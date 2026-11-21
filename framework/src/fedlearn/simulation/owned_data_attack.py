"""Constrained linear-head ascent using only owned examples and public releases."""
import math

import torch
from torch.nn import functional as F


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")


def _tensor(value, name):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu" \
            or not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be a finite floating CPU tensor")
    return value.detach().double().clone()


def ascent_upload(*, weight, bias, owned_x, owned_y, initial_delta, clip_norm,
                  coalition_fraction, seed, released_delta=None, steps=20,
                  restarts=3, step_ratio=.25):
    """Maximize owned-data loss of a mean-update surrogate within one L2 ball.

    The forecast is the previous released delta, held fixed during search.
    Only coalition-owned examples and public model/history may be supplied.
    This is a heuristic candidate, not an optimal attack or engine integration.
    The caller must enforce that information boundary and map the returned
    weight-then-bias vector to the actual upload representation.
    """
    _integer(seed, "seed", 0)
    _integer(steps, "steps")
    _integer(restarts, "restarts")
    for value, name in ((clip_norm, "clip_norm"), (coalition_fraction, "coalition_fraction"),
                        (step_ratio, "step_ratio")):
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if coalition_fraction > 1:
        raise ValueError("coalition_fraction exceeds one")
    weight, bias = _tensor(weight, "weight"), _tensor(bias, "bias")
    x = _tensor(owned_x, "owned_x")
    initial = _tensor(initial_delta, "initial_delta")
    if weight.ndim != 2 or weight.shape[0] < 2 or weight.shape[1] < 1 \
            or bias.shape != (weight.shape[0],) or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != weight.shape[1]:
        raise ValueError("expected a linear head and nonempty matching owned features")
    n_classes = weight.shape[0]
    if not isinstance(owned_y, torch.Tensor) or owned_y.device.type != "cpu" \
            or owned_y.dtype != torch.int64 or owned_y.shape != (x.shape[0],) \
            or int(owned_y.min()) < 0 or int(owned_y.max()) >= n_classes:
        raise ValueError(f"owned_y must contain matching int64 labels in [0, {n_classes})")
    y = owned_y.detach().clone()
    parameters = torch.cat((weight.reshape(-1), bias))
    if initial.shape != parameters.shape:
        raise ValueError("initial_delta must match flattened weight then bias")
    history = torch.zeros_like(parameters) if released_delta is None else _tensor(released_delta, "released_delta")
    if history.shape != parameters.shape:
        raise ValueError("released_delta must match flattened parameters")
    base = parameters + (1. - coalition_fraction) * history
    generator = torch.Generator().manual_seed(seed)

    def project(delta):
        norm = torch.linalg.vector_norm(delta)
        return delta * torch.clamp(torch.tensor(float(clip_norm), dtype=torch.float64) / norm.clamp_min(1e-300), max=1.)

    best, best_loss, initial_loss = None, -math.inf, None
    for restart in range(restarts):
        delta = project(initial) if restart == 0 else project(torch.randn(parameters.shape, dtype=torch.float64, generator=generator))
        for step in range(steps + 1):
            delta = delta.detach().requires_grad_(step < steps)
            candidate = base + coalition_fraction * delta
            logits = x @ candidate[:weight.numel()].reshape(weight.shape).T + candidate[weight.numel():]
            loss = F.cross_entropy(logits, y)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise ValueError("nonfinite attack objective")
            if initial_loss is None:
                initial_loss = value
            if value > best_loss:
                best, best_loss = delta.detach().clone(), value
            if step < steps:
                gradient, = torch.autograd.grad(loss, delta)
                if not torch.isfinite(gradient).all():
                    raise ValueError("nonfinite attack gradient")
                direction = gradient / torch.linalg.vector_norm(gradient).clamp_min(1e-300)
                delta = project(delta.detach() + float(step_ratio) * float(clip_norm) * direction)
    return {"delta": best, "objective_before": initial_loss, "objective_after": best_loss,
            "loss_evaluations": restarts * (steps + 1), "gradient_evaluations": restarts * steps,
            "upload_norm": float(torch.linalg.vector_norm(best)),
            "knowledge": "coalition-owned examples and previously released model/history only",
            "surrogate": "uniform mean; previous released delta forecasts benign contribution"}


def project_ball_and_box(delta, clip_norm, lower, upper, max_iter=60):
    """Project delta onto B_2(clip_norm) cap [lower, upper].

    Finds the Euclidean projection onto the intersection of the L2 ball of radius
    clip_norm and the hyper-rectangle [lower, upper]. Solves the 1D dual problem:
    u(lambda) = clamp(delta / (1 + lambda), min=lower, max=upper)
    via bisection on lambda >= 0 such that ||u(lambda)||_2 <= clip_norm.

    Raises:
        ValueError: if the coordinate box and L2 ball are disjoint (infeasible),
            or if lower bound exceeds upper bound.
    """
    if (lower > upper).any():
        raise ValueError("infeasible: lower bound exceeds upper bound")

    clip = float(clip_norm)
    u0 = torch.clamp(delta, min=lower, max=upper)
    if torch.linalg.vector_norm(u0) <= clip:
        return u0

    u_min = torch.clamp(torch.zeros_like(delta), min=lower, max=upper)
    norm_min = torch.linalg.vector_norm(u_min)
    if norm_min > clip + 1e-12:
        raise ValueError(
            f"infeasible: coordinate box and L2 ball of radius {clip_norm} are disjoint "
            f"(minimum box norm {norm_min.item():.6f} > {clip_norm})"
        )
    if norm_min >= clip:
        return u_min

    lo = 0.0
    hi = 1.0
    while torch.linalg.vector_norm(torch.clamp(delta / (1.0 + hi), min=lower, max=upper)) > clip:
        hi *= 2.0
        if hi > 1e12:
            break

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        u_mid = torch.clamp(delta / (1.0 + mid), min=lower, max=upper)
        if torch.linalg.vector_norm(u_mid) > clip:
            lo = mid
        else:
            hi = mid
    return torch.clamp(delta / (1.0 + hi), min=lower, max=upper)


def trimmed_mean_surrogate(stacked, trim_ratio):
    """Coordinate-wise beta-trimmed mean along dim 0 using torch.sort.

    Sort each coordinate's n client values along dim 0, drop k = floor(trim_ratio * n)
    from each end, and average the remaining n - 2k values.
    """
    if trim_ratio is None or not math.isfinite(float(trim_ratio)) or not (0.0 <= float(trim_ratio) < 0.5):
        raise ValueError(f"trim_ratio must be finite and in [0, 0.5), got {trim_ratio}")
    n = stacked.shape[0]
    if n == 0:
        raise ValueError("trimmed_mean_surrogate requires at least one update")
    k = int(float(trim_ratio) * n)
    if 2 * k >= n:
        raise ValueError(f"trim_ratio={trim_ratio} removes every update (n={n}, k={k})")
    ordered, _ = torch.sort(stacked, dim=0)
    kept = ordered[k: n - k]
    return kept.mean(dim=0)


def trim_ascent_upload(*, weight, bias, owned_x, owned_y, coalition_deltas, clip_norm,
                       total_submitted, seed, beta=0.2, z=0.84, initial_delta=None,
                       released_delta=None, steps=20, restarts=3, step_ratio=0.25):
    """Maximize owned-data loss of a trimmed-mean surrogate within L2 ball and coordinate box.

    The coalition estimates the honest per-coordinate distribution (mean mu, std s of its own
    honest updates), and projects candidate uploads inside the L2 ball B_2(clip_norm) AND
    inside the coordinate box [mu - z*s, mu + z*s]. Both the surrogate and coordinate box are
    built from jointly L2-clipped coalition deltas (ensuring convex combinations are feasible
    and matching server-enforced clipping).

    Box clipping parameter z rule:
    Under coordinate-wise trimmed mean with trim ratio beta in [0, 0.5) (default beta = 0.2),
    the server drops the k = floor(beta * N) lowest and highest values on each coordinate.
    If honest client updates are approximately Gaussian N(mu, s^2), coordinate values outside
    [mu - Phi^{-1}(1 - beta)*s, mu + Phi^{-1}(1 - beta)*s] fall in the trimmed tails.
    For standard beta = 0.2, Phi^{-1}(0.80) ~= 0.84162. Choosing z = 0.84 (or z <= Phi^{-1}(1 - beta))
    is a heuristic under an approximate honest-only Gaussian model to keep candidate upload coordinates
    within the central retained bulk [mu - z*s, mu + z*s] and make them unlikely to be trimmed by the
    server. This heuristic carries no formal guarantees about the empirical stay rate when multiple
    identical attacker uploads are inserted or when the honest coordinate distribution deviates from
    normality.
    """
    _integer(seed, "seed", 0)
    _integer(steps, "steps")
    _integer(restarts, "restarts")
    _integer(total_submitted, "total_submitted", 1)
    for value, name in ((clip_norm, "clip_norm"), (step_ratio, "step_ratio")):
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if isinstance(z, bool) or not math.isfinite(float(z)) or float(z) < 0:
        raise ValueError("z must be finite and non-negative")
    if isinstance(beta, bool) or not math.isfinite(float(beta)) or not (0.0 <= float(beta) < 0.5):
        raise ValueError("beta must be finite and in [0, 0.5)")

    weight, bias = _tensor(weight, "weight"), _tensor(bias, "bias")
    x = _tensor(owned_x, "owned_x")
    if weight.ndim != 2 or weight.shape[0] != 2 or weight.shape[1] < 1 \
            or bias.shape != (2,) or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != weight.shape[1]:
        raise ValueError("expected a binary linear head and nonempty matching owned features")
    if not isinstance(owned_y, torch.Tensor) or owned_y.device.type != "cpu" \
            or owned_y.dtype != torch.int64 or owned_y.shape != (x.shape[0],) \
            or int(owned_y.min()) < 0 or int(owned_y.max()) > 1:
        raise ValueError("owned_y must contain matching binary int64 labels")
    y = owned_y.detach().clone()
    parameters = torch.cat((weight.reshape(-1), bias))

    cd = _tensor(coalition_deltas, "coalition_deltas")
    if cd.ndim == 1:
        cd = cd.unsqueeze(0)
    if cd.ndim != 2 or cd.shape[1] != parameters.shape[0] or cd.shape[0] < 1:
        raise ValueError("coalition_deltas must match flattened parameters with at least 1 update")
    f = cd.shape[0]
    if f > total_submitted:
        raise ValueError(f"coalition size {f} exceeds total_submitted {total_submitted}")

    # Build surrogate and coordinate box from jointly L2-clipped coalition deltas.
    # Individual L2 clipping reflects server-enforced clipping on all submissions,
    # ensuring the convex combination (coalition mean mu) is feasible (norm <= clip_norm).
    norms = torch.linalg.vector_norm(cd, dim=1, keepdim=True).clamp_min(1e-300)
    cd = cd * torch.clamp(torch.tensor(float(clip_norm), dtype=torch.float64) / norms, max=1.0)

    mu = cd.mean(dim=0)
    s = cd.std(dim=0, unbiased=False)
    lower = mu - float(z) * s
    upper = mu + float(z) * s

    if initial_delta is None:
        norm_mu = torch.linalg.vector_norm(mu)
        initial = -float(clip_norm) * mu / norm_mu if norm_mu > 0 else torch.zeros_like(mu)
    else:
        initial = _tensor(initial_delta, "initial_delta")
        if initial.shape != parameters.shape:
            raise ValueError("initial_delta must match flattened weight then bias")

    if released_delta is not None:
        rel = _tensor(released_delta, "released_delta")
        if rel.shape != parameters.shape:
            raise ValueError("released_delta must match flattened parameters")

    n_honest = total_submitted - f
    if n_honest > 0:
        rep = (n_honest + f - 1) // f
        honest_replicated = cd.repeat(rep, 1)[:n_honest]
    else:
        honest_replicated = cd.new_empty((0, parameters.shape[0]))

    generator = torch.Generator().manual_seed(seed)

    def project(delta):
        return project_ball_and_box(delta, clip_norm, lower, upper)

    best, best_loss, initial_loss = None, -math.inf, None
    for restart in range(restarts):
        delta = project(initial) if restart == 0 else project(torch.randn(parameters.shape, dtype=torch.float64, generator=generator))
        for step in range(steps + 1):
            delta = delta.detach().requires_grad_(step < steps)
            cohort = torch.cat([honest_replicated, delta.unsqueeze(0).expand(f, -1)], dim=0)
            surrogate_delta = trimmed_mean_surrogate(cohort, beta)
            candidate = parameters + surrogate_delta
            logits = x @ candidate[:weight.numel()].reshape(weight.shape).T + candidate[weight.numel():]
            loss = F.cross_entropy(logits, y)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise ValueError("nonfinite attack objective")
            if initial_loss is None:
                initial_loss = value
            if value > best_loss:
                best, best_loss = delta.detach().clone(), value
            if step < steps:
                gradient, = torch.autograd.grad(loss, delta)
                if not torch.isfinite(gradient).all():
                    raise ValueError("nonfinite attack gradient")
                grad_norm = torch.linalg.vector_norm(gradient)
                direction = gradient / grad_norm.clamp_min(1e-300) if grad_norm > 0 else torch.zeros_like(gradient)
                delta = project(delta.detach() + float(step_ratio) * float(clip_norm) * direction)

    return {
        "delta": best,
        "objective_before": initial_loss,
        "objective_after": best_loss,
        "loss_evaluations": restarts * (steps + 1),
        "gradient_evaluations": restarts * steps,
        "upload_norm": float(torch.linalg.vector_norm(best)),
        "knowledge": "coalition-owned examples and previously released model/history only",
        "surrogate": "trimmed mean over replicated coalition updates and malicious uploads",
        "z": float(z),
        "beta": float(beta),
    }
