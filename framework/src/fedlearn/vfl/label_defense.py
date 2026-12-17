"""Label-leakage defenses and passive attack diagnostics for vertical FL."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Optional, Tuple

import numpy as np

DefenseMode = Literal["marvell", "maxnorm", "dp_grad", "rr_with_prior", "none"]
_VALID_MODES = frozenset({"marvell", "maxnorm", "dp_grad", "rr_with_prior", "none"})
_ADJACENCY_FACTORS = {"add_remove": 1.0, "replace_one": 2.0}
_PHI = (math.sqrt(5.0) - 1.0) / 2.0
_LOG_HALF = math.log(0.5)
_LOG_SQRT_PI = 0.5 * math.log(math.pi)
_SQRT_TWO_INV = 1.0 / math.sqrt(2.0)


def _log_erfc(x: float) -> float:
    """Compute log(erfc(x)) stably for large x using stdlib math only."""
    if x <= 26.0:
        val = math.erfc(x)
        if val > 0.0:
            return math.log(val)
    x2 = x * x
    # Continued fraction / asymptotic series for log(erfc(x)), x > 26
    inv2x2 = 0.5 / x2
    series = 1.0 - inv2x2 + 3.0 * inv2x2 * inv2x2 - 15.0 * (inv2x2 ** 3)
    return -x2 - math.log(x) - _LOG_SQRT_PI + math.log(series)


def _gdp_delta(epsilon: float, mu: float) -> float:
    """Exact Balle-Wang / GDP delta(epsilon) = Phi(-eps/mu + mu/2) - e^eps * Phi(-eps/mu - mu/2)."""
    if mu <= 0.0:
        return 0.0
    a = -epsilon / mu + 0.5 * mu
    b = -epsilon / mu - 0.5 * mu
    t1 = math.exp(_LOG_HALF + _log_erfc(-a * _SQRT_TWO_INV))
    log_t2 = epsilon + _LOG_HALF + _log_erfc(-b * _SQRT_TWO_INV)
    t2 = math.exp(log_t2) if log_t2 > -745.0 else 0.0
    return max(0.0, t1 - t2)


def _ensure_finite_float(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def _ensure_finite_array(arr: np.ndarray, name: str) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
    return arr


@dataclass(frozen=True)
class VFLDefenseConfig:
    """Configuration for forward embedding and backward gradient defenses.

    Notes on ``mode="rr_with_prior"``:
        Randomized Response is applied **once** to aligned labels before the
        training epoch loop in ``VerticalSplitTrainer.fit()`` (never re-flipped per
        epoch or batch). Formal ``epsilon``-LDP holds strictly when
        ``rr_prior is None`` (uniform over non-true classes) or ``num_classes == 2``;
        for ``K >= 3`` with a skewed ``rr_prior``, non-uniform transition ratios can
        exceed ``exp(rr_epsilon)`` and violate formal ``epsilon``-LDP.
    """

    mode: DefenseMode = "none"
    marvell_budget: float = 4.0
    grad_clip_norm: float = 1.0
    grad_noise_std: float = 0.0
    embed_clip_norm: float | None = None
    embed_noise_std: float = 0.0
    label_smoothing: float = 0.0
    use_passport: bool = False
    rr_epsilon: Optional[float] = None
    rr_prior: Optional[Tuple[float, ...]] = None
    audit_max_samples: int = 512

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {self.mode!r}")
        if _ensure_finite_float(self.marvell_budget, "marvell_budget") < 0.0:
            raise ValueError("marvell_budget must be non-negative")
        if _ensure_finite_float(self.grad_clip_norm, "grad_clip_norm") <= 0.0:
            raise ValueError("grad_clip_norm must be positive")
        if _ensure_finite_float(self.grad_noise_std, "grad_noise_std") < 0.0:
            raise ValueError("grad_noise_std must be non-negative")
        if _ensure_finite_float(self.embed_noise_std, "embed_noise_std") < 0.0:
            raise ValueError("embed_noise_std must be non-negative")
        if self.embed_clip_norm is not None:
            if _ensure_finite_float(self.embed_clip_norm, "embed_clip_norm") <= 0.0:
                raise ValueError("embed_clip_norm must be positive when provided")
        ls = _ensure_finite_float(self.label_smoothing, "label_smoothing")
        if not (0.0 <= ls < 1.0):
            raise ValueError("label_smoothing must satisfy 0.0 <= label_smoothing < 1.0")
        if self.rr_epsilon is not None:
            if _ensure_finite_float(self.rr_epsilon, "rr_epsilon") <= 0.0:
                raise ValueError("rr_epsilon must be positive when provided")
        if self.mode == "rr_with_prior" and self.rr_epsilon is None:
            raise ValueError("rr_epsilon must be provided and positive when mode='rr_with_prior'")
        if self.rr_prior is not None:
            prior_tuple = tuple(_ensure_finite_float(p, "rr_prior") for p in self.rr_prior)
            if len(prior_tuple) < 2 or any(p < 0.0 for p in prior_tuple) or sum(prior_tuple) <= 0.0:
                raise ValueError("rr_prior must contain at least 2 finite non-negative entries with positive sum")
            object.__setattr__(self, "rr_prior", prior_tuple)
        if isinstance(self.audit_max_samples, bool) or int(self.audit_max_samples) < 1:
            raise ValueError("audit_max_samples must be an integer >= 1")
        object.__setattr__(self, "audit_max_samples", int(self.audit_max_samples))


def _validate_binary_grads(
    grads: np.ndarray,
    binary_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(grads, dtype=np.float64)
    y = np.asarray(binary_labels, dtype=np.int64)
    if g.ndim != 2:
        raise ValueError(f"grads must be 2D, got shape {g.shape}")
    _ensure_finite_array(g, "grads")
    if y.shape != (g.shape[0],):
        raise ValueError(f"binary_labels must have shape {(g.shape[0],)}, got {y.shape}")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("binary_labels must contain only 0 and 1")
    return g, y


def _golden_section_min(fn, lo: float, hi: float, iters: int = 48) -> float:
    c = hi - _PHI * (hi - lo)
    d = lo + _PHI * (hi - lo)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - _PHI * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + _PHI * (hi - lo)
            fd = fn(d)
    return 0.5 * (lo + hi)


def marvell_perturb(
    grads: np.ndarray,
    binary_labels: np.ndarray,
    budget: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply MARVEL sumKL-optimal anisotropic Gaussian perturbation to cut-layer gradients."""
    if _ensure_finite_float(budget, "budget") < 0.0:
        raise ValueError("budget must be non-negative")
    g, y = _validate_binary_grads(grads, binary_labels)
    if budget == 0.0 or g.shape[0] == 0:
        return g.copy()
    pos, neg = g[y == 1], g[y == 0]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        return g.copy()

    mu1, mu0 = pos.mean(axis=0), neg.mean(axis=0)
    delta = mu1 - mu0
    delta2 = float(np.sum(delta * delta))
    if delta2 <= 1e-24:
        return g.copy()

    dim = g.shape[1]
    u = delta / math.sqrt(delta2)
    p = pos.shape[0] / g.shape[0]
    q = 1.0 - p
    eps = 1e-8 * delta2 + 1e-16
    r1, r0 = pos - mu1, neg - mu0
    a1 = max(float(np.mean(np.sum(r1 * u, axis=1) ** 2)), eps)
    a0 = max(float(np.mean(np.sum(r0 * u, axis=1) ** 2)), eps)

    total_budget = budget * delta2
    v1 = v0 = 0.0
    if dim > 1:
        b1 = max(float((np.mean(np.sum(r1 * r1, axis=1)) - a1) / (dim - 1)), eps)
        b0 = max(float((np.mean(np.sum(r0 * r0, axis=1)) - a0) / (dim - 1)), eps)
        if b1 > b0:
            v0 = min(b1 - b0, 0.5 * total_budget / (q * (dim - 1)))
        elif b0 > b1:
            v1 = min(b0 - b1, 0.5 * total_budget / (p * (dim - 1)))
    par_budget = max(total_budget - (dim - 1) * (p * v1 + q * v0), 0.0)

    def sum_kl(u1: float) -> float:
        u0 = (par_budget - p * u1) / q
        t1, t0 = a1 + u1, a0 + u0
        return t1 / t0 + t0 / t1 - 2.0 + delta2 * (1.0 / t1 + 1.0 / t0)

    u1_opt = _golden_section_min(sum_kl, 0.0, par_budget / p) if par_budget > 0.0 else 0.0
    u0_opt = max((par_budget - p * u1_opt) / q, 0.0)

    gen = rng if rng is not None else np.random.default_rng()
    noise = np.empty_like(g)
    for mask, s_par, s_orth in (
        (y == 1, math.sqrt(u1_opt), math.sqrt(v1)),
        (y == 0, math.sqrt(u0_opt), math.sqrt(v0)),
    ):
        z = gen.normal(size=(int(mask.sum()), dim))
        z_par = np.sum(z * u, axis=1)[:, None] * u[None, :]
        noise[mask] = s_par * z_par + s_orth * (z - z_par)
    return g + noise


def maxnorm_perturb(
    grads: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Equalize expected squared L2 norms across all samples via isotropic Gaussian noise."""
    g = np.asarray(grads, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"grads must be 2D, got shape {g.shape}")
    _ensure_finite_array(g, "grads")
    if g.shape[0] == 0:
        return g.copy()
    norms_sq = np.sum(g * g, axis=1)
    max_sq = float(np.max(norms_sq))
    if max_sq <= 0.0:
        return g.copy()
    gen = rng if rng is not None else np.random.default_rng()
    sigmas = np.sqrt(np.maximum(0.0, max_sq - norms_sq) / g.shape[1])
    return g + sigmas[:, None] * gen.normal(size=g.shape)


def clip_and_noise(
    tensor: np.ndarray,
    clip_norm: float | None = None,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply per-sample L2 clipping and additive Gaussian noise (rejecting NaN/Inf inputs)."""
    if _ensure_finite_float(noise_std, "noise_std") < 0.0:
        raise ValueError("noise_std must be non-negative")
    if clip_norm is not None and _ensure_finite_float(clip_norm, "clip_norm") <= 0.0:
        raise ValueError("clip_norm must be positive when provided")
    out = np.array(tensor, dtype=np.float64, copy=True)
    _ensure_finite_array(out, "tensor")
    if clip_norm is not None and out.size > 0:
        if out.ndim == 1:
            norm = float(np.linalg.norm(out))
            if norm > clip_norm:
                out *= clip_norm / norm
        else:
            axes = tuple(range(1, out.ndim))
            norms = np.sqrt(np.sum(out * out, axis=axes, keepdims=True))
            scale = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
            out *= scale
    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        out += gen.normal(0.0, noise_std, size=out.shape)
    return out


def calibrate_dp_grad_noise(
    clip_norm: float,
    target_epsilon: float,
    delta: float,
    steps: int = 1,
    adjacency: str = "replace_one",
) -> float:
    """Calibrate per-coordinate Gaussian noise std for ``(epsilon, delta)``-DP cut gradients."""
    cn = _ensure_finite_float(clip_norm, "clip_norm")
    eps = _ensure_finite_float(target_epsilon, "target_epsilon")
    dlt = _ensure_finite_float(delta, "delta")
    if cn <= 0.0:
        raise ValueError("clip_norm must be positive")
    if eps <= 0.0 or not (0.0 < dlt < 1.0):
        raise ValueError("target_epsilon must be > 0 and delta must lie in (0, 1)")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if adjacency not in _ADJACENCY_FACTORS:
        raise ValueError(f"adjacency must be one of {sorted(_ADJACENCY_FACTORS)}, got {adjacency!r}")
    sensitivity = _ADJACENCY_FACTORS[adjacency] * cn
    sqrt_t = math.sqrt(float(steps))
    lo, hi = 1e-6, 1.0
    while _gdp_delta(eps, sqrt_t / hi) > dlt:
        hi *= 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if _gdp_delta(eps, sqrt_t / mid) > dlt:
            lo = mid
        else:
            hi = mid
    return float(hi * sensitivity)


def dp_grad_epsilon(
    noise_std: float,
    clip_norm: float,
    delta: float,
    steps: int = 1,
    adjacency: str = "replace_one",
) -> float:
    """Compute exact analytic Gaussian/GDP epsilon for clipped Gaussian gradient releases."""
    std = _ensure_finite_float(noise_std, "noise_std")
    cn = _ensure_finite_float(clip_norm, "clip_norm")
    dlt = _ensure_finite_float(delta, "delta")
    if std <= 0.0 or cn <= 0.0:
        raise ValueError("noise_std and clip_norm must be positive")
    if not (0.0 < dlt < 1.0) or steps < 1:
        raise ValueError("delta must be in (0, 1) and steps >= 1")
    if adjacency not in _ADJACENCY_FACTORS:
        raise ValueError(f"adjacency must be one of {sorted(_ADJACENCY_FACTORS)}, got {adjacency!r}")
    sensitivity = _ADJACENCY_FACTORS[adjacency] * cn
    mu = math.sqrt(float(steps)) / (std / sensitivity)
    lo, hi = 0.0, max(1.0, mu * mu + 10.0)
    while _gdp_delta(hi, mu) > dlt:
        hi *= 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if _gdp_delta(mid, mu) > dlt:
            lo = mid
        else:
            hi = mid
    return float(hi)


def rr_with_prior(
    labels: np.ndarray,
    epsilon: float,
    num_classes: int = 2,
    prior: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Apply Randomized Response with optional prior-weighted flipping.

    Formal ``epsilon``-LDP holds strictly when ``prior is None`` (uniform over
    non-true classes) or ``num_classes == 2``. For ``num_classes >= 3`` with a
    skewed ``prior``, non-uniform flip weights can break the ``exp(epsilon)``
    likelihood ratio bound.
    """
    eps = _ensure_finite_float(epsilon, "epsilon")
    if eps <= 0.0:
        raise ValueError("epsilon must be positive")
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {y.shape}")
    if np.any((y < 0) | (y >= num_classes)):
        raise ValueError(f"labels must be integers in [0, {num_classes - 1}]")

    exp_eps = math.exp(eps)
    p_keep = exp_eps / (exp_eps + num_classes - 1.0)
    if prior is None:
        prior_vec = np.full(num_classes, 1.0 / num_classes, dtype=np.float64)
    else:
        prior_vec = np.asarray(prior, dtype=np.float64)
        if prior_vec.shape != (num_classes,) or not np.all(np.isfinite(prior_vec)) or np.any(prior_vec < 0.0):
            raise ValueError("prior must be a finite non-negative vector of length num_classes")
        total = float(np.sum(prior_vec))
        if total <= 0.0:
            raise ValueError("prior sum must be positive")
        prior_vec = prior_vec / total

    gen = rng if rng is not None else np.random.default_rng()
    out = y.copy()
    for idx in range(y.shape[0]):
        true_lbl = int(y[idx])
        if gen.random() >= p_keep:
            others = [c for c in range(num_classes) if c != true_lbl]
            weights = np.array([prior_vec[c] for c in others], dtype=np.float64)
            w_sum = float(np.sum(weights))
            probs = weights / w_sum if w_sum > 0.0 else np.full(len(others), 1.0 / len(others))
            out[idx] = int(gen.choice(others, p=probs))
    return out, p_keep


class FedPassPassport:
    """Private per-coordinate affine obfuscation for cut-layer embeddings."""

    def __init__(
        self,
        dim: int,
        seed: int | None = None,
        scale: np.ndarray | None = None,
        bias: np.ndarray | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        gen = np.random.default_rng(seed)
        if scale is None:
            signs = gen.choice(np.array([-1.0, 1.0]), size=dim)
            self.scale = signs * gen.uniform(0.5, 1.5, size=dim)
        else:
            self.scale = np.array(scale, dtype=np.float64, copy=True)
        if bias is None:
            self.bias = gen.normal(0.0, 0.5, size=dim)
        else:
            self.bias = np.array(bias, dtype=np.float64, copy=True)
        if self.scale.shape != (dim,) or self.bias.shape != (dim,):
            raise ValueError(f"scale and bias must have shape {(dim,)}")
        _ensure_finite_array(self.scale, "scale")
        _ensure_finite_array(self.bias, "bias")

    def forward(self, h: np.ndarray) -> np.ndarray:
        """Apply private affine transform ``scale * h + bias``."""
        arr = _ensure_finite_array(np.asarray(h, dtype=np.float64), "embeddings")
        return arr * self.scale + self.bias

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """Propagate upstream gradients through the private scaling factor."""
        arr = _ensure_finite_array(np.asarray(grad_out, dtype=np.float64), "grad_out")
        return arr * self.scale

    def __call__(self, h: np.ndarray) -> np.ndarray:
        return self.forward(h)


def _symmetric_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    n1 = int(np.sum(labels == 1))
    n0 = int(np.sum(labels == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    i = 0
    n = scores.shape[0]
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    u_stat = float(np.sum(ranks[labels == 1])) - n1 * (n1 + 1) / 2.0
    auc = u_stat / (n1 * n0)
    return max(auc, 1.0 - auc)


def label_leak_auc(grads: np.ndarray, binary_labels: np.ndarray) -> dict[str, float]:
    """Measure empirical passive norm and cosine-direction label-leakage AUCs."""
    g, y = _validate_binary_grads(grads, binary_labels)
    norms = np.linalg.norm(g, axis=1)
    norm_auc = _symmetric_roc_auc(y, norms)
    pos, neg = g[y == 1], g[y == 0]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        return {"norm_auc": norm_auc, "direction_auc": 0.5}
    delta = pos.mean(axis=0) - neg.mean(axis=0)
    dnorm = float(np.linalg.norm(delta))
    if dnorm <= 1e-12:
        return {"norm_auc": norm_auc, "direction_auc": 0.5}
    u = delta / dnorm
    cos_sim = np.sum(g * u[None, :], axis=1) / np.maximum(norms, 1e-12)
    return {"norm_auc": norm_auc, "direction_auc": _symmetric_roc_auc(y, cos_sim)}


def _u_center_distance_matrix(dist: np.ndarray) -> np.ndarray:
    """Compute U-centered symmetric zero-diagonal matrix for B >= 4."""
    b = dist.shape[0]
    row_sum = np.sum(dist, axis=1)
    total = float(np.sum(row_sum))
    u_mat = (
        dist
        - row_sum[:, None] / float(b - 2)
        - row_sum[None, :] / float(b - 2)
        + total / float((b - 1) * (b - 2))
    )
    np.fill_diagonal(u_mat, 0.0)
    return u_mat


def _empty_vfl_leakage_metrics() -> dict[str, float]:
    return {
        "norm_auc": 0.5,
        "direction_auc": 0.5,
        "spectral_auc": 0.5,
        "grad_norm_cov": 0.0,
        "grad_isotropy_ratio": 0.0,
        "grad_label_dcor": 0.0,
    }


def audit_vfl_leakage(
    grads_or_embeds: np.ndarray,
    labels: np.ndarray,
    *,
    max_audit_samples: int = 512,
    seed: int | None = 0,
) -> dict[str, float]:
    """Audit passive binary or multiclass label leakage in cut gradients/embeddings.

    Pure-NumPy implementation bounded by ``max_audit_samples`` using Gram-based
    pairwise distances (no ``(B, B, d)`` 3D broadcasting), nominal one-hot
    U-centered distance correlation, and rank-bounded spectrum isotropy over
    ``r = min(B - 1, d)``.
    """
    if isinstance(max_audit_samples, bool) or int(max_audit_samples) < 1:
        raise ValueError("max_audit_samples must be an integer >= 1")
    cap = int(max_audit_samples)

    x = np.asarray(grads_or_embeds, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"grads_or_embeds must be non-empty 2D with d >= 1, got shape {x.shape}")
    _ensure_finite_array(x, "grads_or_embeds")

    y = np.asarray(labels)
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"labels must have shape {(x.shape[0],)}, got {y.shape}")
    if np.issubdtype(y.dtype, np.number):
        _ensure_finite_array(y.astype(np.float64), "labels")

    n_total = x.shape[0]
    if n_total < 2:
        return _empty_vfl_leakage_metrics()

    if n_total > cap:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_total, size=cap, replace=False))
        x_sub = x[idx]
        y_sub = y[idx]
    else:
        x_sub = x
        y_sub = y

    _, y_idx = np.unique(y_sub, return_inverse=True)
    num_classes = int(np.max(y_idx)) + 1 if y_idx.size > 0 else 0
    b_size, dim = x_sub.shape

    norms = np.linalg.norm(x_sub, axis=1)
    mean_norm = float(np.mean(norms))
    grad_norm_cov = float(np.std(norms) / mean_norm) if mean_norm > 1e-12 else 0.0

    if num_classes < 2:
        norm_auc = 0.5
        direction_auc = 0.5
    else:
        norm_aucs = [
            _symmetric_roc_auc((y_idx == cls_id).astype(np.int64), norms)
            for cls_id in range(num_classes)
        ]
        norm_auc = float(np.mean(norm_aucs))

        dir_aucs: list[float] = []
        safe_norms = np.maximum(norms, 1e-12)
        for cls_id in range(num_classes):
            mask = y_idx == cls_id
            delta = x_sub[mask].mean(axis=0) - x_sub[~mask].mean(axis=0)
            dnorm = float(np.linalg.norm(delta))
            if dnorm <= 1e-12:
                dir_aucs.append(0.5)
            else:
                cos_sim = np.einsum("bd,d->b", x_sub, delta / dnorm) / safe_norms
                dir_aucs.append(_symmetric_roc_auc(mask.astype(np.int64), cos_sim))
        direction_auc = float(np.mean(dir_aucs))

    x_centered = x_sub - np.mean(x_sub, axis=0, keepdims=True)
    rank_cap = min(b_size - 1, dim)
    if rank_cap < 1 or float(np.max(np.abs(x_centered))) <= 1e-12:
        grad_isotropy_ratio = 0.0
        spectral_auc = 0.5
    else:
        u_mat, s_vals, _ = np.linalg.svd(x_centered, full_matrices=False)
        s_rank = s_vals[:rank_cap]
        if s_rank.size == 0 or s_rank[0] <= 1e-12:
            grad_isotropy_ratio = 0.0
            spectral_auc = 0.5
        else:
            grad_isotropy_ratio = float(np.clip((s_rank[-1] / s_rank[0]) ** 2, 0.0, 1.0))
            if num_classes < 2:
                spectral_auc = 0.5
            else:
                active_modes = int(np.sum(s_rank > 1e-12))
                num_modes = min(num_classes - 1, rank_cap, active_modes)
                if num_modes < 1:
                    spectral_auc = 0.5
                else:
                    proj = u_mat[:, :num_modes] * s_rank[:num_modes][None, :]
                    spec_aucs = []
                    for cls_id in range(num_classes):
                        cls_mask = (y_idx == cls_id).astype(np.int64)
                        spec_aucs.append(
                            max(
                                _symmetric_roc_auc(cls_mask, proj[:, mode_idx])
                                for mode_idx in range(num_modes)
                            )
                        )
                    spectral_auc = float(np.mean(spec_aucs))

    if b_size < 4 or num_classes < 2 or float(np.max(np.abs(x_centered))) <= 1e-12:
        grad_label_dcor = 0.0
    else:
        sq_norms = np.sum(x_centered * x_centered, axis=1)
        gram = np.einsum("ik,jk->ij", x_centered, x_centered)
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram
        np.maximum(dist_sq, 0.0, out=dist_sq)
        np.fill_diagonal(dist_sq, 0.0)
        dist_x = np.sqrt(dist_sq)
        dist_y = (y_idx[:, None] != y_idx[None, :]).astype(np.float64) * math.sqrt(2.0)

        u_x = _u_center_distance_matrix(dist_x)
        u_y = _u_center_distance_matrix(dist_y)
        inv_scale = 1.0 / float(b_size * (b_size - 3))
        dvar_x = float(np.sum(u_x * u_x)) * inv_scale
        dvar_y = float(np.sum(u_y * u_y)) * inv_scale
        if dvar_x <= 1e-18 or dvar_y <= 1e-18:
            grad_label_dcor = 0.0
        else:
            dcov2_xy = max(0.0, float(np.sum(u_x * u_y)) * inv_scale)
            grad_label_dcor = math.sqrt(min(1.0, dcov2_xy / math.sqrt(dvar_x * dvar_y)))

    return {
        "norm_auc": float(norm_auc),
        "direction_auc": float(direction_auc),
        "spectral_auc": float(spectral_auc),
        "grad_norm_cov": float(grad_norm_cov),
        "grad_isotropy_ratio": float(grad_isotropy_ratio),
        "grad_label_dcor": float(grad_label_dcor),
    }


class LeakageAuditGate:
    """Passive ``"observe"`` leakage audit gate that never mutates gradients or labels."""

    def __init__(
        self,
        *,
        mode: Literal["observe"] = "observe",
        max_auc: float = 0.75,
        max_dcor: float = 0.35,
        max_norm_cov: Optional[float] = None,
        max_audit_samples: int = 512,
        seed: int | None = 0,
    ) -> None:
        if mode != "observe":
            raise ValueError(f"LeakageAuditGate only supports passive mode='observe', got {mode!r}")
        auc_lim = _ensure_finite_float(max_auc, "max_auc")
        if not (0.5 <= auc_lim <= 1.0):
            raise ValueError("max_auc must lie in [0.5, 1.0]")
        dcor_lim = _ensure_finite_float(max_dcor, "max_dcor")
        if not (0.0 <= dcor_lim <= 1.0):
            raise ValueError("max_dcor must lie in [0.0, 1.0]")
        if max_norm_cov is not None and _ensure_finite_float(max_norm_cov, "max_norm_cov") < 0.0:
            raise ValueError("max_norm_cov must be non-negative when provided")
        if isinstance(max_audit_samples, bool) or int(max_audit_samples) < 1:
            raise ValueError("max_audit_samples must be an integer >= 1")
        self.mode: Literal["observe"] = mode
        self.max_auc = auc_lim
        self.max_dcor = dcor_lim
        self.max_norm_cov = None if max_norm_cov is None else float(max_norm_cov)
        self.max_audit_samples = int(max_audit_samples)
        self.seed = seed

    def evaluate(self, grads_or_embeds: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
        """Compute passive leakage metrics and threshold warnings without mutating inputs."""
        metrics = audit_vfl_leakage(
            grads_or_embeds,
            labels,
            max_audit_samples=self.max_audit_samples,
            seed=self.seed,
        )
        warnings: list[str] = []
        for auc_key in ("norm_auc", "direction_auc", "spectral_auc"):
            if metrics[auc_key] > self.max_auc:
                warnings.append(f"{auc_key}={metrics[auc_key]:.4f} > max_auc={self.max_auc:.4f}")
        if metrics["grad_label_dcor"] > self.max_dcor:
            warnings.append(
                f"grad_label_dcor={metrics['grad_label_dcor']:.4f} > max_dcor={self.max_dcor:.4f}"
            )
        if self.max_norm_cov is not None and metrics["grad_norm_cov"] > self.max_norm_cov:
            warnings.append(
                f"grad_norm_cov={metrics['grad_norm_cov']:.4f} > max_norm_cov={self.max_norm_cov:.4f}"
            )
        return {
            "exceeded": bool(warnings),
            "warnings": warnings,
            "metrics": metrics,
        }

    observe = evaluate
    __call__ = evaluate
