"""FR-13 — central differential privacy on the FFA-LoRA adapter delta.

An honest-but-curious server adds Gaussian noise at aggregation time to the released global
adapter, giving client-level (user-level) (epsilon, delta)-DP: one client = one privacy unit.

The mechanism operates over the *aggregatable* adapter keys ONLY — the adapter ``B`` and the
classification head, i.e. every client key that is NOT a frozen ``lora_A`` key. The frozen ``A``
is never touched here (the caller re-attaches it bit-identically), which is precisely what keeps
the FFA invariant ``avg(B) @ A == avg(B @ A)`` exact under DP: noise and clipping change only the
released ``B`` + head dimensions, and the shared ``A`` factors out unchanged.

Steps (mirrors ``RobustAggregator``'s delta pattern, ``robust_aggregation.py:261-282``):

1. ``delta_i = client[k] - global[k]`` over the aggregatable keys.
2. Clip ``delta_i`` JOINTLY to L2 norm ``S`` (global-norm convention, :func:`clip_l2_norm`). One
   client's sensitivity to the summed delta is then exactly ``S``.
3. **Uniform** average (weight ``1/N``), NOT num_examples-weighted — weighting by an
   attacker-reported example count would inflate that client's sensitivity above ``S`` and void
   the epsilon claim. The DP path deliberately drops the weighting (DP-path-only).
4. Add Gaussian noise ``N(0, (c*z*S/N)^2)`` per coordinate on the aggregatable keys. ``z`` is the
   noise multiplier; ``z=0`` is the noiseless clip+uniform-average sanity path. ``c`` is the
   adjacency factor: 1 for add/remove (one client's delta vs. none, over a fixed public
   denominator ``N``), 2 for replace-one (one client's delta vs. any other clipped delta). The
   accountant reads ``z`` as noise std / sensitivity under the chosen relation, so the same ``z``
   carries the same epsilon, for a different neighbour definition.
5. Return ``{k: global[k] + mean_delta[k]}`` for the aggregatable keys; the caller re-attaches
   the frozen keys.

The RNG is a caller-supplied :class:`torch.Generator` so empirical-noise / reproducibility tests
are deterministic; ``None`` draws fresh entropy (the production default).

All arithmetic is done in float32 on CPU: this is a small, server-side reduction over adapter
deltas, and a CPU generator keeps the noise reproducible regardless of the aggregator's device.
"""

import math
import os
from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

# Reuse the exact same global-L2-norm clip the robust-aggregation path (FR-12) uses, so DP clipping
# and Byzantine clipping share one definition of "an update's norm". Imported at module top; the
# strategy imports THIS module lazily (inside the DP branch) to avoid an import cycle.
from fedlearn.hardware.precision import assert_dp_fp32
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.robust_aggregation import centered_clip, clip_l2_norm, trimmed_mean


@contextmanager
def dp_fp32_matmul_scope():
    """Enforce strict FP32 matmul precision (disable CUDA/cuDNN TF32) inside DP scope.

    Saves and restores prior ``torch.get_float32_matmul_precision()`` and
    ``allow_tf32`` flags on scope exit so surrounding mixed-precision training is
    unaffected.
    """
    has_precision_fn = hasattr(torch, "get_float32_matmul_precision") and hasattr(
        torch, "set_float32_matmul_precision"
    )
    prev_precision = torch.get_float32_matmul_precision() if has_precision_fn else None

    cuda_matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    has_cuda_tf32 = cuda_matmul is not None and hasattr(cuda_matmul, "allow_tf32")
    prev_cuda_tf32 = bool(cuda_matmul.allow_tf32) if has_cuda_tf32 else None

    cudnn_mod = getattr(torch.backends, "cudnn", None)
    has_cudnn_tf32 = cudnn_mod is not None and hasattr(cudnn_mod, "allow_tf32")
    prev_cudnn_tf32 = bool(cudnn_mod.allow_tf32) if has_cudnn_tf32 else None

    try:
        if has_precision_fn:
            torch.set_float32_matmul_precision("highest")
        if has_cuda_tf32:
            cuda_matmul.allow_tf32 = False
        if has_cudnn_tf32:
            cudnn_mod.allow_tf32 = False
        yield
    finally:
        if has_precision_fn and prev_precision is not None:
            torch.set_float32_matmul_precision(prev_precision)
        if has_cuda_tf32 and prev_cuda_tf32 is not None:
            cuda_matmul.allow_tf32 = prev_cuda_tf32
        if has_cudnn_tf32 and prev_cudnn_tf32 is not None:
            cudnn_mod.allow_tf32 = prev_cudnn_tf32


# Rules whose replace-one L2 sensitivity shrinks with the cohort. The coordinate-wise median is
# deliberately absent: one client can move it by as much as S at any n, so it has no 1/n bound.
_REPLACE_ONE_RULES = ("mean", "trimmed_mean", "centered_clip")

# Neighbour relations dp_aggregate calibrates for, and the sensitivity of its clipped mean under each,
# in units of S/N. Add/remove holds only over a fixed public denominator: dividing by a cohort size that
# depends on who took part makes one removal move the mean by up to 2S/N (tests/test_dp_adjacency.py).
ADJACENCY_SENSITIVITY_FACTOR = {"add_remove": 1.0, "replace_one": 2.0}

_CSPRNG_CHUNK_PAIRS = 524_288  # 524k float64 pairs = ~8 MiB per os.urandom chunk
_INV_2_53 = 2.0 ** -53
_TWO_PI = 2.0 * math.pi


def sample_gaussian_noise(
    shape: Tuple[int, ...],
    std: float,
    *,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    csprng: Optional[bool] = None,
    high_precision: bool = False,
) -> torch.Tensor:
    """Sample Gaussian noise N(0, std^2) with optional CSPRNG and float64 Box-Muller snapping resistance.

    Args:
        shape: Output tensor shape.
        std: Standard deviation (>= 0).
        generator: Optional torch.Generator used when ``csprng=False``.
        device: Target torch device.
        dtype: Target torch dtype (default ``torch.float32``).
        csprng: If True (or ``None`` when ``generator is None``), draw 53-bit uniform variates
            from ``os.urandom`` and transform via double-precision Box-Muller before casting to
            ``dtype`` (snapping-resistant).
        high_precision: If True (and ``csprng=False``), draw float64 uniforms from ``generator``
            and transform via float64 Box-Muller before casting to ``dtype``.
    """
    if std is None or not math.isfinite(std) or std < 0.0:
        raise ValueError(f"std must be finite and >= 0, got {std!r}")
    if float(std) == 0.0:
        return torch.zeros(shape, dtype=dtype, device=device)

    use_csprng = (generator is None) if csprng is None else bool(csprng)
    if use_csprng:
        numel = math.prod(shape) if shape else 1
        out_np = np.empty(numel, dtype=np.float64)
        pos = 0
        while pos < numel:
            rem = numel - pos
            n_pairs = min(_CSPRNG_CHUNK_PAIRS, (rem + 1) // 2)
            raw = np.frombuffer(os.urandom(16 * n_pairs), dtype=np.uint64)
            u = ((raw >> np.uint64(11)).astype(np.float64) + 0.5) * _INV_2_53
            u1 = u[:n_pairs]
            u2 = u[n_pairs:]
            r = np.sqrt(-2.0 * np.log(u1))
            theta = _TWO_PI * u2
            z = np.empty(2 * n_pairs, dtype=np.float64)
            z[0::2] = r * np.cos(theta)
            z[1::2] = r * np.sin(theta)
            take = min(rem, 2 * n_pairs)
            out_np[pos : pos + take] = float(std) * z[:take]
            pos += take
        t64 = torch.from_numpy(out_np).reshape(shape)
        return t64.to(device=device, dtype=dtype)

    if generator is None:
        generator = torch.Generator()
        generator.seed()

    if high_precision:
        numel = math.prod(shape) if shape else 1
        n_pairs = (numel + 1) // 2
        u = torch.empty(2 * n_pairs, dtype=torch.float64).uniform_(0.0, 1.0, generator=generator)
        u1 = torch.clamp(u[:n_pairs], min=_INV_2_53)
        u2 = u[n_pairs:]
        r = torch.sqrt(-2.0 * torch.log(u1))
        theta = _TWO_PI * u2
        z = torch.empty(2 * n_pairs, dtype=torch.float64)
        z[0::2] = r * torch.cos(theta)
        z[1::2] = r * torch.sin(theta)
        t64 = (float(std) * z[:numel]).reshape(shape)
        return t64.to(device=device, dtype=dtype)

    noise = torch.empty(shape, dtype=dtype, device=device)
    noise.normal_(mean=0.0, std=float(std), generator=generator)
    return noise


def replace_one_sensitivity(
    rule: str, num_clients: int, clip_norm: float, trim_ratio: float = 0.0,
    centered_clip_tau: Optional[float] = None,
) -> float:
    """L2 sensitivity of a clipped aggregate when ONE client's update is replaced by another.

    Each client's delta is jointly clipped to L2 norm ``S``, so a replaced delta moves by at most
    ``2S``. The uniform mean therefore moves by at most ``2S/n``. A coordinate-wise trimmed mean
    that drops ``k = floor(trim_ratio * n)`` values from each end (the same ``k`` as
    :func:`fedlearn.server.robust_aggregation.trimmed_mean`) moves by at most ``2S/(n - 2k)``:
    every coordinate of the trimmed SUM moves by at most the change in the replaced client's value
    at that coordinate, so the joint L2 change is at most ``||x - x'||_2 / (n - 2k)``.
    For centered clipping around a fixed or already-released centre c with radius ``tau`` (at 1 iteration),
    radial projection onto the ball B(c, tau) is non-expansive: ||clip(x - c, tau) - clip(x' - c, tau)||_2 <=
    min(||x - x'||_2, 2 * tau). Because ||x - x'||_2 <= 2 * S, the difference per replaced client is at most
    2 * min(S, tau), yielding sensitivity 2 * min(S, tau) / n. The centre c must be public or a prior DP release.

    This is replace-one adjacency, which is NOT the default add/remove convention of :func:`dp_aggregate`
    (sensitivity ``S/n``); the two must not be mixed within one comparison.

    Raises:
        ValueError: on an unsupported rule, ``num_clients < 1``, non-positive ``clip_norm``,
            negative ``trim_ratio``, or a trim that removes every client.
    """
    if rule not in _REPLACE_ONE_RULES:
        raise ValueError(f"rule must be one of {_REPLACE_ONE_RULES}, got {rule!r}")
    if num_clients is None or num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}")
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError(f"clip_norm (S) must be positive and finite, got {clip_norm}")
    if rule == "mean":
        return 2.0 * float(clip_norm) / num_clients
    if rule == "centered_clip":
        tau = float(centered_clip_tau) if (centered_clip_tau is not None and centered_clip_tau > 0) else float(clip_norm)
        eff_tau = min(float(clip_norm), tau)
        return 2.0 * eff_tau / num_clients
    if trim_ratio is None or not math.isfinite(trim_ratio) or trim_ratio < 0:
        raise ValueError(f"trim_ratio must be finite and >= 0, got {trim_ratio}")
    k = int(trim_ratio * num_clients)  # floor, matching robust_aggregation.trimmed_mean
    kept = num_clients - 2 * k
    if kept <= 0:
        raise ValueError(
            f"trim_ratio={trim_ratio} removes every client (n={num_clients}, k={k})."
        )
    return 2.0 * float(clip_norm) / kept


def _clipped_deltas(results, global_params, keys, clip_norm):
    """Per-client deltas from ``global_params`` over ``keys``, each JOINTLY clipped to L2 norm ``S``.

    Returns ``(ref, clipped)``: the float32 CPU delta reference and one clipped ``OrderedDict`` per
    client, in arrival order. ``num_examples`` is ignored — every DP rule here is unweighted.
    """
    # Delta reference restricted to the aggregatable keys, as float32 CPU.
    ref: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for k in keys:
        if k not in global_params:
            raise KeyError(f"aggregatable key {k!r} missing from global_params.")
        ref[k] = global_params[k].detach().float().cpu()
    assert_dp_fp32(ref, name="dp_reference")

    clipped_deltas = []
    for _client_id, params, _num_examples in normalize_updates(results):
        delta: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        for k in keys:
            if k not in params:
                raise KeyError(f"client update missing aggregatable key {k!r}.")
            delta[k] = params[k].detach().float().cpu() - ref[k]
            # A non-finite (NaN/Inf) coordinate makes the L2 norm non-finite, so the clip becomes a
            # no-op (scale = min(1.0, S/NaN) = 1.0) or produces NaN (Inf*0), silently defeating the
            # sensitivity bound the (eps, delta) guarantee rests on and corrupting the whole
            # aggregated coordinate for every client. Reject it loudly, like the other contract checks.
            if not torch.isfinite(delta[k]).all():
                raise ValueError(
                    f"client {_client_id!r} sent a non-finite value in aggregatable key {k!r} "
                    "(NaN/Inf); a non-finite update defeats the DP L2 clip and would corrupt the "
                    "aggregate — rejecting the round."
                )
        assert_dp_fp32(delta, name="dp_delta")
        # Joint L2 clip of the whole delta to S (sensitivity of one client to the sum is then S).
        clipped, _orig_norm = clip_l2_norm(delta, clip_norm)
        assert_dp_fp32(clipped, name="dp_clipped_delta")
        clipped_deltas.append(clipped)
    return ref, clipped_deltas


# Public name for the shared clip step (ComposedStrategy reuses it so its clipping is the same code
# as dp_robust_aggregate's). An alias rather than a rename: dp_aggregate and dp_robust_aggregate bind
# a local named ``clipped_deltas``, which would shadow a function of that name.
clipped_deltas = _clipped_deltas


def _extract_reference(
    global_params: "OrderedDict[str, torch.Tensor]", keys: Sequence[str]
) -> "OrderedDict[str, torch.Tensor]":
    ref: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for k in keys:
        if k not in global_params:
            raise KeyError(f"aggregatable key {k!r} missing from global_params.")
        ref[k] = global_params[k].detach().float().cpu()
    assert_dp_fp32(ref, name="dp_reference")
    return ref


def dp_aggregate(
    results: Sequence[tuple],
    global_params: "OrderedDict[str, torch.Tensor]",
    aggregatable_keys: Iterable[str],
    clip_norm: float,
    noise_multiplier: float,
    generator: Optional[torch.Generator] = None,
    adjacency: str = "add_remove",
    public_cohort: Optional[int] = None,
    fixed_denominator: Optional[float] = None,
    strict_cohort_check: bool = False,
    csprng_noise: Optional[bool] = None,
    high_precision_noise: bool = False,
) -> "OrderedDict[str, torch.Tensor]":
    """Central-DP aggregation of adapter deltas over the aggregatable keys only.

    Args:
        results: client updates, each ``(client_id, params, num_examples)`` or ``(params,
            num_examples)``; ``params`` is an ``OrderedDict[str, Tensor]`` or a JSON string
            decoding to a dict of lists (mirrors ``FedAvgAggregator``'s accepted wire shapes).
            ``num_examples`` is intentionally ignored — the DP average is uniform.
        global_params: the current running global (delta reference). Must contain every key in
            ``aggregatable_keys``.
        aggregatable_keys: the client keys to privatise (adapter ``B`` + head) — every client key
            that is NOT a frozen ``lora_A`` key. Clipping and noise touch ONLY these keys.
        clip_norm: the L2 clip bound ``S`` (> 0), applied jointly to each client's delta.
        noise_multiplier: ``z`` (>= 0). Per-coordinate Gaussian std is ``c*z*S/denom`` with ``c`` from
            :data:`ADJACENCY_SENSITIVITY_FACTOR`; ``z=0`` => no noise (deterministic clip + uniform
            average).
        generator: optional :class:`torch.Generator` for reproducible noise; ``None`` => fresh
            entropy.
        adjacency: ``"add_remove"`` (default) or ``"replace_one"``: the neighbour relation the
            accounted epsilon refers to.
        public_cohort: the fixed, public cohort size. Under ``replace_one``, a call with a different
            update count is refused. Under ``add_remove``, unless ``strict_cohort_check=True``,
            a varying update count (including empty) divides by ``fixed_denominator`` or
            ``public_cohort`` without acting as a presence oracle.
        fixed_denominator: explicit public denominator ``D`` (> 0) overriding ``public_cohort`` / ``n``.
        strict_cohort_check: if True under ``add_remove``, enforce ``len(results) == public_cohort``.
        csprng_noise: if True, draw snapping-resistant Gaussian noise via ``os.urandom`` float64 Box-Muller.
        high_precision_noise: if True (when ``csprng_noise=False``), use float64 Box-Muller with ``generator``.

    Returns:
        ``OrderedDict`` ``{k: global_params[k] + mean_delta[k]}`` for ``k`` in ``aggregatable_keys``
        (in that order), as float32 CPU tensors. Frozen keys are the caller's to re-attach.

    Raises:
        ValueError: on invalid bounds, empty ``results`` without a public denominator, empty
            ``aggregatable_keys``, an unknown ``adjacency``, or a strict cohort mismatch.
        KeyError: if a key is missing from ``global_params`` or from a client's params.
    """
    if adjacency not in ADJACENCY_SENSITIVITY_FACTOR:
        raise ValueError(f"adjacency must be one of {sorted(ADJACENCY_SENSITIVITY_FACTOR)}, got {adjacency!r}")
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError(f"clip_norm (S) must be positive and finite, got {clip_norm}")
    if noise_multiplier is None or not math.isfinite(noise_multiplier) or noise_multiplier < 0:
        raise ValueError(f"noise_multiplier (z) must be finite and >= 0, got {noise_multiplier}")
    if fixed_denominator is not None and (not math.isfinite(fixed_denominator) or fixed_denominator <= 0):
        raise ValueError(f"fixed_denominator must be positive and finite, got {fixed_denominator}")
    if public_cohort is not None and (not math.isfinite(public_cohort) or public_cohort < 1):
        raise ValueError(f"public_cohort must be >= 1 and finite, got {public_cohort}")

    keys = list(aggregatable_keys)
    if not keys:
        raise ValueError("dp_aggregate requires at least one aggregatable key.")

    use_csprng = (generator is None) if csprng_noise is None else bool(csprng_noise)
    with dp_fp32_matmul_scope():
        has_public_denom = (fixed_denominator is not None) or (public_cohort is not None)
        if adjacency == "replace_one":
            if not results:
                raise ValueError("dp_aggregate requires at least one client update.")
            ref, clipped_list = _clipped_deltas(results, global_params, keys, clip_norm)
            n = len(clipped_list)
            if public_cohort is not None and n != public_cohort:
                raise ValueError(
                    f"dp_aggregate received {n} client updates but the public cohort is {public_cohort}: the "
                    f"noise is calibrated for a fixed denominator, so releasing on a different cohort size "
                    f"would understate epsilon."
                )
            denom = float(fixed_denominator) if fixed_denominator is not None else float(n)
        else:  # add_remove
            if has_public_denom:
                if strict_cohort_check:
                    if not results:
                        raise ValueError("dp_aggregate requires at least one client update.")
                    ref, clipped_list = _clipped_deltas(results, global_params, keys, clip_norm)
                    n = len(clipped_list)
                    if public_cohort is not None and n != public_cohort:
                        raise ValueError(
                            f"dp_aggregate received {n} client updates but the public cohort is {public_cohort}: the "
                            f"noise is calibrated for a fixed denominator, so releasing on a different cohort size "
                            f"would understate epsilon."
                        )
                else:
                    if results:
                        ref, clipped_list = _clipped_deltas(results, global_params, keys, clip_norm)
                    else:
                        ref = _extract_reference(global_params, keys)
                        clipped_list = []
                denom = float(fixed_denominator if fixed_denominator is not None else public_cohort)
            else:
                if not results:
                    raise ValueError("dp_aggregate requires at least one client update.")
                ref, clipped_list = _clipped_deltas(results, global_params, keys, clip_norm)
                denom = float(len(clipped_list))

        # Sum of per-client CLIPPED deltas over the aggregatable keys.
        sum_delta: "OrderedDict[str, torch.Tensor]" = OrderedDict(
            (k, torch.zeros_like(ref[k])) for k in keys
        )
        for clipped in clipped_list:
            for k in keys:
                sum_delta[k] = sum_delta[k] + clipped[k]

        # Uniform average (1/denom) + Gaussian noise N(0, (c*z*S/denom)^2) per coordinate on the aggregatable keys.
        std = ADJACENCY_SENSITIVITY_FACTOR[adjacency] * float(noise_multiplier) * float(clip_norm) / denom
        if generator is None and std > 0.0 and not use_csprng:
            generator = torch.Generator()
            generator.seed()
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        for k in keys:
            mean_delta = sum_delta[k] / denom
            if std > 0.0:
                noise = sample_gaussian_noise(
                    mean_delta.shape,
                    std,
                    generator=generator,
                    device=mean_delta.device,
                    dtype=mean_delta.dtype,
                    csprng=use_csprng,
                    high_precision=high_precision_noise,
                )
                mean_delta = mean_delta + noise
            out[k] = ref[k] + mean_delta
            if "running_var" in k or k.endswith(".var"):
                out[k] = torch.clamp(out[k], min=1e-6)
        assert_dp_fp32(out, name="dp_aggregate_output")
        return out


def dp_robust_aggregate(
    results: Sequence[tuple],
    global_params: "OrderedDict[str, torch.Tensor]",
    aggregatable_keys: Iterable[str],
    clip_norm: float,
    noise_multiplier: float,
    rule: str = "mean",
    trim_ratio: float = 0.0,
    centered_clip_tau: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
    adjacency: str = "replace_one",
    public_cohort: Optional[int] = None,
    fixed_denominator: Optional[float] = None,
    csprng_noise: Optional[bool] = None,
    high_precision_noise: bool = False,
) -> "OrderedDict[str, torch.Tensor]":
    """Central DP over a clipped mean, coordinate-wise trimmed mean, or centered clipping.

    Supports ``replace_one`` adjacency (all three rules, enforcing ``len(results) == public_cohort``
    when ``public_cohort`` is set) and ``add_remove`` adjacency (``mean`` and ``centered_clip``,
    requiring an explicit ``public_cohort`` or ``fixed_denominator`` and supporting arbitrary
    including empty participant counts without leaking presence).
    """
    if adjacency not in ADJACENCY_SENSITIVITY_FACTOR:
        raise ValueError(f"adjacency must be one of {sorted(ADJACENCY_SENSITIVITY_FACTOR)}, got {adjacency!r}")
    if noise_multiplier is None or not math.isfinite(noise_multiplier) or noise_multiplier < 0:
        raise ValueError(f"noise_multiplier (z) must be finite and >= 0, got {noise_multiplier}")
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError(f"clip_norm (S) must be positive and finite, got {clip_norm}")
    if fixed_denominator is not None and (not math.isfinite(fixed_denominator) or fixed_denominator <= 0):
        raise ValueError(f"fixed_denominator must be positive and finite, got {fixed_denominator}")
    if public_cohort is not None and (not math.isfinite(public_cohort) or public_cohort < 1):
        raise ValueError(f"public_cohort must be >= 1 and finite, got {public_cohort}")

    keys = list(aggregatable_keys)
    if not keys:
        raise ValueError("dp_robust_aggregate requires at least one aggregatable key.")

    use_csprng = (generator is None) if csprng_noise is None else bool(csprng_noise)
    with dp_fp32_matmul_scope():
        if adjacency == "add_remove":
            if rule not in ("mean", "centered_clip"):
                raise ValueError(
                    f"dp_robust_aggregate under 'add_remove' adjacency only supports ('mean', 'centered_clip'), got {rule!r}"
                )
            if fixed_denominator is None and public_cohort is None:
                raise ValueError(
                    "dp_robust_aggregate under 'add_remove' adjacency requires explicit public_cohort or fixed_denominator."
                )
            denom = float(fixed_denominator if fixed_denominator is not None else public_cohort)
            eff_clip = (
                min(float(clip_norm), float(centered_clip_tau))
                if (rule == "centered_clip" and centered_clip_tau is not None and centered_clip_tau > 0)
                else float(clip_norm)
            )
            sensitivity = eff_clip / denom
            std = float(noise_multiplier) * sensitivity
            if generator is None and std > 0.0 and not use_csprng:
                generator = torch.Generator()
                generator.seed()
            if results:
                ref, clipped_list = _clipped_deltas(results, global_params, keys, eff_clip)
            else:
                ref = _extract_reference(global_params, keys)
                clipped_list = []

            sum_delta: "OrderedDict[str, torch.Tensor]" = OrderedDict(
                (k, torch.zeros_like(ref[k])) for k in keys
            )
            for c in clipped_list:
                for k in keys:
                    sum_delta[k] = sum_delta[k] + c[k]

            out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
            for k in keys:
                agg = sum_delta[k] / denom
                if std > 0.0:
                    agg = agg + sample_gaussian_noise(
                        agg.shape,
                        std,
                        generator=generator,
                        device=agg.device,
                        dtype=agg.dtype,
                        csprng=use_csprng,
                        high_precision=high_precision_noise,
                    )
                out[k] = ref[k] + agg
                if "running_var" in k or k.endswith(".var"):
                    out[k] = torch.clamp(out[k], min=1e-6)
            assert_dp_fp32(out, name="dp_robust_aggregate_output")
            return out

        # replace_one adjacency
        if not results:
            raise ValueError("dp_robust_aggregate requires at least one client update.")
        n = len(results)
        if public_cohort is not None and n != public_cohort:
            raise ValueError(
                f"dp_robust_aggregate received {n} client updates but the public cohort is {public_cohort}: "
                f"releasing on a mismatched cohort violates replace_one sensitivity."
            )
        if fixed_denominator is not None:
            if rule not in ("mean", "centered_clip"):
                raise ValueError(f"dp_robust_aggregate does not support fixed_denominator with rule={rule!r}.")
            eff_clip = (
                min(float(clip_norm), float(centered_clip_tau))
                if (rule == "centered_clip" and centered_clip_tau is not None and centered_clip_tau > 0)
                else float(clip_norm)
            )
            sensitivity = 2.0 * eff_clip / float(fixed_denominator)
            ref, clipped_list = _clipped_deltas(results, global_params, keys, eff_clip)
        else:
            sensitivity = replace_one_sensitivity(
                rule, n, clip_norm, trim_ratio, centered_clip_tau=centered_clip_tau
            )
            ref, clipped_list = _clipped_deltas(results, global_params, keys, clip_norm)

        std = float(noise_multiplier) * sensitivity
        if generator is None and std > 0.0 and not use_csprng:
            generator = torch.Generator()
            generator.seed()
        out = OrderedDict()

        if rule == "centered_clip" and fixed_denominator is None:
            eff_tau = (
                min(float(clip_norm), float(centered_clip_tau))
                if (centered_clip_tau is not None and centered_clip_tau > 0)
                else float(clip_norm)
            )
            flat = torch.stack([torch.cat([c[k].reshape(-1) for k in keys]) for c in clipped_list], dim=0)
            reduced = centered_clip(flat, centre=torch.zeros_like(flat[0]), tau=eff_tau, iterations=1)
            offset = 0
            for k in keys:
                numel = ref[k].numel()
                agg = reduced[offset:offset + numel].reshape(ref[k].shape).clone()
                offset += numel
                if std > 0.0:
                    agg = agg + sample_gaussian_noise(
                        agg.shape,
                        std,
                        generator=generator,
                        device=agg.device,
                        dtype=agg.dtype,
                        csprng=use_csprng,
                        high_precision=high_precision_noise,
                    )
                out[k] = ref[k] + agg
                if "running_var" in k or k.endswith(".var"):
                    out[k] = torch.clamp(out[k], min=1e-6)
            assert_dp_fp32(out, name="dp_robust_aggregate_output")
            return out

        denom_rep = float(fixed_denominator) if fixed_denominator is not None else float(len(clipped_list))
        for k in keys:
            stacked = torch.stack([c[k] for c in clipped_list], dim=0)
            if rule == "mean" or (rule == "centered_clip" and fixed_denominator is not None):
                agg = stacked.sum(dim=0) / denom_rep
            elif rule == "trimmed_mean":
                agg = trimmed_mean(stacked, trim_ratio)
            else:
                raise ValueError(f"rule must be one of {_REPLACE_ONE_RULES}, got {rule!r}")
            if std > 0.0:
                agg = agg + sample_gaussian_noise(
                    agg.shape,
                    std,
                    generator=generator,
                    device=agg.device,
                    dtype=agg.dtype,
                    csprng=use_csprng,
                    high_precision=high_precision_noise,
                )
            out[k] = ref[k] + agg
            if "running_var" in k or k.endswith(".var"):
                out[k] = torch.clamp(out[k], min=1e-6)
        assert_dp_fp32(out, name="dp_robust_aggregate_output")
        return out
