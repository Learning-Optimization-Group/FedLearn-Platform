"""Sensitivity Registry and Falsification Engine for Differentially Private Aggregation.

Provides formal SensitivityClaim contracts, a registry of sound aggregation rules under
Central Differential Privacy, and an automated falsification engine that subjects
aggregation functions to structured and randomized adversarial witness search.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, Optional, Tuple

import torch

__all__ = [
    "FalsificationResult",
    "GLOBAL_SENSITIVITY_REGISTRY",
    "SensitivityClaim",
    "SensitivityRegistry",
    "clip_tensor_rows",
    "dp_brem_add_remove_sensitivity",
    "dp_brem_momentum_bound",
    "dp_brem_replace_one_sensitivity",
    "find_sensitivity_witness",
    "fixed_denominator_add_remove_sensitivity",
    "replace_one_sensitivity_bound",
    "validate_dp_brem_sensitivity",
    "validate_fixed_denominator_sensitivity",
    "validate_replace_one_sensitivity",
]

def clip_tensor_rows(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Clips each row of a 2D tensor to maximum L2 norm max_norm."""
    if max_norm <= 0:
        raise ValueError(f"max_norm must be positive, got {max_norm}")
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    factors = torch.clamp(float(max_norm) / torch.clamp(norms, min=1e-12), max=1.0)
    return x * factors


@dataclass(frozen=True)
class SensitivityClaim:
    """Formal sensitivity claim for a differentially private aggregation rule."""

    rule_name: str
    adjacency: str  # 'replace_one' or 'add_remove'
    formula_latex: str
    centre_provenance: str  # 'none', 'constant', 'prior_release', 'private_state'
    cohort_semantics: str  # 'public_constant' or 'realised_cohort'
    calculator: Callable[..., float]

    def compute(self, num_clients: int, clip_norm: float, **kwargs) -> float:
        return self.calculator(num_clients=num_clients, clip_norm=clip_norm, **kwargs)


@dataclass
class FalsificationResult:
    """Outcome of attempting to falsify a sensitivity claim."""

    falsified: bool
    claimed_sensitivity: float
    max_observed_distance: float
    breach_factor: float
    iterations_run: int
    witness_notes: str


def _calc_mean_replace_one(num_clients: int, clip_norm: float, **kwargs) -> float:
    return 2.0 * float(clip_norm) / float(num_clients)


def _calc_mean_add_remove(num_clients: int, clip_norm: float, **kwargs) -> float:
    return float(clip_norm) / float(num_clients)


def _calc_trimmed_mean_replace_one(num_clients: int, clip_norm: float, trim_ratio: float = 0.0, **kwargs) -> float:
    if trim_ratio is None or not math.isfinite(trim_ratio) or not (0.0 <= trim_ratio < 0.5):
        raise ValueError(f"trim_ratio must be finite and in [0, 0.5), got {trim_ratio}")
    k = int(trim_ratio * num_clients)
    kept = num_clients - 2 * k
    if kept <= 0:
        raise ValueError(f"Trim ratio {trim_ratio} removes all {num_clients} clients (2k={2*k})")
    return 2.0 * float(clip_norm) / float(kept)


def _calc_centered_clip_replace_one(
    num_clients: int, clip_norm: float, tau: Optional[float] = None, **kwargs
) -> float:
    tau_val = float(tau) if (tau is not None and tau > 0) else float(clip_norm)
    eff_tau = min(float(clip_norm), tau_val)
    return 2.0 * eff_tau / float(num_clients)


def _calc_centered_clip_add_remove(
    num_clients: int, clip_norm: float, tau: Optional[float] = None, **kwargs
) -> float:
    tau_val = float(tau) if (tau is not None and tau > 0) else float(clip_norm)
    eff_tau = min(float(clip_norm), tau_val)
    return eff_tau / float(num_clients)


def dp_brem_momentum_bound(
    clip_norm: float,
    momentum_beta: float = 0.0,
    window_steps: int = 1,
    *,
    normalized_ema: bool = True,
    momentum_clip_norm: Optional[float] = None,
) -> float:
    """Explicit L2 norm upper bound for bounded/window-reset client or server momentum.

    For per-step clipped vectors ||g_t||_2 <= clip_norm over ``window_steps`` rounds:
    - Normalized EMA m_t = beta * m_{t-1} + (1 - beta) * g_t gives ||m_t||_2 <= (1 - beta^W) * C <= C.
    - Unnormalized accumulator m_t = beta * m_{t-1} + g_t gives ||m_t||_2 <= C * sum_{s=0}^{W-1} beta^s.
    If ``momentum_clip_norm`` is provided, the result is additionally capped by that bound.
    """
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0.0:
        raise ValueError(f"clip_norm must be positive and finite, got {clip_norm!r}")
    if not (math.isfinite(momentum_beta) and 0.0 <= momentum_beta <= 1.0):
        raise ValueError(f"momentum_beta must be in [0, 1], got {momentum_beta!r}")
    if isinstance(window_steps, bool) or not isinstance(window_steps, int) or window_steps < 1:
        raise ValueError(f"window_steps must be an int >= 1, got {window_steps!r}")
    c = float(clip_norm)
    beta = float(momentum_beta)
    if normalized_ema:
        if beta == 1.0:
            bound = 0.0
        else:
            bound = (1.0 - (beta ** window_steps)) * c
    else:
        if math.isclose(beta, 1.0):
            bound = float(window_steps) * c
        else:
            bound = c * (1.0 - (beta ** window_steps)) / (1.0 - beta)
    if momentum_clip_norm is not None:
        if not math.isfinite(momentum_clip_norm) or momentum_clip_norm <= 0.0:
            raise ValueError(f"momentum_clip_norm must be positive and finite, got {momentum_clip_norm!r}")
        bound = min(bound, float(momentum_clip_norm))
    return float(bound)


def dp_brem_replace_one_sensitivity(
    num_clients: int,
    clip_norm: float,
    tau: Optional[float] = None,
    iterations: int = 1,
    momentum_beta: float = 0.0,
    window_steps: int = 1,
    *,
    normalized_ema: bool = True,
    momentum_clip_norm: Optional[float] = None,
    anchor_provenance: str = "prior_release",
    **kwargs,
) -> float:
    """Replace-one sensitivity for DP-BREM centered clipping around a prior DP anchor.

    Starting from a prior DP release / zero anchor, K iterations of centered clipping with
    radius ``tau`` over vectors bounded by ``C_eff`` have exact replace-one sensitivity
    ``K * 2 * min(C_eff, tau) / N`` (1-Lipschitzness of radial ball projection).
    """
    if num_clients is None or not math.isfinite(num_clients) or num_clients <= 0:
        raise ValueError(f"num_clients must be positive and finite, got {num_clients!r}")
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0.0:
        raise ValueError(f"clip_norm must be positive and finite, got {clip_norm!r}")
    if anchor_provenance not in ("prior_release", "constant", "none"):
        raise ValueError(
            f"DP-BREM replace_one requires public/prior-DP anchor provenance, got {anchor_provenance!r}"
        )
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError(f"iterations must be an int >= 1, got {iterations!r}")

    c_eff = (
        dp_brem_momentum_bound(
            clip_norm,
            momentum_beta=momentum_beta,
            window_steps=window_steps,
            normalized_ema=normalized_ema,
            momentum_clip_norm=momentum_clip_norm,
        )
        if not normalized_ema or momentum_clip_norm is not None
        else float(clip_norm)
    )
    tau_val = float(tau) if (tau is not None and tau > 0.0) else c_eff
    eff_tau = min(c_eff, tau_val)
    return float(iterations) * 2.0 * eff_tau / float(num_clients)


def dp_brem_add_remove_sensitivity(
    num_clients: int,
    clip_norm: float,
    tau: Optional[float] = None,
    anchor_norm: float = 0.0,
    iterations: int = 1,
    momentum_beta: float = 0.0,
    window_steps: int = 1,
    *,
    normalized_ema: bool = True,
    momentum_clip_norm: Optional[float] = None,
    anchor_provenance: str = "prior_release",
    **kwargs,
) -> float:
    """Fixed-denominator add/remove sensitivity for DP-BREM centered clipping around anchor m_t.

    Under add/remove with fixed public denominator D = ``num_clients`` and public/DP-released
    anchor ||m_t||_2 <= ``anchor_norm``, adding or removing one client shifts
    m_t + (1/D) * sum clip(Delta_i - m_t, tau) by (1/D) * clip(Delta* - m_t, tau), whose L2 norm
    is bounded by min(tau, C_eff + anchor_norm) / D. For m_t = 0, this reduces to min(C_eff, tau) / D.
    """
    if num_clients is None or not math.isfinite(num_clients) or num_clients <= 0:
        raise ValueError(f"num_clients (fixed denominator D) must be positive and finite, got {num_clients!r}")
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0.0:
        raise ValueError(f"clip_norm must be positive and finite, got {clip_norm!r}")
    if not (math.isfinite(anchor_norm) and anchor_norm >= 0.0):
        raise ValueError(f"anchor_norm must be finite and >= 0, got {anchor_norm!r}")
    if anchor_provenance not in ("prior_release", "constant", "none"):
        raise ValueError(
            f"DP-BREM add_remove requires public/prior-DP anchor provenance, got {anchor_provenance!r}"
        )
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations != 1:
        raise ValueError(f"DP-BREM add_remove requires iterations=1 for fixed-denominator soundness, got {iterations!r}")

    c_eff = (
        dp_brem_momentum_bound(
            clip_norm,
            momentum_beta=momentum_beta,
            window_steps=window_steps,
            normalized_ema=normalized_ema,
            momentum_clip_norm=momentum_clip_norm,
        )
        if not normalized_ema or momentum_clip_norm is not None
        else float(clip_norm)
    )
    tau_val = float(tau) if (tau is not None and tau > 0.0) else (c_eff + float(anchor_norm))
    eff_shift = min(tau_val, c_eff + float(anchor_norm))
    return eff_shift / float(num_clients)


def fixed_denominator_add_remove_sensitivity(
    rule: str,
    fixed_denominator: float,
    clip_norm: float,
    *,
    tau: Optional[float] = None,
    anchor_norm: float = 0.0,
) -> float:
    """Compute and validate fixed-denominator add/remove sensitivity for registered rules."""
    if fixed_denominator is None or not math.isfinite(fixed_denominator) or fixed_denominator <= 0.0:
        raise ValueError(f"fixed_denominator must be positive and finite, got {fixed_denominator!r}")
    claim = GLOBAL_SENSITIVITY_REGISTRY.get_claim(rule, "add_remove")
    return float(
        claim.compute(
            num_clients=fixed_denominator,
            clip_norm=clip_norm,
            tau=tau,
            anchor_norm=anchor_norm,
        )
    )


def replace_one_sensitivity_bound(
    rule: str,
    num_clients: int,
    clip_norm: float,
    *,
    trim_ratio: float = 0.0,
    tau: Optional[float] = None,
    iterations: int = 1,
) -> float:
    """Compute and validate replace-one sensitivity for registered rules."""
    if num_clients is None or not math.isfinite(num_clients) or num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients!r}")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError(f"iterations must be an int >= 1, got {iterations!r}")
    if rule == "centered_clip" and iterations != 1:
        raise ValueError("centered_clip replace_one sensitivity requires iterations=1; use rule='dp_brem' for K >= 1.")
    claim = GLOBAL_SENSITIVITY_REGISTRY.get_claim(rule, "replace_one")
    return float(
        claim.compute(
            num_clients=num_clients,
            clip_norm=clip_norm,
            trim_ratio=trim_ratio,
            tau=tau,
            iterations=iterations,
        )
    )


def validate_fixed_denominator_sensitivity(
    rule: str,
    claimed_sensitivity: float,
    fixed_denominator: float,
    clip_norm: float,
    *,
    tau: Optional[float] = None,
    anchor_norm: float = 0.0,
    tol: float = 1e-12,
) -> float:
    """Fail-closed validation that ``claimed_sensitivity`` covers the add/remove bound."""
    required = fixed_denominator_add_remove_sensitivity(
        rule, fixed_denominator, clip_norm, tau=tau, anchor_norm=anchor_norm
    )
    if not math.isfinite(claimed_sensitivity) or claimed_sensitivity + tol < required:
        raise ValueError(
            f"Claimed add/remove sensitivity {claimed_sensitivity} for rule={rule!r} is below "
            f"required bound {required}."
        )
    return required


def validate_replace_one_sensitivity(
    rule: str,
    claimed_sensitivity: float,
    num_clients: int,
    clip_norm: float,
    *,
    trim_ratio: float = 0.0,
    tau: Optional[float] = None,
    iterations: int = 1,
    tol: float = 1e-12,
) -> float:
    """Fail-closed validation that ``claimed_sensitivity`` covers the replace-one bound."""
    required = replace_one_sensitivity_bound(
        rule, num_clients, clip_norm, trim_ratio=trim_ratio, tau=tau, iterations=iterations
    )
    if not math.isfinite(claimed_sensitivity) or claimed_sensitivity + tol < required:
        raise ValueError(
            f"Claimed replace_one sensitivity {claimed_sensitivity} for rule={rule!r} is below "
            f"required bound {required}."
        )
    return required


def validate_dp_brem_sensitivity(
    claimed_sensitivity: float,
    adjacency: str,
    num_clients: int,
    clip_norm: float,
    *,
    tau: Optional[float] = None,
    anchor_norm: float = 0.0,
    iterations: int = 1,
    momentum_beta: float = 0.0,
    window_steps: int = 1,
    normalized_ema: bool = True,
    momentum_clip_norm: Optional[float] = None,
    tol: float = 1e-12,
) -> float:
    """Fail-closed validation for DP-BREM momentum sensitivity under replace_one or add_remove."""
    if adjacency == "replace_one":
        required = dp_brem_replace_one_sensitivity(
            num_clients=num_clients,
            clip_norm=clip_norm,
            tau=tau,
            iterations=iterations,
            momentum_beta=momentum_beta,
            window_steps=window_steps,
            normalized_ema=normalized_ema,
            momentum_clip_norm=momentum_clip_norm,
        )
    elif adjacency == "add_remove":
        required = dp_brem_add_remove_sensitivity(
            num_clients=num_clients,
            clip_norm=clip_norm,
            tau=tau,
            anchor_norm=anchor_norm,
            iterations=iterations,
            momentum_beta=momentum_beta,
            window_steps=window_steps,
            normalized_ema=normalized_ema,
            momentum_clip_norm=momentum_clip_norm,
        )
    else:
        raise ValueError(f"adjacency must be 'replace_one' or 'add_remove', got {adjacency!r}")
    if not math.isfinite(claimed_sensitivity) or claimed_sensitivity + tol < required:
        raise ValueError(
            f"Claimed DP-BREM sensitivity {claimed_sensitivity} ({adjacency}) is below required bound {required}."
        )
    return required


_BUILTIN_CLAIMS: Dict[Tuple[str, str], SensitivityClaim] = {
    ("mean", "replace_one"): SensitivityClaim(
        rule_name="mean",
        adjacency="replace_one",
        formula_latex=r"\frac{2C}{N}",
        centre_provenance="none",
        cohort_semantics="public_constant",
        calculator=_calc_mean_replace_one,
    ),
    ("mean", "add_remove"): SensitivityClaim(
        rule_name="mean",
        adjacency="add_remove",
        formula_latex=r"\frac{C}{N}",
        centre_provenance="none",
        cohort_semantics="public_constant",
        calculator=_calc_mean_add_remove,
    ),
    ("trimmed_mean", "replace_one"): SensitivityClaim(
        rule_name="trimmed_mean",
        adjacency="replace_one",
        formula_latex=r"\frac{2C}{N - 2\lfloor\beta N\rfloor}",
        centre_provenance="none",
        cohort_semantics="public_constant",
        calculator=_calc_trimmed_mean_replace_one,
    ),
    ("centered_clip", "replace_one"): SensitivityClaim(
        rule_name="centered_clip",
        adjacency="replace_one",
        formula_latex=r"\frac{2\min(C, \tau)}{N}",
        centre_provenance="prior_release",
        cohort_semantics="public_constant",
        calculator=_calc_centered_clip_replace_one,
    ),
    ("centered_clip", "add_remove"): SensitivityClaim(
        rule_name="centered_clip",
        adjacency="add_remove",
        formula_latex=r"\frac{\min(C, \tau)}{D}",
        centre_provenance="prior_release",
        cohort_semantics="public_constant",
        calculator=_calc_centered_clip_add_remove,
    ),
    ("dp_brem", "replace_one"): SensitivityClaim(
        rule_name="dp_brem",
        adjacency="replace_one",
        formula_latex=r"\frac{2 K \min(C_{\mathrm{eff}}, \tau)}{N}",
        centre_provenance="prior_release",
        cohort_semantics="public_constant",
        calculator=dp_brem_replace_one_sensitivity,
    ),
    ("dp_brem", "add_remove"): SensitivityClaim(
        rule_name="dp_brem",
        adjacency="add_remove",
        formula_latex=r"\frac{\min(\tau, C_{\mathrm{eff}} + \|m_t\|_2)}{D}",
        centre_provenance="prior_release",
        cohort_semantics="public_constant",
        calculator=dp_brem_add_remove_sensitivity,
    ),
}


class SensitivityRegistry:
    """Registry of verified DP sensitivity claims.
    
    DP runs fail-closed: an aggregation rule without an explicit registered claim
    cannot join an accounted DP pipeline.
    """

    def __init__(self):
        self._registry: Dict[Tuple[str, str], SensitivityClaim] = dict(_BUILTIN_CLAIMS)

    def register(self, claim: SensitivityClaim) -> None:
        key = (claim.rule_name, claim.adjacency)
        self._registry[key] = claim

    def get_claim(self, rule_name: str, adjacency: str) -> SensitivityClaim:
        key = (rule_name, adjacency)
        if key not in self._registry:
            raise ValueError(
                f"Rule {rule_name!r} with adjacency {adjacency!r} is not registered in the DP Sensitivity Registry. "
                f"Available rules: {sorted(list(self._registry.keys()))}. "
                f"To prevent silent under-noising, DP mechanisms fail closed on unregistered rules."
            )
        return self._registry[key]

    def is_registered(self, rule_name: str, adjacency: str) -> bool:
        return (rule_name, adjacency) in self._registry


GLOBAL_SENSITIVITY_REGISTRY = SensitivityRegistry()


def find_sensitivity_witness(
    aggregator_fn: Callable[[torch.Tensor], torch.Tensor],
    claimed_sensitivity: float,
    num_clients: int,
    dim: int,
    clip_norm: float,
    num_random_trials: int = 50,
    seed: int = 42,
    tolerance: float = 1e-4,
    adjacency: str = "replace_one",
) -> FalsificationResult:
    """Search for a witness pair of neighbouring cohorts that falsifies claimed sensitivity.

    Tests both structured extremal constructions (diametric vectors, coordinate extremes,
    and mixed-owner boundary constructions) and random draws.
    Supports adjacency='replace_one' (n vs n clients) and adjacency='add_remove' (n vs n+1 clients).
    """
    if adjacency not in ("replace_one", "add_remove"):
        raise ValueError(f"adjacency must be 'replace_one' or 'add_remove', got {adjacency!r}")
    gen = torch.Generator().manual_seed(seed)
    max_dist = 0.0
    worst_note = "none"
    iterations_run = 0

    def evaluate_pair(c1: torch.Tensor, c2: torch.Tensor, note: str) -> None:
        nonlocal max_dist, worst_note, iterations_run
        iterations_run += 1
        out1 = aggregator_fn(c1)
        out2 = aggregator_fn(c2)
        dist = float(torch.linalg.vector_norm(out1 - out2))
        if dist > max_dist:
            max_dist = dist
            worst_note = note

    if adjacency == "add_remove":
        # --- Structured witness checks for add/remove (n vs n+1 clients) ---
        # 1. Opposite pole addition: n clients at -C*e_0, (n+1)-th client at +C*e_0
        d1 = torch.zeros(num_clients, dim, dtype=torch.float32)
        d1[:, 0] = -clip_norm
        d2 = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
        d2[:num_clients, 0] = -clip_norm
        d2[num_clients, 0] = clip_norm
        evaluate_pair(d1, d2, "structured opposite pole addition")

        # 2. Positive pole addition: n clients at +C*e_0, (n+1)-th client at -C*e_0
        d1_pos = torch.zeros(num_clients, dim, dtype=torch.float32)
        d1_pos[:, 0] = clip_norm
        d2_pos = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
        d2_pos[:num_clients, 0] = clip_norm
        d2_pos[num_clients, 0] = -clip_norm
        evaluate_pair(d1_pos, d2_pos, "structured positive pole addition")

        # 3. Addition to all-zeros base: n clients at 0, (n+1)-th client at +C*e_0
        d1_zero = torch.zeros(num_clients, dim, dtype=torch.float32)
        d2_zero = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
        d2_zero[num_clients, 0] = clip_norm
        evaluate_pair(d1_zero, d2_zero, "structured zero base addition")

        # 4. Saturated coordinate spread: n clients spread, (n+1)-th client at +C*e_0
        d1_sat = torch.zeros(num_clients, dim, dtype=torch.float32)
        step = 2.0 * clip_norm / max(1, num_clients - 1)
        for i in range(num_clients):
            d1_sat[i, 0] = -clip_norm + i * step
        d2_sat = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
        d2_sat[:num_clients] = d1_sat
        d2_sat[num_clients, 0] = clip_norm
        evaluate_pair(d1_sat, d2_sat, "structured coordinate spread addition")

        # 5. Median split pivot under add/remove:
        half = num_clients // 2
        d1_med = torch.zeros(num_clients, dim, dtype=torch.float32)
        d1_med[:half, 0] = -clip_norm
        d1_med[half:, 0] = clip_norm
        d2_med = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
        d2_med[:num_clients] = d1_med
        d2_med[num_clients, 0] = clip_norm
        evaluate_pair(d1_med, d2_med, "structured median split addition")

        # 6. Mixed-owner boundary constructions (each coordinate's boundary entry held by a different client)
        if dim >= 2:
            dB = dim - 1
            a = clip_norm / math.sqrt(dB)
            for k_cand in range(1, max(2, min(num_clients, 10))):
                d1_mo = torch.zeros(num_clients, dim, dtype=torch.float32)
                for t in range(k_cand):
                    m_t = sum(1 for j in range(dB) if j % k_cand == t)
                    c1 = math.sqrt(max(0.0, clip_norm**2 - m_t * (a**2)))
                    d1_mo[t, 0] = c1
                    for j in range(dB):
                        if j % k_cand == t:
                            d1_mo[t, 1 + j] = -a
                d1_mo[k_cand:, 1:] = -a
                d2_mo = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
                d2_mo[:num_clients] = d1_mo
                c_min = float(d1_mo[:k_cand, 0].min()) if k_cand > 0 else clip_norm
                d2_mo[num_clients, 0] = c_min - 1e-4
                evaluate_pair(d1_mo, d2_mo, f"structured mixed-owner boundary addition k={k_cand}")

                # Zero-vector newcomer with cyclic base
                if dim >= num_clients:
                    b = clip_norm / math.sqrt(num_clients - k_cand + 1)
                    d1_z = torch.zeros(num_clients, dim, dtype=torch.float32)
                    for j in range(num_clients):
                        for i in range(num_clients):
                            if (i - j) % num_clients >= k_cand - 1:
                                d1_z[i, j] = -b
                    d2_z = torch.zeros(num_clients + 1, dim, dtype=torch.float32)
                    d2_z[:num_clients] = d1_z
                    evaluate_pair(d1_z, d2_z, f"structured zero newcomer cyclic addition k={k_cand}")

        # 7. Randomized witness search for add/remove (n vs n+1 clients)
        for trial in range(num_random_trials):
            base = torch.randn(num_clients, dim, generator=gen)
            base = clip_tensor_rows(base, max_norm=clip_norm)
            cand = torch.randn(1, dim, generator=gen)
            cand = clip_tensor_rows(cand, max_norm=clip_norm)

            c1 = base
            c2 = torch.cat([base, cand], dim=0)
            evaluate_pair(c1, c2, f"random add/remove trial {trial}")

    else:
        # --- 1. Structured witness check: Diametric opposition on dimension 0 ---
        # Client 0 is at +C * e_0, replaced by -C * e_0. Other clients zero.
        d1 = torch.zeros(num_clients, dim, dtype=torch.float32)
        d2 = torch.zeros(num_clients, dim, dtype=torch.float32)
        d1[0, 0] = clip_norm
        d2[0, 0] = -clip_norm
        evaluate_pair(d1, d2, "structured diametric opposition")

        # --- 2. Structured witness check: Saturated coordinate spread ---
        d1_sat = torch.zeros(num_clients, dim, dtype=torch.float32)
        d2_sat = torch.zeros(num_clients, dim, dtype=torch.float32)
        step = 2.0 * clip_norm / max(1, num_clients - 1)
        for i in range(1, num_clients):
            val = -clip_norm + (i - 1) * step
            d1_sat[i, 0] = val
            d2_sat[i, 0] = val
        d1_sat[0, 0] = clip_norm
        d2_sat[0, 0] = -clip_norm
        evaluate_pair(d1_sat, d2_sat, "structured coordinate spread")

        # --- 3. Structured witness check: Trimming & Order-Statistic Boundaries ---
        max_k = max(1, (num_clients - 1) // 2)
        for k in range(1, max_k + 1):
            d1_trim = torch.zeros(num_clients, dim, dtype=torch.float32)
            d2_trim = torch.zeros(num_clients, dim, dtype=torch.float32)
            # k clients at +C, k clients at -C
            for i in range(1, min(num_clients, 1 + k)):
                d1_trim[i, 0] = clip_norm
                d2_trim[i, 0] = clip_norm
            for i in range(1 + k, min(num_clients, 1 + 2 * k)):
                d1_trim[i, 0] = -clip_norm
                d2_trim[i, 0] = -clip_norm
            d1_trim[0, 0] = clip_norm
            d2_trim[0, 0] = -clip_norm
            evaluate_pair(d1_trim, d2_trim, f"structured trimming boundary k={k}")

        # --- 4. Structured witness check: Median split pivot ---
        # Tests order-N sensitivity collapse on median-like rules by splitting cohort
        # evenly across opposite poles. Replacing client 0 pivots the median across the gap.
        half = num_clients // 2
        d1_med = torch.zeros(num_clients, dim, dtype=torch.float32)
        d2_med = torch.zeros(num_clients, dim, dtype=torch.float32)
        # half clients at -C, other clients at +C
        d1_med[:half, 0] = -clip_norm
        d1_med[half:, 0] = clip_norm
        d2_med = d1_med.clone()
        d2_med[0, 0] = clip_norm  # replace one -C with +C
        evaluate_pair(d1_med, d2_med, "structured median split pivot")

        # --- 5. Structured witness check: Selection cluster pivot (Krum / Bulyan) ---
        # Two tight clusters at -C * e_0 and +C * e_0.
        # Replaced client 0 moves from cluster A to cluster B, shifting the selection minimum.
        if num_clients >= 4:
            d1_sel = torch.zeros(num_clients, dim, dtype=torch.float32)
            d1_sel[1:half, 0] = -clip_norm
            d1_sel[half:, 0] = clip_norm
            d1_sel[0, 0] = -clip_norm  # makes cluster A size half
            d2_sel = d1_sel.clone()
            d2_sel[0, 0] = clip_norm   # makes cluster B size (num_clients - half + 1)
            evaluate_pair(d1_sel, d2_sel, "structured selection cluster pivot")

        # --- 6. Mixed-owner boundary constructions for replace-one ---
        if dim >= 2 and num_clients >= 3:
            dB = dim - 1
            a = clip_norm / math.sqrt(dB)
            for k_cand in range(1, max(2, min(num_clients - 1, 10))):
                d1_mo = torch.zeros(num_clients, dim, dtype=torch.float32)
                for t in range(k_cand):
                    m_t = sum(1 for j in range(dB) if j % k_cand == t)
                    c1 = math.sqrt(max(0.0, clip_norm**2 - m_t * (a**2)))
                    d1_mo[t, 0] = c1
                    for j in range(dB):
                        if j % k_cand == t:
                            d1_mo[t, 1 + j] = -a
                d1_mo[k_cand:num_clients - 1, 1:] = -a
                d1_mo[num_clients - 1, 0] = -clip_norm
                d2_mo = d1_mo.clone()
                c_min = float(d1_mo[:k_cand, 0].min()) if k_cand > 0 else clip_norm
                d2_mo[num_clients - 1, 0] = c_min - 1e-4
                d2_mo[num_clients - 1, 1:] = 0.0
                evaluate_pair(d1_mo, d2_mo, f"structured mixed-owner boundary replacement k={k_cand}")

        # --- 7. Randomized witness search ---
        for trial in range(num_random_trials):
            # Random honest cohort of size num_clients - 1
            honest = torch.randn(num_clients - 1, dim, generator=gen)
            honest = clip_tensor_rows(honest, max_norm=clip_norm)

            # Two candidate updates for replaced client 0
            cand1 = torch.randn(1, dim, generator=gen)
            cand1 = clip_tensor_rows(cand1, max_norm=clip_norm)
            cand2 = torch.randn(1, dim, generator=gen)
            cand2 = clip_tensor_rows(cand2, max_norm=clip_norm)

            c1 = torch.cat([cand1, honest], dim=0)
            c2 = torch.cat([cand2, honest], dim=0)
            evaluate_pair(c1, c2, f"random restart trial {trial}")

    breach_factor = max_dist / claimed_sensitivity if claimed_sensitivity > 0 else float("inf")
    falsified = max_dist > claimed_sensitivity * (1.0 + tolerance)

    return FalsificationResult(
        falsified=falsified,
        claimed_sensitivity=claimed_sensitivity,
        max_observed_distance=max_dist,
        breach_factor=breach_factor,
        iterations_run=iterations_run,
        witness_notes=worst_note,
    )
