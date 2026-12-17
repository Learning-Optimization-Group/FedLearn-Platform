"""Martingale Fully Adaptive Privacy Filter & Odometer.

Implements martingale-valid fully adaptive composition filters and odometers for
RDP, zCDP, and approximate-GDP under data-dependent stopping, adaptive per-round
noise/clipping/subsampling schedules, and dropout rescaling.

References:
    - Whitehouse, J., Ramdas, A., Rogers, R., & Wu, Z. S. (2023).
      Fully-Adaptive Composition in Differential Privacy. ICML 2023.
    - Feldman, V., & Zrnic, T. (2021). Individual Privacy Accounting via a Renyi Filter. NeurIPS 2021.
    - Tran, T., et al. (2026). Adaptive Privacy Filtering and Odometer Schedules for Federated Learning.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fedlearn.privacy.adaptive_clipping import joint_noise_multiplier
from fedlearn.privacy.dp_accountant import compute_rdp
from fedlearn.privacy.gdp_accountant import gdp_delta

__all__ = [
    "AdaptivePrivacyOdometer",
    "COMPACT_FILTER_ORDERS",
    "MartingalePrivacyFilter",
    "PrivacyBudgetExhausted",
    "PrivacyFilterConfig",
    "PrivacyLedgerEntry",
    "RoundPrivacyCharge",
    "effective_dropout_params",
]

# Compact order grid keeps union-bound penalty ln(K / delta)/(alpha - 1) tight in adaptive filtering.
COMPACT_FILTER_ORDERS: Tuple[float, ...] = (
    1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0
)

_VALID_FILTER_MODES = ("rdp_martingale", "zcdp_martingale", "gdp_martingale")


class PrivacyBudgetExhausted(ValueError):
    """Raised when a fail-closed adaptive privacy filter refuses a round."""


@dataclass(frozen=True)
class PrivacyFilterConfig:
    """Configuration for :class:`MartingalePrivacyFilter`."""

    target_epsilon: float
    target_delta: float
    mode: str = "rdp_martingale"
    orders: Optional[Tuple[float, ...]] = None
    fixed_order: Optional[float] = None
    allow_dropout_rescaling: bool = True
    strict_martingale: bool = True
    fail_closed: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.target_epsilon) and self.target_epsilon > 0.0):
            raise ValueError(f"target_epsilon must be > 0 and finite, got {self.target_epsilon!r}")
        if not (0.0 < self.target_delta < 1.0):
            raise ValueError(f"target_delta must be in (0, 1), got {self.target_delta!r}")
        if self.mode not in _VALID_FILTER_MODES:
            raise ValueError(f"mode must be one of {_VALID_FILTER_MODES}, got {self.mode!r}")
        if self.fixed_order is not None:
            if not (math.isfinite(self.fixed_order) and self.fixed_order > 1.0):
                raise ValueError(f"fixed_order must be > 1 and finite, got {self.fixed_order!r}")
        if self.orders is not None:
            if len(self.orders) == 0 or any((not math.isfinite(a) or a <= 1.0) for a in self.orders):
                raise ValueError("orders must be non-empty and all > 1.0")


@dataclass(frozen=True)
class RoundPrivacyCharge:
    """Effective per-round mechanism parameters passed into the privacy filter."""

    round_idx: int
    noise_multiplier: float
    sample_rate: float = 1.0
    clip_norm: Optional[float] = None
    sensitivity: Optional[float] = None
    dropout_rate: float = 0.0
    expected_cohort: Optional[int] = None
    realized_cohort: Optional[int] = None
    fixed_denominator: Optional[float] = None
    indicator_noise_multiplier: Optional[float] = None
    quantile_epsilon: Optional[float] = None


@dataclass(frozen=True)
class PrivacyLedgerEntry:
    """Immutable audit record of one round evaluated by the privacy filter."""

    round_idx: int
    approved: bool
    effective_noise_multiplier: float
    effective_sample_rate: float
    clip_norm: Optional[float]
    sensitivity: Optional[float]
    dropout_rate: float
    rho_step: float
    mu_sq_step: float
    cumulative_epsilon: float
    approx_gdp_epsilon: Optional[float]
    remaining_epsilon: float
    halted: bool
    reason: Optional[str] = None


def effective_dropout_params(
    charge: RoundPrivacyCharge,
    *,
    allow_dropout_rescaling: bool = True,
) -> Tuple[float, float]:
    """Compute effective ``(noise_multiplier, sample_rate)`` after dropout & DP-ARC adjustment.

    - Data-independent dropout ``dropout_rate`` reduces effective sampling rate
      ``q_eff = q * (1 - dropout_rate)``.
    - If denominator is not fixed and ``realized_cohort < expected_cohort``, sensitivity
      inflates by ``expected_cohort / realized_cohort``, reducing effective noise multiplier
      proportionally (or failing closed if rescaling is disallowed or cohort is 0).
    - If ``indicator_noise_multiplier`` is provided (DP-ARC), combines aggregate and
      indicator noise multipliers via ``joint_noise_multiplier``.
    """
    z = float(charge.noise_multiplier)
    q = float(charge.sample_rate)
    if not (math.isfinite(z) and z >= 0.0):
        raise ValueError(f"noise_multiplier must be >= 0 and finite, got {z!r}")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"sample_rate must be in [0, 1], got {q!r}")
    if not (0.0 <= charge.dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0, 1), got {charge.dropout_rate!r}")

    q_eff = q * (1.0 - float(charge.dropout_rate))
    z_eff = z

    if (
        charge.fixed_denominator is None
        and charge.realized_cohort is not None
        and charge.expected_cohort is not None
        and charge.realized_cohort < charge.expected_cohort
    ):
        if not allow_dropout_rescaling:
            raise PrivacyBudgetExhausted(
                f"round {charge.round_idx}: cohort dropout ({charge.realized_cohort} < {charge.expected_cohort}) "
                f"refused with allow_dropout_rescaling=False."
            )
        if charge.realized_cohort <= 0:
            raise PrivacyBudgetExhausted(
                f"round {charge.round_idx}: realized_cohort=0 without fixed_denominator has undefined sensitivity."
            )
        z_eff = z_eff * (float(charge.realized_cohort) / float(charge.expected_cohort))

    if charge.indicator_noise_multiplier is not None:
        z_eff = joint_noise_multiplier(z_eff, float(charge.indicator_noise_multiplier))

    return z_eff, q_eff


def _zcdp_to_epsilon(rho: float, delta: float) -> float:
    """Exact Bun-Steinke (2016) zCDP -> (epsilon, delta)-DP conversion."""
    if rho <= 0.0:
        return 0.0
    return float(rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta)))


def _gdp_epsilon_from_mu(mu: float, delta: float, *, tol: float = 1e-10) -> float:
    if mu <= 0.0 or gdp_delta(0.0, mu) <= delta:
        return 0.0
    lo, hi = 0.0, 1.0
    while gdp_delta(hi, mu) > delta:
        lo, hi = hi, hi * 2.0
        if hi > 1e6:
            return math.inf
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if gdp_delta(mid, mu) > delta:
            lo = mid
        else:
            hi = mid
    return hi


class MartingalePrivacyFilter:
    """Martingale-valid fully adaptive privacy filter & odometer (Whitehouse et al., ICML '23).

    Enforces a pre-committed privacy budget ``(target_epsilon, target_delta)`` across
    adaptively chosen schedules and data-dependent stopping times, failing closed
    before any step whose charge would exceed the budget.
    """

    def __init__(self, config: PrivacyFilterConfig) -> None:
        self.config = config
        if config.fixed_order is not None:
            self.orders: List[float] = [float(config.fixed_order)]
        elif config.orders is not None:
            self.orders = [float(a) for a in config.orders]
        else:
            self.orders = list(COMPACT_FILTER_ORDERS)

        self._rdp: np.ndarray = np.zeros(len(self.orders), dtype=np.float64)
        self._rho_cum: float = 0.0
        self._mu_sq_cum: float = 0.0
        self._halted: bool = False
        self._stop_reason: Optional[str] = None
        self._ledger: List[PrivacyLedgerEntry] = []
        self._refusals: List[PrivacyLedgerEntry] = []

    def reset(self) -> None:
        """Reset odometer and filter state for a fresh run."""
        self._rdp.fill(0.0)
        self._rho_cum = 0.0
        self._mu_sq_cum = 0.0
        self._halted = False
        self._stop_reason = None
        self._ledger.clear()
        self._refusals.clear()

    @property
    def halted(self) -> bool:
        return self._halted

    @property
    def stop_reason(self) -> Optional[str]:
        return self._stop_reason

    @property
    def rounds_completed(self) -> int:
        return len(self._ledger)

    @property
    def ledger(self) -> List[PrivacyLedgerEntry]:
        return list(self._ledger)

    @property
    def refusals(self) -> List[PrivacyLedgerEntry]:
        return list(self._refusals)

    def stop_early(self, reason: str = "data_dependent_stop") -> None:
        """Trigger data-dependent stopping; subsequent steps fail closed."""
        self._halted = True
        self._stop_reason = str(reason)

    def _step_increments(self, z_eff: float, q_eff: float, quantile_eps: Optional[float]) -> Tuple[np.ndarray, float, float]:
        if q_eff == 0.0:
            return np.zeros(len(self.orders), dtype=np.float64), 0.0, 0.0
        if z_eff <= 0.0:
            return np.full(len(self.orders), math.inf, dtype=np.float64), math.inf, math.inf

        rdp_vec = np.asarray(compute_rdp(q_eff, z_eff, 1, self.orders), dtype=np.float64)
        rho_extra = 0.0
        if quantile_eps is not None and quantile_eps > 0.0:
            if q_eff < 1.0:
                eps_amp = math.log1p(q_eff * math.expm1(float(quantile_eps)))
                rho_extra = 0.5 * eps_amp * eps_amp
            else:
                rho_extra = 0.125 * float(quantile_eps) ** 2
            rdp_vec = rdp_vec + rho_extra * np.asarray(self.orders, dtype=np.float64)

        # Conservative zCDP step: exact 1/(2 z^2) at q=1 (subsampled mechanisms inherit un-subsampled zCDP bound)
        rho_step = (0.5 / (z_eff * z_eff)) + rho_extra
        mu_sq_step = 2.0 * rho_step
        return rdp_vec, rho_step, mu_sq_step

    def _compute_epsilon_from_state(
        self, rdp_vec: np.ndarray, rho_cum: float, mu_sq_cum: float
    ) -> Tuple[float, Optional[float]]:
        delta = self.config.target_delta
        approx_gdp: Optional[float] = (
            _gdp_epsilon_from_mu(math.sqrt(mu_sq_cum), delta) if mu_sq_cum > 0.0 else 0.0
        )
        if self.config.mode == "rdp_martingale":
            k = len(self.orders)
            # Union bound over K supermartingales gives valid fully-adaptive odometer epsilon
            log_term = math.log(float(k) / delta)
            eps_candidates = [
                float(r) + log_term / (a - 1.0)
                for a, r in zip(self.orders, rdp_vec)
                if a > 1.0
            ]
            eps = min(eps_candidates) if eps_candidates else math.inf
            return float(eps), approx_gdp

        if self.config.mode == "zcdp_martingale":
            return _zcdp_to_epsilon(rho_cum, delta), approx_gdp

        # gdp_martingale: Whitehouse et al. (2023) quadratic martingale filter
        if self.config.strict_martingale:
            # Strict martingale-valid conversion (zCDP bound on sum mu_s^2 <= mu_max^2)
            return _zcdp_to_epsilon(0.5 * mu_sq_cum, delta), approx_gdp
        return (approx_gdp if approx_gdp is not None else 0.0), approx_gdp

    def get_privacy_spent(self) -> Tuple[float, float]:
        """Current martingale-valid ``(epsilon, delta)`` odometer reading."""
        eps, _ = self._compute_epsilon_from_state(self._rdp, self._rho_cum, self._mu_sq_cum)
        return eps, float(self.config.target_delta)

    def remaining_budget(self) -> Dict[str, float]:
        """Remaining epsilon and quadratic budget headroom."""
        eps_spent, delta = self.get_privacy_spent()
        return {
            "target_epsilon": float(self.config.target_epsilon),
            "epsilon_spent": float(eps_spent),
            "remaining_epsilon": max(0.0, float(self.config.target_epsilon) - float(eps_spent)),
            "target_delta": float(delta),
            "rho_spent": float(self._rho_cum),
            "mu_sq_spent": float(self._mu_sq_cum),
        }

    def can_spend(self, charge: RoundPrivacyCharge) -> Tuple[bool, Dict[str, Any]]:
        """Pre-flight martingale check whether ``charge`` stays within budget."""
        if self._halted:
            eps_cur, approx_gdp = self._compute_epsilon_from_state(self._rdp, self._rho_cum, self._mu_sq_cum)
            return False, {
                "reason": f"privacy filter already halted ({self._stop_reason or 'budget exhausted'})",
                "projected_epsilon": eps_cur,
                "approx_gdp_epsilon": approx_gdp,
                "effective_noise_multiplier": 0.0,
                "effective_sample_rate": float(charge.sample_rate),
                "rho_step": 0.0,
                "mu_sq_step": 0.0,
            }

        try:
            z_eff, q_eff = effective_dropout_params(
                charge, allow_dropout_rescaling=self.config.allow_dropout_rescaling
            )
        except PrivacyBudgetExhausted as exc:
            eps_cur, approx_gdp = self._compute_epsilon_from_state(self._rdp, self._rho_cum, self._mu_sq_cum)
            return False, {
                "reason": str(exc),
                "projected_epsilon": eps_cur,
                "approx_gdp_epsilon": approx_gdp,
                "effective_noise_multiplier": 0.0,
                "effective_sample_rate": float(charge.sample_rate),
                "rho_step": 0.0,
                "mu_sq_step": 0.0,
            }

        rdp_step, rho_step, mu_sq_step = self._step_increments(z_eff, q_eff, charge.quantile_epsilon)
        proj_rdp = self._rdp + rdp_step
        proj_rho = self._rho_cum + rho_step
        proj_mu_sq = self._mu_sq_cum + mu_sq_step
        proj_eps, approx_gdp = self._compute_epsilon_from_state(proj_rdp, proj_rho, proj_mu_sq)

        approved = math.isfinite(proj_eps) and (proj_eps <= self.config.target_epsilon + 1e-12)
        reason = None if approved else (
            f"projected epsilon {proj_eps:.6g} exceeds budget {self.config.target_epsilon:.6g}"
        )
        return approved, {
            "reason": reason,
            "projected_epsilon": float(proj_eps),
            "approx_gdp_epsilon": approx_gdp,
            "effective_noise_multiplier": float(z_eff),
            "effective_sample_rate": float(q_eff),
            "rdp_step": rdp_step,
            "rho_step": float(rho_step),
            "mu_sq_step": float(mu_sq_step),
        }

    def step(self, charge: RoundPrivacyCharge, *, raise_on_refusal: Optional[bool] = None) -> PrivacyLedgerEntry:
        """Attempt to commit ``charge`` against the adaptive privacy filter.

        If approved, advances internal state and appends to the ledger.
        If refused, permanently halts the filter (fail-closed) and either raises
        :class:`PrivacyBudgetExhausted` (when ``fail_closed``/``raise_on_refusal`` is True)
        or returns the refused :class:`PrivacyLedgerEntry`.
        """
        should_raise = self.config.fail_closed if raise_on_refusal is None else bool(raise_on_refusal)
        approved, info = self.can_spend(charge)

        if not approved:
            self._halted = True
            if self._stop_reason is None:
                self._stop_reason = info["reason"]
            eps_cur, approx_gdp = self._compute_epsilon_from_state(self._rdp, self._rho_cum, self._mu_sq_cum)
            refusal = PrivacyLedgerEntry(
                round_idx=int(charge.round_idx),
                approved=False,
                effective_noise_multiplier=float(info["effective_noise_multiplier"]),
                effective_sample_rate=float(info["effective_sample_rate"]),
                clip_norm=charge.clip_norm,
                sensitivity=charge.sensitivity,
                dropout_rate=float(charge.dropout_rate),
                rho_step=float(info["rho_step"]),
                mu_sq_step=float(info["mu_sq_step"]),
                cumulative_epsilon=float(eps_cur),
                approx_gdp_epsilon=approx_gdp,
                remaining_epsilon=max(0.0, float(self.config.target_epsilon) - float(eps_cur)),
                halted=True,
                reason=info["reason"],
            )
            self._refusals.append(refusal)
            if should_raise:
                raise PrivacyBudgetExhausted(
                    f"round {charge.round_idx}: privacy filter refused ({info['reason']})"
                )
            return refusal

        self._rdp = self._rdp + info["rdp_step"]
        self._rho_cum += float(info["rho_step"])
        self._mu_sq_cum += float(info["mu_sq_step"])
        proj_eps = float(info["projected_epsilon"])
        entry = PrivacyLedgerEntry(
            round_idx=int(charge.round_idx),
            approved=True,
            effective_noise_multiplier=float(info["effective_noise_multiplier"]),
            effective_sample_rate=float(info["effective_sample_rate"]),
            clip_norm=charge.clip_norm,
            sensitivity=charge.sensitivity,
            dropout_rate=float(charge.dropout_rate),
            rho_step=float(info["rho_step"]),
            mu_sq_step=float(info["mu_sq_step"]),
            cumulative_epsilon=proj_eps,
            approx_gdp_epsilon=info["approx_gdp_epsilon"],
            remaining_epsilon=max(0.0, float(self.config.target_epsilon) - proj_eps),
            halted=self._halted,
            reason=None,
        )
        self._ledger.append(entry)
        return entry

    def ledger_summary(self) -> Dict[str, Any]:
        """Structured breakdown ledger summary safe for post-DP logging."""
        eps_spent, delta = self.get_privacy_spent()
        return {
            "mode": self.config.mode,
            "target_epsilon": float(self.config.target_epsilon),
            "target_delta": float(delta),
            "epsilon_spent": float(eps_spent),
            "remaining_epsilon": max(0.0, float(self.config.target_epsilon) - float(eps_spent)),
            "rho_spent": float(self._rho_cum),
            "mu_sq_spent": float(self._mu_sq_cum),
            "rounds_completed": len(self._ledger),
            "rounds_refused": len(self._refusals),
            "halted": self._halted,
            "stop_reason": self._stop_reason,
            "entries": [e.__dict__.copy() for e in self._ledger],
            "refusal_entries": [r.__dict__.copy() for r in self._refusals],
        }


AdaptivePrivacyOdometer = MartingalePrivacyFilter
