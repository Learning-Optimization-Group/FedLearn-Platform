"""Differentially Private Adaptive Robust Clipping (DP-ARC).

Implements Adaptive Robust Clipping (Allouah et al., ICLR 2025) with privatized
norm-quantile clipping thresholds so neither the adaptive threshold C_t nor the
clipped aggregate leaks client presence or gets inflated by Byzantine poisoners.

Supports two threshold adaptation modes:
1. ``"indicator"`` (default): causal geometric quantile tracking over binary
   indicators b_i = 1[||Delta_i||_2 <= C_t] via :class:`DPAdaptiveClipping`
   (Andrew et al., NeurIPS 2021). Because each client contributes only a {0, 1}
   indicator, arbitrary norm inflation by poisoners has bounded influence (1 bit),
   and C_t is finalized from prior privatized releases before clipping the next round.
2. ``"trimmed_quantile"``: Exponential Mechanism over a bounded geometric grid
   [min_clip_norm, max_clip_norm] (under DP) or exact ARC order-statistic selection
   (when DP is disabled), with optional symmetric tail trimming.

References:
    - Allouah, Y., Guerraoui, R., Gupta, N., Pinot, R., & Stephan, J. (2025).
      Fixing Byzantine-Robust Optimization with Adaptive Robust Clipping. ICLR 2025.
    - Andrew, G., Thakkar, O., McMahan, H. B., & Ramaswamy, S. (2021).
      Differentially Private Learning with Adaptive Clipping. NeurIPS 2021.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fedlearn.privacy.adaptive_clipping import DPAdaptiveClipping, joint_noise_multiplier

if TYPE_CHECKING:
    import torch

__all__ = [
    "DPARCConfig",
    "DPAdaptiveRobustClipper",
]

_VALID_MODES = ("indicator", "trimmed_quantile")


@dataclass(frozen=True)
class DPARCConfig:
    """Configuration for Differentially Private Adaptive Robust Clipping (DP-ARC)."""

    initial_clip_norm: float = 1.0
    byzantine_fraction: float = 0.0
    target_quantile: Optional[float] = None
    arc_clip_factor: float = 2.0
    default_quantile: float = 0.8
    clip_learning_rate: float = 0.2
    indicator_noise_multiplier: float = 6.0
    min_clip_norm: float = 1e-4
    max_clip_norm: Optional[float] = 100.0
    mode: str = "indicator"
    quantile_epsilon: float = 0.1
    num_quantile_bins: int = 128
    trim_outlier_fraction: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.initial_clip_norm) and self.initial_clip_norm > 0.0):
            raise ValueError(f"initial_clip_norm must be > 0 and finite, got {self.initial_clip_norm!r}")
        if not (math.isfinite(self.byzantine_fraction) and 0.0 <= self.byzantine_fraction < 0.5):
            raise ValueError(f"byzantine_fraction must be in [0, 0.5), got {self.byzantine_fraction!r}")
        if not (math.isfinite(self.arc_clip_factor) and self.arc_clip_factor > 0.0):
            raise ValueError(f"arc_clip_factor must be > 0, got {self.arc_clip_factor!r}")
        if not (0.0 < self.default_quantile < 1.0):
            raise ValueError(f"default_quantile must be in (0, 1), got {self.default_quantile!r}")
        if not (math.isfinite(self.clip_learning_rate) and self.clip_learning_rate > 0.0):
            raise ValueError(f"clip_learning_rate must be > 0, got {self.clip_learning_rate!r}")
        if not (math.isfinite(self.indicator_noise_multiplier) and self.indicator_noise_multiplier >= 0.0):
            raise ValueError(
                f"indicator_noise_multiplier must be >= 0 and finite, got {self.indicator_noise_multiplier!r}"
            )
        if not (math.isfinite(self.min_clip_norm) and self.min_clip_norm > 0.0):
            raise ValueError(f"min_clip_norm must be > 0, got {self.min_clip_norm!r}")
        if self.max_clip_norm is not None:
            if not (math.isfinite(self.max_clip_norm) and self.max_clip_norm >= self.min_clip_norm):
                raise ValueError(
                    f"max_clip_norm ({self.max_clip_norm}) must be >= min_clip_norm ({self.min_clip_norm})"
                )
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {self.mode!r}")
        if self.mode == "trimmed_quantile" and self.max_clip_norm is None:
            raise ValueError("trimmed_quantile mode requires a finite max_clip_norm")
        if not (math.isfinite(self.quantile_epsilon) and self.quantile_epsilon >= 0.0):
            raise ValueError(f"quantile_epsilon must be >= 0, got {self.quantile_epsilon!r}")
        if self.num_quantile_bins < 2:
            raise ValueError(f"num_quantile_bins must be >= 2, got {self.num_quantile_bins!r}")
        if not (math.isfinite(self.trim_outlier_fraction) and 0.0 <= self.trim_outlier_fraction < 0.5):
            raise ValueError(f"trim_outlier_fraction must be in [0, 0.5), got {self.trim_outlier_fraction!r}")
        q = self.resolved_target_quantile
        if not (0.0 < q < 1.0):
            raise ValueError(f"resolved target_quantile must be in (0, 1), got {q!r}")

    @property
    def resolved_target_quantile(self) -> float:
        """Target unclipped quantile derived from ARC clipping fraction or explicit override."""
        if self.target_quantile is not None:
            return float(self.target_quantile)
        if self.byzantine_fraction > 0.0:
            clip_frac = min(0.95, self.arc_clip_factor * self.byzantine_fraction)
            return max(0.05, 1.0 - clip_frac)
        return float(self.default_quantile)


class DPAdaptiveRobustClipper:
    """Stateful DP-ARC clipper integrating private norm-quantile threshold calibration."""

    def __init__(self, config: Optional[DPARCConfig] = None) -> None:
        self.config = config or DPARCConfig()
        self.target_quantile = self.config.resolved_target_quantile
        self._indicator_clipper = DPAdaptiveClipping(
            initial_clip_norm=self.config.initial_clip_norm,
            target_quantile=self.target_quantile,
            clip_learning_rate=self.config.clip_learning_rate,
            noise_multiplier=self.config.indicator_noise_multiplier,
            min_clip_norm=self.config.min_clip_norm,
            max_clip_norm=self.config.max_clip_norm,
            seed=self.config.seed,
        )
        self._rng = np.random.default_rng(self.config.seed)
        self._clip_norm = self._clamp_norm(self.config.initial_clip_norm)
        self._indicator_clipper.clip_norm = self._clip_norm
        self.round_count: int = 0
        self.last_stats: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []

    def _clamp_norm(self, value: float) -> float:
        out = max(float(value), self.config.min_clip_norm)
        if self.config.max_clip_norm is not None:
            out = min(out, self.config.max_clip_norm)
        return out

    @property
    def clip_norm(self) -> float:
        """Current clipping threshold C_t."""
        return float(self._clip_norm)

    def clip_deltas(
        self, deltas: Sequence["OrderedDict[str, torch.Tensor]"]
    ) -> Tuple[List["OrderedDict[str, torch.Tensor]"], List[float]]:
        """Clip deltas to the current threshold ``self.clip_norm``."""
        self._indicator_clipper.clip_norm = self._clip_norm
        return self._indicator_clipper.clip_deltas(deltas)

    def _exponential_mechanism_quantile(
        self,
        client_norms: Sequence[float],
        denom: float,
        *,
        dp_active: bool,
    ) -> float:
        """Select norm quantile via bounded Exponential Mechanism (or exact ARC if non-DP)."""
        norms = np.asarray(client_norms, dtype=np.float64)
        if norms.size > 0 and not np.all(np.isfinite(norms)):
            raise ValueError("client_norms must be finite.")
        if norms.size > 0:
            # Clamp extreme poisoned norms to [0, max_clip_norm] before sorting/counting.
            max_c = self.config.max_clip_norm if self.config.max_clip_norm is not None else float("inf")
            norms = np.clip(norms, 0.0, max_c)

        if not dp_active and self.config.quantile_epsilon == 0.0:
            if norms.size == 0:
                return self._clip_norm
            sorted_norms = np.sort(norms)
            if self.config.trim_outlier_fraction > 0.0:
                k_trim = int(self.config.trim_outlier_fraction * sorted_norms.size)
                if 2 * k_trim < sorted_norms.size:
                    sorted_norms = sorted_norms[k_trim : sorted_norms.size - k_trim]
            idx = min(
                sorted_norms.size - 1,
                max(0, int(math.floor(self.target_quantile * (sorted_norms.size - 1)))),
            )
            return self._clamp_norm(float(sorted_norms[idx]))

        if dp_active and self.config.quantile_epsilon <= 0.0:
            raise ValueError("DP-ARC trimmed_quantile mode requires quantile_epsilon > 0 under DP.")

        max_c = float(self.config.max_clip_norm)
        grid = np.geomspace(self.config.min_clip_norm, max_c, num=self.config.num_quantile_bins)
        # Utility u(D, b_j) = -|#{i : ||x_i|| <= b_j} - target_quantile * denom|; sensitivity Delta u = 1.
        if norms.size == 0:
            counts = np.zeros(grid.size, dtype=np.float64)
        else:
            sorted_norms = np.sort(norms)
            if self.config.trim_outlier_fraction > 0.0:
                k_trim = int(self.config.trim_outlier_fraction * sorted_norms.size)
                if 2 * k_trim < sorted_norms.size:
                    sorted_norms = sorted_norms[k_trim : sorted_norms.size - k_trim]
            counts = np.searchsorted(sorted_norms, grid, side="right").astype(np.float64)

        utilities = -np.abs(counts - self.target_quantile * float(denom))
        logits = 0.5 * self.config.quantile_epsilon * utilities
        logits -= float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs))
        choice = int(self._rng.choice(grid.size, p=probs))
        return self._clamp_norm(float(grid[choice]))

    def prepare_round_clip_norm(
        self,
        client_norms: Optional[Sequence[float]] = None,
        cohort_size: Optional[int] = None,
        *,
        dp_active: bool = True,
    ) -> float:
        """Obtain the threshold C_t to apply in the current round.

        - In ``"indicator"`` mode, C_t is fixed causally from prior rounds (independent of
          current ``client_norms``).
        - In ``"trimmed_quantile"`` mode, C_t is privately sampled from ``client_norms`` via the
          Exponential Mechanism before clipping round updates.
        """
        if self.config.mode == "indicator":
            if dp_active and self.config.indicator_noise_multiplier <= 0.0:
                raise ValueError("DP-ARC indicator mode requires indicator_noise_multiplier > 0 under DP.")
            return self._clip_norm

        if client_norms is None:
            raise ValueError("trimmed_quantile mode requires client_norms in prepare_round_clip_norm.")
        denom = float(cohort_size if cohort_size is not None and cohort_size > 0 else max(1, len(client_norms)))
        sampled = self._exponential_mechanism_quantile(client_norms, denom, dp_active=dp_active)
        self._clip_norm = sampled
        self._indicator_clipper.clip_norm = sampled
        return sampled

    def step_from_norms(
        self,
        client_norms: Sequence[float],
        cohort_size: Optional[int] = None,
        *,
        dp_active: bool = True,
    ) -> Tuple[float, Dict[str, Any]]:
        """Update clipping threshold C after observing round norms and return (next_clip, stats)."""
        n = len(client_norms)
        if n == 0 and (cohort_size is None or cohort_size <= 0):
            raise ValueError("cohort_size must be positive when client_norms is empty.")
        denom = float(cohort_size if cohort_size is not None and cohort_size > 0 else n)

        applied = self._clip_norm
        if self.config.mode == "indicator":
            if dp_active and self.config.indicator_noise_multiplier <= 0.0:
                raise ValueError("DP-ARC indicator mode requires indicator_noise_multiplier > 0 under DP.")
            self._indicator_clipper.clip_norm = applied
            if n == 0:
                next_c = self._indicator_clipper.step_with_empty_cohort(int(round(denom)))
            else:
                next_c = self._indicator_clipper.step(client_norms, cohort_size=int(round(denom)))
            self._clip_norm = next_c
            raw_frac = self._indicator_clipper.last_stats.get("raw_unclipped_fraction")
            noisy_frac = self._indicator_clipper.last_stats.get("noisy_unclipped_fraction")
        else:
            next_c = self._clip_norm
            raw_frac = (
                sum(1.0 for x in client_norms if x <= applied) / float(n) if n > 0 else 0.0
            )
            noisy_frac = None

        self.round_count += 1
        stats: Dict[str, Any] = {
            "mode": self.config.mode,
            "applied_clip_norm": float(applied),
            "next_clip_norm": float(next_c),
            "target_quantile": float(self.target_quantile),
            "indicator_noise_multiplier": (
                float(self.config.indicator_noise_multiplier) if self.config.mode == "indicator" else None
            ),
            "quantile_epsilon": (
                float(self.config.quantile_epsilon) if self.config.mode == "trimmed_quantile" else None
            ),
            "noisy_unclipped_fraction": noisy_frac,
            "raw_unclipped_fraction": None if dp_active else raw_frac,
        }
        self.last_stats = stats
        self.history.append(dict(stats))
        return float(next_c), stats

    def joint_noise_multiplier(self, agg_noise_multiplier: float) -> float:
        """Effective Gaussian noise multiplier for joint aggregate + adaptive-clip release."""
        if self.config.mode == "indicator":
            return joint_noise_multiplier(agg_noise_multiplier, self.config.indicator_noise_multiplier)
        return float(agg_noise_multiplier)

    def round_rdp(
        self,
        agg_noise_multiplier: float,
        sample_rate: float = 1.0,
        orders: Optional[Sequence[float]] = None,
    ) -> List[float]:
        """Single-round RDP covering both the aggregate release and the DP-ARC threshold update."""
        from fedlearn.privacy.dp_accountant import DEFAULT_ORDERS, compute_rdp

        target_orders = DEFAULT_ORDERS if orders is None else orders
        if self.config.mode == "indicator":
            z_eff = self.joint_noise_multiplier(agg_noise_multiplier)
            if z_eff <= 0.0:
                return [math.inf for _ in target_orders]
            return compute_rdp(sample_rate, z_eff, 1, target_orders)

        # trimmed_quantile mode: compose aggregate SGM RDP with Exponential Mechanism Bounded-Range RDP
        agg_rdp = compute_rdp(sample_rate, agg_noise_multiplier, 1, target_orders)
        eps_q = self.config.quantile_epsilon
        if sample_rate < 1.0:
            eps_amp = math.log1p(sample_rate * math.expm1(eps_q))
            rho_q = 0.5 * eps_amp * eps_amp
        else:
            # Bounded range [-\eps_q/2, +\eps_q/2] -> eps_q^2 / 8 zCDP (Cesar & Rogers 2021)
            rho_q = 0.125 * eps_q * eps_q
        return [float(r + rho_q * float(a)) for r, a in zip(agg_rdp, target_orders)]
