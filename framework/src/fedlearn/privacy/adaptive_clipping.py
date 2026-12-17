"""Differentially Private Adaptive Clipping (Andrew et al., NeurIPS 2021).

Implements private quantile estimation for dynamic calibration of the clipping threshold C:
- Mitigates update distortion without manual threshold tuning.
- Estimates the empirical fraction of clipped client updates using a Gaussian indicator mechanism
  with sensitivity Delta = 1.
- Multiplicatively updates C via geometric gradient descent on the quantile loss.

Reference:
    Andrew, G., Thakkar, O., McMahan, H. B., & Ramaswamy, S. (2021).
    Differentially Private Learning with Adaptive Clipping.
    NeurIPS 2021. https://arxiv.org/abs/1905.03871
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from fedlearn.server.robust_aggregation import clip_l2_norm

__all__ = ["DPAdaptiveClipping", "joint_noise_multiplier"]


def joint_noise_multiplier(agg_noise_multiplier: float, indicator_noise_multiplier: float) -> float:
    """Effective noise multiplier for joint release of (aggregate, indicator) per round.

    When the clipped aggregate has noise multiplier z_agg and the indicator sum (sensitivity 1)
    has noise multiplier z_b, the normalized joint L2 sensitivity is sqrt(1/z_agg^2 + 1/z_b^2),
    yielding z_eff = (z_agg^-2 + z_b^-2)^(-1/2).
    """
    z_agg = float(agg_noise_multiplier)
    z_b = float(indicator_noise_multiplier)
    if not (math.isfinite(z_agg) and z_agg >= 0.0):
        raise ValueError(f"agg_noise_multiplier must be finite and >= 0, got {agg_noise_multiplier!r}")
    if not (math.isfinite(z_b) and z_b >= 0.0):
        raise ValueError(f"indicator_noise_multiplier must be finite and >= 0, got {indicator_noise_multiplier!r}")
    if z_agg == 0.0 or z_b == 0.0:
        return 0.0
    inv_sq = (1.0 / (z_agg * z_agg)) + (1.0 / (z_b * z_b))
    return 1.0 / math.sqrt(inv_sq)


class DPAdaptiveClipping:
    """Stateful differentially private adaptive clipping coordinator.

    Args:
        initial_clip_norm: Initial clipping bound C_0 > 0.
        target_quantile: Fraction of updates that should fall below the clipping bound (e.g. 0.5 or 0.8).
        clip_learning_rate: Multiplicative step size eta > 0.
        noise_multiplier: Noise multiplier z_b added to the indicator sum (std = z_b * 1.0).
        min_clip_norm: Lower bound clamp on C to prevent collapse to zero.
        max_clip_norm: Optional upper bound clamp on C.
        seed: Optional RNG seed for deterministic testing. Omit in production for fresh OS entropy.
    """

    def __init__(
        self,
        initial_clip_norm: float = 1.0,
        target_quantile: float = 0.5,
        clip_learning_rate: float = 0.2,
        noise_multiplier: float = 0.5,
        min_clip_norm: float = 1e-4,
        max_clip_norm: Optional[float] = None,
        seed: Optional[int] = None,
        strict_dp: Optional[bool] = None,
    ):
        if initial_clip_norm <= 0:
            raise ValueError(f"initial_clip_norm must be positive, got {initial_clip_norm}")
        if not (0.0 < target_quantile < 1.0):
            raise ValueError(f"target_quantile must be in (0, 1), got {target_quantile}")
        if clip_learning_rate <= 0:
            raise ValueError(f"clip_learning_rate must be positive, got {clip_learning_rate}")
        if noise_multiplier < 0:
            raise ValueError(f"noise_multiplier must be >= 0, got {noise_multiplier}")
        if min_clip_norm <= 0:
            raise ValueError(f"min_clip_norm must be positive, got {min_clip_norm}")
        if max_clip_norm is not None and max_clip_norm < min_clip_norm:
            raise ValueError(f"max_clip_norm ({max_clip_norm}) cannot be less than min_clip_norm ({min_clip_norm})")

        self.clip_norm = float(initial_clip_norm)
        self.target_quantile = float(target_quantile)
        self.lr = float(clip_learning_rate)
        self.z_b = float(noise_multiplier)
        self.min_clip_norm = float(min_clip_norm)
        self.max_clip_norm = float(max_clip_norm) if max_clip_norm is not None else None
        self.strict_dp = (self.z_b > 0.0) if strict_dp is None else bool(strict_dp)

        self._generator = torch.Generator()
        if seed is not None:
            self._generator.manual_seed(int(seed))
        else:
            self._generator.seed()

        self.last_stats: Dict[str, Optional[float]] = {}

    def _update_from_count(self, unclipped_count: float, raw_n: int, denom: float) -> float:
        raw_fraction = (unclipped_count / raw_n) if raw_n > 0 else 0.0

        noise_std = self.z_b * 1.0
        if noise_std > 0.0:
            noise = float(torch.empty(1).normal_(mean=0.0, std=noise_std, generator=self._generator).item())
        else:
            noise = 0.0

        noisy_fraction = (unclipped_count + noise) / denom
        factor = math.exp(-self.lr * (noisy_fraction - self.target_quantile))
        new_clip = max(self.clip_norm * factor, self.min_clip_norm)
        if self.max_clip_norm is not None:
            new_clip = min(new_clip, self.max_clip_norm)

        self.last_stats = {
            "applied_clip_norm": self.clip_norm,
            "next_clip_norm": new_clip,
            "raw_unclipped_fraction": None if self.strict_dp else raw_fraction,
            "noisy_unclipped_fraction": noisy_fraction,
            "indicator_noise_std": noise_std,
        }
        self.clip_norm = new_clip
        return self.clip_norm

    def step(self, client_norms: Sequence[float], cohort_size: Optional[int] = None) -> float:
        """Update the clipping norm C using the noisy indicator mechanism.

        Args:
            client_norms: Sequence of unclipped L2 norms ||Delta_i||_2 for participants in this round.
            cohort_size: Optional total expected cohort size N. If None, len(client_norms) is used.

        Returns:
            The updated clipping bound C_{t+1}.
        """
        n = len(client_norms)
        if n == 0:
            raise ValueError("client_norms must contain at least one value.")
        denom = float(cohort_size if cohort_size is not None and cohort_size > 0 else n)
        unclipped_count = sum(1.0 for x in client_norms if x <= self.clip_norm)
        return self._update_from_count(unclipped_count=unclipped_count, raw_n=n, denom=denom)

    def step_with_empty_cohort(self, cohort_size: int) -> float:
        """Advance clipping norm when 0 updates arrived under a fixed public denominator."""
        if cohort_size is None or cohort_size <= 0:
            raise ValueError(f"cohort_size must be positive for empty-cohort step, got {cohort_size!r}")
        return self._update_from_count(unclipped_count=0.0, raw_n=0, denom=float(cohort_size))

    def privacy_rdp(self, sample_rate: float = 1.0, orders: Optional[Sequence[float]] = None) -> List[float]:
        """Single-step RDP of the indicator release at ``self.z_b``."""
        from fedlearn.privacy.dp_accountant import DEFAULT_ORDERS, compute_rdp

        target_orders = DEFAULT_ORDERS if orders is None else orders
        if self.z_b == 0.0:
            return [math.inf for _ in target_orders]
        return compute_rdp(sample_rate, self.z_b, 1, target_orders)

    def compose_into_accountant(
        self,
        accountant: Any,
        *,
        sample_rate: float = 1.0,
        steps: int = 1,
    ) -> Any:
        """Compose ``steps`` rounds of the indicator release (z_b) into an accountant or privacy filter.

        Supports :class:`~fedlearn.privacy.dp_accountant.RDPAccountant`,
        :class:`~fedlearn.privacy.pld_accountant.PLDAccountant`, and
        :class:`~fedlearn.privacy.adaptive_filter.MartingalePrivacyFilter`.
        """
        if self.z_b <= 0.0:
            raise ValueError("Cannot compose indicator privacy budget when noise_multiplier == 0.0.")
        if not (0.0 <= sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in [0, 1], got {sample_rate!r}")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be a non-negative integer, got {steps!r}")
        if steps == 0:
            return accountant

        if hasattr(accountant, "can_spend") and hasattr(accountant, "step"):
            from fedlearn.privacy.adaptive_filter import RoundPrivacyCharge

            base_round = int(getattr(accountant, "rounds_completed", 0))
            for i in range(steps):
                charge = RoundPrivacyCharge(
                    round_idx=base_round + i + 1,
                    noise_multiplier=self.z_b,
                    sample_rate=float(sample_rate),
                    clip_norm=1.0,
                    sensitivity=1.0,
                )
                accountant.step(charge)
            return accountant

        if hasattr(accountant, "step"):
            accountant.step(noise_multiplier=self.z_b, sample_rate=float(sample_rate), num_steps=int(steps))
            return accountant

        raise TypeError(
            f"accountant {type(accountant).__name__!r} must implement step(...) "
            f"(RDPAccountant, PLDAccountant, or MartingalePrivacyFilter)."
        )

    def clip_deltas(
        self, deltas: Sequence["OrderedDict[str, torch.Tensor]"]
    ) -> Tuple[List["OrderedDict[str, torch.Tensor]"], List[float]]:
        """Clip all updates to the current clip_norm C and return (clipped_deltas, orig_norms)."""
        clipped = []
        norms = []
        for d in deltas:
            c, orig = clip_l2_norm(d, self.clip_norm)
            clipped.append(c)
            norms.append(orig)
        return clipped, norms
