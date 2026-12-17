"""Differential-privacy wrapper over FoT text insight selection.

Implements the Exponential Mechanism (McSherry & Talwar, 2007) with calibrated
utility sensitivity, per-round and cumulative epsilon accounting, deterministic
seed support, and fail-closed budget exhaustion guards.

Torch-free (stdlib only).
"""
from __future__ import annotations

import math
import random
import secrets
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

from fedlearn.fot.model import Insight, InsightLibrary

T = TypeVar("T")

_BUDGET_EPS_TOL = 1e-12


class TextDPBudgetExhaustedError(RuntimeError):
    """Raised when a text-DP operation would exceed the configured epsilon budget."""


@dataclass(frozen=True)
class TextDPRoundRecord:
    """Audit record for a single DP insight-selection invocation."""

    round_index: int
    epsilon_spent: float
    cumulative_epsilon: float
    remaining_budget: float
    num_candidates: int
    selected_insight_ids: Tuple[str, ...]


@dataclass(frozen=True)
class TextDPConfig:
    """Configuration for differentially private FoT insight selection."""

    total_epsilon: float
    epsilon_per_round: float
    sensitivity: float = 1.0
    max_insights: int = 10
    seed: Optional[int] = None
    monotonic_utility: bool = False
    spend_on_empty: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.total_epsilon)) or float(self.total_epsilon) <= 0.0:
            raise ValueError(f"total_epsilon must be finite and > 0, got {self.total_epsilon!r}")
        if not math.isfinite(float(self.epsilon_per_round)) or float(self.epsilon_per_round) <= 0.0:
            raise ValueError(
                f"epsilon_per_round must be finite and > 0, got {self.epsilon_per_round!r}"
            )
        if not math.isfinite(float(self.sensitivity)) or float(self.sensitivity) <= 0.0:
            raise ValueError(f"sensitivity must be finite and > 0, got {self.sensitivity!r}")
        if isinstance(self.max_insights, bool) or int(self.max_insights) < 1:
            raise ValueError(f"max_insights must be >= 1, got {self.max_insights!r}")


def _validate_positive_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _sample_exponential_index(
    utilities: Sequence[float],
    *,
    epsilon: float,
    sensitivity: float,
    monotonic_utility: bool,
    rng: random.Random,
) -> int:
    """Draw one candidate index with probability proportional to exp(scale * utility)."""
    factor = 1.0 if monotonic_utility else 0.5
    scale = (epsilon * factor) / sensitivity
    scaled = [scale * float(u) for u in utilities]
    max_scaled = max(scaled)
    weights = [math.exp(val - max_scaled) for val in scaled]
    total = sum(weights)
    if not math.isfinite(total) or total <= 0.0:
        return rng.randrange(len(utilities))

    threshold = rng.random() * total
    cumulative = 0.0
    for idx, weight in enumerate(weights):
        cumulative += weight
        if threshold <= cumulative:
            return idx
    return len(utilities) - 1


def exponential_mechanism_select(
    candidates: Sequence[T],
    utilities: Sequence[float],
    *,
    epsilon: float,
    sensitivity: float = 1.0,
    k: int = 1,
    monotonic_utility: bool = False,
    rng: Optional[random.Random] = None,
    seed: Optional[int] = None,
) -> List[T]:
    """Select up to ``k`` distinct candidates via sequential Exponential Mechanism.

    Total privacy loss across the ``m = min(k, len(candidates))`` draws is bounded by
    ``epsilon`` by allocating ``epsilon / m`` per draw (sequential composition).
    """
    eps = _validate_positive_finite(epsilon, "epsilon")
    sens = _validate_positive_finite(sensitivity, "sensitivity")
    if isinstance(k, bool) or int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    k = int(k)
    if len(candidates) != len(utilities):
        raise ValueError(
            f"candidates and utilities must have equal length ({len(candidates)} != {len(utilities)})"
        )
    if not candidates:
        return []

    validated_utils: List[float] = []
    for idx, u in enumerate(utilities):
        uf = float(u)
        if not math.isfinite(uf):
            raise ValueError(f"utility at index {idx} must be finite, got {u!r}")
        validated_utils.append(uf)

    if rng is None:
        rng = random.Random(seed) if seed is not None else secrets.SystemRandom()

    num_draws = min(k, len(candidates))
    eps_per_draw = eps / float(num_draws)

    pool_items = list(candidates)
    pool_utils = list(validated_utils)
    selected: List[T] = []
    for _ in range(num_draws):
        chosen = _sample_exponential_index(
            pool_utils,
            epsilon=eps_per_draw,
            sensitivity=sens,
            monotonic_utility=monotonic_utility,
            rng=rng,
        )
        selected.append(pool_items.pop(chosen))
        pool_utils.pop(chosen)
    return selected


def default_insight_utility(insight: Insight) -> float:
    """Calibrated add/remove client-level utility: support_count (sensitivity = 1.0)."""
    return float(insight.support_count)


class TextDPMechanism:
    """Stateful DP budget accountant and Exponential Mechanism selector for FoT insights."""

    def __init__(self, config: TextDPConfig) -> None:
        self.config = config
        self._epsilon_spent: float = 0.0
        self._rounds_executed: int = 0
        self._history: List[TextDPRoundRecord] = []
        self._rng = (
            random.Random(config.seed) if config.seed is not None else secrets.SystemRandom()
        )

    @property
    def total_epsilon(self) -> float:
        return float(self.config.total_epsilon)

    @property
    def epsilon_spent(self) -> float:
        return self._epsilon_spent

    @property
    def remaining_budget(self) -> float:
        return max(0.0, float(self.config.total_epsilon) - self._epsilon_spent)

    @property
    def rounds_executed(self) -> int:
        return self._rounds_executed

    @property
    def history(self) -> Tuple[TextDPRoundRecord, ...]:
        return tuple(self._history)

    def can_spend(self, epsilon: Optional[float] = None) -> bool:
        """Return True iff spending ``epsilon`` stays within ``total_epsilon``."""
        eps = (
            float(self.config.epsilon_per_round)
            if epsilon is None
            else _validate_positive_finite(epsilon, "epsilon")
        )
        return self._epsilon_spent + eps <= float(self.config.total_epsilon) + _BUDGET_EPS_TOL

    def _charge(self, eps: float) -> None:
        if self._epsilon_spent + eps > float(self.config.total_epsilon) + _BUDGET_EPS_TOL:
            raise TextDPBudgetExhaustedError(
                f"Text-DP budget exhausted: requested epsilon={eps:.6g}, "
                f"spent={self._epsilon_spent:.6g}, total_epsilon={self.config.total_epsilon:.6g}"
            )
        self._epsilon_spent = min(float(self.config.total_epsilon), self._epsilon_spent + eps)

    def select_insights(
        self,
        insights: Sequence[Insight],
        *,
        utility_fn: Optional[Callable[[Insight], float]] = None,
        epsilon: Optional[float] = None,
        max_select: Optional[int] = None,
        round_index: Optional[int] = None,
    ) -> Tuple[Insight, ...]:
        """Select up to ``max_select`` insights privately and debit the epsilon budget."""
        eps = (
            float(self.config.epsilon_per_round)
            if epsilon is None
            else _validate_positive_finite(epsilon, "epsilon")
        )
        k = (
            int(self.config.max_insights)
            if max_select is None
            else int(max_select)
        )
        if k < 1:
            raise ValueError(f"max_select must be >= 1, got {k}")

        # Check budget fail-closed before reading/selecting over candidates.
        if not self.can_spend(eps):
            raise TextDPBudgetExhaustedError(
                f"Text-DP budget exhausted: requested epsilon={eps:.6g}, "
                f"spent={self._epsilon_spent:.6g}, total_epsilon={self.config.total_epsilon:.6g}"
            )

        candidates = list(insights)
        if not candidates:
            spent_now = eps if self.config.spend_on_empty else 0.0
            if spent_now > 0.0:
                self._charge(spent_now)
            self._rounds_executed += 1
            r_idx = self._rounds_executed if round_index is None else int(round_index)
            self._history.append(
                TextDPRoundRecord(
                    round_index=r_idx,
                    epsilon_spent=spent_now,
                    cumulative_epsilon=self._epsilon_spent,
                    remaining_budget=self.remaining_budget,
                    num_candidates=0,
                    selected_insight_ids=(),
                )
            )
            return ()

        scorer = utility_fn or default_insight_utility
        utilities = [float(scorer(ins)) for ins in candidates]
        chosen = exponential_mechanism_select(
            candidates,
            utilities,
            epsilon=eps,
            sensitivity=self.config.sensitivity,
            k=k,
            monotonic_utility=self.config.monotonic_utility,
            rng=self._rng,
        )
        self._charge(eps)
        self._rounds_executed += 1
        r_idx = self._rounds_executed if round_index is None else int(round_index)
        self._history.append(
            TextDPRoundRecord(
                round_index=r_idx,
                epsilon_spent=eps,
                cumulative_epsilon=self._epsilon_spent,
                remaining_budget=self.remaining_budget,
                num_candidates=len(candidates),
                selected_insight_ids=tuple(ins.insight_id for ins in chosen),
            )
        )
        return tuple(chosen)

    def select_library(
        self,
        library: InsightLibrary,
        *,
        utility_fn: Optional[Callable[[Insight], float]] = None,
        epsilon: Optional[float] = None,
        max_select: Optional[int] = None,
        round_index: Optional[int] = None,
    ) -> InsightLibrary:
        """Apply differentially private insight selection to an InsightLibrary."""
        chosen = self.select_insights(
            library.insights,
            utility_fn=utility_fn,
            epsilon=epsilon,
            max_select=max_select,
            round_index=round_index,
        )
        return InsightLibrary(insights=chosen, version=library.version)

    def dp_summary(
        self,
        insights: Sequence[Insight],
        *,
        utility_fn: Optional[Callable[[Insight], float]] = None,
        epsilon: Optional[float] = None,
        max_select: Optional[int] = None,
        round_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Select insights with DP and return a structured summary + accounting payload."""
        chosen = self.select_insights(
            insights,
            utility_fn=utility_fn,
            epsilon=epsilon,
            max_select=max_select,
            round_index=round_index,
        )
        last = self._history[-1]
        return {
            "insights": chosen,
            "selected_ids": list(last.selected_insight_ids),
            "epsilon_spent": last.epsilon_spent,
            "cumulative_epsilon": last.cumulative_epsilon,
            "remaining_budget": last.remaining_budget,
            "total_epsilon": self.total_epsilon,
            "sensitivity": self.config.sensitivity,
            "num_candidates": last.num_candidates,
        }


def dp_select_insights(
    insights: Sequence[Insight],
    *,
    epsilon: float,
    sensitivity: float = 1.0,
    max_select: int = 10,
    utility_fn: Optional[Callable[[Insight], float]] = None,
    seed: Optional[int] = None,
    monotonic_utility: bool = False,
) -> Tuple[Insight, ...]:
    """One-shot Exponential Mechanism insight selection helper."""
    cfg = TextDPConfig(
        total_epsilon=epsilon,
        epsilon_per_round=epsilon,
        sensitivity=sensitivity,
        max_insights=max_select,
        seed=seed,
        monotonic_utility=monotonic_utility,
    )
    return TextDPMechanism(cfg).select_insights(insights, utility_fn=utility_fn)
