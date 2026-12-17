"""SIFU (Fraboni et al., AISTATS '24): sensitivity-bounded checkpoint rollback and certified Gaussian noise."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from fedlearn.server.update_recorder import ClientUpdateRecorder


def _to_numpy_dict(parameters: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty mapping of parameter names to arrays/tensors")
    out: Dict[str, np.ndarray] = {}
    for key, value in parameters.items():
        arr = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value, dtype=np.float32)
        out[str(key)] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def calibrate_gaussian_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """Calibrate exact analytic Gaussian noise std (Balle & Wang, ICML '18) using stdlib math."""
    if sensitivity < 0.0 or not math.isfinite(sensitivity):
        raise ValueError("sensitivity must be finite and non-negative")
    if sensitivity == 0.0:
        return 0.0
    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    if not 0.0 < delta < 1.0 or not math.isfinite(delta):
        raise ValueError("delta must lie strictly in (0, 1)")

    def delta_at(alpha: float) -> float:
        if alpha <= 0.0:
            return 0.0
        return _normal_cdf(alpha * 0.5 - epsilon / alpha) - math.exp(epsilon) * _normal_cdf(
            -alpha * 0.5 - epsilon / alpha
        )

    lo = 0.0
    hi = max(1.0, math.sqrt(2.0 * epsilon))
    while delta_at(hi) <= delta:
        lo = hi
        hi *= 2.0
        if hi > 1e6:
            break
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if delta_at(mid) <= delta:
            lo = mid
        else:
            hi = mid
    return float(sensitivity / max(lo, 1e-12))


@dataclass(frozen=True)
class SIFUConfig:
    """Configuration for SIFU bounded-sensitivity rollback and certified noise injection."""

    epsilon: float = 1.0
    delta: float = 1e-5
    sensitivity_threshold: Optional[float] = 0.5
    max_sigma: Optional[float] = None
    default_lipschitz: float = 1.0

    def __post_init__(self) -> None:
        if self.epsilon <= 0.0 or not math.isfinite(self.epsilon):
            raise ValueError("epsilon must be finite and positive")
        if not 0.0 < self.delta < 1.0 or not math.isfinite(self.delta):
            raise ValueError("delta must lie strictly in (0, 1)")
        if self.sensitivity_threshold is not None and (
            self.sensitivity_threshold < 0.0 or not math.isfinite(self.sensitivity_threshold)
        ):
            raise ValueError("sensitivity_threshold must be finite and non-negative")
        if self.max_sigma is not None and (self.max_sigma < 0.0 or not math.isfinite(self.max_sigma)):
            raise ValueError("max_sigma must be finite and non-negative")
        if self.default_lipschitz <= 0.0 or not math.isfinite(self.default_lipschitz):
            raise ValueError("default_lipschitz must be finite and positive")


@dataclass(frozen=True)
class SIFUResult:
    """Auditable output of a SIFU unlearning rollback and perturbation operation."""

    forgotten_clients: tuple[str, ...]
    rolled_back_to_round: int
    original_round: int
    cumulative_sensitivity: float
    sigma: float
    epsilon: float
    delta: float
    exact_zero_sensitivity: bool
    rounds_retrained: int
    remaining_rounds_to_retrain: tuple[int, ...]
    unlearned_parameters: Dict[str, np.ndarray]
    per_round_sensitivities: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "method": "SIFU",
            "forgotten_clients": list(self.forgotten_clients),
            "rolled_back_to_round": self.rolled_back_to_round,
            "original_round": self.original_round,
            "cumulative_sensitivity": self.cumulative_sensitivity,
            "sigma": self.sigma,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "exact_zero_sensitivity": self.exact_zero_sensitivity,
            "rounds_retrained": self.rounds_retrained,
            "remaining_rounds_to_retrain": list(self.remaining_rounds_to_retrain),
            "per_round_sensitivities": dict(self.per_round_sensitivities),
        }


class SIFUUnlearner:
    """Tracks per-round client sensitivities and executes SIFU checkpoint rollback + Gaussian noise."""

    def __init__(
        self,
        config: Optional[SIFUConfig] = None,
        *,
        recorder: Optional[ClientUpdateRecorder] = None,
    ) -> None:
        self.config = config if config is not None else SIFUConfig()
        self.recorder = recorder
        self._round_sensitivities: dict[int, dict[str, float]] = {}
        self._round_lipschitz: dict[int, float] = {}
        self._checkpoints: dict[int, Dict[str, np.ndarray]] = {}
        self._latest_round: int = 0

    @classmethod
    def from_recorder(
        cls,
        recorder: ClientUpdateRecorder,
        *,
        config: Optional[SIFUConfig] = None,
        lipschitz_factor: float = 1.0,
        weight_by_examples: bool = True,
    ) -> SIFUUnlearner:
        """Build a SIFUUnlearner directly from an indexed ClientUpdateRecorder."""
        unlearner = cls(config=config, recorder=recorder)
        checkpoints = recorder.list_checkpoints()
        all_rounds = sorted(
            {ckpt.round_number for ckpt in checkpoints}
            | {
                d.round_number
                for cid in recorder.all_client_ids()
                for d in recorder.get_client_history(cid)
            }
        )
        for r in all_rounds:
            if r < 1:
                continue
            digests = recorder.get_round_digests(r)
            if not digests:
                unlearner.record_round(r, {}, lipschitz_factor=lipschitz_factor)
                continue
            total_ex = sum(max(1, d.num_examples) for d in digests)
            round_map: dict[str, float] = {}
            for d in digests:
                base_sens = d.sensitivity if d.sensitivity is not None else d.l2_norm
                weight = (max(1, d.num_examples) / float(total_ex)) if weight_by_examples else (1.0 / len(digests))
                round_map[d.client_id] = float(base_sens * weight)
            unlearner.record_round(r, round_map, lipschitz_factor=lipschitz_factor)
        return unlearner

    def register_checkpoint(self, round_number: int, parameters: Dict[str, Any]) -> None:
        """Register an in-memory global model checkpoint at `round_number`."""
        r = int(round_number)
        if r < 0:
            raise ValueError("round_number must be non-negative")
        self._checkpoints[r] = _to_numpy_dict(parameters)
        self._latest_round = max(self._latest_round, r)

    def record_round(
        self,
        round_number: int,
        client_sensitivities: Dict[str, float],
        *,
        lipschitz_factor: Optional[float] = None,
    ) -> None:
        """Record per-client incremental sensitivity bounds for round `round_number`."""
        r = int(round_number)
        if r < 1:
            raise ValueError("round_number for training updates must be >= 1")
        lip = self.config.default_lipschitz if lipschitz_factor is None else float(lipschitz_factor)
        if lip <= 0.0 or not math.isfinite(lip):
            raise ValueError("lipschitz_factor must be finite and positive")
        cleaned: dict[str, float] = {}
        for cid, sens in client_sensitivities.items():
            val = float(sens)
            if val < 0.0 or not math.isfinite(val):
                raise ValueError(f"sensitivity for client {cid!r} must be finite and non-negative")
            cleaned[str(cid)] = val
        self._round_sensitivities[r] = cleaned
        self._round_lipschitz[r] = lip
        self._latest_round = max(self._latest_round, r)

    def available_checkpoint_rounds(self) -> list[int]:
        """Return sorted checkpoint rounds available in memory or via the attached recorder."""
        rounds = set(self._checkpoints.keys())
        if self.recorder is not None:
            rounds.update(ckpt.round_number for ckpt in self.recorder.list_checkpoints())
        return sorted(rounds)

    def cumulative_sensitivities_by_round(
        self, target_clients: Iterable[str]
    ) -> dict[int, float]:
        """Compute cumulative sensitivity S_F(r) across rounds using SIFU Lipschitz recurrence."""
        targets = set(str(c) for c in target_clients)
        if not targets:
            raise ValueError("target_clients must be non-empty")
        max_r = max([self._latest_round, *self._round_sensitivities.keys(), *self.available_checkpoint_rounds()], default=0)
        cumulative: dict[int, float] = {0: 0.0}
        running = 0.0
        for r in range(1, max_r + 1):
            lip = self._round_lipschitz.get(r, self.config.default_lipschitz)
            round_contrib = sum(self._round_sensitivities.get(r, {}).get(c, 0.0) for c in targets)
            running = lip * running + round_contrib
            cumulative[r] = float(running)
        return cumulative

    def select_rollback_round(
        self,
        target_clients: Iterable[str],
        *,
        epsilon: Optional[float] = None,
        delta: Optional[float] = None,
        sensitivity_threshold: Optional[float] = None,
        max_sigma: Optional[float] = None,
    ) -> tuple[int, float, float]:
        """Select the latest checkpoint round whose cumulative sensitivity meets the unlearning budget."""
        eps = self.config.epsilon if epsilon is None else float(epsilon)
        dlt = self.config.delta if delta is None else float(delta)
        thresh = self.config.sensitivity_threshold if sensitivity_threshold is None else sensitivity_threshold
        sigma_cap = self.config.max_sigma if max_sigma is None else max_sigma
        if thresh is None and sigma_cap is None:
            thresh = 0.0

        checkpoints = self.available_checkpoint_rounds()
        if not checkpoints:
            raise ValueError("no checkpoints available for SIFU rollback")
        cum_map = self.cumulative_sensitivities_by_round(target_clients)

        best: Optional[tuple[int, float, float]] = None
        for r in checkpoints:
            sens = cum_map.get(r, 0.0)
            if thresh is not None and sens > thresh + 1e-12:
                continue
            sigma = calibrate_gaussian_sigma(sens, eps, dlt)
            if sigma_cap is not None and sigma > sigma_cap + 1e-12:
                continue
            best = (r, sens, sigma)

        if best is None:
            min_sens = min(cum_map.get(r, 0.0) for r in checkpoints)
            raise ValueError(
                f"no checkpoint satisfies SIFU unlearning bounds (min available sensitivity={min_sens:.6g})"
            )
        return best

    def _load_checkpoint_state(self, round_number: int) -> Dict[str, np.ndarray]:
        if round_number in self._checkpoints:
            return {k: v.copy() for k, v in self._checkpoints[round_number].items()}
        if self.recorder is not None:
            _, state = self.recorder.rollback_to_checkpoint(round_number)
            return state
        raise KeyError(f"checkpoint at round {round_number} not found")

    def unlearn(
        self,
        target_clients: Sequence[str] | str,
        *,
        epsilon: Optional[float] = None,
        delta: Optional[float] = None,
        sensitivity_threshold: Optional[float] = None,
        max_sigma: Optional[float] = None,
        seed: Optional[int] = None,
        retrain_fn: Optional[Callable[[Dict[str, np.ndarray], int, int, tuple[str, ...]], Dict[str, Any]]] = None,
    ) -> SIFUResult:
        """Roll back to the latest eligible checkpoint, inject certified Gaussian noise, and optionally retrain."""
        targets = (target_clients,) if isinstance(target_clients, str) else tuple(str(c) for c in target_clients)
        if not targets:
            raise ValueError("target_clients must be non-empty")

        eps = self.config.epsilon if epsilon is None else float(epsilon)
        dlt = self.config.delta if delta is None else float(delta)
        rollback_round, sens, sigma = self.select_rollback_round(
            targets,
            epsilon=eps,
            delta=dlt,
            sensitivity_threshold=sensitivity_threshold,
            max_sigma=max_sigma,
        )
        base_state = self._load_checkpoint_state(rollback_round)
        rng = np.random.default_rng(seed)

        perturbed: Dict[str, np.ndarray] = {}
        for name, arr in base_state.items():
            if sigma > 0.0:
                noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
                perturbed[name] = (arr.astype(np.float32, copy=False) + noise).astype(np.float32)
            else:
                perturbed[name] = arr.astype(np.float32, copy=True)

        remaining = tuple(range(rollback_round + 1, self._latest_round + 1))
        rounds_retrained = 0
        final_params = perturbed
        if retrain_fn is not None and remaining:
            retrained = retrain_fn(
                {k: v.copy() for k, v in perturbed.items()},
                rollback_round + 1,
                self._latest_round,
                targets,
            )
            final_params = _to_numpy_dict(retrained)
            rounds_retrained = len(remaining)

        cum_map = self.cumulative_sensitivities_by_round(targets)
        return SIFUResult(
            forgotten_clients=targets,
            rolled_back_to_round=rollback_round,
            original_round=self._latest_round,
            cumulative_sensitivity=float(sens),
            sigma=float(sigma),
            epsilon=eps,
            delta=dlt,
            exact_zero_sensitivity=(sens == 0.0),
            rounds_retrained=rounds_retrained,
            remaining_rounds_to_retrain=remaining,
            unlearned_parameters=final_params,
            per_round_sensitivities={r: cum_map[r] for r in sorted(cum_map)},
        )
