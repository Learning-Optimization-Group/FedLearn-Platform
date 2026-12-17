"""SIFU (Fraboni et al., AISTATS '24): sensitivity-bounded checkpoint rollback and certified Gaussian noise."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Optional, Sequence

import numpy as np

from fedlearn.privacy.gdp_accountant import gdp_required_noise_multiplier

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


def calibrate_gaussian_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """Calibrate exact analytic Gaussian noise std (Balle & Wang / GDP) via log-space bisection."""
    if sensitivity < 0.0 or not math.isfinite(sensitivity):
        raise ValueError("sensitivity must be finite and non-negative")
    if sensitivity == 0.0:
        return 0.0
    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    if not 0.0 < delta < 1.0 or not math.isfinite(delta):
        raise ValueError("delta must lie strictly in (0, 1)")

    try:
        z = gdp_required_noise_multiplier(epsilon, 1, delta)
    except ValueError as exc:
        if "needs no noise" in str(exc):
            return float(sensitivity * 1e-6)
        raise
    return float(sensitivity * z)


@dataclass(frozen=True)
class SIFUConfig:
    """Configuration for SIFU bounded-sensitivity rollback and certified noise injection."""

    epsilon: float = 1.0
    delta: float = 1e-5
    sensitivity_threshold: Optional[float] = 0.5
    max_sigma: Optional[float] = None
    default_lipschitz: float = 1.0
    max_total_epsilon: Optional[float] = None
    max_total_delta: Optional[float] = None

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
        if self.max_total_epsilon is not None and (
            self.max_total_epsilon <= 0.0 or not math.isfinite(self.max_total_epsilon)
        ):
            raise ValueError("max_total_epsilon must be finite and positive")
        if self.max_total_delta is not None and (
            not 0.0 < self.max_total_delta < 1.0 or not math.isfinite(self.max_total_delta)
        ):
            raise ValueError("max_total_delta must lie strictly in (0, 1)")


@dataclass
class UnlearningLedger:
    """Sequential composition ledger tracking cumulative SIFU unlearning privacy expenditure."""

    cumulative_epsilon: float = 0.0
    cumulative_delta: float = 0.0
    cumulative_mu: float = 0.0
    forgotten_clients_history: list[tuple[str, ...]] = field(default_factory=list)

    def keys(self) -> tuple[str, ...]:
        return ("cumulative_epsilon", "cumulative_delta", "cumulative_mu", "forgotten_clients_history")

    def __getitem__(self, key: str) -> Any:
        if key not in self.keys():
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self.keys() else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cumulative_epsilon": self.cumulative_epsilon,
            "cumulative_delta": self.cumulative_delta,
            "cumulative_mu": self.cumulative_mu,
            "forgotten_clients_history": [list(t) for t in self.forgotten_clients_history],
        }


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


def _delta_norm_from_prior(
    client_state: Dict[str, np.ndarray],
    prior_state: Dict[str, np.ndarray],
    round_num: int,
    client_id: str,
) -> float:
    sq = 0.0
    for k, val in client_state.items():
        arr = val.astype(np.float64, copy=False)
        if k in prior_state:
            if arr.shape != prior_state[k].shape:
                raise ValueError(f"shape mismatch for {k!r} in round {round_num} client {client_id!r}")
            diff = arr - prior_state[k].astype(np.float64, copy=False)
        else:
            diff = arr
        sq += float(np.sum(diff * diff))
    return float(math.sqrt(sq))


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
        self.unlearning_ledger = UnlearningLedger()

    @classmethod
    def from_recorder(
        cls,
        recorder: ClientUpdateRecorder,
        *,
        config: Optional[SIFUConfig] = None,
        lipschitz_factor: float = 1.0,
        weight_by_examples: bool = True,
        updates_are_deltas: Optional[bool] = None,
    ) -> SIFUUnlearner:
        """Build a SIFUUnlearner directly from an indexed ClientUpdateRecorder."""
        unlearner = cls(config=config, recorder=recorder)
        checkpoints = recorder.list_checkpoints()
        digest_rounds = {
            d.round_number
            for cid in recorder.all_client_ids()
            for d in recorder.get_client_history(cid)
        }
        if any(r < 1 for r in digest_rounds):
            bad_rounds = sorted(r for r in digest_rounds if r < 1)
            raise ValueError(f"client update digests must have round_number >= 1, got {bad_rounds}")

        all_rounds = sorted({ckpt.round_number for ckpt in checkpoints} | digest_rounds)
        for r in all_rounds:
            if r < 1:
                if r == 0:
                    unlearner._latest_round = max(unlearner._latest_round, 0)
                continue
            digests = recorder.get_round_digests(r)
            if not digests:
                unlearner.record_round(r, {}, lipschitz_factor=lipschitz_factor)
                continue

            prior_state: Optional[Dict[str, np.ndarray]] = None
            has_model_digests = any(d.kind == "model" for d in digests)
            if updates_are_deltas is False and has_model_digests:
                if recorder.get_checkpoint(r - 1) is None:
                    raise ValueError(
                        f"checkpoint for round {r - 1} is required to recover client deltas when updates_are_deltas=False"
                    )
                _, prior_state = recorder.rollback_to_checkpoint(r - 1)
            elif updates_are_deltas is None and any(
                d.kind == "model" and d.sensitivity is None for d in digests
            ):
                if recorder.get_checkpoint(r - 1) is not None:
                    _, prior_state = recorder.rollback_to_checkpoint(r - 1)

            total_ex = sum(max(1, d.num_examples) for d in digests)
            round_map: dict[str, float] = {}
            for d in digests:
                if updates_are_deltas is True:
                    base_sens = float(d.sensitivity) if d.sensitivity is not None else float(d.l2_norm)
                elif updates_are_deltas is False:
                    if d.kind == "model" and prior_state is not None:
                        base_sens = _delta_norm_from_prior(
                            recorder.load_client_update(r, d.client_id), prior_state, r, d.client_id
                        )
                    else:
                        base_sens = float(d.sensitivity) if d.sensitivity is not None else float(d.l2_norm)
                else:
                    if d.sensitivity is not None:
                        base_sens = float(d.sensitivity)
                    elif d.kind == "model" and prior_state is not None:
                        base_sens = _delta_norm_from_prior(
                            recorder.load_client_update(r, d.client_id), prior_state, r, d.client_id
                        )
                    else:
                        base_sens = float(d.l2_norm)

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

        if sens > 0.0 and sigma > 0.0:
            mu_step = float(sens / sigma)
            eps_step = eps
            delta_step = dlt
        else:
            mu_step = 0.0
            eps_step = 0.0
            delta_step = 0.0

        next_eps = self.unlearning_ledger.cumulative_epsilon + eps_step
        next_delta = self.unlearning_ledger.cumulative_delta + delta_step
        next_mu = math.hypot(self.unlearning_ledger.cumulative_mu, mu_step)
        if self.config.max_total_epsilon is not None and next_eps > self.config.max_total_epsilon + 1e-12:
            raise ValueError(
                f"cumulative unlearning epsilon {next_eps:.6g} exceeds max_total_epsilon {self.config.max_total_epsilon:.6g}"
            )
        if self.config.max_total_delta is not None and next_delta > self.config.max_total_delta + 1e-15:
            raise ValueError(
                f"cumulative unlearning delta {next_delta:.6g} exceeds max_total_delta {self.config.max_total_delta:.6g}"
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

        self.unlearning_ledger.cumulative_epsilon = next_eps
        self.unlearning_ledger.cumulative_delta = next_delta
        self.unlearning_ledger.cumulative_mu = next_mu
        self.unlearning_ledger.forgotten_clients_history.append(targets)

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
