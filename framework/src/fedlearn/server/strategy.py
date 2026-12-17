import inspect
import logging
import math
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Tuple
from collections import OrderedDict
import torch

from fedlearn.hardware.precision import assert_dp_fp32
from fedlearn.server._update_normalize import normalize_update, normalize_updates

log = logging.getLogger(__name__)


def _is_positive_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and float(val) > 0.0
    )


def is_strategy_privacy_protected(
    strategy: Any,
    *,
    secure_aggregation: bool = False,
    has_secure_session_provider: bool = False,
) -> bool:
    """Return True when central differential privacy or secure aggregation is active."""
    if secure_aggregation is True or has_secure_session_provider is True:
        return True
    if strategy is None:
        return False
    if getattr(strategy, "dp_enabled", False) is True:
        return True
    for attr in ("z", "dp_noise_multiplier", "central_noise_multiplier"):
        if _is_positive_finite_number(getattr(strategy, attr, None)):
            return True
    dp_acct = getattr(strategy, "dp_accountant", None)
    if dp_acct is not None and (
        _is_positive_finite_number(getattr(dp_acct, "noise_multiplier", None))
        or _is_positive_finite_number(getattr(dp_acct, "noise_std_sum", None))
    ):
        return True
    dp_cfg = getattr(strategy, "dp_config", None)
    if dp_cfg is not None and (
        _is_positive_finite_number(getattr(dp_cfg, "clip_norm", None))
        and (
            _is_positive_finite_number(getattr(dp_cfg, "target_epsilon", None))
            or _is_positive_finite_number(getattr(dp_cfg, "noise_multiplier", None))
        )
    ):
        return True
    return False


@contextmanager
def _tf32_off_scope() -> Iterator[None]:
    """Temporarily disable CUDA TF32 / reduced-precision matmul for DP arithmetic."""
    prev_prec: Optional[str] = None
    prev_matmul: Optional[bool] = None
    prev_cudnn: Optional[bool] = None
    try:
        if hasattr(torch, "get_float32_matmul_precision") and hasattr(torch, "set_float32_matmul_precision"):
            prev_prec = torch.get_float32_matmul_precision()
        cuda_be = getattr(torch.backends, "cuda", None)
        if cuda_be is not None and hasattr(cuda_be, "matmul") and hasattr(cuda_be.matmul, "allow_tf32"):
            prev_matmul = bool(cuda_be.matmul.allow_tf32)
        cudnn_be = getattr(torch.backends, "cudnn", None)
        if cudnn_be is not None and hasattr(cudnn_be, "allow_tf32"):
            prev_cudnn = bool(cudnn_be.allow_tf32)

        if prev_prec is not None:
            torch.set_float32_matmul_precision("highest")
        if prev_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        if prev_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        if prev_prec is not None:
            try:
                torch.set_float32_matmul_precision(prev_prec)
            except Exception:
                pass
        if prev_matmul is not None:
            try:
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul
            except Exception:
                pass
        if prev_cudnn is not None:
            try:
                torch.backends.cudnn.allow_tf32 = prev_cudnn
            except Exception:
                pass

class Strategy(ABC):
    """Abstract base class for learning strategies."""
    @abstractmethod
    def initialize_parameters(self)->Optional[OrderedDict[str, torch.Tensor]]:
        """Initialize the global"""
        pass


    @abstractmethod
    def aggregate_fit(
            self,
            server_round:int,
            results:list[Tuple[OrderedDict[str, torch.Tensor],int]],
    )-> Optional[OrderedDict[str, torch.Tensor]]:
        """Aggregate training results from clients"""
        pass

    @abstractmethod
    def evaluate(
            self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        """Evaluate the global model."""
        pass


class FedAvg(Strategy):
    """The default strategy for FedAvg."""

    def __init__(
            self,
            initial_parameters: OrderedDict[str, torch.Tensor],
            evaluate_fn:Optional[Callable]=None,
            min_fit_clients:int=1,
            clients_per_round:int=None
    ):
        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = clients_per_round if clients_per_round is not None else min_fit_clients
        self.aggregator = FedAvgAggregator()

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
            self,
            server_round: int,
            results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        # Aggregate using the same logic as before
        return self.aggregator.aggregate(results)

    def evaluate(
            self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None

        # Call the user-provided evaluation function
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info(
            "FedAvg eval round=%d loss=%.4f metrics=%s",
            server_round, loss, metrics,
        )
        return loss, metrics


def _first_tensor_device(updates) -> torch.device:
    """Device of the first tensor in a normalized update list; CPU if there is none.

    The aggregate belongs wherever the client tensors already are. Choosing by global
    availability instead (the old `"cuda" if torch.cuda.is_available()` rule) both ignored MPS
    entirely and overrode a caller's deliberate CPU placement on a GPU host.
    """
    for _cid, params, _n in updates:
        for tensor in params.values():
            if isinstance(tensor, torch.Tensor):
                return tensor.device
    return torch.device("cpu")


class FedAvgAggregator:
    MAX_SAMPLES = 100_000  # Cap to prevent model poisoning via inflated num_examples

    def aggregate(self, updates):
        if not updates:
            raise ValueError("Cannot aggregate an empty list of updates.")

        # Coerce the accepted wire shapes (2-/3-tuples, JSON-encoded params) into a uniform list of
        # (client_id, state_dict, num_examples) via the shared normalizer.
        updates = normalize_updates(updates)

        # Aggregate on the device the DATA is already on. The previous rule picked the device from
        # global availability -- `"cuda" if torch.cuda.is_available() else "cpu"` -- which was wrong
        # in two distinct ways:
        #   1. It never selected MPS at all, so on Apple silicon every client update trained on the
        #      GPU was silently copied to CPU on EVERY round -- an unrequested per-round transfer.
        #   2. On a CUDA host it force-migrated aggregates to CUDA regardless of where the run
        #      actually lived, which is what crashed FedOpt: its `_global` stays on the device
        #      `initial_parameters` arrived on, so `g = old - x_bar` mixed CPU and CUDA tensors.
        #      That single fault aborted FOUR cells of the algorithm x device matrix.
        # Deriving the device from the first incoming tensor is both correct and intent-preserving:
        # a run the caller placed on CPU stays on CPU even on a CUDA box.
        device = _first_tensor_device(updates)

        # Sanitize num_examples: cap and reject invalid values
        sanitized_updates = [
            (cid, p, min(n, self.MAX_SAMPLES))
            for cid, p, n in updates if n > 0
        ]
        if not sanitized_updates:
            raise ValueError("No valid updates after sanitization.")

        by_device: dict[torch.device, list[torch.Tensor]] = {}
        for _cid, params, _ in sanitized_updates:
            for tensor in params.values():
                if isinstance(tensor, torch.Tensor):
                    chk = tensor.to(torch.float32) if tensor.dtype == torch.float64 else tensor
                    by_device.setdefault(tensor.device, []).append(torch.isfinite(chk).all())

        for flags in by_device.values():
            if not bool(torch.stack(flags).all().item()):
                for cid, params, _ in sanitized_updates:
                    for key, tensor in params.items():
                        chk = tensor.to(torch.float32) if tensor.dtype == torch.float64 else tensor
                        if not bool(torch.isfinite(chk).all().item()):
                            raise ValueError(
                                f"Client {cid} update contains non-finite values (NaN or Inf) in parameter '{key}'."
                            )

        # FR-18 / fedavg-4: template the aggregate on the UNION of client keys, and total examples
        # PER KEY. Templating on updates[0] alone silently drops any key only later clients carry;
        # weighting every key by num_examples/total_examples-over-ALL-clients but summing only the
        # clients that HAVE the key scaled a subset-held key by a weight share < 1, decaying it
        # toward zero each round (and letting an inflated-num_examples client bypass the per-client
        # L2 clip on the keys it omitted). Renormalizing each key over the clients that actually
        # provided it fixes both: a client missing a key now contributes nothing to it (correct),
        # and when every client holds every key this reduces exactly to the previous weighted mean.
        aggregated_params: OrderedDict[str, torch.Tensor] = OrderedDict()
        key_totals: dict[str, int] = {}
        for _cid, params, num_examples in sanitized_updates:
            for key, tensor in params.items():
                if key not in aggregated_params:
                    aggregated_params[key] = torch.zeros_like(tensor.to(device), dtype=torch.float32)
                key_totals[key] = key_totals.get(key, 0) + num_examples

        keys = list(aggregated_params.keys())
        key_set = set(keys)
        can_foreach = bool(keys) and len(set(key_totals.values())) == 1
        if can_foreach:
            ref_shapes = [aggregated_params[k].shape for k in keys]
            for _cid, params, _num_examples in sanitized_updates:
                if len(params) != len(keys) or set(params.keys()) != key_set:
                    can_foreach = False
                    break
                if any(params[k].device != device or params[k].shape != ref_shapes[i] for i, k in enumerate(keys)):
                    can_foreach = False
                    break

        if can_foreach:
            agg_list = [aggregated_params[k] for k in keys]
            total_examples = key_totals[keys[0]]
            for _client_id, params, num_examples in sanitized_updates:
                weight = num_examples / total_examples
                src_list = [
                    params[k] if params[k].dtype == torch.float32 else params[k].float()
                    for k in keys
                ]
                torch._foreach_add_(agg_list, src_list, alpha=weight)
                params.clear()
        else:
            for _client_id, params, num_examples in sanitized_updates:
                for key in params:
                    if key in aggregated_params:
                        weight = num_examples / key_totals[key]
                        torch.add(
                            aggregated_params[key],
                            params[key].to(device).float(),
                            alpha=weight,
                            out=aggregated_params[key],
                        )
                # Aggressively free client memory buffer
                params.clear()


        return aggregated_params


class FedLoRA(Strategy):
    """Federated LoRA. Clients communicate ONLY adapter params (FFA: B+head; FedIT: A+B+head).

    Reuses FedAvgAggregator (num-examples-weighted average over whatever keys are present).
    Under FFA_LORA, A is frozen+shared, so it is NOT aggregated — the strategy re-attaches the
    frozen A (captured from initial_parameters) to every aggregated global so it is redistributed
    unchanged and stays identical across clients (which makes avg(B)@A == avg(B@A) exact).
    """

    def __init__(self, initial_parameters, evaluate_fn=None, min_fit_clients=1,
                 clients_per_round=None, aggregation="FFA_LORA",
                 dp_enabled=False, dp_clip_norm=None, dp_noise_multiplier=None, dp_seed=None,
                 dp_target_epsilon=None, dp_delta=None, dp_num_clients=None, dp_rounds=None,
                 dp_adjacency="add_remove", dp_accountant="rdp",
                 subspace_dim=None, subspace_seed=42, csprng_noise=None):
        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = clients_per_round if clients_per_round is not None else min_fit_clients
        self.aggregation = aggregation
        self.subspace_dim = None if subspace_dim is None else int(subspace_dim)
        self.subspace_seed = int(subspace_seed)
        self.aggregator = FedAvgAggregator()
        self._frozen_a = (
            OrderedDict((k, v.clone()) for k, v in initial_parameters.items() if "lora_A" in k)
            if aggregation == "FFA_LORA" else OrderedDict()
        )
        if aggregation == "FFA_LORA" and not self._frozen_a:
            raise ValueError(
                "FFA_LORA requires lora_A keys in initial_parameters (the global adapter must carry "
                "the shared frozen A); none found — ensure the initial adapter is the FULL adapter (A+B+head)."
            )

        # ---- Differential privacy (FR-13). Default OFF: when disabled the aggregate_fit path below
        # is byte-for-byte the original num_examples-weighted average + frozen-A re-attach. When
        # enabled, aggregate_fit takes the central-DP path (clip each client's adapter delta to S,
        # UNIFORM-average, add Gaussian noise z*S/N on the aggregatable keys only) implemented in
        # fedlearn.privacy.dp_mechanism, then re-attaches the frozen A bit-identical (FFA invariant).
        _configure_central_dp(
            self, "FedLoRA", initial_parameters, dp_enabled=dp_enabled, dp_clip_norm=dp_clip_norm,
            dp_noise_multiplier=dp_noise_multiplier, dp_seed=dp_seed, dp_target_epsilon=dp_target_epsilon,
            dp_delta=dp_delta, dp_num_clients=dp_num_clients, dp_rounds=dp_rounds, dp_adjacency=dp_adjacency,
            dp_accountant=dp_accountant, csprng_noise=csprng_noise)

    def initialize_parameters(self):
        return self.initial_parameters

    def aggregate_fit(self, server_round, results):
        if not results:
            return None
        self._assert_client_keys_allowed(results)
        self._assert_homogeneous(results)
        if self.dp_enabled:
            aggregated = self._aggregate_fit_dp(results, server_round=server_round)
        else:
            # --- Non-DP path: byte-for-byte the original weighted-average + frozen-A re-attach. ---
            aggregated = self.aggregator.aggregate(results)
            if self.aggregation == "FFA_LORA":
                agg_device = next((t.device for t in aggregated.values() if isinstance(t, torch.Tensor)), None)
                for k, v in self._frozen_a.items():
                    aggregated[k] = v.to(agg_device).clone() if agg_device is not None else v.clone()
        # Update the running reference for next round's DP delta. Side-effect only: it CLONES
        # `aggregated`, so the object returned to the caller is unchanged (the non-DP return stays
        # byte-identical to the pre-DP behaviour).
        self._global = OrderedDict(
            (k, v.detach().clone().to(torch.float32)) for k, v in aggregated.items()
        )
        if self.dp_enabled:
            assert_dp_fp32(self._global, name="FedLoRA._global")
        return aggregated

    def _aggregate_fit_dp(self, results, server_round=0):
        """Central-DP aggregation path (FR-13). Clip each client's adapter delta to S, uniform-
        average, add Gaussian noise z*S/N on the aggregatable keys ONLY (every client key that is
        NOT a frozen lora_A key), then re-attach the frozen A bit-identical (zero noise on A keeps
        the FFA invariant avg(B)@A == avg(B@A) exact)."""
        aggregatable_keys = sorted([k for k in self._client_keys(results) if k not in self._frozen_a])
        with _tf32_off_scope():
            assert_dp_fp32(
                OrderedDict((k, self._global[k]) for k in aggregatable_keys if k in self._global),
                name="FedLoRA._global",
            )
            if self.subspace_dim is not None:
                from fedlearn.privacy.subspace_dp import subspace_dp_aggregate
                subspace_kwargs = {}
                if "csprng_noise" in inspect.signature(subspace_dp_aggregate).parameters:
                    subspace_kwargs["csprng_noise"] = self.csprng_noise
                aggregated = subspace_dp_aggregate(
                    results,
                    global_params=self._global,
                    aggregatable_keys=aggregatable_keys,
                    clip_norm=self.dp_clip_norm,
                    noise_multiplier=self.dp_noise_multiplier,
                    subspace_dim=self.subspace_dim,
                    server_round=server_round,
                    subspace_seed=self.subspace_seed,
                    generator=self._dp_generator,
                    adjacency=self.dp_adjacency,
                    public_cohort=self.clients_per_round,
                    **subspace_kwargs,
                )
            else:
                from fedlearn.privacy.dp_mechanism import dp_aggregate
                aggregated = dp_aggregate(
                    results,
                    global_params=self._global,
                    aggregatable_keys=aggregatable_keys,
                    clip_norm=self.dp_clip_norm,
                    noise_multiplier=self.dp_noise_multiplier,
                    generator=self._dp_generator,
                    adjacency=self.dp_adjacency,
                    public_cohort=self.clients_per_round,
                    csprng_noise=self.csprng_noise,
                )
            assert_dp_fp32(aggregated, name="FedLoRA.aggregated")
        # Re-attach the frozen A and preserve the client/initial key order so checkpoints never drift.
        if self.aggregation == "FFA_LORA":
            agg_device = next((t.device for t in aggregated.values() if isinstance(t, torch.Tensor)), None)
            ordered = OrderedDict()
            for k in self._client_keys(results):
                if k in aggregated:
                    ordered[k] = aggregated[k]
                elif k in self._frozen_a:
                    v = self._frozen_a[k]
                    ordered[k] = v.to(agg_device).clone() if agg_device is not None else v.clone()
            for k, v in aggregated.items():
                if k not in ordered:
                    ordered[k] = v
            for k, v in self._frozen_a.items():
                if k not in ordered:
                    ordered[k] = v.to(agg_device).clone() if agg_device is not None else v.clone()
            return ordered
        return aggregated

    @staticmethod
    def _client_keys(results):
        """The parameter key list of the first client (homogeneity already asserted upstream),
        decoding a JSON-string payload if necessary via the shared update normalizer."""
        _cid, params, _n = normalize_update(results[0])
        return list(params.keys())

    def evaluate(self, server_round, parameters):
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedLoRA eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics

    def _assert_client_keys_allowed(self, results):
        """Enforce server-side key allowlist against initial_parameters."""
        _assert_keys_in_surface(
            set(self.initial_parameters.keys()),
            results,
            label="FedLoRA",
            surface_desc="adapter surface",
        )

    @staticmethod
    def _assert_homogeneous(results):
        """Raise ValueError if clients disagree on key set or tensor shapes."""
        _assert_homogeneous_shapes(
            results,
            error_message=(
                "Heterogeneous LoRA adapters across clients (key/shape mismatch). "
                "FedLoRA requires homogeneous rank/config."
            ),
        )


def _assert_keys_in_surface(expected_keys, results, *, label: str, surface_desc: str = "parameter surface"):
    """Reject client updates containing keys outside the server's initialized parameter surface."""
    for entry in results:
        _cid, params, _n = normalize_update(entry)
        extra = set(params.keys()) - expected_keys
        if extra:
            raise ValueError(
                f"{label} client sent keys outside the server's {surface_desc}: "
                f"{sorted(extra)} — refusing to aggregate smuggled tensors "
                f"(server-side adapter allowlist, FR-23)."
            )


def _assert_homogeneous_shapes(results, *, error_message: str):
    """Raise ValueError if clients disagree on submitted key set or per-key tensor shapes."""
    _cid, ref, _n = normalize_update(results[0])
    ref_shapes = {k: tuple(v.shape) for k, v in ref.items()}
    for entry in results[1:]:
        _cid, params, _n = normalize_update(entry)
        shapes = {k: tuple(v.shape) for k, v in params.items()}
        if shapes != ref_shapes:
            raise ValueError(error_message)


# --- FedProx proximal-term stability envelope (derived, then measured) ----------------------
# The proximal penalty is applied as an explicit gradient term, `mu * (w - w_global)`, added to
# .grad before the SGD step (LocalTrainer.fit). That makes the penalty's own iteration
#
#     w <- w - lr * mu * (w - w_global)
#
# a linear map with multiplier (1 - lr*mu), which contracts toward the anchor only while
#
#     |1 - lr*mu| < 1   <=>   0 < lr*mu < 2.
#
# At lr*mu >= 2 the penalty OSCILLATES OUTWARD: the term whose entire purpose is to bound client
# drift instead amplifies it, without raising anything. Measured on a 3-class linear task, one
# local epoch, drift = ||w_local - w_global||:
#
#     lr=0.5   mu=3.8  (lr*mu=1.9) -> 0.517      lr=0.5   mu=20  (lr*mu=10) -> 2.4e4
#     lr=0.1   mu=19   (lr*mu=1.9) -> 0.109      lr=0.1   mu=100 (lr*mu=10) -> 4.8e3
#     lr=0.01  mu=190  (lr*mu=1.9) -> 0.011      lr=0.01  mu=1000(lr*mu=10) -> 4.8e2
#
# The minimum sits at lr*mu ~= 2 in all three, and mu=10/lr is catastrophic in all three. So the
# boundary is a property of the discretisation, not of the task. Guarded the same way DeComFL's
# eta is (see decomfl_strategy.lr_stability_statistic): the failure is silent, and a divergent
# FedProx run looks like an ordinary bad-hyperparameter run rather than an unstable one.
PROX_STABILITY_LIMIT = 2.0     # lr*mu at which the penalty stops contracting
PROX_STABILITY_WARN = 1.0      # past here the step is large enough to be worth flagging


def _configure_central_dp(strategy, label, initial_parameters, *, dp_enabled, dp_clip_norm, dp_noise_multiplier,
                          dp_seed, dp_target_epsilon, dp_delta, dp_num_clients, dp_rounds,
                          dp_adjacency="add_remove", dp_accountant="rdp", csprng_noise=None):
    """Shared central-DP configuration for FedLoRA and DPFedAvg (FR-13 / SE-11).

    Sets the ``dp_*`` attributes the eval card reads, solves or validates the noise multiplier with the
    platform RDP accountant, records the accounted epsilon, and creates the dedicated noise generator.
    ``label`` names the strategy in error messages. One implementation keeps every DP strategy's privacy
    claim identical: joint L2 clip to S, uniform average over the fixed cohort, Gaussian noise c*z*S/N per
    coordinate, where ``dp_adjacency`` picks c (1 for add/remove, 2 for replace-one) and so the neighbour
    relation the accounted epsilon refers to. ``dp_accountant`` picks how z and epsilon are related: ``"rdp"``
    (the default; an upper bound, valid for any q) or ``"gdp"`` (exact Gaussian-DP composition, q = 1 only,
    which needs less noise for the same claim).
    """
    strategy.dp_enabled = bool(dp_enabled)
    strategy.dp_clip_norm = None if dp_clip_norm is None else float(dp_clip_norm)
    strategy.dp_noise_multiplier = None if dp_noise_multiplier is None else float(dp_noise_multiplier)
    strategy.dp_seed = None if dp_seed is None else int(dp_seed)
    strategy.dp_target_epsilon = None if dp_target_epsilon is None else float(dp_target_epsilon)
    strategy.dp_delta = None if dp_delta is None else float(dp_delta)
    strategy.dp_num_clients = None if dp_num_clients is None else int(dp_num_clients)
    strategy.dp_rounds = None if dp_rounds is None else int(dp_rounds)
    strategy.dp_adjacency = dp_adjacency
    strategy.dp_accountant = dp_accountant
    # Accounted (ε, δ) trace for the chosen noise multiplier (eval-card / SE-11). None when DP is
    # off or the accounting params (δ + round count) weren't supplied.
    strategy.dp_accounted_epsilon = None
    strategy.dp_q = None
    if strategy.dp_enabled:
        if strategy.dp_clip_norm is None or strategy.dp_clip_norm <= 0:
            raise ValueError(f"{label} dp_enabled requires dp_clip_norm (S) > 0.")
        from fedlearn.privacy.dp_mechanism import ADJACENCY_SENSITIVITY_FACTOR
        if strategy.dp_adjacency not in ADJACENCY_SENSITIVITY_FACTOR:
            raise ValueError(f"{label} dp_adjacency must be one of {sorted(ADJACENCY_SENSITIVITY_FACTOR)}, "
                             f"got {strategy.dp_adjacency!r}.")
        # Subsampling rate for the accountant: cohort / enrolled population (q=1 if the population
        # is unknown — the conservative no-amplification assumption).
        strategy.dp_q = (strategy.clients_per_round / strategy.dp_num_clients) if strategy.dp_num_clients else 1.0
        if strategy.dp_accountant not in ("rdp", "gdp"):
            raise ValueError(f"{label} dp_accountant must be 'rdp' or 'gdp', got {strategy.dp_accountant!r}.")
        if strategy.dp_accountant == "gdp" and strategy.dp_q != 1.0:
            raise ValueError(
                f"{label} dp_accountant='gdp' is exact only with every client in every round (q=1); "
                f"q={strategy.dp_q} needs the RDP accountant.")

        # Calibrate the noise multiplier z: supplied directly, OR solved from a target-ε budget
        # via the chosen accountant. Exactly one of the two must be given.
        from fedlearn.privacy.dp_accountant import (
            compute_rdp, get_epsilon, required_noise_multiplier,
        )
        from fedlearn.privacy.gdp_accountant import gdp_epsilon, gdp_required_noise_multiplier
        if strategy.dp_target_epsilon is not None:
            if strategy.dp_noise_multiplier is not None:
                raise ValueError(
                    f"{label} DP: give either dp_noise_multiplier OR dp_target_epsilon, not both.")
            if strategy.dp_delta is None or strategy.dp_rounds is None:
                raise ValueError(
                    f"{label} dp_target_epsilon requires dp_delta and dp_rounds to solve z.")
            if strategy.dp_accountant == "gdp":
                strategy.dp_noise_multiplier = float(gdp_required_noise_multiplier(
                    strategy.dp_target_epsilon, strategy.dp_rounds, strategy.dp_delta))
            else:
                strategy.dp_noise_multiplier = float(required_noise_multiplier(
                    strategy.dp_target_epsilon, strategy.dp_q, strategy.dp_rounds, strategy.dp_delta))
        elif strategy.dp_noise_multiplier is None:
            raise ValueError(
                f"{label} dp_enabled requires exactly one of dp_noise_multiplier (z) or "
                "dp_target_epsilon.")
        if strategy.dp_noise_multiplier < 0:
            raise ValueError(f"{label} dp_noise_multiplier (z) must be >= 0.")

        # Best-effort accounted-ε trace: computable whenever δ and the round count are known.
        if strategy.dp_delta is not None and strategy.dp_rounds is not None:
            if strategy.dp_accountant == "gdp":
                strategy.dp_accounted_epsilon = (
                    float(gdp_epsilon(strategy.dp_noise_multiplier, strategy.dp_rounds, strategy.dp_delta))
                    if strategy.dp_noise_multiplier > 0 else math.inf)
            else:
                strategy.dp_accounted_epsilon = float(get_epsilon(
                    compute_rdp(strategy.dp_q, strategy.dp_noise_multiplier, strategy.dp_rounds),
                    strategy.dp_delta)[0])

    # Running global reference for the DP delta (mirrors RobustAggregator._global). Kept float32
    # to match the aggregator's output dtype so a delta subtraction never silently upcasts. This
    # is a NEW side-channel: it does not alter the non-DP return value (see aggregate_fit).
    strategy._global = OrderedDict(
        (k, v.detach().clone().to(torch.float32)) for k, v in initial_parameters.items()
    )
    if strategy.dp_enabled:
        assert_dp_fp32(strategy._global, name=f"{label}._global")
    strategy.csprng_noise = (strategy.dp_seed is None) if csprng_noise is None else bool(csprng_noise)
    # The DP noise generator is ALWAYS a DEDICATED torch.Generator (never the global default),
    # persisted across rounds so advancing it never reuses identical noise. With an explicit
    # dp_seed it is reproducible (tests/audits); in production (dp_seed=None) it is seeded from
    # FRESH OS entropy, INDEPENDENT of any global torch seed.
    #
    # This isolation is load-bearing for the (epsilon, delta) guarantee: fl_server.resolve_run_seed
    # calls torch.manual_seed(S) for data/model-init reproducibility and DISCLOSES S on the eval
    # card + logs. If the DP noise were drawn from the global default generator (the old
    # dp_seed=None path passed generator=None), it would become a deterministic function of that
    # disclosed seed — an adversary holding the card could replay the run and STRIP the noise,
    # recovering the un-noised client-level aggregate and voiding DP (DA-3 x FR-13 interaction).
    strategy._dp_generator = None
    if strategy.dp_enabled:
        strategy._dp_generator = torch.Generator()
        if strategy.dp_seed is not None:
            strategy._dp_generator.manual_seed(strategy.dp_seed)
        else:
            strategy._dp_generator.seed()  # non-deterministic OS-entropy seed, independent of global RNG


class DPFedAvg(FedAvg):
    """FedAvg with central differential privacy, using FedLoRA's exact mechanism and accountant.

    Each round every client's delta over the submitted keys is jointly clipped to L2 norm S, the clipped
    deltas are UNIFORMLY averaged (``num_examples`` is ignored: example weighting would make the
    sensitivity data-dependent), and Gaussian noise N(0, (z*S/N)^2) is added per coordinate. Float buffers
    a client submits (e.g. BatchNorm statistics) are privatised with the parameters, since they are
    data-dependent too. Always DP: use :class:`FedAvg` for non-private runs.
    """

    def __init__(self, initial_parameters, evaluate_fn=None, min_fit_clients=1, clients_per_round=None,
                 dp_clip_norm=None, dp_noise_multiplier=None, dp_seed=None, dp_target_epsilon=None,
                 dp_delta=None, dp_num_clients=None, dp_rounds=None, dp_adjacency="add_remove",
                 dp_accountant="rdp", subspace_dim=None, subspace_seed=42, csprng_noise=None):
        super().__init__(initial_parameters, evaluate_fn=evaluate_fn, min_fit_clients=min_fit_clients,
                         clients_per_round=clients_per_round)
        self.subspace_dim = None if subspace_dim is None else int(subspace_dim)
        self.subspace_seed = int(subspace_seed)
        _configure_central_dp(
            self, "DPFedAvg", initial_parameters, dp_enabled=True, dp_clip_norm=dp_clip_norm,
            dp_noise_multiplier=dp_noise_multiplier, dp_seed=dp_seed, dp_target_epsilon=dp_target_epsilon,
            dp_delta=dp_delta, dp_num_clients=dp_num_clients, dp_rounds=dp_rounds, dp_adjacency=dp_adjacency,
            dp_accountant=dp_accountant, csprng_noise=csprng_noise)

    def aggregate_fit(self, server_round, results):
        if not results:
            return None
        expected_surface = set((self.initial_parameters or self._global).keys())
        _assert_keys_in_surface(
            expected_surface,
            results,
            label="DPFedAvg",
            surface_desc="parameter surface",
        )
        _assert_homogeneous_shapes(
            results,
            error_message=(
                "Heterogeneous model updates across clients (key/shape mismatch). "
                "DPFedAvg requires homogeneous tensor keys and shapes."
            ),
        )
        keys = sorted(FedLoRA._client_keys(results))
        with _tf32_off_scope():
            assert_dp_fp32(
                OrderedDict((k, self._global[k]) for k in keys if k in self._global),
                name="DPFedAvg._global",
            )
            if self.subspace_dim is not None:
                from fedlearn.privacy.subspace_dp import subspace_dp_aggregate
                subspace_kwargs = {}
                if "csprng_noise" in inspect.signature(subspace_dp_aggregate).parameters:
                    subspace_kwargs["csprng_noise"] = self.csprng_noise
                aggregated = subspace_dp_aggregate(
                    results,
                    global_params=self._global,
                    aggregatable_keys=keys,
                    clip_norm=self.dp_clip_norm,
                    noise_multiplier=self.dp_noise_multiplier,
                    subspace_dim=self.subspace_dim,
                    server_round=server_round,
                    subspace_seed=self.subspace_seed,
                    generator=self._dp_generator,
                    adjacency=self.dp_adjacency,
                    public_cohort=self.clients_per_round,
                    **subspace_kwargs,
                )
            else:
                from fedlearn.privacy.dp_mechanism import dp_aggregate
                aggregated = dp_aggregate(
                    results,
                    global_params=self._global,
                    aggregatable_keys=keys,
                    clip_norm=self.dp_clip_norm,
                    noise_multiplier=self.dp_noise_multiplier,
                    generator=self._dp_generator,
                    adjacency=self.dp_adjacency,
                    public_cohort=self.clients_per_round,
                    csprng_noise=self.csprng_noise,
                )
            assert_dp_fp32(aggregated, name="DPFedAvg.aggregated")
        for k, v in aggregated.items():
            self._global[k] = v.detach().clone().to(torch.float32)
        return aggregated


def prox_stability_statistic(proximal_mu: float, learning_rate: float) -> float:
    """``lr * mu`` — the multiplier governing whether the proximal term contracts or diverges."""
    return float(learning_rate) * float(proximal_mu)


class FedProx(Strategy):
    """FedProx (Li et al. 2020, "Federated Optimization in Heterogeneous Networks",
    https://arxiv.org/abs/1812.06127).

    Server aggregation is IDENTICAL to FedAvg: the num-examples-weighted mean of the client
    models (reuses FedAvgAggregator — no reimplementation). FedProx's entire difference from
    FedAvg is CLIENT-SIDE: each client minimises its local objective plus a proximal penalty

        min_w  F_i(w) + (mu/2) * || w - w_global ||^2

    which keeps the local solution near the round's starting global model (mitigates client
    drift under heterogeneity + partial work). Because that term lives in the client's loss,
    `mu` never touches server aggregation — so ``mu = 0`` makes aggregation bitwise-identical
    to FedAvg. ``mu`` is plumbed to clients via :meth:`get_client_config` -> config[
    "proximal_mu"], read by :meth:`fedlearn.client.local_trainer.LocalTrainer.fit` exactly the
    way DeComFLClient.fit reads config["learning_rate"].
    """

    def __init__(
            self,
            initial_parameters: OrderedDict[str, torch.Tensor],
            evaluate_fn: Optional[Callable] = None,
            min_fit_clients: int = 1,
            clients_per_round: int = None,
            proximal_mu: float = 0.0,
            learning_rate: float = 0.01,
            local_epochs: int = 1,
            allow_unstable_mu: bool = False,
    ):
        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = clients_per_round if clients_per_round is not None else min_fit_clients
        # Client-side hyperparameters shipped via get_client_config (see class docstring).
        self.mu = float(proximal_mu)
        self.learning_rate = float(learning_rate)
        self.local_epochs = int(local_epochs)
        self.aggregator = FedAvgAggregator()
        self._check_prox_stability(allow_unstable_mu)

    def _check_prox_stability(self, allow_unstable: bool) -> None:
        """Reject a (mu, lr) pair for which the proximal term diverges instead of contracting.

        Checked at construction rather than mid-run so a doomed configuration fails before it
        burns a federation. See PROX_STABILITY_LIMIT for the derivation and the measurements.

        The failure this guards is silent and inverted: past the limit the penalty pushes the
        client AWAY from the global model, so a run configured to reduce drift produces far
        more of it and still completes. Nothing in an accuracy curve says "unstable" -- it
        looks like an ordinary bad-hyperparameter run.
        """
        if self.mu <= 0:
            return  # mu=0 is exactly FedAvg; negative mu is rejected below via the statistic
        s = prox_stability_statistic(self.mu, self.learning_rate)
        if s < PROX_STABILITY_WARN:
            return
        detail = (
            f"lr*mu = {s:.3f} at mu={self.mu:g}, lr={self.learning_rate:g}. The proximal term "
            f"contracts toward the global model only while lr*mu < {PROX_STABILITY_LIMIT:g}"
        )
        if s < PROX_STABILITY_LIMIT:
            log.warning(
                "FedProx: %s, so this is stable but near the boundary -- the penalty step is "
                "large and drift-vs-mu is no longer monotone close to the limit.", detail,
            )
            return
        if allow_unstable:
            log.warning(
                "FedProx: %s. Running anyway (allow_unstable_mu=True): the penalty will "
                "AMPLIFY client drift rather than bound it.", detail,
            )
            return
        raise ValueError(
            f"FedProx: {detail}; at or above it the penalty oscillates outward and amplifies "
            f"the drift it exists to bound (measured: lr=0.5, mu=20 gives drift 2.4e4 vs 1.5 "
            f"for plain FedAvg). Lower mu below {PROX_STABILITY_LIMIT / self.learning_rate:g} "
            f"for this lr, or lower lr. Pass allow_unstable_mu=True to override deliberately."
        )

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
            self,
            server_round: int,
            results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None
        # Pure FedAvg aggregation — mu is applied in the client objective, never here.
        return self.aggregator.aggregate(results)

    def get_client_config(self) -> dict:
        """Per-round hyperparameters delivered to clients (proto config is map<string,string>).

        Values are stringified so they can flow through the string-keyed/valued protobuf config
        map unchanged; the client coerces them back (float(config["proximal_mu"])).
        """
        return {
            "proximal_mu": str(self.mu),
            "learning_rate": str(self.learning_rate),
            "local_epochs": str(self.local_epochs),
        }

    def evaluate(
            self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedProx eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


def fedopt_bias_correction(server_round: int, beta1: float, beta2: float) -> float:
    """Kingma & Ba's ``alpha_t`` factor: ``sqrt(1 - b2^(t+1)) / (1 - b1^(t+1))``.

    Flower's ``FedAdam`` scales the server learning rate by this; Reddi et al. 2021's
    Algorithm 2 -- which FedOpt implements -- does not. The factor is NOT a small correction:
    at b1=0.9, b2=0.99 it is 0.74 at round 1, bottoms near 0.47 around round 12, and is still
    only 0.93 at round 200, so it is roughly a 2x difference in effective server step for the
    whole of any realistic run. See FedOpt.bias_correction.
    """
    return float(
        (1.0 - beta2 ** (server_round + 1.0)) ** 0.5 / (1.0 - beta1 ** (server_round + 1.0))
    )


class FedOpt(Strategy):
    """Server-side adaptive federated optimisation — FedAdam / FedYogi
    (Reddi et al. 2021, "Adaptive Federated Optimization", https://arxiv.org/abs/2003.00295).

    Clients do ordinary local SGD (e.g. LocalTrainer with mu=0). The server aggregates the
    returned client MODELS into ``x_bar`` with the usual num-examples-weighted mean
    (FedAvgAggregator), forms a pseudo-gradient, and applies an Adam-style adaptive step while
    persisting the moment state ``(m, v)`` ACROSS rounds.

    Pseudo-gradient (FR-11 spec): ``g_t = w_global(old) - x_bar``. This is ``-Delta_t`` in the
    paper (they define ``Delta_t = x_bar - w_global`` and ASCEND with +Delta); using ``g_t`` and
    DESCENDING is algebraically identical. Per-coordinate update:

        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        FedAdam:  v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
        FedYogi:  v_t = v_{t-1} - (1 - beta2) * sign(v_{t-1} - g_t^2) * g_t^2
        w_global(new) = w_global(old) - eta * m_t / (sqrt(v_t) + tau)

    ``eta`` is the SERVER learning rate; ``tau`` is the adaptivity/degeneracy constant. Moments
    initialise to zero and accumulate, so a round's step depends on the whole history — a later
    round's update differs from an earlier one on the same aggregated input.

    Explicit ``buffer_names`` identify non-parameter state, such as BatchNorm running statistics.
    These retain the weighted client mean and never enter optimizer moments. Adapting a variance
    as a parameter can turn valid positive client variances negative.
    """

    def __init__(
            self,
            initial_parameters: OrderedDict[str, torch.Tensor],
            evaluate_fn: Optional[Callable] = None,
            min_fit_clients: int = 1,
            clients_per_round: int = None,
            server_learning_rate: float = 1.0,
            beta1: float = 0.9,
            beta2: float = 0.99,
            tau: float = 1e-3,
            variant: str = "adam",
            learning_rate: float = 0.01,
            local_epochs: int = 1,
            bias_correction: bool = False,
            buffer_names=(),
    ):
        variant = str(variant).lower()
        if variant not in ("adam", "yogi"):
            raise ValueError(f"FedOpt variant must be 'adam' or 'yogi', got {variant!r}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = clients_per_round if clients_per_round is not None else min_fit_clients
        self.buffer_names = frozenset(buffer_names)
        if not self.buffer_names.issubset(initial_parameters):
            raise ValueError('FedOpt buffer names must be present in the initial state')

        # Server optimiser hyperparameters.
        self.eta = float(server_learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.tau = float(tau)
        self.variant = variant
        # Kingma & Ba bias correction on the SERVER learning rate. Default OFF because this
        # class implements Reddi et al. 2021 Algorithm 2 literally, and that algorithm has no
        # such term. Flower's FedAdam applies it (and its FedYogi does not) -- an asymmetry
        # mirrored here, since it is what makes our FedYogi cross-validate against theirs at
        # float32 epsilon while FedAdam does not.
        #
        # Turn it ON to compare like-for-like against a Flower FedAdam baseline. Leaving it off
        # while quoting a Flower FedAdam number as the referent compares two optimisers running
        # at ~2x different effective server learning rates.
        self.bias_correction = bool(bias_correction)

        # Client-side SGD hyperparameters (FedOpt clients train plainly; proximal_mu=0).
        self.learning_rate = float(learning_rate)
        self.local_epochs = int(local_epochs)

        self.aggregator = FedAvgAggregator()

        # The server owns the authoritative global model; it needs the PREVIOUS value each round
        # to form g_t = old - x_bar. Kept as float32 to match the aggregator's output dtype.
        self._global = OrderedDict(
            (k, v.detach().clone().to(torch.float32)) for k, v in initial_parameters.items()
        )
        # Persistent Adam moments (m, v), lazily allocated on the first aggregate_fit so their
        # shapes/dtypes match the aggregated tensors exactly. None => "no round has run yet".
        self._m: Optional[OrderedDict[str, torch.Tensor]] = None
        self._v: Optional[OrderedDict[str, torch.Tensor]] = None

        log.info(
            "FedOpt initialised: variant=%s eta=%g beta1=%g beta2=%g tau=%g",
            self.variant, self.eta, self.beta1, self.beta2, self.tau,
        )

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
            self,
            server_round: int,
            results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        # x_bar: num-examples-weighted mean of the client models (reuse FedAvg aggregation).
        aggregated = self.aggregator.aggregate(results)

        # Adopt the device the clients trained on. `initial_parameters` may well have been handed
        # to us on CPU while the run itself lives on CUDA/MPS, and `g = old - x_bar` would then mix
        # devices and raise. Migrating the server state ONCE (rather than converting x_bar every
        # round) keeps all subsequent moment arithmetic on-device and costs no per-round transfer.
        # This is idempotent: after the first round the devices already agree and .to() is a no-op.
        agg_device = next((t.device for t in aggregated.values()
                           if isinstance(t, torch.Tensor)), None)
        if agg_device is not None:
            first = next(iter(self._global.values()), None)
            if first is not None and first.device != agg_device:
                self._global = OrderedDict((k, v.to(agg_device)) for k, v in self._global.items())
                if self._m is not None:
                    self._m = OrderedDict((k, v.to(agg_device)) for k, v in self._m.items())
                    self._v = OrderedDict((k, v.to(agg_device)) for k, v in self._v.items())

        if self._m is None:
            self._m = OrderedDict((k, torch.zeros_like(v)) for k, v in self._global.items()
                                  if k not in self.buffer_names)
            self._v = OrderedDict((k, torch.zeros_like(v)) for k, v in self._global.items()
                                  if k not in self.buffer_names)

        # Adam-only, matching Flower's asymmetry (its FedYogi uses raw eta).
        eta = self.eta
        if self.bias_correction and self.variant == "adam":
            eta = self.eta * fedopt_bias_correction(server_round, self.beta1, self.beta2)

        new_global = OrderedDict()
        for key, old in self._global.items():
            x_bar = aggregated[key].to(device=old.device, dtype=old.dtype)  # device too, not just dtype
            if key in self.buffer_names:
                new_global[key] = x_bar.clone()
                continue
            g = old - x_bar                                    # pseudo-gradient (== -Delta_t)

            m = self.beta1 * self._m[key] + (1.0 - self.beta1) * g
            g2 = g * g
            if self.variant == "adam":
                v = self.beta2 * self._v[key] + (1.0 - self.beta2) * g2
            else:  # yogi
                v = self._v[key] - (1.0 - self.beta2) * torch.sign(self._v[key] - g2) * g2

            new = old - eta * m / (torch.sqrt(torch.clamp(v, min=0.0)) + self.tau)

            self._m[key] = m
            self._v[key] = v
            new_global[key] = new

        self._global = new_global
        # Return a copy so a downstream mutation of the served model can't corrupt server state.
        return OrderedDict((k, v.clone()) for k, v in new_global.items())

    def get_client_config(self) -> dict:
        """Client-side SGD hyperparameters (proto config is map<string,string>)."""
        return {
            "learning_rate": str(self.learning_rate),
            "local_epochs": str(self.local_epochs),
            "proximal_mu": "0.0",
        }

    def evaluate(
            self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedOpt eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics

