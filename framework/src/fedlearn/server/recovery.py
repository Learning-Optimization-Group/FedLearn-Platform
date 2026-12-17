"""State adapters and CPU-staged checkpoint recovery for synchronous/robust/LoRA FL strategies."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import random

import numpy as np
import torch

from .composed_strategy import ComposedStrategy
from .robust_aggregation import RobustAggregator
from .strategy import FedAvg, FedLoRA, FedOpt, FedProx

_SUPPORTED_DEVICES = ("cpu", "cuda", "mps")
_SUPPORTED_TYPES = (FedAvg, FedProx, FedOpt, RobustAggregator, ComposedStrategy, FedLoRA)
_SUPPORTED_NAMES = tuple(cls.__name__ for cls in _SUPPORTED_TYPES)


@dataclass
class RoundSnapshot:
    completed_round: int
    total_rounds: int
    parameters: OrderedDict
    strategy_type: str
    strategy_config: dict
    strategy_tensors: dict
    history: list
    partition_to_client: dict
    torch_rng_state: torch.Tensor
    python_rng_state: tuple
    numpy_rng_state: tuple


def _clone(values) -> OrderedDict:
    """Stage tensors onto CPU as contiguous float32/native clones."""
    return OrderedDict(
        (key, value.detach().cpu().contiguous().clone())
        for key, value in values.items()
    )


def _target_device(values) -> torch.device:
    for value in values.values():
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


def _move_dict(values, device: torch.device) -> OrderedDict:
    return OrderedDict(
        (key, value.detach().to(device).contiguous().clone())
        for key, value in values.items()
    )


def _validate_parameters(values) -> None:
    if not isinstance(values, dict) or not values:
        raise ValueError("checkpoint model and optimizer state must contain finite float32 tensors")
    for key, value in values.items():
        if (not isinstance(key, str) or not key or not isinstance(value, torch.Tensor)
                or value.device.type not in _SUPPORTED_DEVICES
                or value.dtype != torch.float32):
            raise ValueError("checkpoint model and optimizer state must contain finite float32 tensors")
        cpu_val = value.detach().cpu()
        if not bool(torch.isfinite(cpu_val).all()):
            raise ValueError("checkpoint model and optimizer state must contain finite float32 tensors")


def _validate_rng_group(values) -> None:
    if not isinstance(values, dict):
        raise ValueError("checkpoint RNG state group is invalid")
    for key, value in values.items():
        if (not isinstance(key, str) or not key or not isinstance(value, torch.Tensor)
                or value.dtype != torch.uint8 or value.ndim != 1):
            raise ValueError("checkpoint RNG generator state must be a 1D uint8 tensor")
        torch.Generator().set_state(value.detach().cpu())


def _initial_params_digest(initial_parameters) -> str:
    digest = hashlib.sha256()
    for name, value in initial_parameters.items():
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _configuration(strategy) -> dict:
    if type(strategy) not in _SUPPORTED_TYPES:
        raise ValueError(f"unsupported checkpoint strategy: {type(strategy).__name__}")
    _validate_parameters(strategy.initial_parameters)

    layout = [[name, list(value.shape)] for name, value in strategy.initial_parameters.items()]
    result: dict = {
        "min_fit_clients": strategy.min_fit_clients,
        "clients_per_round": strategy.clients_per_round,
        "parameter_layout": layout,
        "initial_parameters_sha256": _initial_params_digest(strategy.initial_parameters),
    }

    if type(strategy) is FedProx:
        for name in ("mu", "learning_rate", "local_epochs"):
            result[name] = getattr(strategy, name)
    elif type(strategy) is FedOpt:
        for name in ("eta", "beta1", "beta2", "tau", "variant", "bias_correction",
                     "learning_rate", "local_epochs"):
            result[name] = getattr(strategy, name)
        result["buffer_names"] = sorted(strategy.buffer_names)
    elif type(strategy) is RobustAggregator:
        for name in ("method", "trim_ratio", "clip_norm", "byzantine_fraction",
                     "centered_clip_tau", "centered_clip_iterations", "multi_krum_m"):
            result[name] = getattr(strategy, name)
    elif type(strategy) is ComposedStrategy:
        for name in ("rule", "clip_norm", "z", "ks_reference_std", "ks_alpha",
                     "subspace_dim", "subspace_seed", "adjacency", "public_cohort",
                     "fixed_denominator", "strict_dp_ledger"):
            result[name] = getattr(strategy, name)
        result["rule_params"] = json.loads(json.dumps(strategy.rule_params, sort_keys=True, allow_nan=False))
        result["norm_band"] = list(strategy.norm_band) if strategy.norm_band is not None else None
        if strategy._fedopt is not None:
            result["optimizer"] = strategy._fedopt.variant
            result["optimizer_lr"] = strategy._fedopt.eta
            result["buffer_names"] = sorted(strategy._fedopt.buffer_names)
        else:
            result["optimizer"] = "none"
            result["optimizer_lr"] = None
            result["buffer_names"] = []
    elif type(strategy) is FedLoRA:
        for name in ("aggregation", "subspace_dim", "subspace_seed", "dp_enabled",
                     "dp_clip_norm", "dp_noise_multiplier", "dp_target_epsilon",
                     "dp_delta", "dp_num_clients", "dp_rounds", "dp_adjacency",
                     "dp_accountant"):
            result[name] = getattr(strategy, name)
        result["frozen_a_keys"] = list(strategy._frozen_a.keys())

    return result


def validate_checkpoint_strategy(strategy) -> None:
    """Validate that ``strategy`` and its device placement qualify for checkpoint recovery."""
    _configuration(strategy)


def _tuple_tree(value):
    return tuple(_tuple_tree(item) for item in value) if isinstance(value, (list, tuple)) else value


def _expected_groups(snapshot: RoundSnapshot) -> set[str]:
    stype = snapshot.strategy_type
    if stype in ("FedAvg", "FedProx"):
        return set()
    if stype == "FedOpt":
        return {"_global", "_m", "_v"}
    if stype == "RobustAggregator":
        return {"_global"}
    if stype == "ComposedStrategy":
        groups = {"_global", "_rng"}
        if snapshot.strategy_config.get("optimizer", "none") != "none":
            groups.add("_fedopt_global")
            if "_fedopt_m" in snapshot.strategy_tensors or "_fedopt_v" in snapshot.strategy_tensors:
                groups.update({"_fedopt_m", "_fedopt_v"})
        return groups
    if stype == "FedLoRA":
        groups = {"_global"}
        if snapshot.strategy_config.get("frozen_a_keys"):
            groups.add("_frozen_a")
        if snapshot.strategy_config.get("dp_enabled"):
            groups.add("_rng")
        return groups
    raise ValueError("unsupported checkpoint strategy")


def validate_snapshot(snapshot: RoundSnapshot) -> None:
    if (type(snapshot.completed_round) is not int or type(snapshot.total_rounds) is not int
            or not 1 <= snapshot.completed_round <= snapshot.total_rounds <= 999_999_999_999):
        raise ValueError("checkpoint round bounds are invalid")
    _validate_parameters(snapshot.parameters)
    if snapshot.strategy_type not in _SUPPORTED_NAMES:
        raise ValueError("unsupported checkpoint strategy")
    if not isinstance(snapshot.strategy_config, dict):
        raise ValueError("checkpoint strategy configuration is invalid")

    expected_groups = _expected_groups(snapshot)
    if set(snapshot.strategy_tensors) != expected_groups:
        raise ValueError("checkpoint strategy state is incomplete")

    for group, values in snapshot.strategy_tensors.items():
        if group == "_rng":
            _validate_rng_group(values)
        else:
            _validate_parameters(values)

    layout = [[name, list(value.shape)] for name, value in snapshot.parameters.items()]
    if layout != snapshot.strategy_config.get("parameter_layout"):
        raise ValueError("checkpoint model layout differs from the original strategy")

    buf_names = snapshot.strategy_config.get("buffer_names", [])
    for group, values in snapshot.strategy_tensors.items():
        if group == "_rng":
            continue
        if group == "_frozen_a":
            frozen_keys = set(snapshot.strategy_config.get("frozen_a_keys", []))
            expected = [entry for entry in layout if entry[0] in frozen_keys]
        elif group in ("_m", "_v", "_fedopt_m", "_fedopt_v"):
            expected = [entry for entry in layout if entry[0] not in buf_names]
        else:
            expected = layout
        if [[name, list(value.shape)] for name, value in values.items()] != expected:
            raise ValueError("checkpoint optimizer layout differs from the original strategy")

    if snapshot.strategy_type == "FedOpt" and any(
            not torch.equal(snapshot.parameters[key].cpu(), snapshot.strategy_tensors["_global"][key].cpu())
            for key in snapshot.parameters):
        raise ValueError("checkpoint optimizer global state differs from the completed model")

    rounds = []
    for entry in snapshot.history:
        if (not isinstance(entry, (list, tuple)) or len(entry) != 2 or type(entry[0]) is not int
                or not 1 <= entry[0] <= snapshot.completed_round
                or (entry[1] is not None and not isinstance(entry[1], dict))):
            raise ValueError("checkpoint history is invalid")
        rounds.append(entry[0])
    if rounds != sorted(set(rounds)):
        raise ValueError("checkpoint history rounds must be unique and ordered")
    if len(rounds) != snapshot.completed_round or any(number != index for index, number in enumerate(rounds, 1)):
        raise ValueError("checkpoint history must cover every completed round")
    if (not isinstance(snapshot.partition_to_client, dict)
            or any(type(key) is not int or key < 0 or not isinstance(value, str) or not value
                   for key, value in snapshot.partition_to_client.items())
            or len(set(snapshot.partition_to_client.values())) != len(snapshot.partition_to_client)):
        raise ValueError("checkpoint identity bindings are invalid")
    if (not isinstance(snapshot.torch_rng_state, torch.Tensor)
            or snapshot.torch_rng_state.dtype != torch.uint8
            or snapshot.torch_rng_state.ndim != 1):
        raise ValueError("checkpoint random state is invalid")
    try:
        torch.Generator().set_state(snapshot.torch_rng_state.detach().cpu())
        random.Random().setstate(_tuple_tree(snapshot.python_rng_state))
        np.random.RandomState().set_state(snapshot.numpy_rng_state)
        json.dumps([snapshot.strategy_config, snapshot.history], allow_nan=False)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("checkpoint metadata or random state is invalid") from error


def capture_round(
    strategy,
    *,
    completed_round: int,
    total_rounds: int,
    parameters: OrderedDict,
    history: list,
    partition_to_client=None,
) -> RoundSnapshot:
    """Copy one evaluated boundary, staging GPU/MPS tensors cleanly onto CPU."""
    config = _configuration(strategy)
    _validate_parameters(parameters)
    if set(parameters) != set(strategy.initial_parameters):
        raise ValueError("checkpoint model layout differs from the original strategy")
    # Protobuf map iteration is unordered; snapshot names in canonical layout order.
    ordered_params = OrderedDict((name, parameters[name]) for name in strategy.initial_parameters)

    groups: dict = {}
    if type(strategy) is FedOpt:
        groups = {name: _clone(getattr(strategy, name)) for name in ("_global", "_m", "_v")}
    elif type(strategy) is RobustAggregator:
        groups = {"_global": _clone(strategy._global)}
    elif type(strategy) is ComposedStrategy:
        groups = {
            "_global": _clone(strategy._global),
            "_rng": OrderedDict([("generator", strategy._generator.get_state().detach().cpu().clone())]),
        }
        if strategy._fedopt is not None:
            groups["_fedopt_global"] = _clone(strategy._fedopt._global)
            if strategy._fedopt._m is not None and strategy._fedopt._v is not None:
                groups["_fedopt_m"] = _clone(strategy._fedopt._m)
                groups["_fedopt_v"] = _clone(strategy._fedopt._v)
    elif type(strategy) is FedLoRA:
        groups = {"_global": _clone(strategy._global)}
        if strategy._frozen_a:
            groups["_frozen_a"] = _clone(strategy._frozen_a)
        if strategy._dp_generator is not None:
            groups["_rng"] = OrderedDict([("dp_generator", strategy._dp_generator.get_state().detach().cpu().clone())])

    snapshot = RoundSnapshot(
        completed_round,
        total_rounds,
        _clone(ordered_params),
        type(strategy).__name__,
        config,
        groups,
        json.loads(json.dumps(history, allow_nan=False)),
        dict(partition_to_client or {}),
        torch.get_rng_state().detach().cpu().clone(),
        random.getstate(),
        np.random.get_state(),
    )
    snapshot.history = [(number, metrics) for number, metrics in snapshot.history]
    validate_snapshot(snapshot)
    return snapshot


def restore_strategy(strategy, snapshot: RoundSnapshot) -> None:
    """Validate target compatibility before restoring mutable strategy and RNG state."""
    validate_snapshot(snapshot)
    if snapshot.strategy_type != type(strategy).__name__ or snapshot.strategy_config != _configuration(strategy):
        raise ValueError("checkpoint strategy configuration does not match the target")
    expected = strategy.initial_parameters
    if list(snapshot.parameters) != list(expected):
        raise ValueError("checkpoint model layout does not match the target")

    target_device = _target_device(expected)
    buf_names = set(getattr(strategy, "buffer_names", ()))
    if type(strategy) is ComposedStrategy and strategy._fedopt is not None:
        buf_names = set(strategy._fedopt.buffer_names)
    frozen_a_keys = set(getattr(strategy, "_frozen_a", {}))

    for group, values in {"parameters": snapshot.parameters, **snapshot.strategy_tensors}.items():
        if group == "_rng":
            continue
        if group == "_frozen_a":
            names = [key for key in expected if key in frozen_a_keys]
        elif group in ("_m", "_v", "_fedopt_m", "_fedopt_v"):
            names = [key for key in expected if key not in buf_names]
        else:
            names = list(expected)
        if list(values) != names or any(values[key].shape != expected[key].shape for key in names):
            raise ValueError("checkpoint optimizer/model layout does not match the target")

    if type(strategy) is FedOpt:
        for name in ("_global", "_m", "_v"):
            setattr(strategy, name, _move_dict(snapshot.strategy_tensors[name], target_device))
    elif type(strategy) is RobustAggregator:
        strategy._global = _move_dict(snapshot.strategy_tensors["_global"], target_device)
        strategy.last_round_failed = False
        strategy.last_round_message = None
    elif type(strategy) is ComposedStrategy:
        # ComposedStrategy maintains _global on CPU float32 for deterministic noise calibration.
        strategy._global = _move_dict(snapshot.strategy_tensors["_global"], _target_device(strategy._global))
        strategy._generator.set_state(snapshot.strategy_tensors["_rng"]["generator"].detach().cpu().clone())
        if strategy._fedopt is not None:
            fedopt_dev = _target_device(strategy._fedopt._global)
            strategy._fedopt._global = _move_dict(snapshot.strategy_tensors["_fedopt_global"], fedopt_dev)
            if "_fedopt_m" in snapshot.strategy_tensors:
                strategy._fedopt._m = _move_dict(snapshot.strategy_tensors["_fedopt_m"], fedopt_dev)
                strategy._fedopt._v = _move_dict(snapshot.strategy_tensors["_fedopt_v"], fedopt_dev)
            else:
                strategy._fedopt._m = None
                strategy._fedopt._v = None
    elif type(strategy) is FedLoRA:
        strategy._global = _move_dict(snapshot.strategy_tensors["_global"], _target_device(strategy._global))
        if "_frozen_a" in snapshot.strategy_tensors:
            strategy._frozen_a = _move_dict(snapshot.strategy_tensors["_frozen_a"], target_device)
        if "_rng" in snapshot.strategy_tensors and strategy._dp_generator is not None:
            strategy._dp_generator.set_state(snapshot.strategy_tensors["_rng"]["dp_generator"].detach().cpu().clone())

    torch.set_rng_state(snapshot.torch_rng_state.detach().cpu())
    random.setstate(_tuple_tree(snapshot.python_rng_state))
    np.random.set_state(snapshot.numpy_rng_state)
