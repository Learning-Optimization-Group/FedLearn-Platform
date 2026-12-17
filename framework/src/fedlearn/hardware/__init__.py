"""Hardware-native device probing, runtime tuning, precision, and memory guards."""
from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str | None]] = {
    "device_profiler": (".device_profiler", None),
    "accelerator": (".accelerator", None),
    "precision": (".precision", None),
    "memory_guard_mod": (".memory_guard", None),
    "tigris_tuner": (".tigris_tuner", None),
    "HardwareProfile": (".device_profiler", "HardwareProfile"),
    "TelemetrySampler": (".device_profiler", "TelemetrySampler"),
    "detect_hardware": (".device_profiler", "detect_hardware"),
    "DataLoaderKwargs": (".accelerator", "DataLoaderKwargs"),
    "RuntimePlan": (".accelerator", "RuntimePlan"),
    "SyncStageTimer": (".accelerator", "SyncStageTimer"),
    "plan_runtime": (".accelerator", "plan_runtime"),
    "configure_runtime": (".accelerator", "configure_runtime"),
    "dataloader_kwargs": (".accelerator", "dataloader_kwargs"),
    "PrecisionPolicy": (".precision", "PrecisionPolicy"),
    "build_precision_policy": (".precision", "build_precision_policy"),
    "autocast_context": (".precision", "autocast_context"),
    "make_grad_scaler": (".precision", "make_grad_scaler"),
    "assert_dp_fp32": (".precision", "assert_dp_fp32"),
    "maybe_compile": (".precision", "maybe_compile"),
    "MemorySnapshot": (".memory_guard", "MemorySnapshot"),
    "MemoryGuard": (".memory_guard", "MemoryGuard"),
    "memory_snapshot": (".memory_guard", "memory_snapshot"),
    "memory_guard": (".memory_guard", "memory_guard"),
    "memory_guard_scope": (".memory_guard", "memory_guard"),
    "maybe_empty_cache": (".memory_guard", "maybe_empty_cache"),
    "ConcurrencyKnee": (".tigris_tuner", "ConcurrencyKnee"),
    "TigrisJobRecommendation": (".tigris_tuner", "TigrisJobRecommendation"),
    "probe_concurrency_knee": (".tigris_tuner", "probe_concurrency_knee"),
    "build_gh200_mps_env": (".tigris_tuner", "build_gh200_mps_env"),
    "recommend_tigris_job": (".tigris_tuner", "recommend_tigris_job"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = _EXPORTS[name]
    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr) if attr is not None else mod
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
