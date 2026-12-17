"""Chaos fault-injection engine and hardware micro-benchmarking utilities."""
from .fault_injector import (
    ChaosEngine,
    FaultKind,
    FaultRule,
    MetricEvent,
    StructuredMetricSink,
    VALID_FAULT_KINDS,
)
from .hardware_bench import (
    measure_import_latency_ms,
    profile_device_step,
    summarize_hardware_matrix,
)

__all__ = [
    "ChaosEngine",
    "FaultKind",
    "FaultRule",
    "MetricEvent",
    "StructuredMetricSink",
    "VALID_FAULT_KINDS",
    "measure_import_latency_ms",
    "profile_device_step",
    "summarize_hardware_matrix",
]
