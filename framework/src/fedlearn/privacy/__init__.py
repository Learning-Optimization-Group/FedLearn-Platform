"""Differential-privacy primitives for the FedLearn framework.

Currently exposes the RDP accountant for the Sampled Gaussian Mechanism
(Mironov-Talwar-Zhang 2019). Pure Python (stdlib + numpy); no opacus /
tensorflow-privacy runtime dependency.
"""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "DPAdaptiveClipping": ".adaptive_clipping",
    "DEFAULT_ORDERS": ".dp_accountant",
    "RDPAccountant": ".dp_accountant",
    "compute_rdp": ".dp_accountant",
    "get_epsilon": ".dp_accountant",
    "required_noise_multiplier": ".dp_accountant",
    "gdp_delta": ".gdp_accountant",
    "gdp_epsilon": ".gdp_accountant",
    "gdp_required_noise_multiplier": ".gdp_accountant",
    "SubspaceProjector": ".subspace",
    "build_orthonormal_basis": ".subspace",
    "subspace_dp_aggregate": ".subspace_dp",
}

__all__ = [
    "DEFAULT_ORDERS",
    "DPAdaptiveClipping",
    "RDPAccountant",
    "SubspaceProjector",
    "build_orthonormal_basis",
    "compute_rdp",
    "get_epsilon",
    "gdp_delta",
    "gdp_epsilon",
    "gdp_required_noise_multiplier",
    "required_noise_multiplier",
    "subspace_dp_aggregate",
]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORTS[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
