"""Differential-privacy primitives for the FedLearn framework.

Currently exposes the RDP accountant for the Sampled Gaussian Mechanism
(Mironov-Talwar-Zhang 2019). Pure Python (stdlib + numpy); no opacus /
tensorflow-privacy runtime dependency.
"""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "DPAdaptiveClipping": ".adaptive_clipping",
    "canary_audit": ".audit",
    "DEFAULT_ORDERS": ".dp_accountant",
    "RDPAccountant": ".dp_accountant",
    "compute_rdp": ".dp_accountant",
    "get_epsilon": ".dp_accountant",
    "required_noise_multiplier": ".dp_accountant",
    "ADJACENCY_SENSITIVITY_FACTOR": ".dp_mechanism",
    "dp_aggregate": ".dp_mechanism",
    "dp_robust_aggregate": ".dp_mechanism",
    "replace_one_sensitivity": ".dp_mechanism",
    "gdp_delta": ".gdp_accountant",
    "gdp_epsilon": ".gdp_accountant",
    "gdp_required_noise_multiplier": ".gdp_accountant",
    "privatize": ".local_dp",
    "plan_central_dp": ".planner",
    "FalsificationResult": ".sensitivity",
    "GLOBAL_SENSITIVITY_REGISTRY": ".sensitivity",
    "SensitivityClaim": ".sensitivity",
    "SensitivityRegistry": ".sensitivity",
    "find_sensitivity_witness": ".sensitivity",
    "SubspaceProjector": ".subspace",
    "build_orthonormal_basis": ".subspace",
    "subspace_dp_aggregate": ".subspace_dp",
}

# Lazy bindings for M3 privacy extensions integrated across submodules.
_EXTENSION_EXPORTS = {
    "sample_gaussian_noise": ".dp_mechanism",
    "AdaptivePrivacyOdometer": ".adaptive_filter",
    "COMPACT_FILTER_ORDERS": ".adaptive_filter",
    "MartingalePrivacyFilter": ".adaptive_filter",
    "PrivacyBudgetExhausted": ".adaptive_filter",
    "PrivacyFilterConfig": ".adaptive_filter",
    "PrivacyLedgerEntry": ".adaptive_filter",
    "RoundPrivacyCharge": ".adaptive_filter",
    "BoundaryWitnessGenerator": ".audit",
    "GradientInversionDiagnostic": ".audit",
    "OneRunFDPAuditResult": ".audit",
    "audit_power": ".audit",
    "empirical_tradeoff_curve": ".audit",
    "norm_cdf": ".audit",
    "norm_ppf": ".audit",
    "one_run_fdp_audit": ".audit",
    "required_audit_samples": ".audit",
    "BLTMechanism": ".bandmf",
    "BandMFFactorization": ".bandmf",
    "BandMFNoiseCorrelator": ".bandmf",
    "build_banded_toeplitz": ".bandmf",
    "build_workload_matrix": ".bandmf",
    "calibrate_blt_parameters": ".bandmf",
    "factorize_banded_toeplitz": ".bandmf",
    "DPARCConfig": ".dp_arc",
    "DPAdaptiveRobustClipper": ".dp_arc",
    "DiscretizedPLD": ".pld_accountant",
    "GaussianPLD": ".pld_accountant",
    "PLDAccountant": ".pld_accountant",
    "SubsampledGaussianPLD": ".pld_accountant",
    "calibrate_noise_multiplier": ".pld_accountant",
    "cross_validate_accountants": ".pld_accountant",
    "cross_validate_rdp_vs_pld": ".dp_accountant",
    "cross_validate_gdp_vs_pld": ".gdp_accountant",
    "pld_delta": ".pld_accountant",
    "pld_epsilon": ".pld_accountant",
    "pld_required_noise_multiplier": ".pld_accountant",
    "dp_brem_add_remove_sensitivity": ".sensitivity",
    "dp_brem_momentum_bound": ".sensitivity",
    "dp_brem_replace_one_sensitivity": ".sensitivity",
    "fixed_denominator_add_remove_sensitivity": ".sensitivity",
    "replace_one_sensitivity_bound": ".sensitivity",
}

__all__ = [
    "ADJACENCY_SENSITIVITY_FACTOR",
    "DEFAULT_ORDERS",
    "DPAdaptiveClipping",
    "FalsificationResult",
    "GLOBAL_SENSITIVITY_REGISTRY",
    "RDPAccountant",
    "SensitivityClaim",
    "SensitivityRegistry",
    "SubspaceProjector",
    "build_orthonormal_basis",
    "canary_audit",
    "compute_rdp",
    "dp_aggregate",
    "dp_robust_aggregate",
    "find_sensitivity_witness",
    "get_epsilon",
    "gdp_delta",
    "gdp_epsilon",
    "gdp_required_noise_multiplier",
    "plan_central_dp",
    "privatize",
    "replace_one_sensitivity",
    "required_noise_multiplier",
    "subspace_dp_aggregate",
    *_EXTENSION_EXPORTS.keys(),
]


def __getattr__(name: str):
    mod_rel = _EXPORTS.get(name) or _EXTENSION_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(mod_rel, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
