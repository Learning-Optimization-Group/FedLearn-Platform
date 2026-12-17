"""Automated schema harmonization, PII pre-screening, and non-IID readiness diagnostics."""
from fedlearn.readiness.noniid_diagnostics import (
    LocalReadinessReport,
    PreflightVerdict,
    ServerReadinessGate,
    jensen_shannon_divergence,
    profile_local_dataset,
)
from fedlearn.readiness.schema_harmonizer import (
    FeatureSpec,
    HarmonizationRule,
    SchemaContract,
    harmonize_columns,
    scan_pii_headers_and_samples,
)

__all__ = [
    "FeatureSpec",
    "HarmonizationRule",
    "LocalReadinessReport",
    "PreflightVerdict",
    "SchemaContract",
    "ServerReadinessGate",
    "harmonize_columns",
    "jensen_shannon_divergence",
    "profile_local_dataset",
    "scan_pii_headers_and_samples",
]
