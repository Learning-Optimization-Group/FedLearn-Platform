"""Federated model watermarking, Tardos traitor tracing, and regulatory compliance cards.

Compliance audit cards load strictly with Python standard-library primitives; NumPy-backed
watermarking and traitor-tracing components load lazily when accessed.
"""
from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple

from fedlearn.watermarking.compliance_card import (
    GENESIS_PREV_SHA256,
    GENESIS_TRANSCRIPT_SHA256,
    HARDWARE_TEE_ENCLAVE_TYPES,
    VALID_DP_ACCOUNTANTS,
    VALID_DP_ADJACENCIES,
    VALID_TEE_ENCLAVE_TYPES,
    ComplianceAuditCard,
    DPLedgerEntry,
    TEEAttestation,
    UnlearningEvent,
    WatermarkAttestation,
    compute_transcript_entry_sha256,
    evaluate_regulatory_checks,
    seal_compliance_card,
    verify_card_chain,
    verify_transcript_chain,
)

_LAZY_EXPORTS: Dict[str, Tuple[str, str | None]] = {
    "FedWatermarkRegistry": (".fedipr", "FedWatermarkRegistry"),
    "OwnershipReport": (".fedipr", "OwnershipReport"),
    "ProvenanceReceipt": (".fedipr", "ProvenanceReceipt"),
    "TardosCodebook": (".traitor_trace", "TardosCodebook"),
    "TraitorAttribution": (".traitor_trace", "TraitorAttribution"),
    "fedipr": (".fedipr", None),
    "traitor_trace": (".traitor_trace", None),
}

__all__ = [
    "ComplianceAuditCard",
    "DPLedgerEntry",
    "FedWatermarkRegistry",
    "GENESIS_PREV_SHA256",
    "GENESIS_TRANSCRIPT_SHA256",
    "HARDWARE_TEE_ENCLAVE_TYPES",
    "OwnershipReport",
    "ProvenanceReceipt",
    "TEEAttestation",
    "TardosCodebook",
    "TraitorAttribution",
    "UnlearningEvent",
    "VALID_DP_ACCOUNTANTS",
    "VALID_DP_ADJACENCIES",
    "VALID_TEE_ENCLAVE_TYPES",
    "WatermarkAttestation",
    "compute_transcript_entry_sha256",
    "evaluate_regulatory_checks",
    "seal_compliance_card",
    "verify_card_chain",
    "verify_transcript_chain",
]


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = _LAZY_EXPORTS[name]
    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr) if attr is not None else mod
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
