"""Federated model watermarking, Tardos traitor tracing, and regulatory compliance cards.

Pure Python + NumPy implementation using only standard-library and NumPy primitives.
"""

from fedlearn.watermarking.compliance_card import (
    GENESIS_PREV_SHA256,
    VALID_DP_ACCOUNTANTS,
    VALID_DP_ADJACENCIES,
    ComplianceAuditCard,
    DPLedgerEntry,
    UnlearningEvent,
    WatermarkAttestation,
    evaluate_regulatory_checks,
    seal_compliance_card,
    verify_card_chain,
)
from fedlearn.watermarking.fedipr import (
    FedWatermarkRegistry,
    OwnershipReport,
    ProvenanceReceipt,
)
from fedlearn.watermarking.traitor_trace import (
    TardosCodebook,
    TraitorAttribution,
)

__all__ = [
    "ComplianceAuditCard",
    "DPLedgerEntry",
    "FedWatermarkRegistry",
    "GENESIS_PREV_SHA256",
    "OwnershipReport",
    "ProvenanceReceipt",
    "TardosCodebook",
    "TraitorAttribution",
    "UnlearningEvent",
    "VALID_DP_ACCOUNTANTS",
    "VALID_DP_ADJACENCIES",
    "WatermarkAttestation",
    "evaluate_regulatory_checks",
    "seal_compliance_card",
    "verify_card_chain",
]
