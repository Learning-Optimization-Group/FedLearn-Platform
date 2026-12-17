"""Tamper-evident regulatory compliance audit cards (EU AI Act & HIPAA).

Models structured audit evidence aligned with:
  * EU AI Act Art. 11 (technical documentation), Art. 12 (record-keeping), and
    Art. 50 (AI output/provenance watermark transparency).
  * HIPAA 45 CFR §164.312(b) (audit controls) and §164.514(b) (PHI de-identification).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "ComplianceAuditCard",
    "DPLedgerEntry",
    "GENESIS_PREV_SHA256",
    "UnlearningEvent",
    "WatermarkAttestation",
    "evaluate_regulatory_checks",
    "seal_compliance_card",
    "verify_card_chain",
]

GENESIS_PREV_SHA256 = "0" * 64


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_scalar(obj: Any) -> Any:
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _coerce_hmac_key(hmac_key: Union[bytes, str]) -> bytes:
    key = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
    if not key:
        raise ValueError("hmac_key must be non-empty when provided")
    return key


@dataclass(frozen=True)
class DPLedgerEntry:
    """Differential-privacy accounting snapshot recorded for a training round."""

    round_index: int
    epsilon: float
    delta: float
    mechanism: str
    noise_multiplier: float = 0.0
    clip_norm: float = 0.0
    cohort_size: int = 0
    accountant: str = "rdp"
    adjacency: str = "add_remove"
    cumulative_epsilon: Optional[float] = None


@dataclass(frozen=True)
class WatermarkAttestation:
    """Ownership and provenance watermark attestation attached to an audit card."""

    verified: bool
    bit_detection_rate: float
    p_value: float
    model_sha256: str
    trigger_accuracy: Optional[float] = None
    trigger_p_value: Optional[float] = None
    receipt_hmac_hex: Optional[str] = None
    scheme: str = "fedipr-tramark-fedtracker"


@dataclass(frozen=True)
class UnlearningEvent:
    """Audit record for a federated client unlearning / right-to-erasure operation."""

    event_id: str
    target_client_id: str
    round_index: int
    method: str
    verified: bool = True
    pre_model_sha256: str = ""
    post_model_sha256: str = ""
    timestamp_utc: str = ""


@dataclass
class ComplianceAuditCard:
    """Hash-chained compliance audit card capturing EU AI Act and HIPAA evidence."""

    card_id: str
    run_id: str
    round_index: int
    model_sha256: str
    model_name: str = ""
    model_version: str = "1.0"
    intended_purpose: str = ""
    technical_doc_uri: str = ""
    created_at_utc: str = field(default_factory=_utc_now_iso)
    operator_id: str = ""
    audit_controls_enabled: bool = True
    phi_deidentified: bool = False
    deidentification_method: str = ""
    max_epsilon_budget: Optional[float] = None
    max_delta_budget: Optional[float] = None
    dp_ledger: List[DPLedgerEntry] = field(default_factory=list)
    watermark_attestation: Optional[WatermarkAttestation] = None
    unlearning_events: List[UnlearningEvent] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    prev_card_sha256: str = GENESIS_PREV_SHA256
    card_sha256: str = ""
    hmac_hex: str = ""


def _canonical_card_bytes(card: ComplianceAuditCard) -> bytes:
    payload = asdict(card)
    payload.pop("card_sha256", None)
    payload.pop("hmac_hex", None)
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_scalar
    ).encode("utf-8")


def seal_compliance_card(
    card: ComplianceAuditCard, *, hmac_key: Optional[Union[bytes, str]] = None
) -> ComplianceAuditCard:
    """Seal ``card`` with canonical JSON SHA-256 and optional HMAC-SHA256."""
    key_bytes = _coerce_hmac_key(hmac_key) if hmac_key is not None else None
    payload = _canonical_card_bytes(card)
    card.card_sha256 = hashlib.sha256(payload).hexdigest()
    card.hmac_hex = (
        hmac.new(key_bytes, payload, hashlib.sha256).hexdigest() if key_bytes is not None else ""
    )
    return card


def verify_card_chain(
    cards: Sequence[ComplianceAuditCard], *, hmac_key: Optional[Union[bytes, str]] = None
) -> Tuple[bool, List[str]]:
    """Verify hash-chain integrity and optional HMAC tags across ordered audit cards."""
    if not cards:
        return False, ["card chain is empty"]
    key_bytes = _coerce_hmac_key(hmac_key) if hmac_key is not None else None
    errors: List[str] = []

    for idx, card in enumerate(cards):
        if idx == 0:
            if card.prev_card_sha256 not in (GENESIS_PREV_SHA256, ""):
                errors.append("card[0] prev_card_sha256 must be genesis sentinel")
        else:
            prev = cards[idx - 1]
            if not prev.card_sha256 or not hmac.compare_digest(
                card.prev_card_sha256, prev.card_sha256
            ):
                errors.append(f"card[{idx}] prev_card_sha256 does not match card[{idx - 1}]")
            if card.round_index < prev.round_index:
                errors.append(
                    f"card[{idx}] round_index regressed ({card.round_index} < {prev.round_index})"
                )

        try:
            payload = _canonical_card_bytes(card)
        except (TypeError, ValueError) as exc:
            errors.append(f"card[{idx}] invalid canonical payload: {exc}")
            continue

        expected_sha = hashlib.sha256(payload).hexdigest()
        if not card.card_sha256 or not hmac.compare_digest(card.card_sha256, expected_sha):
            errors.append(f"card[{idx}] card_sha256 mismatch")

        if key_bytes is not None:
            expected_mac = hmac.new(key_bytes, payload, hashlib.sha256).hexdigest()
            if not card.hmac_hex or not hmac.compare_digest(card.hmac_hex, expected_mac):
                errors.append(f"card[{idx}] hmac_hex verification failed")

    return len(errors) == 0, errors


def _seal_intact(card: ComplianceAuditCard) -> bool:
    if not card.card_sha256:
        return False
    try:
        expected = hashlib.sha256(_canonical_card_bytes(card)).hexdigest()
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(card.card_sha256, expected)


def evaluate_regulatory_checks(
    card: ComplianceAuditCard,
    *,
    require_dp: bool = False,
    require_watermark: bool = False,
) -> Dict[str, bool]:
    """Evaluate EU AI Act (Art. 11/12/50) and HIPAA (§164.312(b)/§164.514(b)) checks."""
    seal_ok = _seal_intact(card)
    art11_ok = (
        bool(card.model_sha256.strip())
        and bool(card.model_name.strip())
        and bool(card.intended_purpose.strip() or card.technical_doc_uri.strip())
    )
    art12_ok = (
        bool(card.card_id.strip())
        and bool(card.run_id.strip())
        and card.round_index >= 0
        and bool(card.created_at_utc.strip())
        and seal_ok
    )

    if card.watermark_attestation is not None:
        att = card.watermark_attestation
        art50_ok = (
            bool(att.verified)
            and att.model_sha256 == card.model_sha256
            and 0.0 <= att.bit_detection_rate <= 1.0
            and 0.0 <= att.p_value <= 0.05
        )
    else:
        art50_ok = not require_watermark

    hipaa_audit_ok = (
        bool(card.audit_controls_enabled)
        and bool(card.operator_id.strip())
        and bool(card.created_at_utc.strip())
        and seal_ok
    )

    entries_ok = all(
        math.isfinite(e.epsilon)
        and e.epsilon >= 0.0
        and math.isfinite(e.delta)
        and 0.0 < e.delta < 1.0
        and bool(e.mechanism.strip())
        for e in card.dp_ledger
    )
    cum_vals = [e.cumulative_epsilon for e in card.dp_ledger if e.cumulative_epsilon is not None]
    spent_eps = max(cum_vals) if cum_vals else sum(e.epsilon for e in card.dp_ledger)
    eps_ok = (card.max_epsilon_budget is None) or (spent_eps <= card.max_epsilon_budget)
    delta_ok = (
        (card.max_delta_budget is None)
        or (not card.dp_ledger)
        or (max(e.delta for e in card.dp_ledger) <= card.max_delta_budget)
    )
    hipaa_deid_ok = (
        bool(card.phi_deidentified)
        and bool(card.deidentification_method.strip())
        and entries_ok
        and eps_ok
        and delta_ok
        and (len(card.dp_ledger) > 0 if require_dp else True)
    )

    return {
        "eu_ai_act_art11_technical_docs": art11_ok,
        "eu_ai_act_art12_record_keeping": art12_ok,
        "eu_ai_act_art50_watermark_transparency": art50_ok,
        "hipaa_164_312b_audit_controls": hipaa_audit_ok,
        "hipaa_164_514b_deidentification": hipaa_deid_ok,
        "unlearning_attestation_verified": all(ev.verified for ev in card.unlearning_events),
    }
