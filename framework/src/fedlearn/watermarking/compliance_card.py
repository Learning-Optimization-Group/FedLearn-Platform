"""Tamper-evident regulatory compliance audit cards (EU AI Act & HIPAA).

Models structured audit evidence aligned with:
  * EU AI Act Art. 11 (technical documentation), Art. 12 (record-keeping), and
    Art. 50 (AI output/provenance watermark transparency).
  * HIPAA 45 CFR §164.312(b) (audit controls) and §164.514(b) (PHI de-identification).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "ComplianceAuditCard",
    "DPLedgerEntry",
    "GENESIS_PREV_SHA256",
    "GENESIS_TRANSCRIPT_SHA256",
    "HARDWARE_TEE_ENCLAVE_TYPES",
    "TEEAttestation",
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

GENESIS_PREV_SHA256 = "0" * 64
GENESIS_TRANSCRIPT_SHA256 = "0" * 64
VALID_DP_ADJACENCIES = frozenset({"add_remove", "replace_one"})
VALID_DP_ACCOUNTANTS = frozenset({"rdp", "gdp", "zcdp", "moments", "exact", "basic"})
HARDWARE_TEE_ENCLAVE_TYPES = frozenset({
    "intel_tdx",
    "amd_sev_snp",
    "nvidia_confidential_gpu",
})
VALID_TEE_ENCLAVE_TYPES = frozenset(HARDWARE_TEE_ENCLAVE_TYPES | {"simulated_tee"})

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX_RE = re.compile(r"^(?:[0-9a-fA-F]{2})+$")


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


def _is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def _is_valid_even_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX_RE.fullmatch(value))


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _normalize_tcb_status(status: str) -> str:
    compact = status.strip().lower().replace("-", "_").replace(" ", "_")
    no_sep = compact.replace("_", "")
    mapping = {
        "uptodate": "up_to_date",
        "swhardeningneeded": "sw_hardening_needed",
        "configurationneeded": "configuration_needed",
        "configurationandswhardeningneeded": "configuration_and_sw_hardening_needed",
        "outofdate": "out_of_date",
        "revoked": "revoked",
    }
    return mapping.get(no_sep, compact)


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_plain_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    raise TypeError(f"Expected mapping or dataclass object, got {type(obj).__name__}")


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("boolean is not a valid float value")
    return float(value)


def _opt_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("boolean is not a valid int value")
    return int(value)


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
class TEEAttestation:
    """JSON-serializable hardware TEE attestation evidence attached to an audit card."""

    verified: bool
    enclave_type: str
    round_index: int
    model_sha256: str = ""
    session_id: str = ""
    aggregation_rule: str = ""
    mr_enclave_hex: str = ""
    mr_signer_hex: str = ""
    product_id: int = 1
    isv_svn: int = 1
    debug_disabled: bool = True
    tcb_status: str = "up_to_date"
    hardware_root_id: str = ""
    auth_scheme: str = ""
    quote_timestamp: float = 0.0
    round_nonce_hex: str = ""
    report_data_hex: str = ""
    input_digest_hex: str = ""
    output_digest_hex: str = ""
    transcript_digest_hex: str = ""
    enclave_public_key_hex: str = ""
    num_clients: int = 0
    padded_size: int = 0
    dimension: int = 0
    trim_ratio: float = 0.0
    claims_provider: Optional[str] = None
    claims_issuer: Optional[str] = None
    claims_hw_model: Optional[str] = None
    claims_gpu_driver_version: Optional[str] = None
    claims_gpu_vbios_version: Optional[str] = None
    claims_gpu_secboot: Optional[bool] = None
    claims_snp_tcb: Optional[str] = None
    claims_nonce_matched: Optional[bool] = None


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
    certified: bool = False
    epsilon: Optional[float] = None
    delta: Optional[float] = None
    sigma: Optional[float] = None
    cumulative_sensitivity: Optional[float] = None
    audit_verdict: str = ""
    audit_power: Optional[float] = None
    rolled_back_to_round: Optional[int] = None
    rounds_retrained: Optional[int] = None

    @classmethod
    def from_sifu(
        cls,
        sifu_result: Any,
        *,
        event_id: str = "",
        target_client_id: Optional[str] = None,
        round_index: Optional[int] = None,
        method: str = "sifu",
        pre_model_sha256: str = "",
        post_model_sha256: str = "",
        audit_result: Any = None,
        audit_verdict: Optional[str] = None,
        audit_power: Optional[float] = None,
        verified: Optional[bool] = None,
        certified: Optional[bool] = None,
        timestamp_utc: str = "",
    ) -> UnlearningEvent:
        """Build an ``UnlearningEvent`` from a SIFU result (dataclass or dict) and optional audit."""
        forgotten = _extract_attr(sifu_result, "forgotten_clients", ())
        if target_client_id is not None:
            target = str(target_client_id)
        elif isinstance(forgotten, (list, tuple)) and forgotten:
            target = ",".join(str(c) for c in forgotten)
        elif isinstance(forgotten, str) and forgotten.strip():
            target = forgotten
        else:
            raise ValueError("target_client_id or non-empty forgotten_clients is required")

        orig_round = _extract_attr(sifu_result, "original_round", 0)
        rnd = int(orig_round if round_index is None else round_index)
        rolled_back = _opt_int(_extract_attr(sifu_result, "rolled_back_to_round"))
        retrained = _opt_int(_extract_attr(sifu_result, "rounds_retrained"))
        eps = _opt_float(_extract_attr(sifu_result, "epsilon"))
        dlt = _opt_float(_extract_attr(sifu_result, "delta"))
        sig = _opt_float(_extract_attr(sifu_result, "sigma"))
        cum_sens = _opt_float(_extract_attr(sifu_result, "cumulative_sensitivity"))

        audit_passed = _extract_attr(audit_result, "passed") if audit_result is not None else None
        raw_verdict = _extract_attr(audit_result, "verdict", "") if audit_result is not None else ""
        resolved_verdict = str(raw_verdict if audit_verdict is None else audit_verdict)
        resolved_power = (
            _opt_float(audit_power)
            if audit_power is not None
            else _opt_float(_extract_attr(audit_result, "audit_power"))
        )

        if verified is not None:
            resolved_verified = bool(verified)
        elif audit_passed is not None:
            resolved_verified = bool(audit_passed)
        elif resolved_verdict:
            resolved_verified = resolved_verdict == "ERASED"
        else:
            resolved_verified = True

        dp_valid = (
            eps is not None
            and math.isfinite(eps)
            and eps > 0.0
            and dlt is not None
            and math.isfinite(dlt)
            and 0.0 < dlt < 1.0
            and sig is not None
            and math.isfinite(sig)
            and sig >= 0.0
            and cum_sens is not None
            and math.isfinite(cum_sens)
            and cum_sens >= 0.0
            and (cum_sens == 0.0 or sig > 0.0)
        )
        if certified is not None:
            resolved_certified = bool(certified)
        else:
            resolved_certified = bool(
                dp_valid
                and resolved_verified
                and (not resolved_verdict or resolved_verdict == "ERASED")
            )

        resolved_event_id = event_id.strip() if event_id.strip() else f"sifu-{target}-r{rnd}"
        return cls(
            event_id=resolved_event_id,
            target_client_id=target,
            round_index=rnd,
            method=str(method),
            verified=resolved_verified,
            pre_model_sha256=str(pre_model_sha256),
            post_model_sha256=str(post_model_sha256),
            timestamp_utc=str(timestamp_utc),
            certified=resolved_certified,
            epsilon=eps,
            delta=dlt,
            sigma=sig,
            cumulative_sensitivity=cum_sens,
            audit_verdict=resolved_verdict,
            audit_power=resolved_power,
            rolled_back_to_round=rolled_back,
            rounds_retrained=retrained,
        )

    @classmethod
    def from_idft(
        cls,
        idft_result: Any,
        *,
        event_id: str = "",
        target_client_id: Optional[str] = None,
        round_index: int = 0,
        method: str = "idft",
        pre_model_sha256: str = "",
        post_model_sha256: str = "",
        audit_result: Any = None,
        audit_verdict: Optional[str] = None,
        audit_power: Optional[float] = None,
        verified: Optional[bool] = None,
        certified: bool = False,
        epsilon: Optional[float] = None,
        delta: Optional[float] = None,
        sigma: Optional[float] = None,
        cumulative_sensitivity: Optional[float] = None,
        timestamp_utc: str = "",
    ) -> UnlearningEvent:
        """Build an ``UnlearningEvent`` from an IDFT result (dataclass or dict) and optional audit."""
        forgotten = _extract_attr(idft_result, "forgotten_clients", ())
        if target_client_id is not None:
            target = str(target_client_id)
        elif isinstance(forgotten, (list, tuple)) and forgotten:
            target = ",".join(str(c) for c in forgotten)
        elif isinstance(forgotten, str) and forgotten.strip():
            target = forgotten
        else:
            raise ValueError("target_client_id or non-empty forgotten_clients is required")

        rnd = int(round_index)
        audit_passed = _extract_attr(audit_result, "passed") if audit_result is not None else None
        raw_verdict = _extract_attr(audit_result, "verdict", "") if audit_result is not None else ""
        resolved_verdict = str(raw_verdict if audit_verdict is None else audit_verdict)
        resolved_power = (
            _opt_float(audit_power)
            if audit_power is not None
            else _opt_float(_extract_attr(audit_result, "audit_power"))
        )

        if verified is not None:
            resolved_verified = bool(verified)
        elif audit_passed is not None:
            resolved_verified = bool(audit_passed)
        elif resolved_verdict:
            resolved_verified = resolved_verdict == "ERASED"
        else:
            resolved_verified = True

        resolved_event_id = event_id.strip() if event_id.strip() else f"idft-{target}-r{rnd}"
        return cls(
            event_id=resolved_event_id,
            target_client_id=target,
            round_index=rnd,
            method=str(method),
            verified=resolved_verified,
            pre_model_sha256=str(pre_model_sha256),
            post_model_sha256=str(post_model_sha256),
            timestamp_utc=str(timestamp_utc),
            certified=bool(certified),
            epsilon=_opt_float(epsilon),
            delta=_opt_float(delta),
            sigma=_opt_float(sigma),
            cumulative_sensitivity=_opt_float(cumulative_sensitivity),
            audit_verdict=resolved_verdict,
            audit_power=resolved_power,
            rolled_back_to_round=None,
            rounds_retrained=None,
        )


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
    transcript_sha256: str = ""
    checkpoint_sha256: str = ""
    tee_attestation: Optional[TEEAttestation] = None
    max_unlearning_epsilon_budget: Optional[float] = None
    max_unlearning_delta_budget: Optional[float] = None


def _canonical_card_bytes(card: ComplianceAuditCard) -> bytes:
    payload = asdict(card)
    payload.pop("card_sha256", None)
    payload.pop("hmac_hex", None)
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_scalar
    ).encode("utf-8")


def compute_transcript_entry_sha256(entry: Any) -> str:
    """Compute canonical JSON SHA-256 hex digest of a transcript chain entry."""
    payload = _to_plain_dict(entry)
    payload.pop("transcript_sha256", None)
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_scalar
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_transcript_chain(
    entries: Sequence[Any],
    *,
    expected_tip_sha256: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Verify canonical SHA-256 and ``prev_transcript_sha256`` linkage across transcript entries."""
    if not entries:
        return False, ["transcript chain is empty"]

    errors: List[str] = []
    prev_sha = GENESIS_TRANSCRIPT_SHA256

    for idx, entry in enumerate(entries):
        try:
            payload = _to_plain_dict(entry)
        except TypeError as exc:
            errors.append(f"transcript[{idx}] invalid entry: {exc}")
            return False, errors

        claimed_prev = payload.get("prev_transcript_sha256")
        if not isinstance(claimed_prev, str) or not _is_valid_sha256_hex(claimed_prev):
            errors.append(f"transcript[{idx}] invalid prev_transcript_sha256")
            return False, errors
        expected_prev = GENESIS_TRANSCRIPT_SHA256 if idx == 0 else prev_sha
        if not hmac.compare_digest(claimed_prev, expected_prev):
            errors.append(
                f"transcript[{idx}] prev_transcript_sha256 mismatch "
                f"({'genesis' if idx == 0 else f'entry[{idx - 1}]'})"
            )

        has_self_hash = "transcript_sha256" in payload and payload["transcript_sha256"] is not None
        claimed_self = payload.pop("transcript_sha256", None)
        try:
            encoded = json.dumps(
                payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_scalar
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            errors.append(f"transcript[{idx}] invalid canonical payload: {exc}")
            return False, errors

        actual_sha = hashlib.sha256(encoded).hexdigest()
        if has_self_hash:
            if not isinstance(claimed_self, str) or not hmac.compare_digest(claimed_self, actual_sha):
                errors.append(f"transcript[{idx}] transcript_sha256 mismatch")

        prev_sha = actual_sha

    if expected_tip_sha256 is not None:
        if not _is_valid_sha256_hex(expected_tip_sha256) or not hmac.compare_digest(
            prev_sha, expected_tip_sha256
        ):
            errors.append("transcript tip SHA-256 does not match expected_tip_sha256")

    return len(errors) == 0, errors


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
            if card.run_id != cards[0].run_id:
                errors.append(
                    f"card[{idx}] run_id mismatch ({card.run_id!r} != {cards[0].run_id!r})"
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


def _verify_watermark_receipt(
    att: WatermarkAttestation,
    card: ComplianceAuditCard,
    watermark_receipt: Any,
    watermark_hmac_key: Optional[Union[bytes, str]],
) -> bool:
    if watermark_receipt is None and watermark_hmac_key is None:
        if att.receipt_hmac_hex is not None:
            return _is_valid_sha256_hex(att.receipt_hmac_hex)
        return True

    if watermark_receipt is None or watermark_hmac_key is None:
        return False
    if not _is_valid_sha256_hex(att.receipt_hmac_hex):
        return False

    try:
        key_bytes = _coerce_hmac_key(watermark_hmac_key)
        r_dict = _to_plain_dict(watermark_receipt)
        r_sha = r_dict["model_sha256"]
        r_round = r_dict["round_index"]
        r_own = _to_plain_dict(r_dict["ownership"])
        r_suspects = [_to_plain_dict(s) for s in r_dict.get("top_suspects", ())]
        r_hmac = r_dict["hmac_hex"]
    except (KeyError, TypeError, ValueError):
        return False

    if not isinstance(r_sha, str) or not r_sha.strip() or not hmac.compare_digest(r_sha, att.model_sha256):
        return False
    if not _is_real_int(r_round) or r_round != card.round_index:
        return False
    if not _is_valid_sha256_hex(r_hmac):
        return False
    if not hmac.compare_digest(r_hmac, att.receipt_hmac_hex):
        return False

    if not bool(r_own.get("verified")) or bool(r_own.get("verified")) != bool(att.verified):
        return False
    if not _is_finite_number(r_own.get("bit_detection_rate")):
        return False
    if abs(float(r_own["bit_detection_rate"]) - float(att.bit_detection_rate)) > 1e-12:
        return False
    if not _is_finite_number(r_own.get("p_value")):
        return False
    if abs(float(r_own["p_value"]) - float(att.p_value)) > 1e-12:
        return False

    for opt_field in ("trigger_accuracy", "trigger_p_value"):
        att_val = getattr(att, opt_field)
        own_val = r_own.get(opt_field)
        if (att_val is None) != (own_val is None):
            return False
        if att_val is not None:
            if not _is_finite_number(own_val) or abs(float(own_val) - float(att_val)) > 1e-12:
                return False

    body = {
        "model_sha256": r_sha,
        "round_index": int(r_round),
        "ownership": r_own,
        "top_suspects": r_suspects,
    }
    try:
        payload = json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_scalar
        ).encode("utf-8")
    except (TypeError, ValueError):
        return False

    expected_mac = hmac.new(key_bytes, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(r_hmac, expected_mac) and hmac.compare_digest(
        att.receipt_hmac_hex, expected_mac
    )


def _tee_attestation_valid(
    att: TEEAttestation,
    card: ComplianceAuditCard,
    *,
    allow_simulated_tee: bool,
) -> bool:
    if not isinstance(att, TEEAttestation):
        return False
    if type(att.verified) is not bool or not att.verified:
        return False
    if not isinstance(att.enclave_type, str) or att.enclave_type not in VALID_TEE_ENCLAVE_TYPES:
        return False
    if not allow_simulated_tee and att.enclave_type not in HARDWARE_TEE_ENCLAVE_TYPES:
        return False
    if type(att.debug_disabled) is not bool or not att.debug_disabled:
        return False
    if not _is_real_int(att.round_index) or att.round_index < 0 or att.round_index != card.round_index:
        return False
    if (
        not isinstance(att.model_sha256, str)
        or not att.model_sha256.strip()
        or not isinstance(card.model_sha256, str)
        or not card.model_sha256.strip()
        or not hmac.compare_digest(att.model_sha256, card.model_sha256)
    ):
        return False
    if not isinstance(att.tcb_status, str) or _normalize_tcb_status(att.tcb_status) != "up_to_date":
        return False
    if not _is_real_int(att.product_id) or att.product_id < 0:
        return False
    if not _is_real_int(att.isv_svn) or att.isv_svn < 0:
        return False
    if not _is_finite_number(att.quote_timestamp) or float(att.quote_timestamp) < 0.0:
        return False
    if not _is_finite_number(att.trim_ratio) or not (0.0 <= float(att.trim_ratio) <= 1.0):
        return False
    for count in (att.num_clients, att.padded_size, att.dimension):
        if not _is_real_int(count) or count < 0:
            return False
    for hex_field in (
        att.mr_enclave_hex,
        att.mr_signer_hex,
        att.round_nonce_hex,
        att.report_data_hex,
        att.input_digest_hex,
        att.output_digest_hex,
        att.transcript_digest_hex,
        att.enclave_public_key_hex,
    ):
        if not isinstance(hex_field, str):
            return False
        if hex_field != "" and not _is_valid_even_hex(hex_field):
            return False
    if att.claims_gpu_secboot is not None and att.claims_gpu_secboot is not True:
        return False
    if att.claims_provider == "nvidia_nras" and att.claims_gpu_secboot is not True:
        return False
    if att.claims_nonce_matched is not None and att.claims_nonce_matched is not True:
        return False
    return True


def _unlearning_event_dp_fields_valid(ev: UnlearningEvent) -> bool:
    if ev.epsilon is not None and (not _is_finite_number(ev.epsilon) or float(ev.epsilon) <= 0.0):
        return False
    if ev.delta is not None and (not _is_finite_number(ev.delta) or not (0.0 < float(ev.delta) < 1.0)):
        return False
    if ev.sigma is not None and (not _is_finite_number(ev.sigma) or float(ev.sigma) < 0.0):
        return False
    if ev.cumulative_sensitivity is not None and (
        not _is_finite_number(ev.cumulative_sensitivity) or float(ev.cumulative_sensitivity) < 0.0
    ):
        return False
    if (
        ev.cumulative_sensitivity is not None
        and ev.sigma is not None
        and float(ev.cumulative_sensitivity) > 0.0
        and float(ev.sigma) <= 0.0
    ):
        return False
    if ev.audit_power is not None and (
        not _is_finite_number(ev.audit_power) or not (0.0 <= float(ev.audit_power) <= 1.0)
    ):
        return False
    if ev.rolled_back_to_round is not None and (
        not _is_real_int(ev.rolled_back_to_round)
        or ev.rolled_back_to_round < 0
        or (_is_real_int(ev.round_index) and ev.rolled_back_to_round > ev.round_index)
    ):
        return False
    if ev.rounds_retrained is not None and (not _is_real_int(ev.rounds_retrained) or ev.rounds_retrained < 0):
        return False
    return True


def _certified_unlearning_event_ok(ev: UnlearningEvent, card: ComplianceAuditCard) -> bool:
    if not (
        bool(ev.verified)
        and bool(ev.certified)
        and isinstance(ev.event_id, str)
        and bool(ev.event_id.strip())
        and isinstance(ev.target_client_id, str)
        and bool(ev.target_client_id.strip())
        and isinstance(ev.method, str)
        and bool(ev.method.strip())
        and _is_real_int(ev.round_index)
        and ev.round_index >= 0
    ):
        return False
    if (
        ev.epsilon is None
        or ev.delta is None
        or ev.sigma is None
        or ev.cumulative_sensitivity is None
    ):
        return False
    if not _unlearning_event_dp_fields_valid(ev):
        return False
    if (
        not isinstance(ev.pre_model_sha256, str)
        or not ev.pre_model_sha256.strip()
        or not isinstance(ev.post_model_sha256, str)
        or not ev.post_model_sha256.strip()
        or not isinstance(card.model_sha256, str)
        or not card.model_sha256.strip()
        or not hmac.compare_digest(ev.post_model_sha256, card.model_sha256)
    ):
        return False
    return ev.audit_verdict == "ERASED"


def evaluate_regulatory_checks(
    card: ComplianceAuditCard,
    *,
    require_dp: bool = False,
    require_watermark: bool = False,
    require_unlearning: bool = False,
    require_transcript: bool = False,
    require_certified_unlearning: bool = False,
    require_tee: bool = False,
    allow_simulated_tee: bool = False,
    transcript_entries: Optional[Sequence[Any]] = None,
    expected_checkpoint_sha256: Optional[str] = None,
    watermark_receipt: Any = None,
    watermark_hmac_key: Optional[Union[bytes, str]] = None,
) -> Dict[str, bool]:
    """Evaluate EU AI Act (Art. 11/12/50), HIPAA (§164.312(b)/§164.514(b)), GDPR Art. 17, and TEE checks."""
    seal_ok = _seal_intact(card)
    art11_ok = (
        bool(card.model_sha256.strip())
        and bool(card.model_name.strip())
        and bool(card.intended_purpose.strip() or card.technical_doc_uri.strip())
    )

    transcript_ok = True
    if card.transcript_sha256:
        if not _is_valid_sha256_hex(card.transcript_sha256):
            transcript_ok = False
    elif require_transcript:
        transcript_ok = False

    if transcript_entries is not None:
        if not card.transcript_sha256 or not _is_valid_sha256_hex(card.transcript_sha256):
            transcript_ok = False
        else:
            chain_ok, _ = verify_transcript_chain(
                transcript_entries, expected_tip_sha256=card.transcript_sha256
            )
            if not chain_ok:
                transcript_ok = False

    checkpoint_ok = True
    if card.checkpoint_sha256 and not _is_valid_sha256_hex(card.checkpoint_sha256):
        checkpoint_ok = False
    if expected_checkpoint_sha256 is not None:
        if (
            not _is_valid_sha256_hex(expected_checkpoint_sha256)
            or not _is_valid_sha256_hex(card.checkpoint_sha256)
            or not hmac.compare_digest(card.checkpoint_sha256, expected_checkpoint_sha256)
        ):
            checkpoint_ok = False

    art12_ok = (
        bool(card.card_id.strip())
        and bool(card.run_id.strip())
        and card.round_index >= 0
        and bool(card.created_at_utc.strip())
        and seal_ok
        and transcript_ok
        and checkpoint_ok
    )

    if card.watermark_attestation is not None:
        att = card.watermark_attestation
        trig_acc_ok = att.trigger_accuracy is None or (
            _is_finite_number(att.trigger_accuracy) and 0.0 <= float(att.trigger_accuracy) <= 1.0
        )
        trig_p_ok = att.trigger_p_value is None or (
            _is_finite_number(att.trigger_p_value) and 0.0 <= float(att.trigger_p_value) <= 1.0
        )
        receipt_ok = _verify_watermark_receipt(
            att, card, watermark_receipt, watermark_hmac_key
        )
        art50_ok = (
            bool(att.verified)
            and bool(att.model_sha256.strip())
            and att.model_sha256 == card.model_sha256
            and math.isfinite(att.bit_detection_rate)
            and 0.0 <= att.bit_detection_rate <= 1.0
            and math.isfinite(att.p_value)
            and 0.0 <= att.p_value <= 0.05
            and trig_acc_ok
            and trig_p_ok
            and receipt_ok
        )
    else:
        art50_ok = (
            not require_watermark
            and watermark_receipt is None
            and watermark_hmac_key is None
        )

    hipaa_audit_ok = (
        bool(card.audit_controls_enabled)
        and bool(card.operator_id.strip())
        and bool(card.created_at_utc.strip())
        and seal_ok
    )

    entries_ok = all(
        e.round_index >= 0
        and math.isfinite(e.epsilon)
        and e.epsilon >= 0.0
        and math.isfinite(e.delta)
        and 0.0 < e.delta < 1.0
        and math.isfinite(e.noise_multiplier)
        and e.noise_multiplier >= 0.0
        and math.isfinite(e.clip_norm)
        and e.clip_norm >= 0.0
        and e.cohort_size >= 0
        and bool(e.mechanism.strip())
        and e.accountant in VALID_DP_ACCOUNTANTS
        and e.adjacency in VALID_DP_ADJACENCIES
        and (
            e.cumulative_epsilon is None
            or (math.isfinite(e.cumulative_epsilon) and e.cumulative_epsilon >= 0.0)
        )
        for e in card.dp_ledger
    )
    spent_eps = 0.0
    prev_cum: Optional[float] = None
    for entry in card.dp_ledger:
        if entry.cumulative_epsilon is not None:
            if prev_cum is not None and entry.cumulative_epsilon < prev_cum - 1e-12:
                entries_ok = False
            prev_cum = entry.cumulative_epsilon
            spent_eps = max(spent_eps, entry.cumulative_epsilon)
        else:
            spent_eps += entry.epsilon

    eps_budget_valid = (
        card.max_epsilon_budget is None
        or (math.isfinite(card.max_epsilon_budget) and card.max_epsilon_budget > 0.0)
    )
    delta_budget_valid = (
        card.max_delta_budget is None
        or (math.isfinite(card.max_delta_budget) and 0.0 < card.max_delta_budget < 1.0)
    )
    eps_ok = eps_budget_valid and (
        card.max_epsilon_budget is None or spent_eps <= card.max_epsilon_budget
    )
    delta_ok = delta_budget_valid and (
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

    unlearning_events_ok = all(
        bool(ev.verified)
        and bool(ev.event_id.strip())
        and bool(ev.target_client_id.strip())
        and bool(ev.method.strip())
        and _is_real_int(ev.round_index)
        and ev.round_index >= 0
        and _unlearning_event_dp_fields_valid(ev)
        and (ev.audit_verdict == "" or ev.audit_verdict == "ERASED")
        for ev in card.unlearning_events
    )

    u_eps_budget_valid = (
        card.max_unlearning_epsilon_budget is None
        or (
            _is_finite_number(card.max_unlearning_epsilon_budget)
            and float(card.max_unlearning_epsilon_budget) > 0.0
        )
    )
    u_delta_budget_valid = (
        card.max_unlearning_delta_budget is None
        or (
            _is_finite_number(card.max_unlearning_delta_budget)
            and 0.0 < float(card.max_unlearning_delta_budget) < 1.0
        )
    )
    dp_params_valid = all(
        _unlearning_event_dp_fields_valid(ev)
        and (ev.audit_verdict == "" or ev.audit_verdict == "ERASED")
        for ev in card.unlearning_events
    )
    u_spent_eps = sum(
        float(ev.epsilon) for ev in card.unlearning_events if ev.epsilon is not None and _is_finite_number(ev.epsilon)
    )
    u_spent_delta = sum(
        float(ev.delta) for ev in card.unlearning_events if ev.delta is not None and _is_finite_number(ev.delta)
    )
    u_budget_ok = (
        u_eps_budget_valid
        and u_delta_budget_valid
        and (
            card.max_unlearning_epsilon_budget is None
            or u_spent_eps <= float(card.max_unlearning_epsilon_budget)
        )
        and (
            card.max_unlearning_delta_budget is None
            or u_spent_delta <= float(card.max_unlearning_delta_budget)
        )
    )

    if require_certified_unlearning:
        certified_unlearning_ok = (
            len(card.unlearning_events) > 0
            and u_budget_ok
            and all(_certified_unlearning_event_ok(ev, card) for ev in card.unlearning_events)
        )
    else:
        certified_events = [ev for ev in card.unlearning_events if ev.certified]
        certified_unlearning_ok = (
            dp_params_valid
            and u_budget_ok
            and all(_certified_unlearning_event_ok(ev, card) for ev in certified_events)
        )

    gdpr_art17_ok = (
        unlearning_events_ok
        and (len(card.unlearning_events) > 0 if require_unlearning else True)
        and (certified_unlearning_ok if require_certified_unlearning else True)
    )

    if card.tee_attestation is not None:
        tee_ok = _tee_attestation_valid(
            card.tee_attestation, card, allow_simulated_tee=allow_simulated_tee
        )
    else:
        tee_ok = not require_tee

    return {
        "eu_ai_act_art11_technical_docs": art11_ok,
        "eu_ai_act_art12_record_keeping": art12_ok,
        "eu_ai_act_art50_watermark_transparency": art50_ok,
        "hipaa_164_312b_audit_controls": hipaa_audit_ok,
        "hipaa_164_514b_deidentification": hipaa_deid_ok,
        "gdpr_art17_right_to_erasure": gdpr_art17_ok,
        "unlearning_attestation_verified": unlearning_events_ok,
        "certified_unlearning_verified": certified_unlearning_ok,
        "tee_attestation_verified": tee_ok,
    }
