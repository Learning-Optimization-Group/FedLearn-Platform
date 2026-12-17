"""Data-oblivious bitonic-sort trimmed mean and attested-enclave transcript envelope.

Designed for Confidential Computing TEEs (Intel TDX, AMD SEV-SNP, NVIDIA
Confidential GPU) where an untrusted host OS/hypervisor can observe branch
outcomes and memory-access patterns:

1. Data-oblivious sorting network & masked trim accumulation:
   - Maps finite IEEE-754 float32 coordinates bijectively into order-preserving
     int64 integers (zero precision loss).
   - Pads cohorts to the next power of two M = 2^ceil(log2(n)) using a fixed
     public sentinel strictly larger than FLT_MAX.
   - Executes a constant-pattern bitonic sorting network where loop indices,
     pair strides, and comparison directions depend ONLY on public M.
   - Performs compare-and-swap via branchless arithmetic/bitwise operations
     (no data-dependent branches or secret-indexed memory reads/writes).
   - Accumulates the trimmed mean (or median) via a public constant indicator
     mask over all M rows unconditionally.

2. Attested-enclave transcript envelope:
   - Binds enclave measurement (TDX / SEV-SNP / Confidential GPU), quote
     report_data (enclave Ephemeral Ed25519 key + session + round + nonce),
     input/output digests, and Ed25519 + optional HMAC-SHA256 authentication.
"""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import hmac
import math
import re
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import jwt
import numpy as np
import torch

if TYPE_CHECKING:
    from fedlearn.watermarking.compliance_card import TEEAttestation

__all__ = [
    "ALLOWED_EAT_JWT_ALGORITHMS",
    "HARDWARE_TEE_ENCLAVES",
    "SUPPORTED_ENCLAVES",
    "AttestationPolicy",
    "AttestationQuote",
    "AttestationVerificationError",
    "AttestedTeeAggregator",
    "AttestedTranscriptEnvelope",
    "EnclaveMeasurement",
    "HardwareAttestationClaims",
    "NonceReplayCache",
    "SnpTcbVersion",
    "build_compliance_tee_attestation",
    "compute_nras_eat_nonce",
    "compute_report_data",
    "compute_transcript_digest",
    "decode_snp_tcb_version",
    "normalize_tcb_status",
    "oblivious_bitonic_median",
    "oblivious_bitonic_sort",
    "oblivious_bitonic_trimmed_mean",
    "verify_attested_envelope",
    "verify_eat_jwt_claims",
]

HARDWARE_TEE_ENCLAVES = frozenset({
    "intel_tdx",
    "amd_sev_snp",
    "nvidia_confidential_gpu",
})
SUPPORTED_ENCLAVES = frozenset(HARDWARE_TEE_ENCLAVES | {"simulated_tee"})
ALLOWED_EAT_JWT_ALGORITHMS = frozenset({"ES384", "RS256"})

_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_DEC_PART_RE = re.compile(r"^[0-9]+$")
_HEX_PART_RE = re.compile(r"^[0-9a-fA-F]+$")
_SNP_GENERATIONS = frozenset({"milan", "genoa", "turin"})
_TCB_CANONICAL_MAP = {
    "uptodate": "up_to_date",
    "swhardeningneeded": "sw_hardening_needed",
    "configurationneeded": "configuration_needed",
    "configurationandswhardeningneeded": "configuration_and_sw_hardening_needed",
    "outofdate": "out_of_date",
    "revoked": "revoked",
}

# Strictly greater than every sortable IEEE-754 float32 (max float32 maps to < 2^31)
_OBLIVIOUS_PAD_SENTINEL = 1 << 60
_REPORT_DOMAIN = b"fedlearn/tee-report/v1"
_QUOTE_DOMAIN = b"fedlearn/tee-quote/v1"
_TRANSCRIPT_DOMAIN = b"fedlearn/tee-transcript/v1"


class AttestationVerificationError(ValueError):
    """Raised when an enclave quote or transcript envelope fails verification."""


# ======================================================================================
# Data-Oblivious Bitonic Sorting Network & Branchless Compare-and-Swap
# ======================================================================================

def _next_pow2(n: int) -> int:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return 1 << (int(n) - 1).bit_length()


def _f32_to_sortable_i64(arr: np.ndarray) -> np.ndarray:
    """Bijective order-preserving map from finite float32 bits into int64 in [-2^31, 2^31)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits_u32 = f32.view(np.uint32)
    # Constant-time finiteness check: exponent bits 0x7F800000 all-ones iff NaN/Inf
    if np.any((bits_u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)):
        raise ValueError("oblivious sort input contains non-finite float32 values (NaN/Inf)")
    bits = bits_u32.view(np.int32).astype(np.int64)
    mask = (bits >> 63) & 0x7FFFFFFF
    return bits ^ mask


def _sortable_i64_to_f32(encoded: np.ndarray) -> np.ndarray:
    """Exact inverse of ``_f32_to_sortable_i64``."""
    bits32 = (encoded ^ ((encoded >> 63) & 0x7FFFFFFF)).astype(np.int32)
    return bits32.view(np.float32)


def _oblivious_cas_stage(
    buf: np.ndarray,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    asc_mask: np.ndarray,
) -> None:
    """Branchless vectorized compare-and-swap at public constant pair indices."""
    a = buf[left_idx]
    b = buf[right_idx]
    diff = a - b
    sgn = diff >> 63  # -1 if a < b else 0 (arithmetic right shift, zero branches)
    lo = b + (diff & sgn)
    hi = a - (diff & sgn)
    # asc_mask is -1 for ascending (lo -> left, hi -> right), 0 for descending (hi -> left, lo -> right)
    delta_swap = (lo - hi) & asc_mask
    buf[left_idx] = hi + delta_swap
    buf[right_idx] = lo - delta_swap


def oblivious_bitonic_sort(
    values: Union[torch.Tensor, np.ndarray],
) -> Tuple[np.ndarray, int]:
    """Sort ``[n, d]`` float32 matrix along axis 0 via constant-pattern bitonic network.

    Returns ``(padded_sorted_f64_or_f32, padded_size_M)`` where the first ``n`` rows
    are sorted ascending and rows ``n .. M-1`` are padding sentinels. Zero
    data-dependent branches or secret-indexed memory accesses occur.
    """
    arr = (
        values.detach().cpu().to(torch.float32).numpy()
        if isinstance(values, torch.Tensor)
        else np.asarray(values, dtype=np.float32)
    )
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"expected non-empty 2-D [n, d] array, got shape {arr.shape}")

    n, d = arr.shape
    m = _next_pow2(n)
    buf = np.full((m, d), _OBLIVIOUS_PAD_SENTINEL, dtype=np.int64)
    buf[:n] = _f32_to_sortable_i64(arr)

    k = 2
    while k <= m:
        j = k >> 1
        while j > 0:
            left_list = [i for i in range(m) if (i ^ j) > i]
            left_idx = np.array(left_list, dtype=np.intp)
            right_idx = np.array([i ^ j for i in left_list], dtype=np.intp)
            asc_mask = np.array([-1 if (i & k) == 0 else 0 for i in left_list], dtype=np.int64)[:, None]
            _oblivious_cas_stage(buf, left_idx, right_idx, asc_mask)
            j >>= 1
        k <<= 1

    # Zero out padding sentinel slots cleanly via public row slice before float32 decoding
    out_f32 = np.zeros((m, d), dtype=np.float32)
    out_f32[:n] = _sortable_i64_to_f32(buf[:n])
    return out_f32, m


def _to_matrix_and_template(
    updates: Union[
        torch.Tensor,
        np.ndarray,
        Sequence[OrderedDict[str, torch.Tensor]],
        Sequence[Sequence[float]],
    ],
) -> Tuple[np.ndarray, Optional[OrderedDict[str, torch.Tensor]], Tuple[int, ...]]:
    """Normalize client updates to ``[n, d]`` float32 matrix and preserve original shape/template."""
    if isinstance(updates, torch.Tensor):
        t = updates.detach().cpu().to(torch.float32)
        if t.ndim < 1 or t.shape[0] == 0:
            raise ValueError("updates tensor must be non-empty")
        orig_inner = tuple(t.shape[1:])
        return t.reshape(t.shape[0], -1).numpy(), None, orig_inner
    if isinstance(updates, np.ndarray):
        arr = np.asarray(updates, dtype=np.float32)
        if arr.ndim < 1 or arr.shape[0] == 0:
            raise ValueError("updates array must be non-empty")
        orig_inner = tuple(arr.shape[1:])
        return arr.reshape(arr.shape[0], -1), None, orig_inner
    seq = list(updates)
    if not seq:
        raise ValueError("updates sequence must be non-empty")
    if isinstance(seq[0], (OrderedDict, dict)):
        template = OrderedDict((k, v.detach().cpu()) for k, v in seq[0].items())
        rows = [
            torch.cat([client[k].detach().cpu().to(torch.float32).reshape(-1) for k in template]).numpy()
            for client in seq  # type: ignore[index]
        ]
        mat = np.stack(rows, axis=0)
        return mat, template, (mat.shape[1],)
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr.reshape(arr.shape[0], -1), None, tuple(arr.shape[1:])


def _restore_output(
    vec_f32: np.ndarray,
    template: Optional[OrderedDict[str, torch.Tensor]],
    orig_inner: Tuple[int, ...],
) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    t = torch.from_numpy(np.ascontiguousarray(vec_f32, dtype=np.float32))
    if template is not None:
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        offset = 0
        for key, ref in template.items():
            numel = ref.numel()
            out[key] = t[offset:offset + numel].reshape(ref.shape).clone()
            offset += numel
        return out
    return t.reshape(orig_inner) if orig_inner else t.squeeze(0)


def oblivious_bitonic_trimmed_mean(
    updates: Union[torch.Tensor, np.ndarray, Sequence[OrderedDict[str, torch.Tensor]], Sequence[Sequence[float]]],
    trim_ratio: float = 0.1,
) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    """Compute coordinate-wise beta-trimmed mean using an oblivious bitonic sorting network.

    Drops ``k = floor(trim_ratio * n)`` extreme values from each end via a public
    constant mask over all ``M = 2^ceil(log2(n))`` rows.
    """
    if trim_ratio is None or not math.isfinite(trim_ratio) or not (0.0 <= trim_ratio < 0.5):
        raise ValueError(f"trim_ratio must be finite and in [0, 0.5), got {trim_ratio}")

    mat, template, orig_inner = _to_matrix_and_template(updates)
    n, _ = mat.shape
    k = int(trim_ratio * n)
    if 2 * k >= n:
        raise ValueError(f"trim_ratio={trim_ratio} trims all clients (n={n}, k={k})")

    sorted_padded, m = oblivious_bitonic_sort(mat)
    # Public constant mask over all M rows (depends only on public n and k)
    mask = np.array([1.0 if (k <= i < n - k) else 0.0 for i in range(m)], dtype=np.float64)[:, None]
    accum = np.sum(sorted_padded.astype(np.float64) * mask, axis=0) / float(n - 2 * k)
    return _restore_output(accum.astype(np.float32), template, orig_inner)


def oblivious_bitonic_median(
    updates: Union[torch.Tensor, np.ndarray, Sequence[OrderedDict[str, torch.Tensor]], Sequence[Sequence[float]]],
) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    """Compute unbiased coordinate-wise median using an oblivious bitonic sorting network."""
    mat, template, orig_inner = _to_matrix_and_template(updates)
    n, _ = mat.shape
    sorted_padded, m = oblivious_bitonic_sort(mat)
    if n % 2 == 1:
        mid = n // 2
        mask = np.array([1.0 if i == mid else 0.0 for i in range(m)], dtype=np.float64)[:, None]
        accum = np.sum(sorted_padded.astype(np.float64) * mask, axis=0)
    else:
        lo, hi = (n // 2) - 1, n // 2
        mask = np.array([0.5 if i in (lo, hi) else 0.0 for i in range(m)], dtype=np.float64)[:, None]
        accum = np.sum(sorted_padded.astype(np.float64) * mask, axis=0)
    return _restore_output(accum.astype(np.float32), template, orig_inner)


# ======================================================================================
# Attested-Enclave Transcript Envelope (TDX / SEV-SNP / Confidential GPU)
# ======================================================================================

@dataclass(frozen=True)
class EnclaveMeasurement:
    """Hardware enclave identity measurement (MRTD/RTMR, SEV-SNP digest, or GPU RIM)."""

    enclave_type: str
    mr_enclave: bytes
    mr_signer: bytes
    product_id: int = 1
    isv_svn: int = 1
    debug_disabled: bool = True
    tcb_status: str = "up_to_date"

    def __post_init__(self) -> None:
        if self.enclave_type not in SUPPORTED_ENCLAVES:
            raise ValueError(
                f"enclave_type must be one of {sorted(SUPPORTED_ENCLAVES)}, got {self.enclave_type!r}"
            )
        if len(self.mr_enclave) < 32 or len(self.mr_signer) < 32:
            raise ValueError("mr_enclave and mr_signer must be at least 32 bytes")

    def canonical_bytes(self) -> bytes:
        return (
            self.enclave_type.encode()
            + b"|"
            + len(self.mr_enclave).to_bytes(2, "big")
            + self.mr_enclave
            + len(self.mr_signer).to_bytes(2, "big")
            + self.mr_signer
            + int(self.product_id).to_bytes(4, "big")
            + int(self.isv_svn).to_bytes(4, "big")
            + bytes([1 if self.debug_disabled else 0])
            + self.tcb_status.encode()
        )


@dataclass(frozen=True)
class AttestationQuote:
    """Signed hardware attestation quote binding ``measurement`` to ``report_data``."""

    enclave_type: str
    measurement: EnclaveMeasurement
    report_data: bytes
    quote_signature: bytes
    quote_timestamp: float
    hardware_root_id: str
    auth_scheme: str = "ed25519"


@dataclass(frozen=True)
class AttestedTranscriptEnvelope:
    """Verifiable enclave transcript envelope authenticating an oblivious aggregation round."""

    session_id: str
    round_index: int
    round_nonce: bytes
    aggregation_rule: str
    trim_ratio: float
    num_clients: int
    padded_size: int
    dimension: int
    input_digest: bytes
    output_digest: bytes
    transcript_digest: bytes
    enclave_public_key: bytes
    quote: AttestationQuote
    transcript_signature: bytes
    transcript_hmac: Optional[bytes] = None


def compute_report_data(
    enclave_public_key: bytes,
    session_id: str,
    round_index: int,
    round_nonce: bytes,
) -> bytes:
    """Compute 64-byte hardware REPORT_DATA binding enclave key to session/round/nonce."""
    h = hashlib.sha512()
    h.update(_REPORT_DOMAIN)
    h.update(len(enclave_public_key).to_bytes(2, "big") + enclave_public_key)
    sid = session_id.encode()
    h.update(len(sid).to_bytes(4, "big") + sid)
    h.update(int(round_index).to_bytes(8, "big", signed=True))
    h.update(len(round_nonce).to_bytes(2, "big") + round_nonce)
    return h.digest()


def _quote_signing_payload(
    enclave_type: str,
    measurement: EnclaveMeasurement,
    report_data: bytes,
    quote_timestamp: float,
    hardware_root_id: str,
) -> bytes:
    return (
        _QUOTE_DOMAIN
        + enclave_type.encode()
        + b"|"
        + measurement.canonical_bytes()
        + b"|"
        + report_data
        + int(round(quote_timestamp * 1_000_000)).to_bytes(8, "big")
        + hardware_root_id.encode()
    )


def compute_transcript_digest(
    *,
    session_id: str,
    round_index: int,
    round_nonce: bytes,
    aggregation_rule: str,
    trim_ratio: float,
    num_clients: int,
    padded_size: int,
    dimension: int,
    input_digest: bytes,
    output_digest: bytes,
    measurement: EnclaveMeasurement,
    enclave_public_key: bytes,
) -> bytes:
    """Compute domain-separated SHA-256 transcript digest covering inputs, config, and output."""
    h = hashlib.sha256()
    h.update(_TRANSCRIPT_DOMAIN)
    for field in (session_id.encode(), aggregation_rule.encode(), round_nonce):
        h.update(len(field).to_bytes(4, "big") + field)
    h.update(int(round_index).to_bytes(8, "big", signed=True))
    h.update(f"{float(trim_ratio):.12g}".encode())
    h.update(int(num_clients).to_bytes(4, "big"))
    h.update(int(padded_size).to_bytes(4, "big"))
    h.update(int(dimension).to_bytes(4, "big"))
    h.update(input_digest)
    h.update(output_digest)
    h.update(measurement.canonical_bytes())
    h.update(enclave_public_key)
    return h.digest()


def _digest_matrix_inputs(mat: np.ndarray) -> bytes:
    h = hashlib.sha256(b"fedlearn/tee-inputs/v1|")
    h.update(int(mat.shape[0]).to_bytes(4, "big"))
    h.update(int(mat.shape[1]).to_bytes(4, "big"))
    h.update(np.ascontiguousarray(mat, dtype=np.float32).tobytes())
    return h.digest()


def _digest_output_value(output: Union[torch.Tensor, OrderedDict[str, torch.Tensor]]) -> bytes:
    if isinstance(output, (OrderedDict, dict)):
        flat = torch.cat([v.detach().cpu().to(torch.float32).reshape(-1) for v in output.values()]).numpy()
    else:
        flat = output.detach().cpu().to(torch.float32).reshape(-1).numpy()
    return hashlib.sha256(b"fedlearn/tee-output/v1|" + np.ascontiguousarray(flat, dtype=np.float32).tobytes()).digest()


class AttestedTeeAggregator:
    """TEE enclave execution wrapper producing attested oblivious aggregation envelopes."""

    def __init__(
        self,
        measurement: EnclaveMeasurement,
        *,
        hardware_root_private_key: Optional[Ed25519PrivateKey] = None,
        hardware_root_hmac_key: Optional[bytes] = None,
        hardware_root_id: str = "tee-root-ca-v1",
    ) -> None:
        self.measurement = measurement
        self.hardware_root_id = str(hardware_root_id)
        self._enclave_priv = Ed25519PrivateKey.generate()
        self.enclave_public_key = self._enclave_priv.public_key().public_bytes(
            Encoding.Raw, PublicFormat.Raw
        )
        if hardware_root_hmac_key is not None:
            self._auth_scheme = "hmac_sha256"
            self._root_hmac_key: Optional[bytes] = bytes(hardware_root_hmac_key)
            self._root_priv: Optional[Ed25519PrivateKey] = None
            self.root_public_key: Optional[bytes] = None
        else:
            self._auth_scheme = "ed25519"
            self._root_hmac_key = None
            self._root_priv = hardware_root_private_key or Ed25519PrivateKey.generate()
            self.root_public_key = self._root_priv.public_key().public_bytes(
                Encoding.Raw, PublicFormat.Raw
            )

    def issue_quote(self, session_id: str, round_index: int, round_nonce: bytes) -> AttestationQuote:
        ts = time.time()
        report_data = compute_report_data(self.enclave_public_key, session_id, round_index, round_nonce)
        payload = _quote_signing_payload(
            self.measurement.enclave_type, self.measurement, report_data, ts, self.hardware_root_id
        )
        if self._auth_scheme == "hmac_sha256":
            sig = hmac.new(self._root_hmac_key, payload, hashlib.sha256).digest()  # type: ignore[arg-type]
        else:
            sig = self._root_priv.sign(payload)  # type: ignore[union-attr]
        return AttestationQuote(
            enclave_type=self.measurement.enclave_type,
            measurement=self.measurement,
            report_data=report_data,
            quote_signature=sig,
            quote_timestamp=ts,
            hardware_root_id=self.hardware_root_id,
            auth_scheme=self._auth_scheme,
        )

    def execute_trimmed_mean(
        self,
        updates: Union[torch.Tensor, np.ndarray, Sequence[OrderedDict[str, torch.Tensor]], Sequence[Sequence[float]]],
        *,
        trim_ratio: float = 0.1,
        session_id: str = "default-session",
        round_index: int = 1,
        round_nonce: Optional[bytes] = None,
        transcript_hmac_key: Optional[bytes] = None,
    ) -> Tuple[Union[torch.Tensor, OrderedDict[str, torch.Tensor]], AttestedTranscriptEnvelope]:
        """Run oblivious bitonic trimmed mean inside enclave context and seal attested envelope."""
        mat, _, _ = _to_matrix_and_template(updates)
        n, d = mat.shape
        padded_size = _next_pow2(n)
        result = oblivious_bitonic_trimmed_mean(updates, trim_ratio=trim_ratio)
        return self._build_envelope(
            mat=mat,
            result=result,
            rule="oblivious_bitonic_trimmed_mean",
            trim_ratio=trim_ratio,
            num_clients=n,
            padded_size=padded_size,
            dimension=d,
            session_id=session_id,
            round_index=round_index,
            round_nonce=round_nonce,
            transcript_hmac_key=transcript_hmac_key,
        )

    def execute_median(
        self,
        updates: Union[torch.Tensor, np.ndarray, Sequence[OrderedDict[str, torch.Tensor]], Sequence[Sequence[float]]],
        *,
        session_id: str = "default-session",
        round_index: int = 1,
        round_nonce: Optional[bytes] = None,
        transcript_hmac_key: Optional[bytes] = None,
    ) -> Tuple[Union[torch.Tensor, OrderedDict[str, torch.Tensor]], AttestedTranscriptEnvelope]:
        """Run oblivious bitonic median inside enclave context and seal attested envelope."""
        mat, _, _ = _to_matrix_and_template(updates)
        n, d = mat.shape
        padded_size = _next_pow2(n)
        result = oblivious_bitonic_median(updates)
        return self._build_envelope(
            mat=mat,
            result=result,
            rule="oblivious_bitonic_median",
            trim_ratio=0.5,
            num_clients=n,
            padded_size=padded_size,
            dimension=d,
            session_id=session_id,
            round_index=round_index,
            round_nonce=round_nonce,
            transcript_hmac_key=transcript_hmac_key,
        )

    def _build_envelope(
        self,
        *,
        mat: np.ndarray,
        result: Union[torch.Tensor, OrderedDict[str, torch.Tensor]],
        rule: str,
        trim_ratio: float,
        num_clients: int,
        padded_size: int,
        dimension: int,
        session_id: str,
        round_index: int,
        round_nonce: Optional[bytes],
        transcript_hmac_key: Optional[bytes],
    ) -> Tuple[Union[torch.Tensor, OrderedDict[str, torch.Tensor]], AttestedTranscriptEnvelope]:
        nonce = secrets.token_bytes(32) if round_nonce is None else bytes(round_nonce)
        quote = self.issue_quote(session_id=session_id, round_index=round_index, round_nonce=nonce)
        in_digest = _digest_matrix_inputs(mat)
        out_digest = _digest_output_value(result)
        t_digest = compute_transcript_digest(
            session_id=session_id,
            round_index=round_index,
            round_nonce=nonce,
            aggregation_rule=rule,
            trim_ratio=trim_ratio,
            num_clients=num_clients,
            padded_size=padded_size,
            dimension=dimension,
            input_digest=in_digest,
            output_digest=out_digest,
            measurement=self.measurement,
            enclave_public_key=self.enclave_public_key,
        )
        t_sig = self._enclave_priv.sign(t_digest)
        t_hmac = (
            hmac.new(transcript_hmac_key, t_digest, hashlib.sha256).digest()
            if transcript_hmac_key is not None else None
        )
        envelope = AttestedTranscriptEnvelope(
            session_id=session_id,
            round_index=int(round_index),
            round_nonce=nonce,
            aggregation_rule=rule,
            trim_ratio=float(trim_ratio),
            num_clients=num_clients,
            padded_size=padded_size,
            dimension=dimension,
            input_digest=in_digest,
            output_digest=out_digest,
            transcript_digest=t_digest,
            enclave_public_key=self.enclave_public_key,
            quote=quote,
            transcript_signature=t_sig,
            transcript_hmac=t_hmac,
        )
        return result, envelope


# ======================================================================================
# Hardware Claims, TCB Decoders, Policy, Nonce Replay Cache & EAT JWT Verification (D13)
# ======================================================================================


def normalize_tcb_status(status: str) -> str:
    """Normalize hardware vendor TCB status strings (e.g. 'UpToDate' / 'up_to_date')."""
    if not isinstance(status, str) or not status.strip():
        raise ValueError("tcb_status must be a non-empty string")
    compact = status.strip().lower().replace("-", "_").replace(" ", "_")
    return _TCB_CANONICAL_MAP.get(compact.replace("_", ""), compact)


def _parse_decimal_version(version: str) -> Tuple[int, ...]:
    if not isinstance(version, str) or not version.strip():
        raise ValueError("decimal version must be a non-empty string")
    parts = version.strip().split(".")
    parsed = []
    for part in parts:
        if not _DEC_PART_RE.fullmatch(part):
            raise ValueError(f"invalid decimal version component {part!r} in {version!r}")
        parsed.append(int(part, 10))
    return tuple(parsed)


def _parse_hex_version(version: str) -> Tuple[int, ...]:
    if not isinstance(version, str) or not version.strip():
        raise ValueError("hexadecimal version must be a non-empty string")
    cleaned = version.strip()
    if cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:]
    parts = cleaned.split(".")
    parsed = []
    for part in parts:
        if not _HEX_PART_RE.fullmatch(part):
            raise ValueError(f"invalid hexadecimal version component {part!r} in {version!r}")
        parsed.append(int(part, 16))
    return tuple(parsed)


def _compare_version_tuples(actual: Tuple[int, ...], minimum: Tuple[int, ...]) -> int:
    width = max(len(actual), len(minimum))
    a_pad = actual + (0,) * (width - len(actual))
    m_pad = minimum + (0,) * (width - len(minimum))
    if a_pad < m_pad:
        return -1
    if a_pad > m_pad:
        return 1
    return 0


def _decode_binary_claim(value: Any, *, allow_int_seq: bool = False) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if allow_int_seq and isinstance(value, Sequence) and not isinstance(value, str):
        items = []
        for elem in value:
            if not isinstance(elem, int) or isinstance(elem, bool) or not (0 <= elem <= 255):
                raise ValueError("byte sequence elements must be ints in [0, 255]")
            items.append(elem)
        return bytes(items)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("binary claim string must be non-empty")
        if text.lower().startswith("0x"):
            hex_str = text[2:]
            if len(hex_str) % 2 != 0 or not _HEX_RE.fullmatch(hex_str):
                raise ValueError("invalid 0x-prefixed hex claim")
            return bytes.fromhex(hex_str)
        if len(text) % 2 == 0 and len(text) in (32, 64, 96, 128) and _HEX_RE.fullmatch(text):
            return bytes.fromhex(text)
        padded = text + ("=" * ((4 - len(text) % 4) % 4))
        for decoder in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                if decoder is base64.b64decode:
                    return decoder(text, validate=True)
                return decoder(padded.encode("ascii"))
            except (binascii.Error, ValueError):
                continue
        raise ValueError("unable to decode binary claim as hex or base64")
    raise TypeError(f"unsupported binary claim type: {type(value).__name__}")


@dataclass(frozen=True)
class SnpTcbVersion:
    """Decoded AMD SEV-SNP TCB version components (Milan/Genoa and Turin)."""

    boot_loader: int
    tee: int
    snp: int
    microcode: int
    fmc: int = 0
    generation: Optional[str] = None

    def __post_init__(self) -> None:
        for fname in ("boot_loader", "tee", "snp", "microcode", "fmc"):
            val = getattr(self, fname)
            if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 255):
                raise ValueError(f"{fname} must be an integer in [0, 255], got {val!r}")
        if self.generation is not None:
            gen = str(self.generation).strip().lower()
            if gen not in _SNP_GENERATIONS:
                raise ValueError(f"unsupported AMD SEV-SNP generation: {self.generation!r}")
            object.__setattr__(self, "generation", gen)

    def meets_minimum(self, minimum: SnpTcbVersion) -> bool:
        """Return True iff every SVN component is >= ``minimum`` component-wise."""
        return (
            self.fmc >= minimum.fmc
            and self.boot_loader >= minimum.boot_loader
            and self.tee >= minimum.tee
            and self.snp >= minimum.snp
            and self.microcode >= minimum.microcode
        )

    def format_version(self) -> str:
        if self.generation == "turin" or self.fmc > 0:
            return (
                f"fmc={self.fmc},bl={self.boot_loader},tee={self.tee},"
                f"snp={self.snp},ucode={self.microcode}"
            )
        return f"bl={self.boot_loader},tee={self.tee},snp={self.snp},ucode={self.microcode}"


def decode_snp_tcb_version(
    raw_tcb: Union[int, bytes, bytearray, memoryview, str],
    *,
    generation: str,
) -> SnpTcbVersion:
    """Decode a 64-bit AMD SEV-SNP TCB_VERSION for Milan/Genoa or Turin.

    Milan / Genoa layout: ``[7:0]=BL, [15:8]=TEE, [55:48]=SNP, [63:56]=ucode``.
    Turin layout: ``[7:0]=FMC, [15:8]=BL, [23:16]=TEE, [31:24]=SNP, [63:56]=ucode``.
    Fails closed on any unknown processor generation.
    """
    if not isinstance(generation, str) or not generation.strip():
        raise ValueError("AMD SEV-SNP generation must be a non-empty string")
    gen = generation.strip().lower()
    if gen not in _SNP_GENERATIONS:
        raise ValueError(f"unsupported AMD SEV-SNP generation: {generation!r}")

    if isinstance(raw_tcb, int) and not isinstance(raw_tcb, bool):
        if raw_tcb < 0 or raw_tcb >= (1 << 64):
            raise ValueError("raw_tcb integer must fit in unsigned 64 bits")
        val = raw_tcb
    elif isinstance(raw_tcb, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw_tcb)
        if len(raw_bytes) != 8:
            raise ValueError(f"raw_tcb bytes must be 8 bytes, got {len(raw_bytes)}")
        val = int.from_bytes(raw_bytes, "little")
    elif isinstance(raw_tcb, str):
        text = raw_tcb.strip()
        if text.lower().startswith("0x"):
            text = text[2:]
        if not text or len(text) > 16 or not _HEX_RE.fullmatch(text):
            raise ValueError(f"invalid hexadecimal raw_tcb: {raw_tcb!r}")
        val = int(text, 16)
    else:
        raise TypeError(f"unsupported raw_tcb type: {type(raw_tcb).__name__}")

    if gen in ("milan", "genoa"):
        return SnpTcbVersion(
            boot_loader=(val >> 0) & 0xFF,
            tee=(val >> 8) & 0xFF,
            snp=(val >> 48) & 0xFF,
            microcode=(val >> 56) & 0xFF,
            fmc=0,
            generation=gen,
        )
    return SnpTcbVersion(
        fmc=(val >> 0) & 0xFF,
        boot_loader=(val >> 8) & 0xFF,
        tee=(val >> 16) & 0xFF,
        snp=(val >> 24) & 0xFF,
        microcode=(val >> 56) & 0xFF,
        generation=gen,
    )


@dataclass(frozen=True)
class HardwareAttestationClaims:
    """Normalized hardware attestation claims parsed from Intel ITA, NVIDIA NRAS, or SEV-SNP."""

    enclave_type: Optional[str] = None
    provider: str = ""
    issuer: str = ""
    tcb_status: Optional[str] = None
    debug_disabled: Optional[bool] = None
    isv_svn: Optional[int] = None
    product_id: Optional[int] = None
    mr_enclave: Optional[bytes] = None
    mr_signer: Optional[bytes] = None
    tdx_tcb_svn: Optional[bytes] = None
    snp_tcb: Optional[SnpTcbVersion] = None
    snp_generation: Optional[str] = None
    gpu_driver_version: Optional[str] = None
    gpu_vbios_version: Optional[str] = None
    secboot: Optional[bool] = None
    dbgstat: Optional[str] = None
    measres: Optional[str] = None
    hwmodel: Optional[str] = None
    eat_nonce: Optional[str] = None
    report_data: Optional[bytes] = None
    nonce_matched: Optional[bool] = None
    issued_at: Optional[float] = None
    expires_at: Optional[float] = None


@dataclass(frozen=True)
class AttestationPolicy:
    """Fail-closed attestation appraisal policy for hardware TEE quotes and EAT claims."""

    allowed_tcb_statuses: Tuple[str, ...] = ("up_to_date",)
    allow_simulated: bool = False
    require_debug_disabled: bool = True
    min_isv_svn: int = 1
    min_tdx_tcb_svn: Optional[bytes] = None
    min_snp_tcb: Optional[SnpTcbVersion] = None
    min_gpu_driver_version: Optional[str] = None
    min_gpu_vbios_version: Optional[str] = None
    require_gpu_secboot: bool = True
    max_quote_age_s: float = 300.0
    max_future_skew_s: float = 30.0
    min_nonce_bytes: int = 16
    allowed_enclave_types: Optional[Tuple[str, ...]] = None
    require_claims_for_hardware: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.allowed_tcb_statuses, str) or not isinstance(
            self.allowed_tcb_statuses, Iterable
        ):
            raise ValueError("allowed_tcb_statuses must be a non-empty sequence of status strings")
        norm_statuses = tuple(normalize_tcb_status(s) for s in self.allowed_tcb_statuses)
        if not norm_statuses:
            raise ValueError("allowed_tcb_statuses must be non-empty")
        object.__setattr__(self, "allowed_tcb_statuses", norm_statuses)

        if not isinstance(self.min_isv_svn, int) or isinstance(self.min_isv_svn, bool) or self.min_isv_svn < 0:
            raise ValueError("min_isv_svn must be a non-negative integer")
        if self.min_tdx_tcb_svn is not None:
            if not isinstance(self.min_tdx_tcb_svn, (bytes, bytearray, memoryview)):
                raise TypeError("min_tdx_tcb_svn must be 16 bytes")
            svn_bytes = bytes(self.min_tdx_tcb_svn)
            if len(svn_bytes) != 16:
                raise ValueError(f"min_tdx_tcb_svn must be 16 bytes, got {len(svn_bytes)}")
            object.__setattr__(self, "min_tdx_tcb_svn", svn_bytes)
        if self.min_snp_tcb is not None and not isinstance(self.min_snp_tcb, SnpTcbVersion):
            raise TypeError("min_snp_tcb must be an SnpTcbVersion")
        if self.min_gpu_driver_version is not None:
            _parse_decimal_version(self.min_gpu_driver_version)
        if self.min_gpu_vbios_version is not None:
            _parse_hex_version(self.min_gpu_vbios_version)
        if not math.isfinite(self.max_quote_age_s) or self.max_quote_age_s < 0.0:
            raise ValueError("max_quote_age_s must be finite and >= 0")
        if not math.isfinite(self.max_future_skew_s) or self.max_future_skew_s < 0.0:
            raise ValueError("max_future_skew_s must be finite and >= 0")
        if (
            not isinstance(self.min_nonce_bytes, int)
            or isinstance(self.min_nonce_bytes, bool)
            or self.min_nonce_bytes < 0
        ):
            raise ValueError("min_nonce_bytes must be a non-negative integer")
        if self.allowed_enclave_types is not None:
            types = tuple(self.allowed_enclave_types)
            if not types or any(t not in SUPPORTED_ENCLAVES for t in types):
                raise ValueError("allowed_enclave_types must contain valid SUPPORTED_ENCLAVES entries")
            object.__setattr__(self, "allowed_enclave_types", types)


class NonceReplayCache:
    """Thread-safe bounded LRU cache preventing attestation round_nonce replay."""

    def __init__(self, max_size: int = 4096) -> None:
        if not isinstance(max_size, int) or isinstance(max_size, bool) or max_size < 1:
            raise ValueError(f"max_size must be a positive integer, got {max_size!r}")
        self._max_size = int(max_size)
        self._lock = threading.RLock()
        self._entries: OrderedDict[bytes, float] = OrderedDict()

    @property
    def max_size(self) -> int:
        return self._max_size

    @staticmethod
    def _coerce_nonce(nonce: Union[bytes, bytearray, memoryview, str]) -> bytes:
        if isinstance(nonce, (bytes, bytearray, memoryview)):
            return bytes(nonce)
        if isinstance(nonce, str):
            return nonce.encode("utf-8")
        raise TypeError(f"nonce must be bytes-like or str, got {type(nonce).__name__}")

    def __contains__(self, nonce: object) -> bool:
        try:
            key = self._coerce_nonce(nonce)  # type: ignore[arg-type]
        except TypeError:
            return False
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return True
            return False

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def add(self, nonce: Union[bytes, bytearray, memoryview, str]) -> bool:
        """Record ``nonce`` as seen; return True if newly inserted, False if already seen."""
        key = self._coerce_nonce(nonce)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return False
            if len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
            self._entries[key] = time.monotonic()
            return True

    def check_and_add(self, nonce: Union[bytes, bytearray, memoryview, str]) -> bool:
        """Atomically check and insert ``nonce``; return True if fresh, False on replay."""
        return self.add(nonce)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def compute_nras_eat_nonce(report_data: Union[bytes, bytearray, memoryview]) -> str:
    """Compute the 32-byte lowercase hex NRAS ``eat_nonce`` binding 64-byte ``report_data``."""
    if not isinstance(report_data, (bytes, bytearray, memoryview)) or len(report_data) == 0:
        raise ValueError("report_data must be non-empty bytes")
    return hashlib.sha256(bytes(report_data)).hexdigest()


def _resolve_offline_verification_key(verification_key: Any, token_header: Mapping[str, Any]) -> Any:
    if verification_key is None or isinstance(verification_key, (bool, int, float)):
        raise AttestationVerificationError("verification_key must be an asymmetric public key or JWK")
    if isinstance(verification_key, (str, bytes)):
        if not verification_key:
            raise AttestationVerificationError("verification_key must be non-empty")
        return verification_key
    if isinstance(verification_key, Mapping):
        if "keys" in verification_key:
            keys_raw = verification_key["keys"]
            if not isinstance(keys_raw, Sequence) or not keys_raw:
                raise AttestationVerificationError("offline JWKS contains no keys")
            kid = token_header.get("kid")
            selected = None
            if kid is not None:
                for entry in keys_raw:
                    if isinstance(entry, Mapping) and entry.get("kid") == kid:
                        selected = entry
                        break
            elif len(keys_raw) == 1 and isinstance(keys_raw[0], Mapping):
                selected = keys_raw[0]
            if selected is None:
                raise AttestationVerificationError("matching JWK kid not found in offline JWKS")
            jwk_dict = dict(selected)
        else:
            jwk_dict = dict(verification_key)
        if jwk_dict.get("kty") == "oct":
            raise AttestationVerificationError("symmetric oct JWK is not permitted for EAT verification")
        return jwt.PyJWK.from_dict(jwk_dict).key
    return verification_key


def _normalize_enclave_name(raw_type: Any) -> Optional[str]:
    if not isinstance(raw_type, str) or not raw_type.strip():
        return None
    norm = raw_type.strip().lower().replace("-", "_")
    mapping = {
        "tdx": "intel_tdx",
        "intel_tdx": "intel_tdx",
        "snp": "amd_sev_snp",
        "sev_snp": "amd_sev_snp",
        "amd_sev_snp": "amd_sev_snp",
        "nvgpu": "nvidia_confidential_gpu",
        "gpu": "nvidia_confidential_gpu",
        "nvidia_confidential_gpu": "nvidia_confidential_gpu",
        "simulated_tee": "simulated_tee",
    }
    return mapping.get(norm)


def verify_eat_jwt_claims(
    eat_jwt: str,
    verification_key: Any,
    *,
    allowed_algorithms: Sequence[str] = ("ES384", "RS256"),
    expected_issuer: Optional[str] = None,
    expected_audience: Optional[Union[str, Sequence[str]]] = None,
    expected_report_data: Optional[bytes] = None,
    expected_nonce: Optional[Union[bytes, str]] = None,
    allowed_tcb_statuses: Optional[Sequence[str]] = ("up_to_date",),
    leeway_seconds: float = 30.0,
    require_exp: bool = True,
) -> HardwareAttestationClaims:
    """Verify an Intel ITA or NVIDIA NRAS EAT JWT strictly offline via PyJWT.

    Forbids network JWKS fetching and restricts algorithms to ``<= {"ES384", "RS256"}``.
    """
    try:
        if not isinstance(eat_jwt, str) or not eat_jwt.strip():
            raise AttestationVerificationError("eat_jwt must be a non-empty JWT string")
        if isinstance(allowed_algorithms, str) or not isinstance(allowed_algorithms, Sequence):
            raise AttestationVerificationError("allowed_algorithms must be a sequence of algorithm names")
        algs = tuple(allowed_algorithms)
        if not algs or not set(algs).issubset(ALLOWED_EAT_JWT_ALGORITHMS):
            raise AttestationVerificationError(
                f"allowed_algorithms must be a non-empty subset of {sorted(ALLOWED_EAT_JWT_ALGORITHMS)}"
            )
        if not math.isfinite(leeway_seconds) or leeway_seconds < 0.0:
            raise AttestationVerificationError("leeway_seconds must be finite and >= 0")

        header = jwt.get_unverified_header(eat_jwt)
        alg = header.get("alg")
        if alg not in algs:
            raise AttestationVerificationError(f"disallowed EAT JWT algorithm: {alg!r}")

        key_obj = _resolve_offline_verification_key(verification_key, header)

        required_claims = ["exp"] if require_exp else []
        decode_options: Dict[str, Any] = {"verify_aud": expected_audience is not None}
        decode_kwargs: Dict[str, Any] = {
            "algorithms": list(algs),
            "leeway": float(leeway_seconds),
        }
        if expected_audience is not None:
            if isinstance(expected_audience, str) and not expected_audience.strip():
                raise AttestationVerificationError("expected_audience must be non-empty when provided")
            decode_kwargs["audience"] = expected_audience
            required_claims.append("aud")
        if expected_issuer is not None:
            if not isinstance(expected_issuer, str) or not expected_issuer.strip():
                raise AttestationVerificationError("expected_issuer must be non-empty when provided")
            decode_kwargs["issuer"] = expected_issuer
            required_claims.append("iss")
        if required_claims:
            decode_options["require"] = required_claims
        decode_kwargs["options"] = decode_options

        claims = jwt.decode(eat_jwt, key_obj, **decode_kwargs)
        if not isinstance(claims, Mapping):
            raise AttestationVerificationError("decoded EAT JWT claims must be a JSON object")

        if "x-nvidia-overall-att-result" in claims:
            overall = claims["x-nvidia-overall-att-result"]
            if type(overall) is not bool or not overall:
                raise AttestationVerificationError("NRAS x-nvidia-overall-att-result is not True")

        gpu_records: list[Mapping[str, Any]] = []
        if "submods" in claims:
            submods = claims["submods"]
            if not isinstance(submods, Mapping) or not submods:
                raise AttestationVerificationError("EAT submods must be a non-empty mapping")
            for sub_val in submods.values():
                if not isinstance(sub_val, Mapping):
                    raise AttestationVerificationError("EAT submods entries must be claim mappings")
                gpu_records.append(sub_val)
        elif "nvgpu" in claims and isinstance(claims["nvgpu"], Mapping):
            gpu_records.append(claims["nvgpu"])

        nras_keys = {
            "measres",
            "secboot",
            "dbgstat",
            "x-nvidia-gpu-driver-version",
            "x-nvidia-gpu-vbios-version",
            "gpu_driver_version",
            "gpu_vbios_version",
            "hwmodel",
        }
        is_nras = (
            "x-nvidia-overall-att-result" in claims
            or bool(gpu_records)
            or any(k in claims for k in nras_keys)
        )

        measres_val: Optional[str] = None
        secboot_val: Optional[bool] = None
        dbgstat_val: Optional[str] = None
        gpu_driver: Optional[str] = None
        gpu_vbios: Optional[str] = None
        hwmodel: Optional[str] = None
        debug_disabled: Optional[bool] = None

        if is_nras:
            targets = gpu_records if gpu_records else [claims]
            for rec in targets:
                m_res = rec.get("measres")
                s_boot = rec.get("secboot")
                d_stat = rec.get("dbgstat")
                if not isinstance(m_res, str) or m_res != "success":
                    raise AttestationVerificationError(f"NRAS measres must equal 'success', got {m_res!r}")
                if type(s_boot) is not bool or s_boot is not True:
                    raise AttestationVerificationError(f"NRAS secboot must be True, got {s_boot!r}")
                if not isinstance(d_stat, str) or d_stat != "disabled":
                    raise AttestationVerificationError(f"NRAS dbgstat must equal 'disabled', got {d_stat!r}")

                drv = rec.get(
                    "x-nvidia-gpu-driver-version",
                    rec.get("gpu_driver_version", rec.get("driver_version")),
                )
                vb = rec.get(
                    "x-nvidia-gpu-vbios-version",
                    rec.get("gpu_vbios_version", rec.get("vbios_version")),
                )
                if drv is not None:
                    if not isinstance(drv, str):
                        raise AttestationVerificationError("GPU driver version must be a string")
                    _parse_decimal_version(drv)
                    if gpu_driver is None:
                        gpu_driver = drv.strip()
                if vb is not None:
                    if not isinstance(vb, str):
                        raise AttestationVerificationError("GPU VBIOS version must be a string")
                    _parse_hex_version(vb)
                    if gpu_vbios is None:
                        gpu_vbios = vb.strip()
                if hwmodel is None and rec.get("hwmodel") is not None:
                    hwmodel = str(rec["hwmodel"])

            measres_val = "success"
            secboot_val = True
            dbgstat_val = "disabled"
            debug_disabled = True

        # Intel ITA / TDX / SEV-SNP fields
        for dbg_key in ("tdx_is_debuggable", "tdx_attributes_debug", "sgx_is_debuggable"):
            if dbg_key in claims:
                flag = claims[dbg_key]
                if type(flag) is not bool:
                    raise AttestationVerificationError(f"{dbg_key} must be a boolean")
                if flag is True:
                    raise AttestationVerificationError(f"debuggable enclave rejected ({dbg_key}=True)")
                debug_disabled = True
        if "debug_disabled" in claims:
            flag = claims["debug_disabled"]
            if type(flag) is not bool:
                raise AttestationVerificationError("debug_disabled must be a boolean")
            if flag is False:
                raise AttestationVerificationError("debug-enabled enclave rejected (debug_disabled=False)")
            debug_disabled = True

        raw_tcb_status = claims.get("attester_tcb_status", claims.get("tcb_status"))
        tcb_status_val: Optional[str] = None
        if raw_tcb_status is not None:
            tcb_status_val = normalize_tcb_status(str(raw_tcb_status))
            if allowed_tcb_statuses is not None:
                norm_allowed = {normalize_tcb_status(s) for s in allowed_tcb_statuses}
                if tcb_status_val not in norm_allowed:
                    raise AttestationVerificationError(
                        f"EAT TCB status {raw_tcb_status!r} rejected by policy"
                    )

        raw_tdx_svn = claims.get(
            "tdx_tee_tcb_svn", claims.get("attester_tcb_svn", claims.get("tdx_tcb_svn"))
        )
        tdx_tcb_svn_val: Optional[bytes] = None
        if raw_tdx_svn is not None:
            tdx_tcb_svn_val = _decode_binary_claim(raw_tdx_svn, allow_int_seq=True)
            if len(tdx_tcb_svn_val) != 16:
                raise AttestationVerificationError(
                    f"tdx_tcb_svn must be 16 bytes, got {len(tdx_tcb_svn_val)}"
                )

        snp_gen = claims.get("snp_generation", claims.get("generation"))
        raw_snp = claims.get("snp_tcb", claims.get("sev_snp_tcb", claims.get("reported_tcb", claims.get("current_tcb"))))
        snp_tcb_val: Optional[SnpTcbVersion] = None
        if raw_snp is not None:
            if isinstance(raw_snp, Mapping):
                snp_tcb_val = SnpTcbVersion(
                    boot_loader=int(raw_snp["boot_loader"]),
                    tee=int(raw_snp["tee"]),
                    snp=int(raw_snp["snp"]),
                    microcode=int(raw_snp["microcode"]),
                    fmc=int(raw_snp.get("fmc", 0)),
                    generation=str(snp_gen) if snp_gen is not None else raw_snp.get("generation"),
                )
            else:
                if snp_gen is None:
                    raise AttestationVerificationError("snp_generation is required to decode raw SEV-SNP TCB")
                snp_tcb_val = decode_snp_tcb_version(raw_snp, generation=str(snp_gen))

        isv_svn_raw = claims.get("attester_isvsvn", claims.get("tdx_isvsvn", claims.get("isv_svn")))
        isv_svn_val = None
        if isv_svn_raw is not None:
            if isinstance(isv_svn_raw, bool):
                raise AttestationVerificationError("isv_svn must be an integer")
            isv_svn_val = int(isv_svn_raw)

        prod_id_raw = claims.get("attester_isvprodid", claims.get("tdx_isvprodid", claims.get("product_id")))
        prod_id_val = None
        if prod_id_raw is not None:
            if isinstance(prod_id_raw, bool):
                raise AttestationVerificationError("product_id must be an integer")
            prod_id_val = int(prod_id_raw)

        mr_enclave_raw = claims.get("tdx_mrtd", claims.get("attester_measurement", claims.get("mr_enclave")))
        mr_enclave_val = _decode_binary_claim(mr_enclave_raw) if mr_enclave_raw is not None else None
        mr_signer_raw = claims.get("tdx_mrsignerseam", claims.get("tdx_mrseam", claims.get("attester_mrsigner", claims.get("mr_signer"))))
        mr_signer_val = _decode_binary_claim(mr_signer_raw) if mr_signer_raw is not None else None

        eat_nonce_raw = claims.get("eat_nonce", claims.get("nonce"))
        eat_nonce_val: Optional[str] = None
        if eat_nonce_raw is not None:
            if not isinstance(eat_nonce_raw, str) or not eat_nonce_raw.strip():
                raise AttestationVerificationError("eat_nonce must be a non-empty string")
            eat_nonce_val = eat_nonce_raw.strip().lower().removeprefix("0x")

        held_raw = claims.get(
            "attester_held_data",
            claims.get("tdx_report_data", claims.get("attester_runtime_data", claims.get("report_data"))),
        )
        report_data_val = _decode_binary_claim(held_raw) if held_raw is not None else None

        nonce_matched: Optional[bool] = None
        if expected_report_data is not None or expected_nonce is not None:
            matched = False
            if expected_report_data is not None:
                exp_rd = bytes(expected_report_data)
                exp_eat = compute_nras_eat_nonce(exp_rd)
                if eat_nonce_val is not None:
                    if hmac.compare_digest(eat_nonce_val, exp_eat) or (
                        len(exp_rd) == 32 and hmac.compare_digest(eat_nonce_val, exp_rd.hex())
                    ):
                        matched = True
                if report_data_val is not None and hmac.compare_digest(report_data_val, exp_rd):
                    matched = True
            if expected_nonce is not None:
                if isinstance(expected_nonce, (bytes, bytearray, memoryview)):
                    exp_b = bytes(expected_nonce)
                    exp_hex = exp_b.hex()
                    exp_nras = compute_nras_eat_nonce(exp_b)
                    if eat_nonce_val is not None and (
                        hmac.compare_digest(eat_nonce_val, exp_hex)
                        or hmac.compare_digest(eat_nonce_val, exp_nras)
                    ):
                        matched = True
                    if report_data_val is not None and hmac.compare_digest(report_data_val, exp_b):
                        matched = True
                elif isinstance(expected_nonce, str):
                    exp_s = expected_nonce.strip().lower().removeprefix("0x")
                    if eat_nonce_val is not None and hmac.compare_digest(eat_nonce_val, exp_s):
                        matched = True
                else:
                    raise TypeError("expected_nonce must be bytes or str")
            if not matched:
                raise AttestationVerificationError("EAT JWT nonce / report_data mismatch")
            nonce_matched = True

        enclave_type = _normalize_enclave_name(claims.get("attester_type"))
        if enclave_type is None:
            if is_nras:
                enclave_type = "nvidia_confidential_gpu"
            elif snp_tcb_val is not None:
                enclave_type = "amd_sev_snp"
            elif tdx_tcb_svn_val is not None or any(k.startswith("tdx_") for k in claims):
                enclave_type = "intel_tdx"

        if is_nras and enclave_type == "intel_tdx":
            provider = "intel_ita+nvidia_nras"
        elif is_nras:
            provider = "nvidia_nras"
        elif enclave_type == "intel_tdx" or "attester_type" in claims or "attester_tcb_status" in claims:
            provider = "intel_ita"
        elif enclave_type == "amd_sev_snp":
            provider = "amd_sev_snp"
        else:
            provider = "eat_jwt"

        iat_val = claims.get("iat")
        exp_val = claims.get("exp")
        return HardwareAttestationClaims(
            enclave_type=enclave_type,
            provider=provider,
            issuer=str(claims.get("iss") or ""),
            tcb_status=tcb_status_val,
            debug_disabled=debug_disabled,
            isv_svn=isv_svn_val,
            product_id=prod_id_val,
            mr_enclave=mr_enclave_val,
            mr_signer=mr_signer_val,
            tdx_tcb_svn=tdx_tcb_svn_val,
            snp_tcb=snp_tcb_val,
            snp_generation=str(snp_gen).strip().lower() if snp_gen is not None else None,
            gpu_driver_version=gpu_driver,
            gpu_vbios_version=gpu_vbios,
            secboot=secboot_val,
            dbgstat=dbgstat_val,
            measres=measres_val,
            hwmodel=hwmodel,
            eat_nonce=eat_nonce_val,
            report_data=report_data_val,
            nonce_matched=nonce_matched,
            issued_at=float(iat_val) if isinstance(iat_val, (int, float)) and not isinstance(iat_val, bool) else None,
            expires_at=float(exp_val) if isinstance(exp_val, (int, float)) and not isinstance(exp_val, bool) else None,
        )
    except AttestationVerificationError:
        raise
    except (jwt.PyJWTError, TypeError, ValueError, KeyError) as exc:
        raise AttestationVerificationError(str(exc) or exc.__class__.__name__) from exc


def _enforce_policy_and_claims(
    envelope: AttestedTranscriptEnvelope,
    *,
    policy: Optional[AttestationPolicy],
    claims: Optional[HardwareAttestationClaims],
    require_debug_disabled: bool,
    now: Optional[float],
) -> None:
    q = envelope.quote
    effective_debug_disabled = (
        bool(policy.require_debug_disabled) if policy is not None else bool(require_debug_disabled)
    )

    if claims is not None:
        if claims.enclave_type is not None and claims.enclave_type != q.enclave_type:
            raise AttestationVerificationError(
                f"claims enclave_type {claims.enclave_type!r} != quote enclave_type {q.enclave_type!r}"
            )
        if claims.nonce_matched is False:
            raise AttestationVerificationError("claims nonce binding failed")
        if claims.eat_nonce is not None:
            exp_eat = compute_nras_eat_nonce(q.report_data)
            norm_eat = claims.eat_nonce.strip().lower().removeprefix("0x")
            if not hmac.compare_digest(norm_eat, exp_eat):
                raise AttestationVerificationError("claims eat_nonce does not match quote report_data")
        if claims.report_data is not None and not hmac.compare_digest(claims.report_data, q.report_data):
            raise AttestationVerificationError("claims report_data does not match quote report_data")
        if effective_debug_disabled:
            if claims.debug_disabled is False:
                raise AttestationVerificationError("claims indicate debug-enabled enclave")
            if claims.dbgstat is not None and claims.dbgstat != "disabled":
                raise AttestationVerificationError(f"claims dbgstat {claims.dbgstat!r} != 'disabled'")
        if claims.measres is not None and claims.measres != "success":
            raise AttestationVerificationError(f"claims measres {claims.measres!r} != 'success'")
        if policy is None and claims.tcb_status is not None:
            if normalize_tcb_status(claims.tcb_status) != "up_to_date":
                raise AttestationVerificationError(f"claims TCB status {claims.tcb_status!r} rejected")
        if policy is None and (
            q.enclave_type == "nvidia_confidential_gpu" or claims.provider == "nvidia_nras"
        ):
            if claims.secboot is False:
                raise AttestationVerificationError("GPU claims secboot is False")

    if policy is None:
        return

    if not policy.allow_simulated and q.enclave_type == "simulated_tee":
        raise AttestationVerificationError("simulated_tee rejected by attestation policy")
    if policy.allowed_enclave_types is not None and q.enclave_type not in policy.allowed_enclave_types:
        raise AttestationVerificationError(
            f"enclave_type {q.enclave_type!r} not allowed by attestation policy"
        )
    if len(envelope.round_nonce) < policy.min_nonce_bytes:
        raise AttestationVerificationError(
            f"round_nonce too short ({len(envelope.round_nonce)} < {policy.min_nonce_bytes} bytes)"
        )

    if not isinstance(q.quote_timestamp, (int, float)) or isinstance(q.quote_timestamp, bool) or not math.isfinite(q.quote_timestamp):
        raise AttestationVerificationError("quote_timestamp must be a finite number")
    check_now = time.time() if now is None else float(now)
    if q.quote_timestamp > check_now + policy.max_future_skew_s:
        raise AttestationVerificationError("quote_timestamp exceeds max_future_skew_s")
    if (check_now - q.quote_timestamp) > policy.max_quote_age_s:
        raise AttestationVerificationError("quote_timestamp expired (exceeds max_quote_age_s)")

    if q.measurement.isv_svn < policy.min_isv_svn:
        raise AttestationVerificationError(
            f"quote isv_svn {q.measurement.isv_svn} < policy min_isv_svn {policy.min_isv_svn}"
        )

    try:
        q_tcb = normalize_tcb_status(q.measurement.tcb_status)
    except ValueError as exc:
        raise AttestationVerificationError(str(exc)) from exc
    if q_tcb not in policy.allowed_tcb_statuses:
        raise AttestationVerificationError(
            f"quote tcb_status {q.measurement.tcb_status!r} not in {policy.allowed_tcb_statuses}"
        )

    if policy.require_claims_for_hardware and q.enclave_type != "simulated_tee" and claims is None:
        raise AttestationVerificationError("hardware attestation claims required by policy")

    if claims is not None:
        if claims.tcb_status is not None:
            try:
                c_tcb = normalize_tcb_status(claims.tcb_status)
            except ValueError as exc:
                raise AttestationVerificationError(str(exc)) from exc
            if c_tcb not in policy.allowed_tcb_statuses:
                raise AttestationVerificationError(
                    f"claims tcb_status {claims.tcb_status!r} not in {policy.allowed_tcb_statuses}"
                )
        if claims.isv_svn is not None and claims.isv_svn < policy.min_isv_svn:
            raise AttestationVerificationError(
                f"claims isv_svn {claims.isv_svn} < policy min_isv_svn {policy.min_isv_svn}"
            )
        if claims.issued_at is not None and claims.issued_at > check_now + policy.max_future_skew_s:
            raise AttestationVerificationError("claims iat exceeds max_future_skew_s")
        is_gpu_claims = (
            q.enclave_type == "nvidia_confidential_gpu"
            or "nvidia_nras" in claims.provider
            or claims.measres is not None
            or claims.dbgstat is not None
            or claims.secboot is not None
            or claims.gpu_driver_version is not None
            or claims.gpu_vbios_version is not None
        )
        if is_gpu_claims:
            if claims.measres != "success":
                raise AttestationVerificationError("GPU claims require measres == 'success'")
            if policy.require_gpu_secboot and claims.secboot is not True:
                raise AttestationVerificationError("GPU claims require secboot is True")
            if policy.require_debug_disabled and claims.dbgstat != "disabled":
                raise AttestationVerificationError("GPU claims require dbgstat == 'disabled'")

    if policy.min_tdx_tcb_svn is not None:
        if claims is None or claims.tdx_tcb_svn is None or len(claims.tdx_tcb_svn) != 16:
            raise AttestationVerificationError("16-byte tdx_tcb_svn claims required by policy")
        if any(a < m for a, m in zip(claims.tdx_tcb_svn, policy.min_tdx_tcb_svn)):
            raise AttestationVerificationError("TDX TCB SVN component below minimum policy")

    if policy.min_snp_tcb is not None:
        if claims is None or claims.snp_tcb is None:
            raise AttestationVerificationError("AMD SEV-SNP TCB claims required by policy")
        if not claims.snp_tcb.meets_minimum(policy.min_snp_tcb):
            raise AttestationVerificationError("AMD SEV-SNP TCB version below minimum policy")

    if policy.min_gpu_driver_version is not None:
        if claims is None or claims.gpu_driver_version is None:
            raise AttestationVerificationError("GPU driver version claims required by policy")
        try:
            drv_actual = _parse_decimal_version(claims.gpu_driver_version)
            drv_min = _parse_decimal_version(policy.min_gpu_driver_version)
        except ValueError as exc:
            raise AttestationVerificationError(str(exc)) from exc
        if _compare_version_tuples(drv_actual, drv_min) < 0:
            raise AttestationVerificationError(
                f"GPU driver version {claims.gpu_driver_version!r} < {policy.min_gpu_driver_version!r}"
            )

    if policy.min_gpu_vbios_version is not None:
        if claims is None or claims.gpu_vbios_version is None:
            raise AttestationVerificationError("GPU VBIOS version claims required by policy")
        try:
            vb_actual = _parse_hex_version(claims.gpu_vbios_version)
            vb_min = _parse_hex_version(policy.min_gpu_vbios_version)
        except ValueError as exc:
            raise AttestationVerificationError(str(exc)) from exc
        if _compare_version_tuples(vb_actual, vb_min) < 0:
            raise AttestationVerificationError(
                f"GPU VBIOS version {claims.gpu_vbios_version!r} < {policy.min_gpu_vbios_version!r}"
            )


def verify_attested_envelope(
    envelope: AttestedTranscriptEnvelope,
    *,
    expected_measurement: Optional[EnclaveMeasurement] = None,
    root_public_key: Optional[bytes] = None,
    root_hmac_key: Optional[bytes] = None,
    transcript_hmac_key: Optional[bytes] = None,
    expected_session_id: Optional[str] = None,
    expected_round: Optional[int] = None,
    expected_nonce: Optional[bytes] = None,
    expected_output: Optional[Union[torch.Tensor, OrderedDict[str, torch.Tensor]]] = None,
    require_debug_disabled: bool = True,
    raise_on_error: bool = True,
    policy: Optional[AttestationPolicy] = None,
    claims: Optional[HardwareAttestationClaims] = None,
    eat_jwt: Optional[str] = None,
    eat_verification_key: Any = None,
    eat_allowed_algorithms: Sequence[str] = ("ES384", "RS256"),
    eat_expected_issuer: Optional[str] = None,
    eat_expected_audience: Optional[Union[str, Sequence[str]]] = None,
    seen_nonces: Optional[Union[NonceReplayCache, set]] = None,
    now: Optional[float] = None,
) -> bool:
    """Verify enclave quote measurement, report_data nonce binding, policy, and transcript."""
    try:
        nonce_bytes = bytes(envelope.round_nonce)
        if seen_nonces is not None and nonce_bytes in seen_nonces:
            raise AttestationVerificationError("replay detected: round_nonce already seen")

        q = envelope.quote
        if q.enclave_type not in SUPPORTED_ENCLAVES or q.measurement.enclave_type not in SUPPORTED_ENCLAVES:
            raise AttestationVerificationError(f"unsupported enclave_type: {q.enclave_type!r}")
        if q.enclave_type != q.measurement.enclave_type:
            raise AttestationVerificationError(
                f"quote enclave_type {q.enclave_type!r} != measurement enclave_type {q.measurement.enclave_type!r}"
            )
        effective_debug_disabled = (
            bool(policy.require_debug_disabled) if policy is not None else bool(require_debug_disabled)
        )
        if effective_debug_disabled and not q.measurement.debug_disabled:
            raise AttestationVerificationError("debug-enabled enclave measurement rejected")
        if expected_measurement is not None and q.measurement != expected_measurement:
            raise AttestationVerificationError("enclave measurement mismatch")
        if expected_session_id is not None and envelope.session_id != expected_session_id:
            raise AttestationVerificationError("session_id mismatch")
        if expected_round is not None and envelope.round_index != int(expected_round):
            raise AttestationVerificationError("round_index mismatch")
        if expected_nonce is not None and not hmac.compare_digest(envelope.round_nonce, expected_nonce):
            raise AttestationVerificationError("round_nonce mismatch")

        expected_rd = compute_report_data(
            envelope.enclave_public_key,
            envelope.session_id,
            envelope.round_index,
            envelope.round_nonce,
        )
        if not hmac.compare_digest(q.report_data, expected_rd):
            raise AttestationVerificationError("quote report_data binding mismatch")

        q_payload = _quote_signing_payload(
            q.enclave_type, q.measurement, q.report_data, q.quote_timestamp, q.hardware_root_id
        )
        if q.auth_scheme == "hmac_sha256":
            if root_hmac_key is None:
                raise AttestationVerificationError("root_hmac_key required for hmac_sha256 quote")
            exp_q_sig = hmac.new(root_hmac_key, q_payload, hashlib.sha256).digest()
            if not hmac.compare_digest(q.quote_signature, exp_q_sig):
                raise AttestationVerificationError("invalid quote HMAC signature")
        elif q.auth_scheme == "ed25519":
            if root_public_key is None:
                raise AttestationVerificationError("root_public_key required for ed25519 quote")
            try:
                Ed25519PublicKey.from_public_bytes(root_public_key).verify(q.quote_signature, q_payload)
            except (InvalidSignature, ValueError) as exc:
                raise AttestationVerificationError("invalid Ed25519 quote signature") from exc
        else:
            raise AttestationVerificationError(f"unsupported quote auth_scheme: {q.auth_scheme!r}")

        if expected_output is not None:
            exp_out_digest = _digest_output_value(expected_output)
            if not hmac.compare_digest(envelope.output_digest, exp_out_digest):
                raise AttestationVerificationError("output_digest does not match aggregated output")

        exp_t_digest = compute_transcript_digest(
            session_id=envelope.session_id,
            round_index=envelope.round_index,
            round_nonce=envelope.round_nonce,
            aggregation_rule=envelope.aggregation_rule,
            trim_ratio=envelope.trim_ratio,
            num_clients=envelope.num_clients,
            padded_size=envelope.padded_size,
            dimension=envelope.dimension,
            input_digest=envelope.input_digest,
            output_digest=envelope.output_digest,
            measurement=q.measurement,
            enclave_public_key=envelope.enclave_public_key,
        )
        if not hmac.compare_digest(envelope.transcript_digest, exp_t_digest):
            raise AttestationVerificationError("transcript_digest mismatch")

        try:
            Ed25519PublicKey.from_public_bytes(envelope.enclave_public_key).verify(
                envelope.transcript_signature, envelope.transcript_digest
            )
        except (InvalidSignature, ValueError) as exc:
            raise AttestationVerificationError("invalid enclave transcript Ed25519 signature") from exc

        if transcript_hmac_key is not None:
            if envelope.transcript_hmac is None:
                raise AttestationVerificationError("missing transcript_hmac")
            exp_hmac = hmac.new(transcript_hmac_key, envelope.transcript_digest, hashlib.sha256).digest()
            if not hmac.compare_digest(envelope.transcript_hmac, exp_hmac):
                raise AttestationVerificationError("invalid transcript_hmac")

        resolved_claims = claims
        if eat_jwt is not None:
            if claims is not None:
                raise AttestationVerificationError("supply either claims or eat_jwt, not both")
            if eat_verification_key is None:
                raise AttestationVerificationError("eat_verification_key required when eat_jwt is provided")
            resolved_claims = verify_eat_jwt_claims(
                eat_jwt,
                eat_verification_key,
                allowed_algorithms=eat_allowed_algorithms,
                expected_issuer=eat_expected_issuer,
                expected_audience=eat_expected_audience,
                expected_report_data=q.report_data,
                allowed_tcb_statuses=policy.allowed_tcb_statuses if policy is not None else ("up_to_date",),
                leeway_seconds=policy.max_future_skew_s if policy is not None else 30.0,
            )

        _enforce_policy_and_claims(
            envelope,
            policy=policy,
            claims=resolved_claims,
            require_debug_disabled=require_debug_disabled,
            now=now,
        )

        # Commit nonce to replay cache ONLY after every verification check has passed.
        if seen_nonces is not None:
            if isinstance(seen_nonces, NonceReplayCache):
                if not seen_nonces.add(nonce_bytes):
                    raise AttestationVerificationError("replay detected: round_nonce already seen")
            else:
                if nonce_bytes in seen_nonces:
                    raise AttestationVerificationError("replay detected: round_nonce already seen")
                seen_nonces.add(nonce_bytes)
        return True
    except AttestationVerificationError:
        if raise_on_error:
            raise
        return False


def build_compliance_tee_attestation(
    envelope: AttestedTranscriptEnvelope,
    *,
    policy: Optional[AttestationPolicy] = None,
    model_sha256: str = "",
    **verify_kwargs: Any,
) -> "TEEAttestation":
    """Verify ``envelope`` under ``policy`` (defaulting to ``AttestationPolicy()``) and build ``TEEAttestation``."""
    effective_policy = AttestationPolicy() if policy is None else policy
    kwargs = dict(verify_kwargs)
    kwargs.pop("raise_on_error", None)
    verify_attested_envelope(
        envelope,
        policy=effective_policy,
        raise_on_error=True,
        **kwargs,
    )

    resolved_claims: Optional[HardwareAttestationClaims] = kwargs.get("claims")
    if resolved_claims is None and kwargs.get("eat_jwt") is not None and kwargs.get("eat_verification_key") is not None:
        resolved_claims = verify_eat_jwt_claims(
            kwargs["eat_jwt"],
            kwargs["eat_verification_key"],
            allowed_algorithms=kwargs.get("eat_allowed_algorithms", ("ES384", "RS256")),
            expected_issuer=kwargs.get("eat_expected_issuer"),
            expected_audience=kwargs.get("eat_expected_audience"),
            expected_report_data=envelope.quote.report_data,
            allowed_tcb_statuses=effective_policy.allowed_tcb_statuses,
            leeway_seconds=effective_policy.max_future_skew_s,
        )

    from fedlearn.watermarking.compliance_card import TEEAttestation

    q = envelope.quote
    m = q.measurement
    return TEEAttestation(
        verified=True,
        enclave_type=str(q.enclave_type),
        round_index=int(envelope.round_index),
        model_sha256=str(model_sha256),
        session_id=str(envelope.session_id),
        aggregation_rule=str(envelope.aggregation_rule),
        mr_enclave_hex=m.mr_enclave.hex(),
        mr_signer_hex=m.mr_signer.hex(),
        product_id=int(m.product_id),
        isv_svn=int(m.isv_svn),
        debug_disabled=bool(m.debug_disabled),
        tcb_status=normalize_tcb_status(m.tcb_status),
        hardware_root_id=str(q.hardware_root_id),
        auth_scheme=str(q.auth_scheme),
        quote_timestamp=float(q.quote_timestamp),
        round_nonce_hex=envelope.round_nonce.hex(),
        report_data_hex=q.report_data.hex(),
        input_digest_hex=envelope.input_digest.hex(),
        output_digest_hex=envelope.output_digest.hex(),
        transcript_digest_hex=envelope.transcript_digest.hex(),
        enclave_public_key_hex=envelope.enclave_public_key.hex(),
        num_clients=int(envelope.num_clients),
        padded_size=int(envelope.padded_size),
        dimension=int(envelope.dimension),
        trim_ratio=float(envelope.trim_ratio),
        claims_provider=resolved_claims.provider if resolved_claims is not None else None,
        claims_issuer=resolved_claims.issuer if resolved_claims is not None else None,
        claims_hw_model=resolved_claims.hwmodel if resolved_claims is not None else None,
        claims_gpu_driver_version=(
            resolved_claims.gpu_driver_version if resolved_claims is not None else None
        ),
        claims_gpu_vbios_version=(
            resolved_claims.gpu_vbios_version if resolved_claims is not None else None
        ),
        claims_gpu_secboot=resolved_claims.secboot if resolved_claims is not None else None,
        claims_snp_tcb=(
            resolved_claims.snp_tcb.format_version()
            if resolved_claims is not None and resolved_claims.snp_tcb is not None
            else None
        ),
        claims_nonce_matched=(
            resolved_claims.nonce_matched if resolved_claims is not None else None
        ),
    )
