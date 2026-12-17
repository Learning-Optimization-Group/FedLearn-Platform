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

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import hmac
import math
import secrets
import time
from typing import Optional, Sequence, Tuple, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import numpy as np
import torch

__all__ = [
    "SUPPORTED_ENCLAVES",
    "AttestationVerificationError",
    "EnclaveMeasurement",
    "AttestationQuote",
    "AttestedTranscriptEnvelope",
    "AttestedTeeAggregator",
    "oblivious_bitonic_sort",
    "oblivious_bitonic_trimmed_mean",
    "oblivious_bitonic_median",
    "compute_report_data",
    "compute_transcript_digest",
    "verify_attested_envelope",
]

SUPPORTED_ENCLAVES = frozenset({
    "intel_tdx",
    "amd_sev_snp",
    "nvidia_confidential_gpu",
    "simulated_tee",
})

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
) -> bool:
    """Verify enclave quote measurement, report_data nonce binding, and transcript signature."""
    try:
        q = envelope.quote
        if q.enclave_type not in SUPPORTED_ENCLAVES:
            raise AttestationVerificationError(f"unsupported enclave_type: {q.enclave_type!r}")
        if require_debug_disabled and not q.measurement.debug_disabled:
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
        return True
    except AttestationVerificationError:
        if raise_on_error:
            raise
        return False
