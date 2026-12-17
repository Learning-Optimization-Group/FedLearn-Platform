"""P2-2 slices 2 & 3 — LightSecAgg with Pedersen VSS and X25519+AES-GCM transport.

LightSecAgg (So, Guler, Avestimehr, 2021, https://arxiv.org/abs/2109.14236) enables
one-shot dropout recovery by having each client secret-share its own mask so
survivors submit a single summed share vector and the server performs one decode.

Slice 3 extends the module with:
* End-to-end authenticated encrypted share transport via ``security/key_agreement.py``
  (X25519 ECDH + HKDF-SHA256 + AES-GCM with round/sender/recipient AEAD binding).
* Vector Pedersen Verifiable Secret Sharing (VSS) over NIST P-256, detecting
  malicious dealers or corrupted holder shares prior to reconstruction while
  remaining compatible with ``PRIME = 2**31 - 1`` masked wire payloads.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
import secrets
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from fedlearn.security.key_agreement import decrypt_share, derive_shared_key, encrypt_share
from fedlearn.security.verifiable_decomfl import (
    P256_G,
    P256_H,
    P256_N,
    P256_P,
    _INF,
    _derive_generator_point,
    _jadd,
    _jadd_affine,
    _jdouble,
    _mul_comb_gh,
    _strauss_msm,
    _to_affine,
    bytes_to_point,
    point_to_bytes,
)

# 2**31 - 1 is prime (a Mersenne prime), which Shamir requires and slice 1's 2**32 is not.
PRIME = 2 ** 31 - 1


def csprng_uniform_mod_prime(num_scalars: int, prime: int = PRIME) -> torch.Tensor:
    """Generate uniform random int64 integers in [0, prime - 1] using cryptographic OS entropy.

    Draws bytes directly from ``os.urandom`` with unbiased rejection sampling.
    Avoids 32-bit PRNG seed truncation inherent to ``torch.Generator`` on CPU.
    """
    if prime <= 0:
        raise ValueError(f"prime must be positive, got {prime}")
    if prime > 2 ** 31 - 1:
        raise ValueError(f"csprng_uniform_mod_prime currently requires prime <= 2**31 - 1, got {prime}")

    raw = os.urandom(num_scalars * 4)
    arr = np.frombuffer(raw, dtype=np.uint32).copy()
    limit = 2 * prime
    mask = arr >= limit
    while np.any(mask):
        n_needed = int(np.sum(mask))
        arr[mask] = np.frombuffer(os.urandom(n_needed * 4), dtype=np.uint32)
        mask = arr >= limit
    return torch.from_numpy((arr % prime).astype(np.int64))


def _inv(a: int, p: int = PRIME) -> int:
    """Modular inverse via Fermat's little theorem (valid because ``p`` is prime)."""
    val = int(a) % p
    if val == 0:
        raise ZeroDivisionError(f"Cannot invert zero modulo {p}")
    return pow(val, p - 2, p)


def shamir_share(
        secret: torch.Tensor,
        num_shares: int,
        threshold: int,
        seed: Optional[int] = None,
) -> Dict[int, torch.Tensor]:
    """Split ``secret`` (an int64 vector) into ``num_shares`` Shamir shares over ``PRIME``.

    Builds a degree ``threshold - 1`` polynomial per coordinate whose constant term is the secret,
    and evaluates it at ``x = 1..num_shares``. Any ``threshold`` shares reconstruct it; fewer
    reveal nothing.

    Share indices start at 1 because ``x = 0`` evaluates to the secret itself.

    Returns:
        ``{share_index: share_vector}`` for ``share_index`` in ``1..num_shares``.

    Raises:
        ValueError: if ``threshold`` is outside ``[1, num_shares]``.
    """
    if not (1 <= threshold <= num_shares):
        raise ValueError(
            f"threshold must be in [1, num_shares={num_shares}], got threshold={threshold}"
        )

    secret = secret.to(torch.int64) % PRIME
    length = secret.numel()

    # coeffs[0] is the secret; the rest are uniform in the field.
    coeffs = [secret]
    if seed is not None:
        gen = torch.Generator().manual_seed(int(seed))
        for _ in range(threshold - 1):
            coeffs.append(torch.randint(0, PRIME, (length,), generator=gen, dtype=torch.int64))
    else:
        for _ in range(threshold - 1):
            coeffs.append(csprng_uniform_mod_prime(length, PRIME))

    shares: Dict[int, torch.Tensor] = {}
    for x in range(1, num_shares + 1):
        # Horner from the top coefficient down keeps every intermediate inside the field.
        acc = torch.zeros(length, dtype=torch.int64)
        for c in reversed(coeffs):
            acc = (acc * x + c) % PRIME
        shares[x] = acc
    return shares


def shamir_reconstruct(shares: Dict[int, torch.Tensor], threshold: int) -> torch.Tensor:
    """Recover the secret from ``threshold`` or more shares by Lagrange interpolation at ``x=0``.

    Because interpolation is linear, feeding this SUMMED shares recovers the SUM of the underlying
    secrets — which is the property the whole LightSecAgg recovery path is built on.

    Raises:
        ValueError: if fewer than ``threshold`` shares are supplied.
    """
    if len(shares) < threshold:
        raise ValueError(
            f"reconstruction needs at least threshold={threshold} shares, got {len(shares)}"
        )

    xs = sorted(shares.keys())[:threshold]
    length = shares[xs[0]].numel()
    out = torch.zeros(length, dtype=torch.int64)

    for i in xs:
        # Lagrange basis at x = 0: prod_{j != i} (0 - x_j) / (x_i - x_j)
        num, den = 1, 1
        for j in xs:
            if j == i:
                continue
            num = (num * (-j)) % PRIME
            den = (den * (i - j)) % PRIME
        coeff = (num * _inv(den)) % PRIME
        out = (out + shares[i].to(torch.int64) % PRIME * coeff) % PRIME
    return out


# --------------------------------------------------------------------------------------------------
# The protocol, in the order the parties execute it
# --------------------------------------------------------------------------------------------------
def client_mask(client_id: str, round_seed: int, length: int) -> torch.Tensor:
    """Client ``i``'s own random mask ``z_i``, uniform over the field.

    Unlike slice 1's pairwise masks this is INDEPENDENT of the cohort — it does not have to cancel
    against anyone. Removal is handled by reconstruction from shares, which is what lets the scheme
    survive a dropout at all.

    Derived from ``(client_id, round_seed)`` so a client can regenerate it, and so reuse across
    rounds — which would leak the difference of two rounds' inputs — cannot happen by accident.
    """
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    digest = hashlib.sha256(f"{round_seed}|{client_id}".encode()).digest()
    gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") >> 1)
    return torch.randint(0, PRIME, (length,), generator=gen, dtype=torch.int64)


def mask_values(
        values: Sequence[float],
        mask: torch.Tensor,
        scale: int = 1_000_000,
) -> torch.Tensor:
    """Client ``i``'s wire payload ``y_i = quantize(x_i) + z_i (mod PRIME)``.

    Uniform to anyone without the shares, including the server.
    """
    q = torch.round(torch.as_tensor(values, dtype=torch.float64) * scale).to(torch.int64) % PRIME
    return (q + mask.to(torch.int64)) % PRIME


def aggregate_shares(shares: Sequence[torch.Tensor]) -> torch.Tensor:
    """A holder's single reply: the sum of the shares it holds from the SURVIVING dealers.

    This is the one-shot step. A holder returns ONE vector however many dealers there were, and
    the server decodes once however many dropped — where classic SecAgg would reconstruct each
    dropped client's mask separately.
    """
    if not shares:
        raise ValueError("aggregate_shares requires at least one share.")
    total = torch.zeros(shares[0].numel(), dtype=torch.int64)
    for s in shares:
        total = (total + s.to(torch.int64)) % PRIME
    return total


def recover_aggregate(
        masked_values: Sequence[torch.Tensor],
        summed_shares: Dict[int, torch.Tensor],
        threshold: int,
        scale: int = 1_000_000,
) -> torch.Tensor:
    """Server side: recover ``sum_i x_i`` over the survivors, as float32.

    ``sum(y_i) - sum(z_i)`` where the second term comes from ONE Lagrange interpolation over the
    summed shares. The server never sees an individual ``x_i`` or ``z_i``.

    Raises:
        ValueError: if there are no masked values, or fewer than ``threshold`` summed shares.
    """
    if not masked_values:
        raise ValueError("recover_aggregate requires at least one masked value.")

    length = masked_values[0].numel()
    masked_total = torch.zeros(length, dtype=torch.int64)
    for y in masked_values:
        masked_total = (masked_total + y.to(torch.int64)) % PRIME

    mask_total = shamir_reconstruct(summed_shares, threshold=threshold)
    plain = (masked_total - mask_total) % PRIME

    # Field elements above PRIME/2 are negative sums.
    signed = torch.where(plain > PRIME // 2, plain - PRIME, plain)
    return (signed.to(torch.float64) / scale).to(torch.float32)


# ======================================================================================
# Slice 3: Vector Pedersen VSS (NIST P-256) + Encrypted Share Transport
# ======================================================================================

class VSSVerificationError(ValueError):
    """Raised when a Shamir share or summed share fails Pedersen VSS verification."""


_VSS_BASIS_CACHE: List[Tuple[int, int]] = [P256_G]
_VSS_BASIS_LOCK = threading.Lock()


def _vss_generators(num_slots: int) -> List[Tuple[int, int]]:
    """Return ``num_slots`` independent nothing-up-my-sleeve P-256 generators."""
    with _VSS_BASIS_LOCK:
        while len(_VSS_BASIS_CACHE) < num_slots:
            idx = len(_VSS_BASIS_CACHE)
            tag = f"fedlearn/lightsecagg/vss-gen/v1|{idx}|".encode()
            pt = _derive_generator_point(tag)
            while pt == P256_H or pt in _VSS_BASIS_CACHE:
                tag = tag + b"x"
                pt = _derive_generator_point(tag)
            _VSS_BASIS_CACHE.append(pt)
        return list(_VSS_BASIS_CACHE[:num_slots])


def _jac_equal_jac(p1: Tuple[int, int, int], p2: Tuple[int, int, int]) -> bool:
    X1, Y1, Z1 = p1
    X2, Y2, Z2 = p2
    if Z1 == 0 or Z2 == 0:
        return Z1 == 0 and Z2 == 0
    z1_2 = (Z1 * Z1) % P256_P
    z2_2 = (Z2 * Z2) % P256_P
    z1_3 = (z1_2 * Z1) % P256_P
    z2_3 = (z2_2 * Z2) % P256_P
    return (X1 * z2_2 - X2 * z1_2) % P256_P == 0 and (Y1 * z2_3 - Y2 * z1_3) % P256_P == 0


def _mul_var_jac(scalar: int, pt: Tuple[int, int, int]) -> Tuple[int, int, int]:
    k = scalar % P256_N
    if k == 0 or pt[2] == 0:
        return _INF
    acc = _INF
    cur = pt
    while k:
        if k & 1:
            acc = _jadd(acc, cur)
        cur = _jdouble(cur)
        k >>= 1
    return acc


def _pack_for_vss(secret: torch.Tensor) -> Tuple[List[int], int, int]:
    """Pack int64 coordinates into Z_N slots (3 x 64-bit lanes when values < 2^32)."""
    vals = [int(v) for v in secret.to(torch.int64).reshape(-1).tolist()]
    length = len(vals)
    if length == 0:
        raise ValueError("secret must be non-empty")
    if all(0 <= v < (1 << 32) for v in vals):
        lanes = 3
        slots: List[int] = []
        for i in range(0, length, lanes):
            packed = 0
            for lane, v in enumerate(vals[i:i + lanes]):
                packed |= v << (64 * lane)
            slots.append(packed)
        return slots, lanes, length
    return [v % P256_N for v in vals], 1, length


def _unpack_from_vss(slots: Sequence[int], lanes: int, length: int, prime: int = PRIME) -> torch.Tensor:
    if lanes == 1:
        out = [int(v) % prime for v in slots[:length]]
        return torch.tensor(out, dtype=torch.int64)
    mask64 = (1 << 64) - 1
    out: List[int] = []
    for packed in slots:
        val = int(packed)
        for lane in range(lanes):
            if len(out) >= length:
                break
            lane_val = (val >> (64 * lane)) & mask64
            out.append(lane_val % prime)
    return torch.tensor(out, dtype=torch.int64)


@dataclass(frozen=True)
class VSSCommitments:
    """Public Pedersen polynomial commitments C_0 .. C_{t-1} for one dealer's mask."""

    commitments: Tuple[bytes, ...]
    threshold: int
    num_elements: int
    lanes_per_slot: int
    num_slots: int

    def to_bytes(self) -> bytes:
        header = (
            int(self.threshold).to_bytes(4, "big")
            + int(self.num_elements).to_bytes(4, "big")
            + int(self.lanes_per_slot).to_bytes(1, "big")
            + int(self.num_slots).to_bytes(4, "big")
        )
        return header + b"".join(self.commitments)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "VSSCommitments":
        if len(raw) < 13:
            raise ValueError("truncated VSSCommitments payload")
        threshold = int.from_bytes(raw[0:4], "big")
        num_elements = int.from_bytes(raw[4:8], "big")
        lanes = raw[8]
        num_slots = int.from_bytes(raw[9:13], "big")
        body = raw[13:]
        if len(body) != threshold * 33 or threshold < 1 or num_slots < 1 or lanes not in (1, 3):
            raise ValueError("malformed VSSCommitments payload")
        commits = tuple(body[i * 33:(i + 1) * 33] for i in range(threshold))
        return cls(
            commitments=commits,
            threshold=threshold,
            num_elements=num_elements,
            lanes_per_slot=lanes,
            num_slots=num_slots,
        )


@dataclass(frozen=True)
class VSSShare:
    """Verifiable secret share (values mod P256_N, blinding mod P256_N) for holder_index."""

    holder_index: int
    values: Tuple[int, ...]
    blinding: int

    def to_bytes(self) -> bytes:
        parts = [
            int(self.holder_index).to_bytes(4, "big"),
            len(self.values).to_bytes(4, "big"),
            int(self.blinding % P256_N).to_bytes(32, "big"),
        ]
        for v in self.values:
            parts.append(int(v % P256_N).to_bytes(32, "big"))
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "VSSShare":
        if len(raw) < 40:
            raise ValueError("truncated VSSShare payload")
        holder_index = int.from_bytes(raw[0:4], "big")
        count = int.from_bytes(raw[4:8], "big")
        if len(raw) != 40 + count * 32 or count < 1 or holder_index < 1:
            raise ValueError("malformed VSSShare payload")
        blinding = int.from_bytes(raw[8:40], "big")
        vals = tuple(int.from_bytes(raw[40 + i * 32:40 + (i + 1) * 32], "big") for i in range(count))
        return cls(holder_index=holder_index, values=vals, blinding=blinding)


def _commit_slot_vector(vec: Sequence[int], blinding: int, gens: Sequence[Tuple[int, int]]) -> bytes:
    """Compute vector Pedersen commitment sum_l vec[l]*G_l + blinding*H."""
    acc = _mul_comb_gh(vec[0] % P256_N, blinding % P256_N)
    if len(vec) > 1:
        acc = _jadd(acc, _strauss_msm(vec[1:], gens[1:]))
    aff = _to_affine(acc)
    if aff is None:
        raise ValueError("Pedersen VSS commitment evaluated to point at infinity")
    return point_to_bytes(aff)


def pedersen_vss_share(
    secret: torch.Tensor,
    num_shares: int,
    threshold: int,
    seed: Optional[int] = None,
) -> Tuple[Dict[int, VSSShare], VSSCommitments]:
    """Split ``secret`` with information-theoretically hiding Pedersen VSS over P-256."""
    if not (1 <= threshold <= num_shares):
        raise ValueError(f"threshold must be in [1, num_shares={num_shares}], got {threshold}")

    slots, lanes, length = _pack_for_vss(secret)
    num_slots = len(slots)
    gens = _vss_generators(num_slots)

    def _rand_scalar() -> int:
        return secrets.randbelow(P256_N - 1) + 1

    if seed is not None:
        # Deterministic coeff derivation only when explicitly requested (tests/fixtures).
        coeffs: List[List[int]] = [slots]
        blind_coeffs: List[int] = []
        for k in range(threshold):
            if k == 0:
                d = hashlib.sha256(f"vss-blind|{int(seed)}|{k}".encode()).digest()
                blind_coeffs.append((int.from_bytes(d, "big") % (P256_N - 1)) + 1)
                continue
            row: List[int] = []
            for l_idx in range(num_slots):
                d = hashlib.sha256(f"vss-coeff|{int(seed)}|{k}|{l_idx}".encode()).digest()
                row.append(int.from_bytes(d, "big") % P256_N)
            coeffs.append(row)
            d_b = hashlib.sha256(f"vss-blind|{int(seed)}|{k}".encode()).digest()
            blind_coeffs.append((int.from_bytes(d_b, "big") % (P256_N - 1)) + 1)
    else:
        coeffs = [slots] + [
            [secrets.randbelow(P256_N) for _ in range(num_slots)] for _ in range(threshold - 1)
        ]
        blind_coeffs = [_rand_scalar() for _ in range(threshold)]

    commitments = tuple(
        _commit_slot_vector(coeffs[k], blind_coeffs[k], gens) for k in range(threshold)
    )

    shares: Dict[int, VSSShare] = {}
    for x in range(1, num_shares + 1):
        y_vec = [0] * num_slots
        for coeff_row in reversed(coeffs):
            for l_idx in range(num_slots):
                y_vec[l_idx] = (y_vec[l_idx] * x + coeff_row[l_idx]) % P256_N
        y_blind = 0
        for b_c in reversed(blind_coeffs):
            y_blind = (y_blind * x + b_c) % P256_N
        shares[x] = VSSShare(holder_index=x, values=tuple(y_vec), blinding=y_blind)

    vss_comms = VSSCommitments(
        commitments=commitments,
        threshold=threshold,
        num_elements=length,
        lanes_per_slot=lanes,
        num_slots=num_slots,
    )
    return shares, vss_comms


def verify_vss_share(
    share: VSSShare,
    commitments: VSSCommitments,
    holder_index: Optional[int] = None,
) -> bool:
    """Verify ``share`` against Pedersen polynomial ``commitments`` (detects forgery/corruption)."""
    x = share.holder_index if holder_index is None else int(holder_index)
    if x < 1 or share.holder_index != x:
        return False
    if len(share.values) != commitments.num_slots or len(commitments.commitments) != commitments.threshold:
        return False
    if not (0 <= share.blinding < P256_N) or any(not (0 <= v < P256_N) for v in share.values):
        return False

    try:
        c_pts = [bytes_to_point(c) for c in commitments.commitments]
    except ValueError:
        return False

    gens = _vss_generators(commitments.num_slots)
    lhs = _mul_comb_gh(share.values[0], share.blinding)
    if commitments.num_slots > 1:
        lhs = _jadd(lhs, _strauss_msm(share.values[1:], gens[1:]))

    rhs = _INF
    for c_pt in reversed(c_pts):
        if rhs[2] != 0:
            rhs = _mul_var_jac(x, rhs)
        rhs = _jadd_affine(rhs, c_pt)
    return _jac_equal_jac(lhs, rhs)


def aggregate_vss_shares(shares: Sequence[VSSShare], holder_index: Optional[int] = None) -> VSSShare:
    """Homomorphically sum verified VSS shares for one holder over surviving dealers."""
    if not shares:
        raise ValueError("aggregate_vss_shares requires at least one share")
    target_idx = shares[0].holder_index if holder_index is None else int(holder_index)
    num_slots = len(shares[0].values)
    acc = [0] * num_slots
    blind_acc = 0
    for sh in shares:
        if sh.holder_index != target_idx or len(sh.values) != num_slots:
            raise ValueError("cannot aggregate VSS shares with mismatched holder_index or slot length")
        for l_idx, v in enumerate(sh.values):
            acc[l_idx] = (acc[l_idx] + v) % P256_N
        blind_acc = (blind_acc + sh.blinding) % P256_N
    return VSSShare(holder_index=target_idx, values=tuple(acc), blinding=blind_acc)


def aggregate_vss_commitments(commitments_list: Sequence[VSSCommitments]) -> VSSCommitments:
    """Homomorphically sum dealer Pedersen VSS commitments over the surviving set."""
    if not commitments_list:
        raise ValueError("aggregate_vss_commitments requires at least one commitment set")
    ref = commitments_list[0]
    for item in commitments_list[1:]:
        if (
            item.threshold != ref.threshold
            or item.num_elements != ref.num_elements
            or item.lanes_per_slot != ref.lanes_per_slot
            or item.num_slots != ref.num_slots
        ):
            raise ValueError("cannot aggregate mismatched VSSCommitments metadata")

    summed_commits: List[bytes] = []
    for k in range(ref.threshold):
        acc = _INF
        for item in commitments_list:
            acc = _jadd_affine(acc, bytes_to_point(item.commitments[k]))
        aff = _to_affine(acc)
        if aff is None:
            raise ValueError("aggregated VSS commitment evaluated to point at infinity")
        summed_commits.append(point_to_bytes(aff))

    return VSSCommitments(
        commitments=tuple(summed_commits),
        threshold=ref.threshold,
        num_elements=ref.num_elements,
        lanes_per_slot=ref.lanes_per_slot,
        num_slots=ref.num_slots,
    )


def verify_summed_vss_share(
    summed_share: VSSShare,
    dealer_commitments: Sequence[VSSCommitments],
) -> bool:
    """Verify a holder's summed share against the aggregate commitments of surviving dealers."""
    agg_commit = aggregate_vss_commitments(dealer_commitments)
    return verify_vss_share(summed_share, agg_commit)


def identify_malicious_vss_shares(
    shares: Dict[int, VSSShare],
    commitments: VSSCommitments,
) -> Tuple[Dict[int, VSSShare], List[int]]:
    """Partition shares into (valid_shares, rejected_holder_indices) via VSS check."""
    valid: Dict[int, VSSShare] = {}
    rejected: List[int] = []
    for h_idx, sh in shares.items():
        if verify_vss_share(sh, commitments, holder_index=int(h_idx)):
            valid[int(h_idx)] = sh
        else:
            rejected.append(int(h_idx))
    return valid, sorted(rejected)


def reconstruct_vss_secret(
    shares: Dict[int, VSSShare],
    threshold: int,
    *,
    commitments: Optional[VSSCommitments] = None,
    length: Optional[int] = None,
    prime: int = PRIME,
) -> torch.Tensor:
    """Reconstruct secret from ``threshold`` verified VSS shares (rejects invalid shares first)."""
    if commitments is not None:
        valid, rejected = identify_malicious_vss_shares(shares, commitments)
        if rejected:
            raise VSSVerificationError(
                f"detected inconsistent/malicious VSS share(s) from holder(s) {rejected}"
            )
        shares = valid

    if len(shares) < threshold:
        raise ValueError(f"reconstruction needs at least threshold={threshold} shares, got {len(shares)}")

    xs = sorted(shares.keys())[:threshold]
    ref_share = shares[xs[0]]
    num_slots = len(ref_share.values)
    out_slots = [0] * num_slots

    for i in xs:
        num, den = 1, 1
        for j in xs:
            if j == i:
                continue
            num = (num * (-j)) % P256_N
            den = (den * (i - j)) % P256_N
        coeff = (num * pow(den, -1, P256_N)) % P256_N
        sh_vals = shares[i].values
        for l_idx in range(num_slots):
            out_slots[l_idx] = (out_slots[l_idx] + sh_vals[l_idx] * coeff) % P256_N

    if commitments is not None:
        return _unpack_from_vss(
            out_slots,
            commitments.lanes_per_slot,
            commitments.num_elements if length is None else int(length),
            prime=prime,
        )
    lanes = 3 if num_slots > 0 and all(v < (1 << 192) for v in out_slots) else 1
    out_len = (num_slots * lanes) if length is None else int(length)
    return _unpack_from_vss(out_slots, lanes, out_len, prime=prime)


def recover_vss_aggregate(
    masked_values: Sequence[torch.Tensor],
    summed_shares: Dict[int, VSSShare],
    dealer_commitments: Sequence[VSSCommitments],
    threshold: int,
    scale: int = 1_000_000,
    prime: int = PRIME,
) -> torch.Tensor:
    """Slice 3 server recovery: verify all summed shares against dealer VSS commitments, then decode."""
    if not masked_values:
        raise ValueError("recover_vss_aggregate requires at least one masked value.")
    agg_commit = aggregate_vss_commitments(dealer_commitments)
    length = masked_values[0].numel()
    masked_total = torch.zeros(length, dtype=torch.int64)
    for y in masked_values:
        masked_total = (masked_total + y.to(torch.int64)) % prime

    mask_total = reconstruct_vss_secret(
        summed_shares, threshold=threshold, commitments=agg_commit, prime=prime
    )
    plain = (masked_total - mask_total) % prime
    signed = torch.where(plain > prime // 2, plain - prime, plain)
    return (signed.to(torch.float64) / scale).to(torch.float32)


def _share_context(round_num: int) -> bytes:
    return f"fedlearn|lightsecagg|vss|round={int(round_num)}".encode()


def _share_ad(round_num: int, sender: int, recipient: int) -> bytes:
    return f"vss|round={int(round_num)}|from={int(sender)}|to={int(recipient)}".encode()


def seal_vss_share(
    sender_private_key: bytes,
    recipient_public_key: bytes,
    share: VSSShare,
    round_num: int,
    sender_partition: int,
    recipient_partition: int,
) -> bytes:
    """X25519 + HKDF-SHA256 + AES-GCM seal a ``VSSShare`` for ``recipient_partition``."""
    key = derive_shared_key(sender_private_key, recipient_public_key, context=_share_context(round_num))
    ad = _share_ad(round_num, sender_partition, recipient_partition)
    return encrypt_share(key, share.to_bytes(), ad)


def open_vss_share(
    recipient_private_key: bytes,
    sender_public_key: bytes,
    ciphertext: bytes,
    round_num: int,
    sender_partition: int,
    recipient_partition: int,
    commitments: Optional[VSSCommitments] = None,
    expected_holder_index: Optional[int] = None,
) -> VSSShare:
    """Decrypt and optionally Pedersen-VSS verify an inbound sealed share."""
    key = derive_shared_key(recipient_private_key, sender_public_key, context=_share_context(round_num))
    ad = _share_ad(round_num, sender_partition, recipient_partition)
    share = VSSShare.from_bytes(decrypt_share(key, ciphertext, ad))
    if commitments is not None and not verify_vss_share(share, commitments, holder_index=expected_holder_index):
        raise VSSVerificationError(
            f"decrypted share from partition {sender_partition} in round {round_num} failed Pedersen VSS check"
        )
    return share
