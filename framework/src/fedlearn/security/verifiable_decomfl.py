"""Verifiable, dimension-free private, Byzantine-robust scalar aggregation for DeComFL.

Provides three composable defenses operating directly on DeComFL's O(K * P)
gradient scalar channel (independent of model dimension d):

1. Dimension-free scalar central DP: per-client L2 clipping over the flattened
   K x P scalar vector combined with calibrated Gaussian noise via analytic
   Gaussian (GDP) or Renyi Differential Privacy (RDP) accounting using stdlib
   ``math``, ``numpy``, and ``torch`` only.
2. Scalar Byzantine-robust aggregation: coordinate-wise median and
   coordinate-wise beta-trimmed mean over client scalar matrices.
3. Lightweight Pedersen commitment + bounded bit-decomposition Schnorr ZKP
   over NIST P-256 (cofactor-1 prime-order curve) with independent
   nothing-up-my-sleeve generators (G, H), proving each quantized scalar lies
   in [-B, B] without revealing its value.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import secrets
import threading
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon, required_noise_multiplier
from fedlearn.privacy.gdp_accountant import gdp_epsilon, gdp_required_noise_multiplier

__all__ = [
    "P256_P",
    "P256_N",
    "P256_G",
    "P256_H",
    "ScalarDPConfig",
    "ScalarDPAccountant",
    "PedersenRangeProof",
    "ScalarVectorProofBundle",
    "VerifiableScalarSubmission",
    "point_to_bytes",
    "bytes_to_point",
    "is_valid_point",
    "pedersen_commit",
    "verify_pedersen_opening",
    "aggregate_commitments",
    "prove_scalar_range",
    "verify_scalar_range",
    "prove_scalar_vector_range",
    "verify_scalar_vector_range",
    "verify_verifiable_submission",
    "clip_scalar_vector",
    "analytic_gaussian_sigma",
    "calibrate_scalar_dp_noise",
    "scalar_coordinate_median",
    "scalar_trimmed_mean",
    "aggregate_decomfl_scalars",
    "apply_scalar_central_dp",
]

# ======================================================================================
# NIST P-256 (secp256r1) Arithmetic & Fixed-Base Precomputation
# ======================================================================================

P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_P256_A = P256_P - 3
_P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5
P256_G: Tuple[int, int] = (_GX, _GY)

_INF = (0, 1, 0)
_ZKP_DOMAIN = b"fedlearn/zkp/pedersen-range-p256/v1"
_H_DOMAIN = b"fedlearn/pedersen-p256-H/v1|"
_TWO_EXP_SQRT = (P256_P + 1) // 4  # P256_P == 3 (mod 4)


def _derive_generator_point(tag: bytes) -> Tuple[int, int]:
    """Derive a nothing-up-my-sleeve P-256 curve point via try-and-increment hash."""
    counter = 0
    while True:
        digest = hashlib.sha256(tag + counter.to_bytes(4, "big")).digest()
        x = int.from_bytes(digest, "big") % P256_P
        if x > 0:
            rhs = (pow(x, 3, P256_P) + _P256_A * x + _P256_B) % P256_P
            y = pow(rhs, _TWO_EXP_SQRT, P256_P)
            if (y * y) % P256_P == rhs:
                if y & 1:
                    y = P256_P - y
                if (x, y) != P256_G and (x, y) != (_GX, P256_P - _GY):
                    return (x, y)
        counter += 1


P256_H: Tuple[int, int] = _derive_generator_point(_H_DOMAIN)


def is_valid_point(pt: Optional[Tuple[int, int]]) -> bool:
    """True iff ``pt`` is a non-infinity affine point on NIST P-256."""
    if pt is None or not isinstance(pt, tuple) or len(pt) != 2:
        return False
    x, y = pt
    if not (isinstance(x, int) and isinstance(y, int)):
        return False
    if not (0 <= x < P256_P and 0 <= y < P256_P):
        return False
    return (y * y) % P256_P == (pow(x, 3, P256_P) + _P256_A * x + _P256_B) % P256_P


def point_to_bytes(pt: Optional[Tuple[int, int]]) -> bytes:
    """Encode an affine P-256 point in compressed SEC1 format (33 bytes)."""
    if not is_valid_point(pt):
        raise ValueError("cannot serialize invalid or infinity P-256 point")
    x, y = pt  # type: ignore[misc]
    prefix = b"\x03" if (y & 1) else b"\x02"
    return prefix + x.to_bytes(32, "big")


def bytes_to_point(raw: bytes) -> Tuple[int, int]:
    """Decode and validate a compressed SEC1 P-256 point (33 bytes)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != 33:
        raise ValueError(f"expected 33-byte compressed P-256 point, got {len(raw) if hasattr(raw, '__len__') else type(raw)}")
    prefix = raw[0]
    if prefix not in (2, 3):
        raise ValueError(f"invalid compressed SEC1 prefix: {prefix:#x}")
    x = int.from_bytes(raw[1:], "big")
    if x >= P256_P:
        raise ValueError("point x-coordinate outside field")
    rhs = (pow(x, 3, P256_P) + _P256_A * x + _P256_B) % P256_P
    y = pow(rhs, _TWO_EXP_SQRT, P256_P)
    if (y * y) % P256_P != rhs:
        raise ValueError("decoded point is not on P-256")
    if (y & 1) != (prefix & 1):
        y = P256_P - y
    return (x, y)


def _jdouble(p1: Tuple[int, int, int]) -> Tuple[int, int, int]:
    X1, Y1, Z1 = p1
    if Z1 == 0 or Y1 == 0:
        return _INF
    Z1Z1 = (Z1 * Z1) % P256_P
    Y1Y1 = (Y1 * Y1) % P256_P
    S = (4 * X1 * Y1Y1) % P256_P
    M = (3 * ((X1 - Z1Z1) * (X1 + Z1Z1))) % P256_P
    X3 = (M * M - 2 * S) % P256_P
    Y3 = (M * (S - X3) - 8 * Y1Y1 * Y1Y1) % P256_P
    Z3 = (2 * Y1 * Z1) % P256_P
    return (X3, Y3, Z3)


def _jadd(p1: Tuple[int, int, int], p2: Tuple[int, int, int]) -> Tuple[int, int, int]:
    X1, Y1, Z1 = p1
    X2, Y2, Z2 = p2
    if Z1 == 0:
        return p2
    if Z2 == 0:
        return p1
    Z1Z1 = (Z1 * Z1) % P256_P
    Z2Z2 = (Z2 * Z2) % P256_P
    U1 = (X1 * Z2Z2) % P256_P
    U2 = (X2 * Z1Z1) % P256_P
    S1 = (Y1 * Z2 * Z2Z2) % P256_P
    S2 = (Y2 * Z1 * Z1Z1) % P256_P
    if U1 == U2:
        if S1 != S2:
            return _INF
        return _jdouble(p1)
    H = (U2 - U1) % P256_P
    I = (4 * H * H) % P256_P
    J = (H * I) % P256_P
    r = (2 * (S2 - S1)) % P256_P
    V = (U1 * I) % P256_P
    X3 = (r * r - J - 2 * V) % P256_P
    Y3 = (r * (V - X3) - 2 * S1 * J) % P256_P
    Z3 = (((Z1 + Z2) ** 2 - Z1Z1 - Z2Z2) * H) % P256_P
    return (X3, Y3, Z3)


def _jadd_affine(p1: Tuple[int, int, int], aff: Optional[Tuple[int, int]]) -> Tuple[int, int, int]:
    if aff is None:
        return p1
    X1, Y1, Z1 = p1
    x2, y2 = aff
    if Z1 == 0:
        return (x2, y2, 1)
    Z1Z1 = (Z1 * Z1) % P256_P
    U2 = (x2 * Z1Z1) % P256_P
    S2 = (y2 * Z1 * Z1Z1) % P256_P
    if X1 == U2:
        if Y1 != S2:
            return _INF
        return _jdouble(p1)
    H = (U2 - X1) % P256_P
    HH = (H * H) % P256_P
    I = (4 * HH) % P256_P
    J = (H * I) % P256_P
    r = (2 * (S2 - Y1)) % P256_P
    V = (X1 * I) % P256_P
    X3 = (r * r - J - 2 * V) % P256_P
    Y3 = (r * (V - X3) - 2 * Y1 * J) % P256_P
    Z3 = (((Z1 + H) ** 2 - Z1Z1 - HH)) % P256_P
    return (X3, Y3, Z3)


def _batch_to_affine(jpoints: Sequence[Tuple[int, int, int]]) -> List[Optional[Tuple[int, int]]]:
    """Montgomery batch inversion converting Jacobian points to affine coordinates."""
    nz_indices = [i for i, pt in enumerate(jpoints) if pt[2] != 0]
    out: List[Optional[Tuple[int, int]]] = [None] * len(jpoints)
    if not nz_indices:
        return out
    prods = [0] * len(nz_indices)
    acc = 1
    for idx_pos, j_idx in enumerate(nz_indices):
        acc = (acc * jpoints[j_idx][2]) % P256_P
        prods[idx_pos] = acc
    inv_all = pow(acc, P256_P - 2, P256_P)
    for idx_pos in range(len(nz_indices) - 1, -1, -1):
        j_idx = nz_indices[idx_pos]
        X, Y, Z = jpoints[j_idx]
        prev_prod = prods[idx_pos - 1] if idx_pos > 0 else 1
        zi = (inv_all * prev_prod) % P256_P
        inv_all = (inv_all * Z) % P256_P
        zi2 = (zi * zi) % P256_P
        out[j_idx] = ((X * zi2) % P256_P, (Y * zi2 * zi) % P256_P)
    return out


def _to_affine(pt: Tuple[int, int, int]) -> Optional[Tuple[int, int]]:
    X, Y, Z = pt
    if Z == 0:
        return None
    zi = pow(Z, P256_P - 2, P256_P)
    zi2 = (zi * zi) % P256_P
    return ((X * zi2) % P256_P, (Y * zi2 * zi) % P256_P)


def _build_fixed_table(pt: Tuple[int, int]) -> List[List[Optional[Tuple[int, int]]]]:
    """Precompute 64 x 15-entry affine lookup table (4-bit windows) using batch inversion."""
    raw_jac: List[Tuple[int, int, int]] = []
    cur = (pt[0], pt[1], 1)
    for _ in range(64):
        acc = _INF
        for _j in range(1, 16):
            acc = _jadd(acc, cur)
            raw_jac.append(acc)
        for _ in range(4):
            cur = _jdouble(cur)
    aff_all = _batch_to_affine(raw_jac)
    table: List[List[Optional[Tuple[int, int]]]] = []
    pos = 0
    for _ in range(64):
        row: List[Optional[Tuple[int, int]]] = [None] * 16
        for j in range(1, 16):
            row[j] = aff_all[pos]
            pos += 1
        table.append(row)
    return table


_FIXED_TABLES: Dict[Tuple[int, int], List[List[Optional[Tuple[int, int]]]]] = {}
_FIXED_TABLES_LOCK = threading.Lock()


def _get_fixed_table(pt: Tuple[int, int]) -> List[List[Optional[Tuple[int, int]]]]:
    with _FIXED_TABLES_LOCK:
        tbl = _FIXED_TABLES.get(pt)
        if tbl is None:
            tbl = _build_fixed_table(pt)
            _FIXED_TABLES[pt] = tbl
        return tbl


def _mul_fixed_jac(scalar: int, pt: Tuple[int, int]) -> Tuple[int, int, int]:
    k = scalar % P256_N
    if k == 0:
        return _INF
    tbl = _get_fixed_table(pt)
    acc = _INF
    for row in tbl:
        nib = k & 0xF
        if nib:
            acc = _jadd_affine(acc, row[nib])
        k >>= 4
        if not k:
            break
    return acc


def _mul_comb_gh(s_g: int, s_h: int) -> Tuple[int, int, int]:
    """Simultaneous fixed-base scalar multiplication s_g*G + s_h*H."""
    kg = s_g % P256_N
    kh = s_h % P256_N
    if kg == 0 and kh == 0:
        return _INF
    tg = _get_fixed_table(P256_G)
    th = _get_fixed_table(P256_H)
    acc = _INF
    for w in range(64):
        ng = kg & 0xF
        nh = kh & 0xF
        if ng:
            acc = _jadd_affine(acc, tg[w][ng])
        if nh:
            acc = _jadd_affine(acc, th[w][nh])
        kg >>= 4
        kh >>= 4
        if not kg and not kh:
            break
    return acc


def _strauss_msm(scalars: Sequence[int], points: Sequence[Tuple[int, int]]) -> Tuple[int, int, int]:
    """Simultaneous multi-scalar multiplication sum_i scalars[i] * points[i]."""
    active = [(s % P256_N, pt) for s, pt in zip(scalars, points) if (s % P256_N) != 0]
    if not active:
        return _INF
    max_bits = max(s.bit_length() for s, _ in active)
    acc = _INF
    for bit in range(max_bits - 1, -1, -1):
        if acc[2] != 0:
            acc = _jdouble(acc)
        for s, pt in active:
            if (s >> bit) & 1:
                acc = _jadd_affine(acc, pt)
    return acc


def _jac_equal_affine(jpt: Tuple[int, int, int], aff: Optional[Tuple[int, int]]) -> bool:
    if aff is None:
        return jpt[2] == 0
    if jpt[2] == 0:
        return False
    X, Y, Z = jpt
    x, y = aff
    Z2 = (Z * Z) % P256_P
    Z3 = (Z2 * Z) % P256_P
    return X == (x * Z2) % P256_P and Y == (y * Z3) % P256_P


# ======================================================================================
# Pedersen Commitments & Bounded Bit-Decomposition Schnorr ZKP
# ======================================================================================

@dataclass(frozen=True)
class PedersenRangeProof:
    """Zero-knowledge proof that a Pedersen commitment C opens to s in [-B, B].

    Encodes dual bit-decompositions of v_1 = s + B and v_2 = B - s (each in
    [0, 2^m - 1] with m = max(1, (2*B).bit_length())), Fiat-Shamir Sigma
    OR-proofs for every bit b_{d,j} in {0, 1}, and homomorphic bit-sum ties to
    C and (2B)*G - C.
    """

    bound: int
    bit_width: int
    bits_1_commitments: Tuple[bytes, ...]
    bits_2_commitments: Tuple[bytes, ...]
    a0_1: Tuple[bytes, ...]
    a1_1: Tuple[bytes, ...]
    e0_1: Tuple[int, ...]
    e1_1: Tuple[int, ...]
    z0_1: Tuple[int, ...]
    z1_1: Tuple[int, ...]
    a0_2: Tuple[bytes, ...]
    a1_2: Tuple[bytes, ...]
    e0_2: Tuple[int, ...]
    e1_2: Tuple[int, ...]
    z0_2: Tuple[int, ...]
    z1_2: Tuple[int, ...]


@dataclass(frozen=True)
class ScalarVectorProofBundle:
    """Commitments and ZKP range proofs for a client's flattened K x P quantized vector."""

    bound: int
    scale: int
    quantized: Tuple[int, ...]
    commitments: Tuple[bytes, ...]
    blindings: Tuple[int, ...]
    proofs: Tuple[PedersenRangeProof, ...]
    context_prefix: bytes = b""


@dataclass(frozen=True)
class VerifiableScalarSubmission:
    """Client submission carrying gradient scalars, commitments, and range proofs."""

    client_id: str
    round_index: int
    grad_scalars: List[List[float]]
    num_examples: int
    commitments: Tuple[bytes, ...]
    proofs: Tuple[PedersenRangeProof, ...]
    bound: int
    scale: int = 1_000_000
    blindings: Optional[Tuple[int, ...]] = None


def pedersen_commit(value: int, blinding: Optional[int], bound: int) -> Tuple[bytes, int]:
    """Compute hiding+binding Pedersen commitment C = (value + bound)*G + blinding*H.

    Returns ``(compressed_point_33b, blinding_scalar)``.
    """
    if bound < 0:
        raise ValueError(f"bound must be >= 0, got {bound}")
    if blinding is None:
        r = secrets.randbelow(P256_N - 1) + 1
    else:
        r = int(blinding) % P256_N
        if r == 0:
            raise ValueError("blinding must be non-zero modulo P256_N")
    v_shift = (int(value) + int(bound)) % P256_N
    pt = _to_affine(_mul_comb_gh(v_shift, r))
    if pt is None:
        raise ValueError("commitment evaluated to point at infinity; choose non-zero blinding")
    return point_to_bytes(pt), r


def verify_pedersen_opening(commitment: bytes, value: int, blinding: int, bound: int) -> bool:
    """Verify that ``commitment`` opens to ``(value, blinding)`` under shift ``bound``."""
    try:
        target = bytes_to_point(commitment)
    except ValueError:
        return False
    v_shift = (int(value) + int(bound)) % P256_N
    expected = _mul_comb_gh(v_shift, int(blinding) % P256_N)
    return _jac_equal_affine(expected, target)


def aggregate_commitments(commitments: Sequence[bytes]) -> bytes:
    """Homomorphically add Pedersen commitments (returns compressed P-256 point)."""
    if not commitments:
        raise ValueError("aggregate_commitments requires at least one commitment")
    acc = _INF
    for c_bytes in commitments:
        pt = bytes_to_point(c_bytes)
        acc = _jadd_affine(acc, pt)
    aff = _to_affine(acc)
    if aff is None:
        raise ValueError("aggregate commitment evaluated to point at infinity")
    return point_to_bytes(aff)


def _bit_decompose_commit_and_prep(
    value: int,
    blinding: int,
    bit_width: int,
) -> Tuple[List[int], List[int], List[bytes], List[int], List[int], List[int], List[bytes], List[bytes]]:
    """Build bit commitments C_j = b_j*G + r_j*H and CDS Sigma OR announcements."""
    bits = [(value >> j) & 1 for j in range(bit_width)]
    while True:
        if bit_width == 1:
            r_bits = [blinding % P256_N]
        else:
            r_bits = [secrets.randbelow(P256_N - 1) + 1 for _ in range(bit_width - 1)]
            partial = sum((r_bits[j] << j) for j in range(bit_width - 1)) % P256_N
            inv_pow = pow(pow(2, bit_width - 1, P256_N), -1, P256_N)
            r_last = ((blinding - partial) * inv_pow) % P256_N
            if r_last == 0:
                continue
            r_bits.append(r_last)
        # Ensure no bit commitment collapses to infinity.
        c_points: List[Optional[Tuple[int, int]]] = [
            _to_affine(_mul_comb_gh(bits[j], r_bits[j])) for j in range(bit_width)
        ]
        if all(pt is not None for pt in c_points):
            break

    c_bytes = [point_to_bytes(pt) for pt in c_points]
    w_reals: List[int] = []
    e_sims: List[int] = []
    z_sims: List[int] = []
    a0_bytes: List[bytes] = []
    a1_bytes: List[bytes] = []

    for j in range(bit_width):
        b = bits[j]
        r_j = r_bits[j]
        while True:
            w = secrets.randbelow(P256_N - 1) + 1
            e_sim = secrets.randbelow(P256_N - 1) + 1
            z_sim = secrets.randbelow(P256_N - 1) + 1
            a_real = _to_affine(_mul_fixed_jac(w, P256_H))
            if b == 0:
                # Simulated branch 1: A1 = z1*H - e1*(C_j - G) = e1*G + (z1 - e1*r_j)*H
                a_sim = _to_affine(_mul_comb_gh(e_sim, (z_sim - e_sim * r_j) % P256_N))
                a0_pt, a1_pt = a_real, a_sim
            else:
                # Simulated branch 0: A0 = z0*H - e0*C_j = (-e0)*G + (z0 - e0*r_j)*H
                a_sim = _to_affine(_mul_comb_gh((-e_sim) % P256_N, (z_sim - e_sim * r_j) % P256_N))
                a0_pt, a1_pt = a_sim, a_real
            if a0_pt is not None and a1_pt is not None:
                break
        w_reals.append(w)
        e_sims.append(e_sim)
        z_sims.append(z_sim)
        a0_bytes.append(point_to_bytes(a0_pt))
        a1_bytes.append(point_to_bytes(a1_pt))

    return bits, r_bits, c_bytes, w_reals, e_sims, z_sims, a0_bytes, a1_bytes


def _fiat_shamir_root(
    bound: int,
    bit_width: int,
    context: bytes,
    commitment: bytes,
    c1: Sequence[bytes],
    c2: Sequence[bytes],
    a0_1: Sequence[bytes],
    a1_1: Sequence[bytes],
    a0_2: Sequence[bytes],
    a1_2: Sequence[bytes],
) -> bytes:
    h = hashlib.sha256()
    h.update(_ZKP_DOMAIN)
    h.update(len(context).to_bytes(4, "big"))
    h.update(context)
    h.update(int(bound).to_bytes(32, "big"))
    h.update(int(bit_width).to_bytes(4, "big"))
    h.update(point_to_bytes(P256_G))
    h.update(point_to_bytes(P256_H))
    h.update(commitment)
    for seq in (c1, c2, a0_1, a1_1, a0_2, a1_2):
        for item in seq:
            h.update(item)
    return h.digest()


def _bit_challenge(root_digest: bytes, branch_id: int, bit_idx: int) -> int:
    d = hashlib.sha256(root_digest + bytes([branch_id]) + bit_idx.to_bytes(4, "big")).digest()
    return (int.from_bytes(d, "big") % (P256_N - 1)) + 1


def _finalize_or_responses(
    root_digest: bytes,
    branch_id: int,
    bits: Sequence[int],
    r_bits: Sequence[int],
    w_reals: Sequence[int],
    e_sims: Sequence[int],
    z_sims: Sequence[int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    e0_out: List[int] = []
    e1_out: List[int] = []
    z0_out: List[int] = []
    z1_out: List[int] = []
    for j, b in enumerate(bits):
        e = _bit_challenge(root_digest, branch_id, j)
        e_sim = e_sims[j]
        z_sim = z_sims[j]
        e_real = (e - e_sim) % P256_N
        z_real = (w_reals[j] + e_real * r_bits[j]) % P256_N
        if b == 0:
            e0_out.append(e_real)
            e1_out.append(e_sim)
            z0_out.append(z_real)
            z1_out.append(z_sim)
        else:
            e0_out.append(e_sim)
            e1_out.append(e_real)
            z0_out.append(z_sim)
            z1_out.append(z_real)
    return tuple(e0_out), tuple(e1_out), tuple(z0_out), tuple(z1_out)


def prove_scalar_range(
    scalar: int,
    blinding: Optional[int],
    bound: int,
    context: bytes = b"",
) -> Tuple[bytes, int, PedersenRangeProof]:
    """Commit to ``scalar`` and prove ``-bound <= scalar <= bound`` in zero knowledge.

    Returns ``(commitment_bytes, blinding, PedersenRangeProof)``.
    """
    s = int(scalar)
    B = int(bound)
    if B < 0:
        raise ValueError(f"bound must be >= 0, got {B}")
    if blinding is not None and (int(blinding) % P256_N) == 0:
        raise ValueError("blinding must be non-zero modulo P256_N")
    if not (-B <= s <= B):
        raise ValueError(f"scalar {s} is outside [-{B}, {B}]")
    m = max(1, (2 * B).bit_length())
    if 2 * ((1 << m) - 1) >= P256_N:
        raise ValueError(f"bound {B} exceeds P-256 non-wrap range")

    commitment, r = pedersen_commit(s, blinding, B)
    v1 = s + B
    v2 = B - s
    r2 = (-r) % P256_N

    b1, r1_bits, c1, w1, es1, zs1, a0_1, a1_1 = _bit_decompose_commit_and_prep(v1, r, m)
    b2, r2_bits, c2, w2, es2, zs2, a0_2, a1_2 = _bit_decompose_commit_and_prep(v2, r2, m)

    root = _fiat_shamir_root(B, m, context, commitment, c1, c2, a0_1, a1_1, a0_2, a1_2)
    e0_1, e1_1, z0_1, z1_1 = _finalize_or_responses(root, 1, b1, r1_bits, w1, es1, zs1)
    e0_2, e1_2, z0_2, z1_2 = _finalize_or_responses(root, 2, b2, r2_bits, w2, es2, zs2)

    proof = PedersenRangeProof(
        bound=B,
        bit_width=m,
        bits_1_commitments=tuple(c1),
        bits_2_commitments=tuple(c2),
        a0_1=tuple(a0_1),
        a1_1=tuple(a1_1),
        e0_1=e0_1,
        e1_1=e1_1,
        z0_1=z0_1,
        z1_1=z1_1,
        a0_2=tuple(a0_2),
        a1_2=tuple(a1_2),
        e0_2=e0_2,
        e1_2=e1_2,
        z0_2=z0_2,
        z1_2=z1_2,
    )
    return commitment, r, proof


def _horner_bit_sum(pts: Sequence[Tuple[int, int]]) -> Tuple[int, int, int]:
    """Compute sum_{j=0}^{m-1} 2^j * pts[j] in O(m) doublings/additions."""
    acc = _INF
    for pt in reversed(pts):
        if acc[2] != 0:
            acc = _jdouble(acc)
        acc = _jadd_affine(acc, pt)
    return acc


def _prepare_range_verification(
    commitment: bytes,
    proof: PedersenRangeProof,
    bound: int,
    context: bytes,
) -> Optional[Tuple[int, int, List[int], List[Tuple[int, int]]]]:
    """Validate structure, points, bit-sum equations, and accumulate randomized MSM terms."""
    B = int(bound)
    if B < 0 or proof.bound != B:
        return None
    m = max(1, (2 * B).bit_length())
    if proof.bit_width != m or 2 * ((1 << m) - 1) >= P256_N:
        return None

    seq_fields = (
        proof.bits_1_commitments, proof.bits_2_commitments,
        proof.a0_1, proof.a1_1, proof.e0_1, proof.e1_1, proof.z0_1, proof.z1_1,
        proof.a0_2, proof.a1_2, proof.e0_2, proof.e1_2, proof.z0_2, proof.z1_2,
    )
    if any(len(seq) != m for seq in seq_fields):
        return None

    try:
        c1_target = bytes_to_point(commitment)
        c1_pts = [bytes_to_point(b) for b in proof.bits_1_commitments]
        c2_pts = [bytes_to_point(b) for b in proof.bits_2_commitments]
        a0_1_pts = [bytes_to_point(b) for b in proof.a0_1]
        a1_1_pts = [bytes_to_point(b) for b in proof.a1_1]
        a0_2_pts = [bytes_to_point(b) for b in proof.a0_2]
        a1_2_pts = [bytes_to_point(b) for b in proof.a1_2]
    except ValueError:
        return None

    for seq in (proof.e0_1, proof.e1_1, proof.z0_1, proof.z1_1, proof.e0_2, proof.e1_2, proof.z0_2, proof.z1_2):
        for val in seq:
            if not (0 <= val < P256_N):
                return None

    if not _jac_equal_affine(_horner_bit_sum(c1_pts), c1_target):
        return None
    two_b_g = _mul_fixed_jac((2 * B) % P256_N, P256_G)
    c2_target = _to_affine(_jadd(two_b_g, (c1_target[0], (P256_P - c1_target[1]) % P256_P, 1)))
    if not _jac_equal_affine(_horner_bit_sum(c2_pts), c2_target):
        return None

    root = _fiat_shamir_root(
        B, m, context, commitment,
        proof.bits_1_commitments, proof.bits_2_commitments,
        proof.a0_1, proof.a1_1, proof.a0_2, proof.a1_2,
    )

    h_coeff = 0
    g_coeff = 0
    var_scalars: List[int] = []
    var_points: List[Tuple[int, int]] = []

    for branch_id, c_pts, a0_pts, a1_pts, e0s, e1s, z0s, z1s in (
        (1, c1_pts, a0_1_pts, a1_1_pts, proof.e0_1, proof.e1_1, proof.z0_1, proof.z1_1),
        (2, c2_pts, a0_2_pts, a1_2_pts, proof.e0_2, proof.e1_2, proof.z0_2, proof.z1_2),
    ):
        for j in range(m):
            expected_e = _bit_challenge(root, branch_id, j)
            if (e0s[j] + e1s[j]) % P256_N != expected_e:
                return None
            alpha = secrets.randbits(128) | 1
            beta = secrets.randbits(128) | 1
            h_coeff = (h_coeff + alpha * z0s[j] + beta * z1s[j]) % P256_N
            g_coeff = (g_coeff + beta * e1s[j]) % P256_N
            c_neg = (-(alpha * e0s[j] + beta * e1s[j])) % P256_N
            var_scalars.extend((c_neg, (-alpha) % P256_N, (-beta) % P256_N))
            var_points.extend((c_pts[j], a0_pts[j], a1_pts[j]))

    return g_coeff, h_coeff, var_scalars, var_points


def verify_scalar_range(
    commitment: bytes,
    proof: PedersenRangeProof,
    bound: int,
    context: bytes = b"",
) -> bool:
    """Verify a Pedersen range proof for ``commitment`` against ``[-bound, bound]``."""
    prep = _prepare_range_verification(commitment, proof, bound, context)
    if prep is None:
        return False
    g_coeff, h_coeff, var_scalars, var_points = prep
    acc = _jadd(_mul_comb_gh(g_coeff, h_coeff), _strauss_msm(var_scalars, var_points))
    return acc[2] == 0


def _scalar_context(prefix: bytes, idx: int) -> bytes:
    return prefix + b"|idx=" + idx.to_bytes(4, "big")


def prove_scalar_vector_range(
    values: Sequence[float],
    bound: int,
    scale: int = 1_000_000,
    context_prefix: bytes = b"",
) -> ScalarVectorProofBundle:
    """Quantize ``values`` by ``scale`` and prove every coordinate lies in ``[-bound, bound]``."""
    B = int(bound)
    sc = int(scale)
    if B < 0 or sc <= 0:
        raise ValueError(f"bound must be >= 0 and scale > 0, got bound={B}, scale={sc}")
    q_vals: List[int] = []
    commitments: List[bytes] = []
    blindings: List[int] = []
    proofs: List[PedersenRangeProof] = []
    for idx, val in enumerate(values):
        if not (isinstance(val, (int, float)) and math.isfinite(val)):
            raise ValueError(f"non-finite scalar at index {idx}: {val!r}")
        q = int(round(float(val) * sc))
        c_bytes, r, proof = prove_scalar_range(q, None, B, context=_scalar_context(context_prefix, idx))
        q_vals.append(q)
        commitments.append(c_bytes)
        blindings.append(r)
        proofs.append(proof)
    return ScalarVectorProofBundle(
        bound=B,
        scale=sc,
        quantized=tuple(q_vals),
        commitments=tuple(commitments),
        blindings=tuple(blindings),
        proofs=tuple(proofs),
        context_prefix=context_prefix,
    )


def verify_scalar_vector_range(
    commitments: Sequence[bytes],
    proofs: Sequence[PedersenRangeProof],
    bound: int,
    context_prefix: bytes = b"",
) -> bool:
    """Batch-verify every coordinate's commitment and range proof in a scalar vector."""
    if not commitments or len(commitments) != len(proofs):
        return False
    g_total = 0
    h_total = 0
    all_scalars: List[int] = []
    all_points: List[Tuple[int, int]] = []
    for idx, (c_bytes, proof) in enumerate(zip(commitments, proofs)):
        prep = _prepare_range_verification(c_bytes, proof, bound, _scalar_context(context_prefix, idx))
        if prep is None:
            return False
        g_c, h_c, v_s, v_p = prep
        g_total = (g_total + g_c) % P256_N
        h_total = (h_total + h_c) % P256_N
        all_scalars.extend(v_s)
        all_points.extend(v_p)
    acc = _jadd(_mul_comb_gh(g_total, h_total), _strauss_msm(all_scalars, all_points))
    return acc[2] == 0


def verify_verifiable_submission(
    submission: VerifiableScalarSubmission,
    *,
    context_prefix: Optional[bytes] = None,
) -> bool:
    """Verify a client's scalar submission: shapes, finiteness, range proofs, and openings."""
    if submission.bound < 0 or submission.scale <= 0:
        return False
    flat = [float(v) for row in submission.grad_scalars for v in row]
    if not flat or not all(math.isfinite(v) for v in flat):
        return False
    if len(submission.commitments) != len(flat) or len(submission.proofs) != len(flat):
        return False
    prefix = (
        f"round={submission.round_index}|client={submission.client_id}".encode()
        if context_prefix is None
        else context_prefix
    )
    if not verify_scalar_vector_range(submission.commitments, submission.proofs, submission.bound, prefix):
        return False
    max_float_bound = submission.bound / float(submission.scale)
    if any(abs(v) > max_float_bound + 0.5 / float(submission.scale) for v in flat):
        return False
    if submission.blindings is not None:
        if len(submission.blindings) != len(flat):
            return False
        for c_bytes, v, r in zip(submission.commitments, flat, submission.blindings):
            if (int(r) % P256_N) == 0:
                return False
            q_val = int(round(v * submission.scale))
            if not (-submission.bound <= q_val <= submission.bound):
                return False
            if not verify_pedersen_opening(c_bytes, q_val, int(r), submission.bound):
                return False
    return True


# ======================================================================================
# Dimension-Free Scalar Central DP (Analytic Gaussian / GDP & RDP Accounting)
# ======================================================================================

_ADJACENCY_FACTORS = {"add_remove": 1.0, "replace_one": 2.0}


@dataclass(frozen=True)
class ScalarDPConfig:
    """Dimension-free central DP configuration for K x P DeComFL scalars."""

    clip_norm: float
    target_epsilon: float
    delta: float
    rounds: int = 1
    sample_rate: float = 1.0
    adjacency: str = "replace_one"
    accountant: str = "auto"
    noise_multiplier: Optional[float] = None

    def __post_init__(self) -> None:
        if self.clip_norm <= 0 or not math.isfinite(self.clip_norm):
            raise ValueError(f"clip_norm must be positive finite, got {self.clip_norm}")
        if self.target_epsilon <= 0 or not math.isfinite(self.target_epsilon):
            raise ValueError(f"target_epsilon must be positive finite, got {self.target_epsilon}")
        if not (0.0 < self.delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {self.delta}")
        if self.rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {self.rounds}")
        if not (0.0 < self.sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {self.sample_rate}")
        if self.adjacency not in _ADJACENCY_FACTORS:
            raise ValueError(f"adjacency must be one of {sorted(_ADJACENCY_FACTORS)}, got {self.adjacency!r}")
        if self.accountant not in ("auto", "analytic", "gdp", "rdp"):
            raise ValueError(f"accountant must be 'auto', 'analytic', 'gdp', or 'rdp', got {self.accountant!r}")
        if self.noise_multiplier is not None and (self.noise_multiplier <= 0 or not math.isfinite(self.noise_multiplier)):
            raise ValueError(f"noise_multiplier must be positive finite or None, got {self.noise_multiplier}")


def analytic_gaussian_sigma(
    target_epsilon: float,
    delta: float,
    sensitivity: float,
    rounds: int = 1,
) -> float:
    """Analytic Gaussian noise std (Balle & Wang 2018 / exact GDP composition)."""
    if sensitivity <= 0 or not math.isfinite(sensitivity):
        raise ValueError(f"sensitivity must be positive finite, got {sensitivity}")
    z = gdp_required_noise_multiplier(target_epsilon=target_epsilon, steps=rounds, delta=delta)
    return float(z * sensitivity)


def calibrate_scalar_dp_noise(
    config: ScalarDPConfig,
    sensitivity_scale: float = 1.0,
) -> Tuple[float, float, float]:
    """Return ``(noise_multiplier, noise_std_sum, projected_epsilon)`` for ``config``.

    Uses exact analytic Gaussian / GDP calibration when ``sample_rate == 1.0``
    and ``accountant in ('auto', 'analytic', 'gdp')``, otherwise falls back to
    the subsampled RDP accountant using stdlib math only.
    """
    sensitivity = _ADJACENCY_FACTORS[config.adjacency] * config.clip_norm * float(sensitivity_scale)
    use_analytic = config.sample_rate == 1.0 and config.accountant in ("auto", "analytic", "gdp")

    if config.noise_multiplier is not None:
        z = float(config.noise_multiplier)
    elif use_analytic:
        z = float(gdp_required_noise_multiplier(config.target_epsilon, config.rounds, config.delta))
    else:
        z = float(required_noise_multiplier(config.target_epsilon, config.sample_rate, config.rounds, config.delta))

    if use_analytic:
        eps = float(gdp_epsilon(z, config.rounds, config.delta))
    else:
        eps = float(get_epsilon(compute_rdp(config.sample_rate, z, config.rounds), config.delta)[0])
    return z, z * sensitivity, eps


class ScalarDPAccountant:
    """Tracks cumulative dimension-free (epsilon, delta) across DeComFL rounds."""

    def __init__(self, config: ScalarDPConfig, sensitivity_scale: float = 1.0) -> None:
        self.config = config
        self.noise_multiplier, self.noise_std_sum, self.projected_epsilon = calibrate_scalar_dp_noise(
            config, sensitivity_scale=sensitivity_scale
        )
        self.steps_taken = 0

    def step(self, num_steps: int = 1) -> float:
        """Record ``num_steps`` releases and return current cumulative epsilon."""
        if num_steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {num_steps}")
        self.steps_taken += int(num_steps)
        return self.current_epsilon()

    def current_epsilon(self) -> float:
        if self.steps_taken == 0:
            return 0.0
        if self.config.sample_rate == 1.0 and self.config.accountant in ("auto", "analytic", "gdp"):
            return float(gdp_epsilon(self.noise_multiplier, self.steps_taken, self.config.delta))
        rdp = compute_rdp(self.config.sample_rate, self.noise_multiplier, self.steps_taken)
        return float(get_epsilon(rdp, self.config.delta)[0])


def clip_scalar_vector(
    grad_scalars: Sequence[Sequence[float]],
    clip_norm: float,
) -> Tuple[List[List[float]], float]:
    """L2-clip one client's K x P scalar matrix to ``clip_norm``."""
    if clip_norm <= 0 or not math.isfinite(clip_norm):
        raise ValueError(f"clip_norm must be positive finite, got {clip_norm}")
    arr = np.asarray(grad_scalars, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("grad_scalars must be a finite 2-D K x P matrix")
    norm = float(np.linalg.norm(arr))
    if norm > clip_norm:
        arr = arr * (clip_norm / norm)
    return arr.tolist(), norm


# ======================================================================================
# Scalar Byzantine-Robust Aggregation & Central DP Composition
# ======================================================================================

def scalar_coordinate_median(stacked: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Unbiased coordinate-wise statistical median over axis 0 (clients)."""
    arr = stacked.detach().cpu().numpy() if isinstance(stacked, torch.Tensor) else np.asarray(stacked, dtype=np.float64)
    if arr.shape[0] == 0:
        raise ValueError("scalar_coordinate_median requires at least one client")
    return np.median(arr.astype(np.float64, copy=False), axis=0)


def scalar_trimmed_mean(
    stacked: Union[np.ndarray, torch.Tensor],
    trim_ratio: float,
) -> np.ndarray:
    """Coordinate-wise beta-trimmed mean over axis 0, dropping ``floor(beta * n)`` per tail."""
    if trim_ratio is None or not math.isfinite(trim_ratio) or not (0.0 <= trim_ratio < 0.5):
        raise ValueError(f"trim_ratio must be finite and in [0, 0.5), got {trim_ratio}")
    arr = stacked.detach().cpu().numpy() if isinstance(stacked, torch.Tensor) else np.asarray(stacked, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        raise ValueError("scalar_trimmed_mean requires at least one client")
    k = int(trim_ratio * n)
    if 2 * k >= n:
        raise ValueError(f"trim_ratio={trim_ratio} trims all clients (n={n}, k={k})")
    ordered = np.sort(arr.astype(np.float64, copy=False), axis=0)
    return np.mean(ordered[k: n - k], axis=0)


def aggregate_decomfl_scalars(
    client_scalars: Sequence[Sequence[Sequence[float]]],
    *,
    method: str = "mean",
    trim_ratio: float = 0.1,
    byzantine_fraction: float = 0.0,
    clip_norm: Optional[float] = None,
) -> Tuple[List[List[float]], Dict[str, float]]:
    """Aggregate K x P scalar matrices across clients with optional L2 clip and Byzantine defense."""
    if not client_scalars:
        raise ValueError("aggregate_decomfl_scalars requires at least one client")
    rule = str(method).lower().replace("-", "_")
    if rule not in ("mean", "median", "trimmed_mean"):
        raise ValueError(f"unsupported scalar aggregation method {method!r}; expected 'mean', 'median', or 'trimmed_mean'")
    if rule == "median" and byzantine_fraction > 0.5:
        raise ValueError(f"byzantine_fraction={byzantine_fraction} exceeds median breakdown point 0.5")
    if rule == "trimmed_mean" and byzantine_fraction > trim_ratio:
        raise ValueError(f"byzantine_fraction={byzantine_fraction} exceeds trim_ratio={trim_ratio}")

    clipped_list: List[List[List[float]]] = []
    clipped_count = 0
    orig_norms: List[float] = []
    for mat in client_scalars:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2 or not np.all(np.isfinite(arr)):
            raise ValueError("each client scalar matrix must be finite 2-D K x P")
        if clip_norm is not None:
            clipped_mat, norm = clip_scalar_vector(arr, clip_norm)
            if norm > clip_norm:
                clipped_count += 1
            clipped_list.append(clipped_mat)
            orig_norms.append(norm)
        else:
            clipped_list.append(arr.tolist())
            orig_norms.append(float(np.linalg.norm(arr)))

    stacked = np.asarray(clipped_list, dtype=np.float64)
    if rule == "mean":
        agg = np.mean(stacked, axis=0)
    elif rule == "median":
        agg = scalar_coordinate_median(stacked)
    else:
        agg = scalar_trimmed_mean(stacked, trim_ratio=trim_ratio)

    stats = {
        "num_clients": float(stacked.shape[0]),
        "clipped_clients": float(clipped_count),
        "max_norm": float(max(orig_norms)) if orig_norms else 0.0,
    }
    return agg.tolist(), stats


def apply_scalar_central_dp(
    client_scalars: Sequence[Sequence[Sequence[float]]],
    dp_config: ScalarDPConfig,
    *,
    method: str = "mean",
    trim_ratio: float = 0.1,
    byzantine_fraction: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    accountant: Optional[ScalarDPAccountant] = None,
) -> Tuple[List[List[float]], Dict[str, float]]:
    """Clip K x P scalars, aggregate, and add dimension-free calibrated Gaussian noise.

    For ``method='mean'``, sensitivity of the sum is ``adjacency_factor * C``
    (completely independent of both model dimension d and K*P), so the mean
    receives noise with std ``noise_std_sum / n``.
    For ``method='trimmed_mean'``, each coordinate shifts by at most
    ``adjacency_factor * C / (n - 2k)``, giving L2 sensitivity factor
    ``sqrt(K*P) * n / (n - 2k)`` on the sum.
    """
    if not client_scalars:
        raise ValueError("apply_scalar_central_dp requires at least one client")
    n = len(client_scalars)
    k_dim = len(client_scalars[0])
    p_dim = len(client_scalars[0][0]) if k_dim > 0 else 0
    rule = str(method).lower().replace("-", "_")

    sens_scale = 1.0
    if rule == "trimmed_mean":
        trim_k = int(trim_ratio * n)
        if 2 * trim_k >= n:
            raise ValueError(f"trim_ratio={trim_ratio} removes all clients (n={n})")
        sens_scale = math.sqrt(max(1, k_dim * p_dim)) * (n / float(n - 2 * trim_k))
    elif rule == "median":
        if n < 3:
            raise ValueError("scalar DP with median requires at least 3 clients")
        sens_scale = math.sqrt(max(1, k_dim * p_dim)) * float(n)

    acc = accountant if accountant is not None else ScalarDPAccountant(dp_config, sensitivity_scale=sens_scale)
    agg_mean, stats = aggregate_decomfl_scalars(
        client_scalars,
        method=rule,
        trim_ratio=trim_ratio,
        byzantine_fraction=byzantine_fraction,
        clip_norm=dp_config.clip_norm,
    )

    noise_std_mean = acc.noise_std_sum / float(n)
    if rng is not None:
        noise = rng.normal(0.0, noise_std_mean, size=(k_dim, p_dim))
    else:
        raw_bytes = secrets.token_bytes(k_dim * p_dim * 8)
        # Box-Muller transform from OS CSPRNG bytes for cryptographic independence
        u = (np.frombuffer(raw_bytes, dtype=np.uint64).astype(np.float64) + 0.5) / float(1 << 64)
        u = np.clip(u.reshape(k_dim, p_dim), 1e-16, 1.0 - 1e-16)
        if k_dim * p_dim > 1:
            flat_u = u.reshape(-1)
            out_n = np.empty_like(flat_u)
            for idx in range(0, flat_u.size - 1, 2):
                r_val = math.sqrt(-2.0 * math.log(float(flat_u[idx])))
                theta = 2.0 * math.pi * float(flat_u[idx + 1])
                out_n[idx] = r_val * math.cos(theta)
                out_n[idx + 1] = r_val * math.sin(theta)
            if flat_u.size % 2 == 1:
                r_val = math.sqrt(-2.0 * math.log(float(flat_u[-1])))
                v_extra = (int.from_bytes(secrets.token_bytes(8), "big") + 0.5) / float(1 << 64)
                out_n[-1] = r_val * math.cos(2.0 * math.pi * v_extra)
            noise = out_n.reshape(k_dim, p_dim) * noise_std_mean
        else:
            r_val = math.sqrt(-2.0 * math.log(float(u[0, 0])))
            v_extra = (int.from_bytes(secrets.token_bytes(8), "big") + 0.5) / float(1 << 64)
            noise = np.array([[r_val * math.cos(2.0 * math.pi * v_extra) * noise_std_mean]], dtype=np.float64)

    noisy_mean = np.asarray(agg_mean, dtype=np.float64) + noise
    eps_spent = acc.step(1)
    stats.update({
        "noise_multiplier": float(acc.noise_multiplier),
        "noise_std_mean": float(noise_std_mean),
        "epsilon_spent": float(eps_spent),
    })
    return noisy_mean.tolist(), stats
