"""Pure-Python ECDH-PSI alignment over NIST P-256 using compressed SEC1 points.

Security note:
    Although ``_scalar_mul`` uses a fixed-width Montgomery ladder with bitwise
    conditional swaps and ``ECDHPSIParty`` applies fresh multiplicative-order
    scalar blinding ``k' = k + m * _ORDER``, CPython ``int`` big-integer arithmetic
    and heap allocation are NOT hardware constant-time against microarchitectural,
    cache, or timing side-channel attacks.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
import secrets
from typing import Sequence

_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_A = _P - 3
_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_SQRT_EXP = (_P + 1) // 4
_INF_JAC = (0, 1, 0)
_HASH_DOMAIN = b"fedlearn-vfl-ecdh-psi-p256-v1|"


@dataclass(frozen=True)
class P256Point:
    """Affine point on NIST P-256 (cofactor-1 prime-order curve)."""

    x: int
    y: int
    infinity: bool = False

    def __post_init__(self) -> None:
        if self.infinity:
            if self.x != 0 or self.y != 0:
                raise ValueError("Infinity point must have x=0, y=0")
            return
        if not (0 <= self.x < _P and 0 <= self.y < _P):
            raise ValueError("P-256 point coordinates out of field range")
        if (self.y * self.y) % _P != (pow(self.x, 3, _P) + _A * self.x + _B) % _P:
            raise ValueError("Point is not on NIST P-256")

    def is_point_at_infinity(self) -> bool:
        return self.infinity

    def __mul__(self, scalar: int) -> "P256Point":
        if not isinstance(scalar, int):
            return NotImplemented
        return _scalar_mul(scalar, self)

    def __rmul__(self, scalar: int) -> "P256Point":
        if not isinstance(scalar, int):
            return NotImplemented
        return _scalar_mul(scalar, self)


P256_INFINITY = P256Point(0, 0, infinity=True)


@dataclass(frozen=True)
class PSIAlignment:
    """Aligned local row indices and shared intersection commitment."""

    local_indices: list[int]
    intersection_size: int
    protocol_digest: str


def _normalize_id(entity_id: str | bytes) -> bytes:
    return entity_id.encode("utf-8") if isinstance(entity_id, str) else bytes(entity_id)


def _y_from_x(x: int, parity: int) -> int | None:
    if not (0 <= x < _P):
        return None
    rhs = (pow(x, 3, _P) + _A * x + _B) % _P
    y = pow(rhs, _SQRT_EXP, _P)
    if (y * y) % _P != rhs:
        return None
    return _P - y if (y & 1) != (parity & 1) else y


def _jdouble(pt: tuple[int, int, int]) -> tuple[int, int, int]:
    X1, Y1, Z1 = pt
    if Z1 == 0 or Y1 == 0:
        return _INF_JAC
    Z1Z1 = (Z1 * Z1) % _P
    Y1Y1 = (Y1 * Y1) % _P
    S = (4 * X1 * Y1Y1) % _P
    M = (3 * (X1 - Z1Z1) * (X1 + Z1Z1)) % _P
    X3 = (M * M - 2 * S) % _P
    Y3 = (M * (S - X3) - 8 * Y1Y1 * Y1Y1) % _P
    Z3 = (2 * Y1 * Z1) % _P
    return (X3, Y3, Z3)


def _jadd(p1: tuple[int, int, int], p2: tuple[int, int, int]) -> tuple[int, int, int]:
    X1, Y1, Z1 = p1
    X2, Y2, Z2 = p2
    if Z1 == 0:
        return p2
    if Z2 == 0:
        return p1
    Z1Z1 = (Z1 * Z1) % _P
    Z2Z2 = (Z2 * Z2) % _P
    U1 = (X1 * Z2Z2) % _P
    U2 = (X2 * Z1Z1) % _P
    S1 = (Y1 * Z2 * Z2Z2) % _P
    S2 = (Y2 * Z1 * Z1Z1) % _P
    if U1 == U2:
        if S1 != S2:
            return _INF_JAC
        return _jdouble(p1)
    H = (U2 - U1) % _P
    I = (4 * H * H) % _P
    J = (H * I) % _P
    r = (2 * (S2 - S1)) % _P
    V = (U1 * I) % _P
    X3 = (r * r - J - 2 * V) % _P
    Y3 = (r * (V - X3) - 2 * S1 * J) % _P
    Z3 = (((Z1 + Z2) ** 2 - Z1Z1 - Z2Z2) * H) % _P
    return (X3, Y3, Z3)


def _to_affine(pt: tuple[int, int, int]) -> P256Point:
    X, Y, Z = pt
    if Z == 0:
        return P256_INFINITY
    zi = pow(Z, _P - 2, _P)
    zi2 = (zi * zi) % _P
    return P256Point((X * zi2) % _P, (Y * zi2 * zi) % _P)


def _cswap_jac(
    bit: int,
    p0: tuple[int, int, int],
    p1: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    mask = -int(bit & 1)
    dx = (p0[0] ^ p1[0]) & mask
    dy = (p0[1] ^ p1[1]) & mask
    dz = (p0[2] ^ p1[2]) & mask
    return (p0[0] ^ dx, p0[1] ^ dy, p0[2] ^ dz), (p1[0] ^ dx, p1[1] ^ dy, p1[2] ^ dz)


def _scalar_mul(scalar: int, point: P256Point) -> P256Point:
    """Montgomery ladder scalar multiplication on NIST P-256.

    Note: CPython ``int`` big-integer arithmetic is not hardware constant-time.
    Blinded scalars ``k' = k + m * _ORDER`` (``< 2**320``) execute a fixed 320-bit
    ladder without reducing modulo ``_ORDER`` prior to the loop, while unblinded
    256-bit scalars execute a fixed 256-bit ladder and zero-order multiples
    return ``P256_INFINITY``.
    """
    raw = int(scalar)
    if point.infinity or (raw % _ORDER) == 0:
        return P256_INFINITY
    if raw < 0:
        raw %= _ORDER
    if raw < (1 << 256):
        bit_width = 256
    elif raw < (1 << 320):
        bit_width = 320
    else:
        bit_width = raw.bit_length()
    r0 = _INF_JAC
    r1 = (point.x, point.y, 1)
    for bit_idx in range(bit_width - 1, -1, -1):
        bit = (raw >> bit_idx) & 1
        r0, r1 = _cswap_jac(bit, r0, r1)
        r1 = _jadd(r0, r1)
        r0 = _jdouble(r0)
        r0, r1 = _cswap_jac(bit, r0, r1)
    return _to_affine(r0)


def hash_to_p256(entity_id: str | bytes) -> P256Point:
    """Map an identifier deterministically to a non-infinity NIST P-256 point."""
    raw = _normalize_id(entity_id)
    for ctr in range(1024):
        digest = hashlib.sha512(_HASH_DOMAIN + ctr.to_bytes(4, "big") + raw).digest()
        x = int.from_bytes(digest[:32], "big")
        if x >= _P:
            continue
        y = _y_from_x(x, digest[32] & 1)
        if y is not None:
            return P256Point(x, y)
    raise RuntimeError("Failed to hash identifier onto P-256")


def encode_point(point: P256Point) -> bytes:
    """Encode a non-infinity P-256 point as a 33-byte compressed SEC1 value."""
    if point.is_point_at_infinity():
        raise ValueError("Cannot encode point at infinity")
    prefix = b"\x03" if int(point.y) & 1 else b"\x02"
    return prefix + int(point.x).to_bytes(32, "big")


def decode_point(data: bytes) -> P256Point:
    """Decode and validate a 33-byte compressed SEC1 P-256 point."""
    if not isinstance(data, (bytes, bytearray)) or len(data) != 33 or data[0] not in (2, 3):
        raise ValueError("Invalid compressed P-256 point encoding")
    x = int.from_bytes(data[1:], "big")
    y = _y_from_x(x, data[0] & 1)
    if y is None:
        raise ValueError("Decoded point is not on P-256")
    return P256Point(x, y)


class ECDHPSIParty:
    """Single party in a two-party P-256 ECDH-PSI alignment exchange.

    Applies per-point scalar blinding ``k' = k + m * _ORDER`` in ``blind_local``
    and ``double_blind``; see module docstring for CPython ``int`` timing caveats.
    """

    def __init__(
        self,
        entity_ids: Sequence[str | bytes],
        scalar: int | None = None,
        seed: int | None = None,
    ) -> None:
        items = [_normalize_id(eid) for eid in entity_ids]
        if len(set(items)) != len(items):
            raise ValueError("entity_ids must be unique")
        if scalar is None:
            scalar = secrets.randbelow(_ORDER - 1) + 1
        elif not (1 <= int(scalar) < _ORDER):
            raise ValueError("scalar must satisfy 1 <= scalar < P-256 order")
        self._items = items
        self._scalar = int(scalar)
        self._perm = list(range(len(items)))
        rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
        rng.shuffle(self._perm)

    def _blind_scalar(self) -> int:
        return self._scalar + ((1 << 63) + secrets.randbelow(1 << 63)) * _ORDER

    def blind_local(self) -> list[bytes]:
        """Hash, scalar-blind, and permute local identifiers."""
        return [
            encode_point(_scalar_mul(self._blind_scalar(), hash_to_p256(self._items[idx])))
            for idx in self._perm
        ]

    def double_blind(self, peer_blinded: Sequence[bytes]) -> list[bytes]:
        """Apply this party's secret scalar to peer-blinded compressed points."""
        normalized = [bytes(raw) for raw in peer_blinded]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate blinded points received from peer")
        out: list[bytes] = []
        for raw in normalized:
            pt = _scalar_mul(self._blind_scalar(), decode_point(raw))
            if pt.is_point_at_infinity():
                raise ValueError("Double-blinding produced point at infinity")
            out.append(encode_point(pt))
        return out

    def align_from_double_blinded(
        self,
        own_double_blinded: Sequence[bytes],
        peer_double_blinded: Sequence[bytes],
    ) -> PSIAlignment:
        """Compute canonical sorted alignment from both parties' double-blinded sets."""
        own_norm = [bytes(raw) for raw in own_double_blinded]
        peer_norm = [bytes(raw) for raw in peer_double_blinded]
        if len(own_norm) != len(self._items):
            raise ValueError("own_double_blinded length does not match local entity_ids")
        if len(set(own_norm)) != len(own_norm):
            raise ValueError("Duplicate double-blinded points in own_double_blinded")
        if len(set(peer_norm)) != len(peer_norm):
            raise ValueError("Duplicate double-blinded points received from peer")
        for raw in own_norm:
            decode_point(raw)
        for raw in peer_norm:
            decode_point(raw)
        peer_set = set(peer_norm)
        matches = sorted(
            (
                (pt_bytes, self._perm[pos])
                for pos, pt_bytes in enumerate(own_norm)
                if pt_bytes in peer_set
            ),
            key=lambda item: item[0],
        )
        local_indices = [orig_idx for _, orig_idx in matches]
        digest = hashlib.sha256(b"".join(pt for pt, _ in matches)).hexdigest()
        return PSIAlignment(
            local_indices=local_indices,
            intersection_size=len(matches),
            protocol_digest=digest,
        )


def run_ecdh_psi(
    ids_a: Sequence[str | bytes],
    ids_b: Sequence[str | bytes],
) -> tuple[PSIAlignment, PSIAlignment]:
    """Run a two-party P-256 ECDH-PSI protocol and return aligned indices for each side."""
    party_a = ECDHPSIParty(ids_a)
    party_b = ECDHPSIParty(ids_b)
    blind_a = party_a.blind_local()
    blind_b = party_b.blind_local()
    double_a = party_b.double_blind(blind_a)
    double_b = party_a.double_blind(blind_b)
    return (
        party_a.align_from_double_blinded(double_a, double_b),
        party_b.align_from_double_blinded(double_b, double_a),
    )
