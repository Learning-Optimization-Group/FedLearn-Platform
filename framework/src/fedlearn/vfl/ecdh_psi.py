"""ECDH-PSI alignment over NIST P-256 using compressed SEC1 points."""
from __future__ import annotations

import hashlib
import random
import secrets
from dataclasses import dataclass
from typing import Sequence

from Crypto.PublicKey import ECC
from Crypto.PublicKey._point import EccPoint
from Crypto.Random import random as crypto_random

_CURVE = ECC._curves["P-256"]
_P = int(_CURVE.p)
_B = int(_CURVE.b)
_ORDER = int(_CURVE.order)
_SQRT_EXP = (_P + 1) // 4
_HASH_DOMAIN = b"fedlearn-vfl-ecdh-psi-p256-v1|"


@dataclass(frozen=True)
class PSIAlignment:
    """Aligned local row indices and shared intersection commitment."""

    local_indices: list[int]
    intersection_size: int
    protocol_digest: str


def _normalize_id(entity_id: str | bytes) -> bytes:
    return entity_id.encode("utf-8") if isinstance(entity_id, str) else bytes(entity_id)


def _y_from_x(x: int, parity: int) -> int | None:
    if x >= _P:
        return None
    rhs = (pow(x, 3, _P) - 3 * x + _B) % _P
    y = pow(rhs, _SQRT_EXP, _P)
    if pow(y, 2, _P) != rhs:
        return None
    return _P - y if (y & 1) != (parity & 1) else y


def hash_to_p256(entity_id: str | bytes) -> EccPoint:
    """Map an identifier deterministically to a non-infinity NIST P-256 point."""
    raw = _normalize_id(entity_id)
    for ctr in range(1024):
        digest = hashlib.sha512(_HASH_DOMAIN + ctr.to_bytes(4, "big") + raw).digest()
        x = int.from_bytes(digest[:32], "big")
        y = _y_from_x(x, digest[32] & 1)
        if y is not None:
            return EccPoint(x, y, curve="P-256")
    raise RuntimeError("Failed to hash identifier onto P-256")


def encode_point(point: EccPoint) -> bytes:
    """Encode a non-infinity P-256 point as a 33-byte compressed SEC1 value."""
    if point.is_point_at_infinity():
        raise ValueError("Cannot encode point at infinity")
    prefix = b"\x03" if int(point.y) & 1 else b"\x02"
    return prefix + int(point.x).to_bytes(32, "big")


def decode_point(data: bytes) -> EccPoint:
    """Decode and validate a 33-byte compressed SEC1 P-256 point."""
    if len(data) != 33 or data[0] not in (2, 3):
        raise ValueError("Invalid compressed P-256 point encoding")
    x = int.from_bytes(data[1:], "big")
    y = _y_from_x(x, data[0] & 1)
    if y is None:
        raise ValueError("Decoded point is not on P-256")
    return EccPoint(x, y, curve="P-256")


class ECDHPSIParty:
    """Single party in a two-party P-256 ECDH-PSI alignment exchange."""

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
            scalar = crypto_random.randrange(1, _ORDER)
        elif not (1 <= scalar < _ORDER):
            raise ValueError("scalar must satisfy 1 <= scalar < P-256 order")
        self._items = items
        self._scalar = int(scalar)
        self._perm = list(range(len(items)))
        rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
        rng.shuffle(self._perm)

    def blind_local(self) -> list[bytes]:
        """Hash, scalar-blind, and permute local identifiers."""
        return [
            encode_point(self._scalar * hash_to_p256(self._items[idx]))
            for idx in self._perm
        ]

    def double_blind(self, peer_blinded: Sequence[bytes]) -> list[bytes]:
        """Apply this party's secret scalar to peer-blinded compressed points."""
        if len(set(peer_blinded)) != len(peer_blinded):
            raise ValueError("Duplicate blinded points received from peer")
        out: list[bytes] = []
        for raw in peer_blinded:
            pt = self._scalar * decode_point(raw)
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
        if len(own_double_blinded) != len(self._items):
            raise ValueError("own_double_blinded length does not match local entity_ids")
        if len(set(peer_double_blinded)) != len(peer_double_blinded):
            raise ValueError("Duplicate double-blinded points received from peer")
        for raw in peer_double_blinded:
            decode_point(raw)
        peer_set = set(peer_double_blinded)
        matches = sorted(
            (
                (pt_bytes, self._perm[pos])
                for pos, pt_bytes in enumerate(own_double_blinded)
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
