"""LightSecAgg with coded mask shares (So, Guler, Avestimehr, MLSys 2022, arXiv:2109.14236).

``lightsecagg.py`` Shamir-shares every coordinate of a client's mask to every peer, so each peer
receives a full-length share and the offline traffic is ``N * L`` field elements per client. The
paper's encoding splits the mask into ``U - T`` pieces, appends ``T`` uniformly random pieces, and
sends peer ``j`` the evaluation at ``alpha_j`` of the degree ``U - 1`` polynomial through those
``U`` pieces. Each share is ``ceil(L / (U - T))`` elements long.

* Privacy: any ``T`` colluding peers see ``T`` evaluations, which the ``T`` random pieces make
  uniform and independent of the mask (the ``T x T`` block of the encoding matrix on the random
  pieces is invertible).
* Dropout resilience: any ``U`` surviving peers' summed shares determine the summed polynomial, so
  the server recovers the aggregate mask of the survivors with one decode while up to ``N - U``
  peers have dropped.

As in ``lightsecagg.py``, shares are assumed to travel over authenticated private channels, and a
malicious client submitting inconsistent shares is out of scope.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fedlearn.privacy import distributed_skellam as skellam
from fedlearn.security.key_agreement import decrypt_share, derive_shared_key, encrypt_share

__all__ = [
    "CodedParams",
    "CodedSecAggBridge",
    "client_mask",
    "encoding_matrix",
    "encode_mask",
    "decode_aggregate_mask",
    "secure_sum",
    "bytes_per_client",
    "flatten_dense_update",
    "unflatten_dense_update",
    "quantize_dense_vector",
    "dequantize_dense_vector",
    "csprng_coded_mask",
    "seal_coded_share",
    "open_coded_share",
]


@dataclass(frozen=True)
class CodedParams:
    """``num_users`` N, privacy threshold ``privacy`` T (colluders), target survivors ``target`` U, field ``prime``."""
    num_users: int
    privacy: int
    target: int
    prime: int

    def __post_init__(self):
        if not 0 <= self.privacy < self.target <= self.num_users:
            raise ValueError(f"need 0 <= T < U <= N, got T={self.privacy} U={self.target} N={self.num_users}")
        if self.prime <= self.target + self.num_users:
            raise ValueError("the field must hold U + N distinct evaluation points")
        if self.prime >= 2 ** 31:
            raise ValueError("prime must be below 2**31 so field products fit in int64")

    @property
    def pieces(self) -> int:
        return self.target - self.privacy

    def betas(self) -> List[int]:
        return list(range(1, self.target + 1))

    def alphas(self) -> List[int]:
        return list(range(self.target + 1, self.target + self.num_users + 1))

    def piece_length(self, length: int) -> int:
        return math.ceil(length / self.pieces)


def _inv(a: int, p: int) -> int:
    return pow(int(a) % p, p - 2, p)


def _lagrange(nodes: Sequence[int], points: Sequence[int], p: int) -> np.ndarray:
    """``M[r, k]`` = the k-th Lagrange basis polynomial over ``nodes`` evaluated at ``points[r]``, mod p."""
    out = np.zeros((len(points), len(nodes)), dtype=np.int64)
    for r, x in enumerate(points):
        for k, xk in enumerate(nodes):
            num, den = 1, 1
            for m, xm in enumerate(nodes):
                if m != k:
                    num = num * (x - xm) % p
                    den = den * (xk - xm) % p
            out[r, k] = num * _inv(den, p) % p
    return out


@lru_cache(maxsize=8)
def encoding_matrix(params: CodedParams) -> np.ndarray:
    """``W[j, k]``: the weight of piece ``k`` in peer ``j``'s share (N x U), read-only and cached."""
    out = _lagrange(params.betas(), params.alphas(), params.prime)
    out.flags.writeable = False
    return out


def _matmul_mod(a: np.ndarray, b: np.ndarray, p: int) -> np.ndarray:
    """(a @ b) mod p for int64 entries in [0, p), accumulating term by term so nothing overflows."""
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.int64)
    for k in range(a.shape[1]):
        out = (out + np.outer(a[:, k], b[k]) % p) % p
    return out


def client_mask(client_id: str, round_seed: int, length: int, prime: int) -> np.ndarray:
    """Client ``i``'s uniform field mask for one round, regenerable from ``(client_id, round_seed)``."""
    digest = hashlib.sha256(f"coded-lightsecagg|{round_seed}|{client_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big")).integers(0, prime, size=length, dtype=np.int64)


def encode_mask(mask: np.ndarray, params: CodedParams, rng: np.random.Generator,
                weights: np.ndarray = None) -> np.ndarray:
    """The N coded shares of ``mask`` (row j goes to peer j), each ``piece_length`` elements."""
    p, m = params.prime, params.piece_length(mask.size)
    padded = np.zeros(m * params.pieces, dtype=np.int64)
    padded[:mask.size] = np.mod(mask, p)
    pieces = np.concatenate([padded.reshape(params.pieces, m),
                             rng.integers(0, p, size=(params.privacy, m), dtype=np.int64)])
    w = encoding_matrix(params) if weights is None else weights
    return _matmul_mod(w, pieces, p)


def decode_aggregate_mask(summed_shares: Dict[int, np.ndarray], params: CodedParams, length: int) -> np.ndarray:
    """Sum of the survivors' masks from ``U`` peers' summed shares (keys are peer indices 0..N-1)."""
    if len(summed_shares) < params.target:
        raise ValueError(f"decoding needs U={params.target} summed shares, got {len(summed_shares)}")
    holders = sorted(summed_shares)[:params.target]
    alphas = params.alphas()
    basis = _lagrange([alphas[j] for j in holders], params.betas()[:params.pieces], params.prime)
    stacked = np.stack([np.mod(summed_shares[j], params.prime) for j in holders])
    return _matmul_mod(basis, stacked, params.prime).reshape(-1)[:length]


def secure_sum(messages: Dict[int, np.ndarray], params: CodedParams, round_seed: int, *,
               rng: np.random.Generator, dropped_after_upload: Iterable[int] = ()) -> Tuple[np.ndarray, Dict]:
    """Run one round of the protocol in-process over ``messages`` (client index -> field vector).

    Every client in ``messages`` uploads ``message + mask``; clients in ``dropped_after_upload`` then
    go silent, and the server decodes the aggregate mask from the remaining peers. Returns the field
    sum of the messages and a record of what was exchanged.
    """
    p = params.prime
    ids = sorted(messages)
    if len(ids) != params.num_users:
        raise ValueError(f"protocol was set up for N={params.num_users} clients, got {len(ids)}")
    length = int(next(iter(messages.values())).size)
    weights = encoding_matrix(params)
    held = {j: [] for j in range(params.num_users)}
    masked_total = np.zeros(length, dtype=np.int64)
    for i in ids:
        mask = client_mask(str(i), round_seed, length, p)
        shares = encode_mask(mask, params, rng, weights)
        for j in range(params.num_users):
            held[j].append(shares[j])
        masked_total = (masked_total + np.mod(messages[i], p) + mask) % p
    silent = {ids.index(c) for c in dropped_after_upload}
    replies = {j: np.mod(np.sum(np.stack(held[j]), axis=0), p) for j in range(params.num_users) if j not in silent}
    aggregate_mask = decode_aggregate_mask(replies, params, length)
    record = {"replies": len(replies), "piece_length": params.piece_length(length), "length": length}
    return (masked_total - aggregate_mask) % p, record


def bytes_per_client(length: int, params: CodedParams, *, bits: int, coded: bool = True) -> Dict[str, float]:
    """Analytic per-client traffic of one round, with field elements bit-packed at ``bits`` bits.

    ``coded=False`` gives the full-length Shamir sharing of ``lightsecagg.py`` under the same accounting.
    """
    share = params.piece_length(length) if coded else length
    element = bits / 8.0
    offline = (params.num_users - 1) * share * element
    upload = length * element
    recovery = share * element
    return {"offlineShares": offline, "maskedUpload": upload, "recoveryShare": recovery,
            "total": offline + upload + recovery}


# ======================================================================================
# Dense Tensor + Distributed Skellam Quantization Bridge for Coded LightSecAgg
# ======================================================================================

def flatten_dense_update(
    update: Union[OrderedDict[str, torch.Tensor], torch.Tensor, np.ndarray, Sequence[float]],
) -> Tuple[np.ndarray, Optional[OrderedDict[str, torch.Tensor]]]:
    """Flatten a tensor, state dict, numpy array, or sequence into a 1-D float64 vector."""
    if isinstance(update, OrderedDict) or (isinstance(update, dict) and all(isinstance(v, torch.Tensor) for v in update.values())):
        template = OrderedDict((k, v.detach().cpu()) for k, v in update.items())
        flat = torch.cat([v.detach().cpu().to(torch.float64).reshape(-1) for v in update.values()]).numpy()
        return flat, template
    if isinstance(update, torch.Tensor):
        return update.detach().cpu().to(torch.float64).reshape(-1).numpy(), None
    arr = np.asarray(update, dtype=np.float64).reshape(-1)
    return arr, None


def unflatten_dense_update(
    flat: Union[np.ndarray, torch.Tensor],
    template: Optional[OrderedDict[str, torch.Tensor]] = None,
) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    """Restore a 1-D float32 tensor or state dict matching ``template``."""
    vec = flat.detach().cpu().to(torch.float32) if isinstance(flat, torch.Tensor) else torch.from_numpy(np.asarray(flat, dtype=np.float32))
    if template is None:
        return vec
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    offset = 0
    for key, ref in template.items():
        numel = ref.numel()
        out[key] = vec[offset:offset + numel].reshape(ref.shape).clone()
        offset += numel
    return out


def csprng_coded_mask(length: int, prime: int) -> np.ndarray:
    """Cryptographically uniform random field mask in [0, prime)^length using os.urandom."""
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if not (2 <= prime < 2 ** 31):
        raise ValueError(f"prime must be in [2, 2^31 - 1], got {prime}")
    raw = np.frombuffer(os.urandom(length * 4), dtype=np.uint32).copy()
    limit = (2 ** 32 // prime) * prime
    bad = raw >= limit
    while np.any(bad):
        raw[bad] = np.frombuffer(os.urandom(int(np.sum(bad)) * 4), dtype=np.uint32)
        bad = raw >= limit
    return (raw % prime).astype(np.int64)


def quantize_dense_vector(
    update: Union[OrderedDict[str, torch.Tensor], torch.Tensor, np.ndarray, Sequence[float]],
    *,
    scale: int = 1_000_000,
    prime: int = 2 ** 31 - 1,
    skellam_plan: Optional[skellam.SkellamPlan] = None,
    signs: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    clip: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Quantize a dense tensor/state-dict into finite-field integers (fixed-point or Skellam)."""
    flat, template = flatten_dense_update(update)
    if not np.all(np.isfinite(flat)):
        raise ValueError("dense update contains non-finite values")

    if skellam_plan is not None:
        if signs is None:
            raise ValueError("signs array is required when skellam_plan is provided")
        gen = rng if rng is not None else np.random.default_rng(int.from_bytes(os.urandom(8), "big"))
        field_vec, integers, tries = skellam.encode(flat, skellam_plan, signs, gen, clip=clip)
        meta: Dict[str, object] = {
            "mode": "skellam",
            "prime": skellam_plan.prime,
            "length": skellam_plan.d_pad,
            "orig_dim": skellam_plan.d,
            "rounding_tries": tries,
            "unreduced_integers": integers,
            "template": template,
        }
        return field_vec.astype(np.int64), meta

    q = np.mod(np.round(flat * float(scale)).astype(np.int64), int(prime))
    meta = {
        "mode": "fixed_point",
        "prime": int(prime),
        "scale": int(scale),
        "length": int(q.size),
        "orig_dim": int(q.size),
        "template": template,
    }
    return q, meta


def dequantize_dense_vector(
    field_sum: Union[np.ndarray, torch.Tensor, Sequence[int]],
    *,
    scale: int = 1_000_000,
    prime: int = 2 ** 31 - 1,
    skellam_plan: Optional[skellam.SkellamPlan] = None,
    signs: Optional[np.ndarray] = None,
    num_clients: int = 1,
    average: bool = False,
    template: Optional[OrderedDict[str, torch.Tensor]] = None,
) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
    """Decode an aggregated finite-field sum back into float32 tensor or state dict."""
    arr = field_sum.detach().cpu().numpy().astype(np.int64) if isinstance(field_sum, torch.Tensor) else np.asarray(field_sum, dtype=np.int64)
    if skellam_plan is not None:
        if signs is None:
            raise ValueError("signs array is required when skellam_plan is provided")
        decoded = skellam.decode(arr, skellam_plan, signs)
    else:
        p = int(prime)
        v = np.mod(arr, p)
        centred = np.where(v > p // 2, v - p, v).astype(np.float64)
        decoded = centred / float(scale)

    if average and num_clients > 0:
        decoded = decoded / float(num_clients)
    return unflatten_dense_update(decoded.astype(np.float32), template=template)


def _coded_context(round_num: int) -> bytes:
    return f"fedlearn|lightsecagg-coded|round={int(round_num)}".encode()


def _coded_ad(round_num: int, sender: int, recipient: int) -> bytes:
    return f"coded|round={int(round_num)}|from={int(sender)}|to={int(recipient)}".encode()


def seal_coded_share(
    sender_private_key: bytes,
    recipient_public_key: bytes,
    coded_share: Union[np.ndarray, torch.Tensor, Sequence[int]],
    round_num: int,
    sender_partition: int,
    recipient_partition: int,
) -> bytes:
    """Encrypt one coded LightSecAgg share vector with X25519 + AES-GCM."""
    key = derive_shared_key(sender_private_key, recipient_public_key, context=_coded_context(round_num))
    arr = np.asarray(coded_share, dtype=np.int64).reshape(-1)
    payload = b"".join(int(v).to_bytes(8, "big", signed=False) for v in arr.tolist())
    return encrypt_share(key, payload, _coded_ad(round_num, sender_partition, recipient_partition))


def open_coded_share(
    recipient_private_key: bytes,
    sender_public_key: bytes,
    ciphertext: bytes,
    round_num: int,
    sender_partition: int,
    recipient_partition: int,
) -> np.ndarray:
    """Decrypt an inbound coded LightSecAgg share vector."""
    key = derive_shared_key(recipient_private_key, sender_public_key, context=_coded_context(round_num))
    raw = decrypt_share(key, ciphertext, _coded_ad(round_num, sender_partition, recipient_partition))
    if len(raw) % 8 != 0:
        raise ValueError(f"coded share payload is {len(raw)} bytes, not a multiple of 8")
    return np.array([int.from_bytes(raw[i:i + 8], "big", signed=False) for i in range(0, len(raw), 8)], dtype=np.int64)


class CodedSecAggBridge:
    """Client/server bridge combining Coded LightSecAgg with dense/Skellam quantization."""

    def __init__(
        self,
        params: CodedParams,
        *,
        scale: int = 1_000_000,
        skellam_plan: Optional[skellam.SkellamPlan] = None,
    ) -> None:
        if skellam_plan is not None and skellam_plan.prime != params.prime:
            raise ValueError(
                f"skellam_plan.prime ({skellam_plan.prime}) must match CodedParams.prime ({params.prime})"
            )
        self.params = params
        self.scale = int(scale)
        self.skellam_plan = skellam_plan

    def prepare_client_upload(
        self,
        update: Union[OrderedDict[str, torch.Tensor], torch.Tensor, np.ndarray, Sequence[float]],
        *,
        round_seed: int = 0,
        clip: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
        """Quantize dense update, draw CSPRNG mask, return ``(masked, shares, mask, meta)``."""
        gen = rng if rng is not None else np.random.default_rng(int.from_bytes(os.urandom(8), "big"))
        signs = skellam.rotation_signs(round_seed, self.skellam_plan.d_pad) if self.skellam_plan is not None else None
        q, meta = quantize_dense_vector(
            update,
            scale=self.scale,
            prime=self.params.prime,
            skellam_plan=self.skellam_plan,
            signs=signs,
            rng=gen,
            clip=clip,
        )
        mask = csprng_coded_mask(q.size, self.params.prime)
        shares = encode_mask(mask, self.params, gen)
        masked = np.mod(q + mask, self.params.prime)
        meta["signs"] = signs
        return masked, shares, mask, meta

    def recover_sum(
        self,
        masked_values: Sequence[Union[np.ndarray, torch.Tensor]],
        summed_shares: Dict[int, Union[np.ndarray, torch.Tensor]],
        length: int,
        *,
        round_seed: int = 0,
        num_clients: Optional[int] = None,
        average: bool = False,
        template: Optional[OrderedDict[str, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, OrderedDict[str, torch.Tensor]]:
        """Decode coded aggregate mask from ``U`` holders and recover dense sum/mean."""
        if not masked_values:
            raise ValueError("recover_sum requires at least one masked value")
        p = self.params.prime
        masked_total = np.zeros(length, dtype=np.int64)
        for mv in masked_values:
            arr = mv.detach().cpu().numpy().astype(np.int64) if isinstance(mv, torch.Tensor) else np.asarray(mv, dtype=np.int64)
            masked_total = np.mod(masked_total + arr, p)

        norm_shares = {
            int(k): (v.detach().cpu().numpy().astype(np.int64) if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.int64))
            for k, v in summed_shares.items()
        }
        agg_mask = decode_aggregate_mask(norm_shares, self.params, length)
        plain_field = np.mod(masked_total - agg_mask, p)
        signs = skellam.rotation_signs(round_seed, self.skellam_plan.d_pad) if self.skellam_plan is not None else None
        return dequantize_dense_vector(
            plain_field,
            scale=self.scale,
            prime=p,
            skellam_plan=self.skellam_plan,
            signs=signs,
            num_clients=len(masked_values) if num_clients is None else num_clients,
            average=average,
            template=template,
        )
