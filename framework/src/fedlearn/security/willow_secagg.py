"""Reference prototype of Willow one-shot secure aggregation (CRYPTO 2025).

Implements single-message client submission via Key-Homomorphic Additive
Encryption (KAHE over Ring-LWE with CRT-NTT) paired with a t-out-of-M threshold
Decryptor Committee running Ring-LWE Additive Homomorphic Encryption (AHE):

1. Setup: Decryptor committee generates a shared RLWE public key pk_comm and
   holds (t_D, M) Shamir shares of sk_comm over the 90-bit 3-prime CRT ring.
2. One-Shot Client: Client i draws one short ternary KAHE key s_i, encrypts
   its quantized payload vector as ct_data = A * s_i + e_i + Delta_data * x_i
   (across ceil(L / N_ring) CRS polynomials A_c), and encrypts s_i once under
   pk_comm into constant-size (u_i, v_i). Client sends one message and goes offline.
3. Untrusted Aggregator: Sums surviving clients' ct_data and (u_i, v_i) in
   linear time over the ring.
4. Threshold Decryptor Committee: Any t_D decryptors compute smudged partial
   decryptions of the single aggregate (U_sum, V_sum) to recover ONLY
   S_sum = sum_{i in S} s_i, allowing the server to unmask sum_{i in S} x_i.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

__all__ = [
    "WillowConfig",
    "WillowPublicParams",
    "WillowClientPayload",
    "WillowCommittee",
    "WillowClient",
    "WillowAggregator",
    "run_willow_round",
    "benchmark_willow",
]

# Three 30-bit NTT-friendly primes (< 2^30 so products stay within signed int64):
# Each satisfies (Q_k - 1) % 2048 == 0 and has primitive root 3.
_CRT_PRIMES: Tuple[int, int, int] = (998244353, 1004535809, 985661441)
_PRIMITIVE_ROOT = 3


class _NegacyclicNTT:
    """Vectorized negacyclic Number Theoretic Transform over Z_q[X]/(X^N + 1)."""

    def __init__(self, ring_dim: int, prime: int) -> None:
        if ring_dim < 16 or (ring_dim & (ring_dim - 1)) != 0:
            raise ValueError(f"ring_dim must be a power of 2 >= 16, got {ring_dim}")
        if (prime - 1) % (2 * ring_dim) != 0:
            raise ValueError(f"2*ring_dim={2 * ring_dim} does not divide prime-1={prime - 1}")
        self.n = int(ring_dim)
        self.q = int(prime)

        psi = pow(_PRIMITIVE_ROOT, (self.q - 1) // (2 * self.n), self.q)
        w = pow(psi, 2, self.q)
        psi_inv = pow(psi, -1, self.q)
        w_inv = pow(w, -1, self.q)

        self.psi_pows = np.array([pow(psi, i, self.q) for i in range(self.n)], dtype=np.int64)
        self.psi_inv_pows = np.array([pow(psi_inv, i, self.q) for i in range(self.n)], dtype=np.int64)
        self.n_inv = pow(self.n, -1, self.q)

        bits = self.n.bit_length() - 1
        self.rev = np.array([int(f"{i:0{bits}b}"[::-1], 2) for i in range(self.n)], dtype=np.int64)

        self.fwd_stages: List[Tuple[int, int, np.ndarray]] = []
        self.inv_stages: List[Tuple[int, int, np.ndarray]] = []
        m = 2
        while m <= self.n:
            half = m // 2
            wm = pow(w, self.n // m, self.q)
            wm_inv = pow(w_inv, self.n // m, self.q)
            self.fwd_stages.append((m, half, np.array([pow(wm, j, self.q) for j in range(half)], dtype=np.int64)))
            self.inv_stages.append((m, half, np.array([pow(wm_inv, j, self.q) for j in range(half)], dtype=np.int64)))
            m *= 2

    def forward(self, poly: np.ndarray) -> np.ndarray:
        x = (np.mod(poly, self.q) * self.psi_pows) % self.q
        x = x[self.rev]
        for m, half, tw in self.fwd_stages:
            x = x.reshape(-1, m)
            u = x[:, :half]
            t = (x[:, half:] * tw) % self.q
            x = np.concatenate([(u + t) % self.q, (u - t) % self.q], axis=1)
        return x.reshape(-1)

    def inverse(self, ntt_poly: np.ndarray) -> np.ndarray:
        x = np.mod(ntt_poly, self.q)[self.rev]
        for m, half, tw in self.inv_stages:
            x = x.reshape(-1, m)
            u = x[:, :half]
            t = (x[:, half:] * tw) % self.q
            x = np.concatenate([(u + t) % self.q, (u - t) % self.q], axis=1)
        x = x.reshape(-1)
        return ((x * self.n_inv) % self.q * self.psi_inv_pows) % self.q

    def mul_ntt_left(self, a_ntt: np.ndarray, b_poly: np.ndarray) -> np.ndarray:
        """Compute negacyclic product a * b when ``a`` is already in NTT domain."""
        b_ntt = self.forward(b_poly)
        return self.inverse((a_ntt * b_ntt) % self.q)


_NTT_CACHE: Dict[Tuple[int, int], _NegacyclicNTT] = {}
_NTT_CACHE_LOCK = threading.Lock()


def _get_ntt(ring_dim: int, prime: int) -> _NegacyclicNTT:
    key = (int(ring_dim), int(prime))
    with _NTT_CACHE_LOCK:
        ntt = _NTT_CACHE.get(key)
        if ntt is None:
            ntt = _NegacyclicNTT(ring_dim, prime)
            _NTT_CACHE[key] = ntt
        return ntt


def _prg_uniform_mod_q(seed: bytes, length: int, prime: int) -> np.ndarray:
    """Expand a 32-byte seed deterministically into uniform [0, prime)^length via rejection sampling."""
    if length < 0:
        raise ValueError(f"length must be >= 0, got {length}")
    if prime <= 0:
        raise ValueError(f"prime must be > 0, got {prime}")
    if length == 0:
        return np.empty(0, dtype=np.int64)
    p = int(prime)
    limit = (1 << 64) - ((1 << 64) % p)
    out = np.empty(length, dtype=np.int64)
    pos = 0
    counter = 0
    while pos < length:
        digest = hashlib.blake2b(seed + counter.to_bytes(4, "big"), digest_size=64).digest()
        counter += 1
        words = np.frombuffer(digest, dtype="<u8")
        accepted = words[words < limit]
        if accepted.size == 0:
            continue
        take = min(length - pos, int(accepted.size))
        out[pos : pos + take] = (accepted[:take] % np.uint64(p)).astype(np.int64)
        pos += take
    return out


def _csprng_integers(low: int, high_exclusive: int, length: int) -> np.ndarray:
    """Unbiased uniform int64 draws in [low, high_exclusive) directly from ``os.urandom``."""
    span = int(high_exclusive) - int(low)
    if span <= 0:
        raise ValueError(f"invalid integer range [{low}, {high_exclusive})")
    if length <= 0:
        return np.empty(0, dtype=np.int64)
    if span == 1:
        return np.full(length, int(low), dtype=np.int64)
    if span <= (1 << 32):
        word_dtype = np.dtype("<u4")
        word_bytes = 4
        modulus = 1 << 32
    elif span <= (1 << 63):
        word_dtype = np.dtype("<u8")
        word_bytes = 8
        modulus = 1 << 64
    else:
        raise ValueError(f"span {span} exceeds 63-bit signed integer range")

    limit = modulus - (modulus % span)
    out = np.empty(length, dtype=np.int64)
    pos = 0
    while pos < length:
        rem = length - pos
        batch = max(rem, min(rem * 2, 65_536))
        raw = np.frombuffer(os.urandom(batch * word_bytes), dtype=word_dtype)
        accepted = raw[raw < limit]
        if accepted.size == 0:
            continue
        take = min(rem, int(accepted.size))
        vals = (accepted[:take].astype(np.uint64) % np.uint64(span)).astype(np.int64)
        out[pos : pos + take] = vals + int(low)
        pos += take
    return out


def _sample_ternary(length: int, rng: Optional[np.random.Generator]) -> np.ndarray:
    if rng is None:
        return _csprng_integers(-1, 2, length)
    return rng.integers(-1, 2, size=length, dtype=np.int64)


def _sample_bounded(length: int, bound: int, rng: Optional[np.random.Generator]) -> np.ndarray:
    if rng is None:
        return _csprng_integers(-int(bound), int(bound) + 1, length)
    return rng.integers(-bound, bound + 1, size=length, dtype=np.int64)


def _sample_mod_q(length: int, prime: int, rng: Optional[np.random.Generator]) -> np.ndarray:
    if rng is None:
        return _csprng_integers(0, int(prime), length)
    return rng.integers(0, prime, size=length, dtype=np.int64)


@dataclass(frozen=True)
class WillowConfig:
    """Configuration for a Willow one-shot secure aggregation round.

    Note:
        The default ``ring_dim=512`` (paired with three 30-bit CRT primes for an ~90-bit
        modulus) is a **prototype/benchmark parameterization** for fast unit verification and
        throughput measurement, not a 128-bit cryptographic RLWE security level (production
        deployments require larger ring dimensions such as ``ring_dim >= 4096``).
    """

    num_clients: int = 10
    committee_size: int = 5
    threshold: int = 3
    ring_dim: int = 512  # Prototype/benchmark parameterization (not 128-bit production RLWE)
    quant_scale: int = 10_000
    data_delta: int = 1 << 24
    error_bound: int = 2
    smudge_bits: int = 32
    round_id: int = 1

    def __post_init__(self) -> None:
        if self.num_clients < 1:
            raise ValueError(f"num_clients must be >= 1, got {self.num_clients}")
        if not (1 <= self.threshold <= self.committee_size <= 12):
            raise ValueError(
                f"require 1 <= threshold <= committee_size <= 12, got t={self.threshold}, M={self.committee_size}"
            )
        if self.ring_dim < 16 or (self.ring_dim & (self.ring_dim - 1)) != 0:
            raise ValueError(f"ring_dim must be power of 2 >= 16, got {self.ring_dim}")
        if self.quant_scale <= 0 or self.data_delta <= 0 or self.error_bound < 0:
            raise ValueError("quant_scale, data_delta must be positive and error_bound >= 0")


@dataclass(frozen=True)
class WillowPublicParams:
    """Broadcast parameters issued once before clients send their single message."""

    config: WillowConfig
    pk_a_ntt: Tuple[np.ndarray, ...]
    pk_b_ntt: Tuple[np.ndarray, ...]
    ahe_delta: int
    ahe_lambda: int
    q_ahe: int
    q_data: int
    crs_seed: bytes


@dataclass(frozen=True)
class WillowClientPayload:
    """Single one-shot message sent by a client to the aggregation server."""

    client_id: Union[int, str]
    length: int
    ct_data_q1: np.ndarray
    ct_data_q2: np.ndarray
    ahe_u: Tuple[np.ndarray, ...]
    ahe_v: Tuple[np.ndarray, ...]

    def payload_bytes(self) -> int:
        data_bytes = int(self.ct_data_q1.size + self.ct_data_q2.size) * 4
        ahe_bytes = sum(int(arr.size) * 4 for arr in self.ahe_u) + sum(int(arr.size) * 4 for arr in self.ahe_v)
        return data_bytes + ahe_bytes


class WillowCommittee:
    """Threshold Decryptor Committee holding Shamir shares of the AHE secret key."""

    def __init__(self, config: WillowConfig, rng: Optional[np.random.Generator] = None) -> None:
        self.config = config
        self._rng = rng
        self.primes_ahe = _CRT_PRIMES
        self.primes_data = _CRT_PRIMES[:2]
        self.q_ahe = math.prod(self.primes_ahe)
        self.q_data = math.prod(self.primes_data)

        # Plaintext space must accommodate sum of up to max(num_clients, 1024) ternary secrets.
        max_sum = max(int(config.num_clients), 1024)
        p_ahe = 1 << max(12, (2 * max_sum + 1).bit_length())
        self.ahe_lambda = math.factorial(config.committee_size)
        self.ahe_delta = self.q_ahe // (self.ahe_lambda * p_ahe)
        if self.ahe_delta < (1 << 32):
            raise ValueError("insufficient AHE scaling headroom for committee/cohort size")

        n_ring = config.ring_dim
        self.crs_seed = hashlib.sha256(f"willow-crs|round={config.round_id}|n={n_ring}".encode()).digest()
        pk_seed = hashlib.sha256(f"willow-pk|round={config.round_id}|n={n_ring}".encode()).digest()

        self._sk = _sample_ternary(n_ring, self._rng)
        err = _sample_bounded(n_ring, config.error_bound, self._rng)

        pk_a_ntt: List[np.ndarray] = []
        pk_b_ntt: List[np.ndarray] = []
        for idx, q in enumerate(self.primes_ahe):
            ntt = _get_ntt(n_ring, q)
            a_poly = _prg_uniform_mod_q(pk_seed + idx.to_bytes(1, "big"), n_ring, q)
            a_ntt = ntt.forward(a_poly)
            sk_ntt = ntt.forward(self._sk)
            b_ntt = (a_ntt * sk_ntt + ntt.forward(err)) % q
            pk_a_ntt.append(a_ntt)
            pk_b_ntt.append(b_ntt)

        self.public_params = WillowPublicParams(
            config=config,
            pk_a_ntt=tuple(pk_a_ntt),
            pk_b_ntt=tuple(pk_b_ntt),
            ahe_delta=self.ahe_delta,
            ahe_lambda=self.ahe_lambda,
            q_ahe=self.q_ahe,
            q_data=self.q_data,
            crs_seed=self.crs_seed,
        )

        # Shamir-share sk over Z_Q_ahe (each residue mod Q_k independently; bijection by CRT).
        self._shares: Dict[int, Tuple[np.ndarray, ...]] = {
            m: tuple(np.zeros(n_ring, dtype=np.int64) for _ in self.primes_ahe)
            for m in range(1, config.committee_size + 1)
        }
        coeffs_per_prime: List[List[np.ndarray]] = []
        for q in self.primes_ahe:
            c_list = [np.mod(self._sk, q)] + [
                _sample_mod_q(n_ring, q, self._rng)
                for _ in range(config.threshold - 1)
            ]
            coeffs_per_prime.append(c_list)

        for m in range(1, config.committee_size + 1):
            member_shares: List[np.ndarray] = []
            for p_idx, q in enumerate(self.primes_ahe):
                acc = np.zeros(n_ring, dtype=np.int64)
                for c in reversed(coeffs_per_prime[p_idx]):
                    acc = (acc * m + c) % q
                member_shares.append(acc)
            self._shares[m] = tuple(member_shares)

        # Compute smudging bound safely inside noise margin of Lambda * Delta_AHE / 2
        max_lambda_coeff = self.ahe_lambda * math.comb(config.committee_size, config.threshold)
        margin = (self.ahe_lambda * self.ahe_delta) // max(4 * config.threshold * max_lambda_coeff, 1)
        desired = 1 << int(config.smudge_bits)
        self._smudge_bound = max(16, min(desired, int(margin // 4)))

    def partial_decrypt(
        self,
        member_id: int,
        u_sum: Tuple[np.ndarray, ...],
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, ...]:
        """Compute one committee member's smudged partial decryption share of ``u_sum``."""
        if member_id not in self._shares:
            raise ValueError(f"unknown committee member {member_id}")
        n_ring = self.config.ring_dim
        smudge = _sample_bounded(n_ring, self._smudge_bound, rng)
        share_tuple = self._shares[member_id]
        partials: List[np.ndarray] = []
        for idx, q in enumerate(self.primes_ahe):
            ntt = _get_ntt(n_ring, q)
            prod = ntt.inverse((ntt.forward(u_sum[idx]) * ntt.forward(share_tuple[idx])) % q)
            partials.append((prod + smudge) % q)
        return tuple(partials)

    def combine_partial_decryptions(
        self,
        u_sum: Tuple[np.ndarray, ...],
        v_sum: Tuple[np.ndarray, ...],
        partial_shares: Dict[int, Tuple[np.ndarray, ...]],
    ) -> np.ndarray:
        """Combine >= threshold partial decryptions to recover exact sum_{i in S} s_i."""
        t = self.config.threshold
        if len(partial_shares) < t:
            raise ValueError(f"need at least threshold={t} committee shares, got {len(partial_shares)}")
        members = sorted(partial_shares)[:t]
        n_ring = self.config.ring_dim
        lam_total = self.ahe_lambda

        # Cleared integer Lagrange coefficients: tilde_lambda_m = M! * prod_{j!=m} (-j)/(m - j)
        cleared_lambdas: Dict[int, int] = {}
        for m in members:
            num, den = lam_total, 1
            for j in members:
                if j != m:
                    num *= -j
                    den *= (m - j)
            if num % den != 0:
                raise ArithmeticError("cleared Lagrange coefficient is not integral")
            cleared_lambdas[m] = num // den

        residues: List[np.ndarray] = []
        for idx, q in enumerate(self.primes_ahe):
            combined = (lam_total % q) * np.mod(v_sum[idx], q) % q
            for m in members:
                lam_m = cleared_lambdas[m] % q
                combined = (combined - lam_m * np.mod(partial_shares[m][idx], q)) % q
            residues.append(combined)

        # Garner CRT reconstruction mod Q_ahe = Q1 * Q2 * Q3
        q1, q2, q3 = self.primes_ahe
        q12 = q1 * q2
        inv12 = pow(q1, -1, q2)
        inv123 = pow(q12 % q3, -1, q3)
        half_q = self.q_ahe // 2
        step = lam_total * self.ahe_delta
        half_step = step // 2

        out_secret = np.empty(n_ring, dtype=np.int64)
        r1_arr, r2_arr, r3_arr = residues
        for i in range(n_ring):
            r1 = int(r1_arr[i])
            r2 = int(r2_arr[i])
            r3 = int(r3_arr[i])
            t1 = ((r2 - r1) * inv12) % q2
            x12 = r1 + q1 * t1
            t2 = ((r3 - (x12 % q3)) * inv123) % q3
            w = x12 + q12 * t2
            if w > half_q:
                w -= self.q_ahe
            if w >= 0:
                s_val = (w + half_step) // step
            else:
                s_val = -((-w + half_step) // step)
            out_secret[i] = s_val
        return out_secret


def _crs_poly_ntt(crs_seed: bytes, chunk_idx: int, prime_idx: int, ring_dim: int, prime: int) -> np.ndarray:
    a_poly = _prg_uniform_mod_q(
        crs_seed + chunk_idx.to_bytes(4, "big") + prime_idx.to_bytes(1, "big"),
        ring_dim,
        prime,
    )
    return _get_ntt(ring_dim, prime).forward(a_poly)


class WillowClient:
    """Strictly one-shot Willow client encrypting an entire vector in one message."""

    def __init__(self, client_id: Union[int, str], public_params: WillowPublicParams) -> None:
        self.client_id = client_id
        self.params = public_params

    def encrypt_submission(
        self,
        values: Union[Sequence[float], np.ndarray, torch.Tensor],
        rng: Optional[np.random.Generator] = None,
    ) -> WillowClientPayload:
        """Quantize ``values`` and produce a single KAHE+AHE payload with zero interaction."""
        gen = rng
        cfg = self.params.config
        n_ring = cfg.ring_dim

        arr = (
            values.detach().cpu().to(torch.float64).reshape(-1).numpy()
            if isinstance(values, torch.Tensor)
            else np.asarray(values, dtype=np.float64).reshape(-1)
        )
        if not np.all(np.isfinite(arr)):
            raise ValueError("client submission contains non-finite values")
        length = int(arr.size)
        if length == 0:
            raise ValueError("client submission must be non-empty")

        quantized = np.round(arr * float(cfg.quant_scale)).astype(np.int64)
        n_chunks = math.ceil(length / n_ring)
        padded = np.zeros(n_chunks * n_ring, dtype=np.int64)
        padded[:length] = quantized

        # Sample client short KAHE secret s_i in {-1, 0, 1}^N_ring
        s_i = _sample_ternary(n_ring, gen)

        # 1. KAHE encryption of payload across chunks mod (Q1, Q2)
        q1, q2 = _CRT_PRIMES[:2]
        ntt1, ntt2 = _get_ntt(n_ring, q1), _get_ntt(n_ring, q2)
        s_ntt1, s_ntt2 = ntt1.forward(s_i), ntt2.forward(s_i)

        ct1_chunks: List[np.ndarray] = []
        ct2_chunks: List[np.ndarray] = []
        delta_d = cfg.data_delta
        for c_idx in range(n_chunks):
            chunk_x = padded[c_idx * n_ring:(c_idx + 1) * n_ring]
            e_chunk = _sample_bounded(n_ring, cfg.error_bound, gen)
            a1_ntt = _crs_poly_ntt(self.params.crs_seed, c_idx, 0, n_ring, q1)
            a2_ntt = _crs_poly_ntt(self.params.crs_seed, c_idx, 1, n_ring, q2)
            pad1 = ntt1.inverse((a1_ntt * s_ntt1) % q1)
            pad2 = ntt2.inverse((a2_ntt * s_ntt2) % q2)
            ct1_chunks.append((pad1 + e_chunk + (delta_d % q1) * chunk_x) % q1)
            ct2_chunks.append((pad2 + e_chunk + (delta_d % q2) * chunk_x) % q2)

        ct1 = np.concatenate(ct1_chunks)[:length]
        ct2 = np.concatenate(ct2_chunks)[:length]

        # 2. AHE encryption of short key s_i under committee pk_comm mod (Q1, Q2, Q3)
        r_i = _sample_ternary(n_ring, gen)
        e1 = _sample_bounded(n_ring, cfg.error_bound, gen)
        e2 = _sample_bounded(n_ring, cfg.error_bound, gen)
        delta_a = self.params.ahe_delta

        ahe_u: List[np.ndarray] = []
        ahe_v: List[np.ndarray] = []
        for idx, q in enumerate(_CRT_PRIMES):
            ntt = _get_ntt(n_ring, q)
            r_ntt = ntt.forward(r_i)
            u_poly = (ntt.inverse((self.params.pk_a_ntt[idx] * r_ntt) % q) + e1) % q
            v_poly = (ntt.inverse((self.params.pk_b_ntt[idx] * r_ntt) % q) + e2 + (delta_a % q) * s_i) % q
            ahe_u.append(u_poly)
            ahe_v.append(v_poly)

        return WillowClientPayload(
            client_id=self.client_id,
            length=length,
            ct_data_q1=ct1,
            ct_data_q2=ct2,
            ahe_u=tuple(ahe_u),
            ahe_v=tuple(ahe_v),
        )


class WillowAggregator:
    """Server-side aggregator summing one-shot ciphertexts and unmasking after committee decrypt."""

    def __init__(self, public_params: WillowPublicParams) -> None:
        self.params = public_params
        self._length: Optional[int] = None
        self._count = 0
        self._ct1_sum: Optional[np.ndarray] = None
        self._ct2_sum: Optional[np.ndarray] = None
        self._u_sum: Optional[List[np.ndarray]] = None
        self._v_sum: Optional[List[np.ndarray]] = None

    @property
    def count(self) -> int:
        return self._count

    def add_submission(self, payload: WillowClientPayload) -> None:
        q1, q2 = _CRT_PRIMES[:2]
        if self._length is None:
            self._length = payload.length
            self._ct1_sum = np.zeros(self._length, dtype=np.int64)
            self._ct2_sum = np.zeros(self._length, dtype=np.int64)
            n_ring = self.params.config.ring_dim
            self._u_sum = [np.zeros(n_ring, dtype=np.int64) for _ in _CRT_PRIMES]
            self._v_sum = [np.zeros(n_ring, dtype=np.int64) for _ in _CRT_PRIMES]
        elif payload.length != self._length:
            raise ValueError(f"payload length {payload.length} != expected {self._length}")

        self._ct1_sum = (self._ct1_sum + payload.ct_data_q1) % q1
        self._ct2_sum = (self._ct2_sum + payload.ct_data_q2) % q2
        for idx, q in enumerate(_CRT_PRIMES):
            self._u_sum[idx] = (self._u_sum[idx] + payload.ahe_u[idx]) % q
            self._v_sum[idx] = (self._v_sum[idx] + payload.ahe_v[idx]) % q
        self._count += 1

    def aggregate_ahe_ciphertext(self) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
        if self._u_sum is None or self._v_sum is None or self._count == 0:
            raise ValueError("no submissions aggregated yet")
        return tuple(self._u_sum), tuple(self._v_sum)

    def unmask_aggregate(self, sum_secret: np.ndarray) -> torch.Tensor:
        """Subtract A * sum_secret from ct_data_sum and decode float32 aggregate vector."""
        if self._length is None or self._ct1_sum is None or self._ct2_sum is None:
            raise ValueError("no submissions aggregated yet")
        cfg = self.params.config
        n_ring = cfg.ring_dim
        length = self._length
        n_chunks = math.ceil(length / n_ring)
        q1, q2 = _CRT_PRIMES[:2]
        ntt1, ntt2 = _get_ntt(n_ring, q1), _get_ntt(n_ring, q2)
        s_ntt1, s_ntt2 = ntt1.forward(sum_secret), ntt2.forward(sum_secret)

        pad1_list: List[np.ndarray] = []
        pad2_list: List[np.ndarray] = []
        for c_idx in range(n_chunks):
            a1_ntt = _crs_poly_ntt(self.params.crs_seed, c_idx, 0, n_ring, q1)
            a2_ntt = _crs_poly_ntt(self.params.crs_seed, c_idx, 1, n_ring, q2)
            pad1_list.append(ntt1.inverse((a1_ntt * s_ntt1) % q1))
            pad2_list.append(ntt2.inverse((a2_ntt * s_ntt2) % q2))

        mask1 = np.concatenate(pad1_list)[:length]
        mask2 = np.concatenate(pad2_list)[:length]
        rem1 = (self._ct1_sum - mask1) % q1
        rem2 = (self._ct2_sum - mask2) % q2

        inv12 = pow(q1, -1, q2)
        q12 = q1 * q2
        half_q12 = q12 // 2
        t1 = ((rem2 - rem1) * inv12) % q2
        combined = rem1 + q1 * t1
        signed = np.where(combined > half_q12, combined - q12, combined)

        delta_d = cfg.data_delta
        half_d = delta_d // 2
        ints = np.where(signed >= 0, (signed + half_d) // delta_d, -((-signed + half_d) // delta_d))
        return torch.from_numpy((ints.astype(np.float64) / float(cfg.quant_scale)).astype(np.float32))


def run_willow_round(
    client_vectors: Dict[Union[int, str], Union[Sequence[float], np.ndarray, torch.Tensor]],
    *,
    committee_size: int = 5,
    threshold: int = 3,
    ring_dim: int = 512,
    quant_scale: int = 10_000,
    seed: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Execute a complete Willow one-shot round and return ``(recovered_sum, stats)``."""
    if not client_vectors:
        raise ValueError("client_vectors must be non-empty")
    rng = np.random.default_rng(seed) if seed is not None else None
    cfg = WillowConfig(
        num_clients=len(client_vectors),
        committee_size=committee_size,
        threshold=threshold,
        ring_dim=ring_dim,
        quant_scale=quant_scale,
    )
    t_setup0 = time.perf_counter()
    committee = WillowCommittee(cfg, rng=rng)
    pub = committee.public_params
    t_setup1 = time.perf_counter()

    aggregator = WillowAggregator(pub)
    t_client_total = 0.0
    t_agg_total = 0.0
    payload_bytes = 0
    for cid, vec in client_vectors.items():
        client = WillowClient(cid, pub)
        tc0 = time.perf_counter()
        payload = client.encrypt_submission(vec, rng=rng)
        tc1 = time.perf_counter()
        ta0 = time.perf_counter()
        aggregator.add_submission(payload)
        ta1 = time.perf_counter()
        t_client_total += tc1 - tc0
        t_agg_total += ta1 - ta0
        payload_bytes = payload.payload_bytes()

    t_dec0 = time.perf_counter()
    u_sum, v_sum = aggregator.aggregate_ahe_ciphertext()
    partials = {
        m: committee.partial_decrypt(m, u_sum, rng=rng)
        for m in range(1, threshold + 1)
    }
    sum_secret = committee.combine_partial_decryptions(u_sum, v_sum, partials)
    recovered = aggregator.unmask_aggregate(sum_secret)
    t_dec1 = time.perf_counter()

    stats = {
        "num_clients": float(len(client_vectors)),
        "setup_ms": (t_setup1 - t_setup0) * 1000.0,
        "client_encrypt_total_ms": t_client_total * 1000.0,
        "client_encrypt_per_client_ms": (t_client_total / len(client_vectors)) * 1000.0,
        "server_aggregate_ms": t_agg_total * 1000.0,
        "committee_decrypt_ms": (t_dec1 - t_dec0) * 1000.0,
        "client_payload_bytes": float(payload_bytes),
    }
    return recovered, stats


def benchmark_willow(
    client_counts: Sequence[int] = (10, 100, 1000),
    vector_dim: int = 16,
    committee_size: int = 5,
    threshold: int = 3,
    ring_dim: int = 512,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Run Willow one-shot benchmarks for n = 10..1000 clients."""
    rng = np.random.default_rng(seed)
    results: List[Dict[str, float]] = []
    for n in client_counts:
        vectors = {i: rng.uniform(-1.0, 1.0, size=vector_dim) for i in range(n)}
        expected = np.sum(np.stack(list(vectors.values())), axis=0)
        recovered, stats = run_willow_round(
            vectors,
            committee_size=committee_size,
            threshold=threshold,
            ring_dim=ring_dim,
            seed=seed + n,
        )
        max_err = float(np.max(np.abs(recovered.numpy() - expected)))
        results.append({**stats, "vector_dim": float(vector_dim), "max_abs_error": max_err})
    return results
