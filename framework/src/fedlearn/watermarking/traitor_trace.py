"""Symmetric Tardos collusion-resistant fingerprinting for federated traitor tracing.

Implements the symmetric arcsine-biased Tardos codebook (Skoric et al., 2008;
Tardos, 2003), calibrated so innocent clients follow ~N(0, 1) z-scores while
single traitors and bounded colluder coalitions achieve high positive z-scores.
"""
from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["TardosCodebook", "TraitorAttribution"]


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _inv_normal_upper_tail(alpha: float) -> float:
    """Return z such that P(N(0, 1) >= z) == alpha using stdlib math.erfc bisection."""
    if not 0.0 < alpha < 0.5 or not math.isfinite(alpha):
        raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha!r}")
    lo, hi = 0.0, 16.0
    while 1.0 - _normal_cdf(hi) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 1.0 - _normal_cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class TraitorAttribution:
    """Attribution scores ranking an enrolled client as a potential leaker."""

    client_id: str
    tardos_z_score: float
    fss_score: float
    bit_match_rate: float
    is_accused: bool = False


class TardosCodebook:
    """Symmetric arcsine-biased Tardos collusion-resistant fingerprinting codebook."""

    def __init__(self, code_len: int = 128, max_colluders: int = 3, *, seed: Optional[int] = None) -> None:
        if isinstance(code_len, bool) or int(code_len) < 1:
            raise ValueError(f"code_len must be >= 1, got {code_len!r}")
        if isinstance(max_colluders, bool) or int(max_colluders) < 1:
            raise ValueError(f"max_colluders must be >= 1, got {max_colluders!r}")
        if seed is not None and isinstance(seed, bool):
            raise ValueError(f"seed must be an int or None, got {seed!r}")

        self.code_len = int(code_len)
        self.max_colluders = int(max_colluders)
        self.seed = secrets.randbits(128) if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)

        cutoff = min(0.25, 1.0 / (300.0 * self.max_colluders))
        t_prime = math.asin(math.sqrt(cutoff))
        angles = t_prime + (math.pi / 2.0 - 2.0 * t_prime) * self._rng.random(self.code_len)
        self._bias = np.sin(angles) ** 2
        self._g1 = np.sqrt((1.0 - self._bias) / self._bias)
        self._g0 = -np.sqrt(self._bias / (1.0 - self._bias))
        self._codewords: Dict[str, np.ndarray] = {}

    @property
    def bias(self) -> np.ndarray:
        """Per-bit Bernoulli probabilities drawn from the truncated arcsine law."""
        return self._bias.copy()

    @property
    def enrolled_clients(self) -> Tuple[str, ...]:
        """Enrolled client identifiers in enrollment order."""
        return tuple(self._codewords.keys())

    def enroll(self, client_id: str) -> np.ndarray:
        """Enroll ``client_id`` (idempotently) and return a copy of its {0, 1} codeword."""
        if not isinstance(client_id, str) or not client_id:
            raise ValueError("client_id must be a non-empty string")
        if client_id not in self._codewords:
            bits = (self._rng.random(self.code_len) < self._bias).astype(np.int8)
            self._codewords[client_id] = bits
        return self._codewords[client_id].copy()

    def get_codeword(self, client_id: str) -> np.ndarray:
        """Return a copy of the enrolled {0, 1} codeword for ``client_id``."""
        if client_id not in self._codewords:
            raise KeyError(f"client_id {client_id!r} is not enrolled")
        return self._codewords[client_id].copy()

    def _normalize_bits(self, extracted_bits: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(extracted_bits, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.code_len:
            raise ValueError(
                f"extracted_bits must be 1D of length {self.code_len}, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("extracted_bits must contain only finite values")
        if np.all((arr >= 0.0) & (arr <= 1.0)):
            return (arr >= 0.5).astype(np.int8)
        return (arr > 0.0).astype(np.int8)

    def score_clients(self, extracted_bits: Sequence[float] | np.ndarray) -> Dict[str, float]:
        """Score all enrolled clients against ``extracted_bits`` (sorted descending).

        Innocent clients have mean 0 and unit variance (~N(0, 1)); colluders whose bits
        influenced ``extracted_bits`` yield positive z-scores.
        """
        y_bits = self._normalize_bits(extracted_bits)
        if not self._codewords:
            return {}

        cids = list(self._codewords.keys())
        code_mat = np.vstack([self._codewords[cid] for cid in cids])
        u_if_one = np.where(code_mat == 1, self._g1, self._g0)
        y_pm = (2.0 * y_bits - 1.0).astype(np.float64)
        z_scores = np.sum(u_if_one * y_pm, axis=1) / math.sqrt(self.code_len)

        ranked = sorted(
            ((cid, float(score)) for cid, score in zip(cids, z_scores)),
            key=lambda item: item[1],
            reverse=True,
        )
        return dict(ranked)

    def bit_match_rates(self, extracted_bits: Sequence[float] | np.ndarray) -> Dict[str, float]:
        """Return exact bit-agreement fraction in [0, 1] for each enrolled client."""
        y_bits = self._normalize_bits(extracted_bits)
        return {
            cid: float(np.mean(code == y_bits))
            for cid, code in self._codewords.items()
        }

    def accusation_threshold(
        self,
        *,
        alpha: float = 0.01,
        num_clients: int | None = None,
        bonferroni: bool = True,
    ) -> float:
        """Return the N(0, 1) Tardos z-score cutoff for false-positive rate ``alpha``.

        Applies a Bonferroni correction over ``num_clients`` (or enrolled cohort size)
        when ``bonferroni=True`` so family-wise innocent accusation probability <= ``alpha``.
        """
        if not 0.0 < alpha < 0.5 or not math.isfinite(alpha):
            raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha!r}")
        n_enrolled = len(self._codewords) if num_clients is None else int(num_clients)
        if n_enrolled < 1:
            raise ValueError("num_clients must be >= 1")
        eff_alpha = (alpha / float(n_enrolled)) if bonferroni else alpha
        return float(_inv_normal_upper_tail(eff_alpha))

    def collusion_bound_check(
        self,
        *,
        alpha: float = 0.01,
        num_clients: int | None = None,
    ) -> Dict[str, float | int | bool]:
        """Report asymptotic Tardos code-length sufficiency for ``max_colluders``."""
        n_clients = max(1, len(self._codewords) if num_clients is None else int(num_clients))
        if not 0.0 < alpha < 0.5 or not math.isfinite(alpha):
            raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha!r}")
        # Symmetric Tardos scaling: m_min ~ ceil(pi^2 * c^2 * ln(N / alpha) / 2).
        min_code_len = int(math.ceil(0.5 * (math.pi ** 2) * (self.max_colluders ** 2) * math.log(n_clients / alpha)))
        return {
            "code_len": self.code_len,
            "max_colluders": self.max_colluders,
            "num_clients": n_clients,
            "recommended_min_code_len": min_code_len,
            "meets_asymptotic_bound": self.code_len >= min_code_len,
            "accusation_threshold_z": self.accusation_threshold(alpha=alpha, num_clients=n_clients),
        }

    def flag_suspects(
        self,
        extracted_bits: Sequence[float] | np.ndarray,
        *,
        alpha: float = 0.01,
        bonferroni: bool = True,
    ) -> Tuple[float, Dict[str, bool]]:
        """Score enrolled clients and return ``(z_threshold, {client_id: is_accused})``."""
        scores = self.score_clients(extracted_bits)
        if not scores:
            return self.accusation_threshold(alpha=alpha, num_clients=1, bonferroni=False), {}
        thresh = self.accusation_threshold(alpha=alpha, num_clients=len(scores), bonferroni=bonferroni)
        return thresh, {cid: (z >= thresh) for cid, z in scores.items()}
