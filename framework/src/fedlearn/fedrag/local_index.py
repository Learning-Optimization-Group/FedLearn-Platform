"""Local differentially private vector silo with per-document privacy accounting."""
from __future__ import annotations

import hashlib
import math
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b\d{4}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b")


def canonical_content_hash(text: str) -> str:
    """Return a deterministic SHA-256 digest over whitespace- and case-normalized text."""
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def default_pii_redactor(text: str) -> str:
    """Mask common PII patterns (SSN, card, email, phone) using stdlib regexes."""
    out = _SSN_RE.sub("[REDACTED_SSN]", text)
    out = _CARD_RE.sub("[REDACTED_CARD]", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    return _PHONE_RE.sub("[REDACTED_PHONE]", out)


def _normalize_l2(vec: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("embedding must be a finite non-empty 1D vector")
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr.copy()


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed text chunk and its embedding on a local silo."""

    doc_id: str
    text: str
    embedding: Union[np.ndarray, Sequence[float]]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedHit:
    """A scoreless, redacted retrieval result returned by a local silo."""

    silo_id: str
    content_hash: str
    text: str
    rank: int


class IndividualPrivacyLedger:
    """Two-tier per-document privacy accountant (lifetime cap + optional epoch cap)."""

    def __init__(
        self,
        max_doc_epsilon: float = 10.0,
        *,
        epoch_doc_epsilon: Optional[float] = None,
    ) -> None:
        if not math.isfinite(max_doc_epsilon) or max_doc_epsilon <= 0.0:
            raise ValueError("max_doc_epsilon must be positive and finite")
        if epoch_doc_epsilon is not None and (
            not math.isfinite(epoch_doc_epsilon) or epoch_doc_epsilon <= 0.0
        ):
            raise ValueError("epoch_doc_epsilon must be positive and finite when provided")
        self.max_doc_epsilon = float(max_doc_epsilon)
        self.epoch_doc_epsilon: Optional[float] = (
            float(epoch_doc_epsilon) if epoch_doc_epsilon is not None else None
        )
        self._lock = threading.RLock()
        self._spent: Dict[str, float] = {}
        self._retired: Set[str] = set()
        self._epoch: int = 0
        self._epoch_spent: Dict[str, float] = {}

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def spent(self, doc_id: str) -> float:
        with self._lock:
            return self._spent.get(doc_id, 0.0)

    def epoch_spent(self, doc_id: str) -> float:
        with self._lock:
            return self._epoch_spent.get(doc_id, 0.0)

    def remaining(self, doc_id: str) -> float:
        with self._lock:
            return max(0.0, self.max_doc_epsilon - self._spent.get(doc_id, 0.0))

    def epoch_remaining(self, doc_id: str) -> float:
        with self._lock:
            if doc_id in self._retired:
                return 0.0
            life_rem = max(0.0, self.max_doc_epsilon - self._spent.get(doc_id, 0.0))
            if self.epoch_doc_epsilon is None:
                return life_rem
            ep_rem = max(0.0, self.epoch_doc_epsilon - self._epoch_spent.get(doc_id, 0.0))
            return min(life_rem, ep_rem)

    def is_retired(self, doc_id: str) -> bool:
        with self._lock:
            return doc_id in self._retired

    def is_epoch_throttled(self, doc_id: str) -> bool:
        with self._lock:
            if self.epoch_doc_epsilon is None:
                return False
            return self._epoch_spent.get(doc_id, 0.0) >= self.epoch_doc_epsilon - 1e-12

    def advance_epoch(self) -> int:
        """Reset only per-epoch spend counters while keeping lifetime spend immutable."""
        with self._lock:
            self._epoch_spent.clear()
            self._epoch += 1
            return self._epoch

    def is_eligible(self, doc_id: str, epsilon: float) -> bool:
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be positive and finite")
        eps = float(epsilon)
        with self._lock:
            if doc_id in self._retired:
                return False
            if self._spent.get(doc_id, 0.0) + eps > self.max_doc_epsilon + 1e-12:
                return False
            if self.epoch_doc_epsilon is not None and (
                self._epoch_spent.get(doc_id, 0.0) + eps > self.epoch_doc_epsilon + 1e-12
            ):
                return False
            return True

    def record(self, doc_ids: Iterable[str], epsilon: float) -> List[str]:
        """Atomically charge epsilon to all unique doc_ids and retire exhausted ones."""
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be positive and finite")
        eps = float(epsilon)
        unique_ids = list(dict.fromkeys(doc_ids))
        with self._lock:
            for doc_id in unique_ids:
                if doc_id in self._retired or (
                    self._spent.get(doc_id, 0.0) + eps > self.max_doc_epsilon + 1e-12
                ):
                    raise ValueError(f"document '{doc_id}' exceeds remaining privacy budget")
                if self.epoch_doc_epsilon is not None and (
                    self._epoch_spent.get(doc_id, 0.0) + eps > self.epoch_doc_epsilon + 1e-12
                ):
                    raise ValueError(f"document '{doc_id}' exceeds epoch privacy budget")
            newly_retired: List[str] = []
            for doc_id in unique_ids:
                updated = self._spent.get(doc_id, 0.0) + eps
                self._spent[doc_id] = updated
                self._epoch_spent[doc_id] = self._epoch_spent.get(doc_id, 0.0) + eps
                if updated >= self.max_doc_epsilon - 1e-12:
                    self._retired.add(doc_id)
                    newly_retired.append(doc_id)
            return newly_retired


class LocalVectorSilo:
    """In-memory L2-normalized silo with one-shot Gumbel DP top-k retrieval."""

    def __init__(
        self,
        silo_id: str,
        chunks: Sequence[DocumentChunk] = (),
        *,
        ledger: Optional[IndividualPrivacyLedger] = None,
        max_doc_epsilon: float = 10.0,
        redactor: Optional[Union[Callable[[str], str], Any]] = None,
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if not silo_id:
            raise ValueError("silo_id must be non-empty")
        self.silo_id = silo_id
        self.ledger = ledger if ledger is not None else IndividualPrivacyLedger(max_doc_epsilon)
        self._redactor = redactor
        self._lock = threading.RLock()
        self._rng = rng if rng is not None else np.random.default_rng(seed)
        self._chunks: List[DocumentChunk] = []
        self._doc_ids: Set[str] = set()
        self._vectors: List[np.ndarray] = []
        self._dim: Optional[int] = None
        self._index_version: int = 0
        self._centroid_cache: Dict[Tuple[int, int, float], np.ndarray] = {}
        if chunks:
            self.add_chunks(chunks)

    def add_chunk(self, chunk: DocumentChunk) -> None:
        vec = _normalize_l2(chunk.embedding)
        with self._lock:
            if not chunk.doc_id or chunk.doc_id in self._doc_ids:
                raise ValueError(f"invalid or duplicate doc_id '{chunk.doc_id}' in '{self.silo_id}'")
            if self._dim is None:
                self._dim = int(vec.shape[0])
            elif vec.shape[0] != self._dim:
                raise ValueError(f"expected embedding dim {self._dim}, got {vec.shape[0]}")
            self._doc_ids.add(chunk.doc_id)
            self._chunks.append(chunk)
            self._vectors.append(vec)
            self._index_version += 1
            self._centroid_cache.clear()

    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> None:
        with self._lock:
            for chunk in chunks:
                self.add_chunk(chunk)

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks)

    def _redact_text(self, text: str) -> str:
        if self._redactor is None:
            return default_pii_redactor(text)
        if callable(self._redactor):
            return str(self._redactor(text))
        if hasattr(self._redactor, "redact_text") and callable(self._redactor.redact_text):
            return str(self._redactor.redact_text(text))
        if hasattr(self._redactor, "redact") and callable(self._redactor.redact):
            res = self._redactor.redact({"chunk": text})
            return str(res.kept.get("chunk", "[REDACTED]")) if hasattr(res, "kept") else str(res)
        raise TypeError("redactor must be callable or expose redact_text/redact")

    def coarse_centroid(self, noise_std: float = 0.05) -> np.ndarray:
        """Return a thread-safe, epoch-memoized L2-normalized perturbed centroid.

        Memoizing on ``(epoch_id, index_version, noise_std)`` and returning a fresh
        ``.copy()`` prevents repeated routing queries from averaging out DP noise.
        """
        if not math.isfinite(noise_std) or noise_std < 0.0:
            raise ValueError("noise_std must be >= 0 and finite")
        std = 0.0 if noise_std == 0.0 else float(noise_std)
        with self._lock:
            if not self._vectors:
                raise ValueError(f"silo '{self.silo_id}' has no indexed chunks")
            epoch_id = int(getattr(self.ledger, "epoch", 0))
            cache_key = (epoch_id, self._index_version, std)
            cached = self._centroid_cache.get(cache_key)
            if cached is not None:
                return cached.copy()
            centroid = np.mean(np.vstack(self._vectors), axis=0)
            if std > 0.0:
                centroid = centroid + self._rng.normal(0.0, std, size=centroid.shape[0])
            norm = float(np.linalg.norm(centroid))
            result = centroid / norm if norm > 0.0 else centroid
            stale_keys = [
                key
                for key in self._centroid_cache
                if key[0] != epoch_id or key[1] != self._index_version
            ]
            for key in stale_keys:
                del self._centroid_cache[key]
            self._centroid_cache[cache_key] = result
            return result.copy()

    def query(
        self, query_vec: Union[np.ndarray, Sequence[float]], k: int = 5, epsilon: float = 1.0
    ) -> List[RankedHit]:
        """Select up to k chunks via one-shot Gumbel noise (beta = 2 * k / epsilon)."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be positive and finite")
        q_norm = _normalize_l2(query_vec)
        with self._lock:
            if not self._chunks:
                return []
            if self._dim is not None and q_norm.shape[0] != self._dim:
                raise ValueError(f"expected query dim {self._dim}, got {q_norm.shape[0]}")
            eligible = [
                i for i, c in enumerate(self._chunks) if self.ledger.is_eligible(c.doc_id, epsilon)
            ]
            if not eligible:
                return []
            clipped = np.clip(np.vstack([self._vectors[i] for i in eligible]) @ q_norm, 0.0, 1.0)
            beta = (2.0 * float(k)) / float(epsilon)
            noisy = clipped + self._rng.gumbel(loc=0.0, scale=beta, size=len(eligible))
            order = np.argsort(-noisy, kind="stable")[: min(k, len(eligible))]
            chosen = [self._chunks[eligible[int(idx)]] for idx in order]
            self.ledger.record([c.doc_id for c in chosen], epsilon)
        hits: List[RankedHit] = []
        for rank, chunk in enumerate(chosen, start=1):
            redacted = self._redact_text(chunk.text)
            hits.append(RankedHit(self.silo_id, canonical_content_hash(redacted), redacted, rank))
        return hits
