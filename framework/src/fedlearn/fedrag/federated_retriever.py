"""Coordinator for private federated vector retrieval and FoT prompt grounding."""
from __future__ import annotations

import math
from typing import (
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

import numpy as np

from fedlearn.fedrag.local_index import RankedHit
from fedlearn.fedrag.private_rrf import FusedEvidence, reciprocal_rank_fusion


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol for text-to-vector encoders used by the federated coordinator."""

    def embed(self, text: str) -> Union[np.ndarray, Sequence[float]]:
        ...


@runtime_checkable
class SiloRetriever(Protocol):
    """Protocol for a local or remote vector silo serving private top-k hits."""

    silo_id: str

    def coarse_centroid(self, noise_std: float = 0.05) -> np.ndarray:
        ...

    def query(
        self, query_vec: Union[np.ndarray, Sequence[float]], k: int = 5, epsilon: float = 1.0
    ) -> Sequence[RankedHit]:
        ...


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 0.0 and nb > 0.0 else 0.0


class FederatedRAGCoordinator:
    """Routes queries via noisy silo centroids and fuses rank-only hits with RRF.

    Optional DistanceDP query perturbation (``query_noise_std > 0``) L2-normalizes
    the query vector, adds a single ``N(0, sigma_q^2 I_d)`` draw once per
    ``retrieve()`` call, re-normalizes ``q_dp``, and forwards the exact same
    ``q_dp`` to both routing and every silo query. Because expected noise norm
    scales as ``sigma_q * sqrt(d)`` while unit signal norm is ``1``, cosine SNR
    degrades as ``1 / (sigma_q * sqrt(d))`` with embedding dimension ``d``.
    """

    def __init__(
        self,
        silos: Sequence[SiloRetriever],
        *,
        embedder: Optional[EmbeddingBackend] = None,
        rrf_k: int = 60,
        silo_weights: Optional[Mapping[str, float]] = None,
        min_silo_quorum: int = 1,
        centroid_noise_std: float = 0.05,
        query_noise_std: float = 0.0,
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        seen = set()
        for silo in silos:
            if not silo.silo_id or silo.silo_id in seen:
                raise ValueError(f"invalid or duplicate silo_id '{silo.silo_id}'")
            seen.add(silo.silo_id)
        if not math.isfinite(centroid_noise_std) or centroid_noise_std < 0.0:
            raise ValueError("centroid_noise_std must be >= 0 and finite")
        if not math.isfinite(query_noise_std) or query_noise_std < 0.0:
            raise ValueError("query_noise_std must be >= 0 and finite")
        if rrf_k < 0 or min_silo_quorum < 1:
            raise ValueError("require rrf_k >= 0 and min_silo_quorum >= 1")
        self._silos: List[SiloRetriever] = list(silos)
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.silo_weights = dict(silo_weights) if silo_weights is not None else None
        self.min_silo_quorum = min_silo_quorum
        self.centroid_noise_std = float(centroid_noise_std)
        self.query_noise_std = float(query_noise_std)
        self._rng = rng if rng is not None else np.random.default_rng(seed)

    def route_top_silos(
        self,
        query_vec: Union[np.ndarray, Sequence[float]],
        *,
        top_silos: Optional[int] = None,
        noise_std: Optional[float] = None,
    ) -> List[SiloRetriever]:
        """Select silos ordered by cosine similarity to their perturbed coarse centroids."""
        std = self.centroid_noise_std if noise_std is None else float(noise_std)
        if not math.isfinite(std) or std < 0.0:
            raise ValueError("noise_std must be >= 0 and finite")
        if top_silos is not None and top_silos < 0:
            raise ValueError("top_silos must be >= 0")
        if top_silos == 0 or not self._silos:
            return []
        q = np.asarray(query_vec, dtype=np.float64)
        if q.ndim != 1 or q.size == 0 or not np.all(np.isfinite(q)):
            raise ValueError("query_vec must be a finite non-empty 1D vector")
        scored: List[Tuple[float, str, SiloRetriever]] = []
        for silo in self._silos:
            try:
                centroid = np.asarray(silo.coarse_centroid(noise_std=std), dtype=np.float64)
            except ValueError:
                continue
            if centroid.shape != q.shape:
                raise ValueError(f"centroid dim {centroid.shape} for '{silo.silo_id}' != {q.shape}")
            scored.append((_cosine(q, centroid), silo.silo_id, silo))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_silos]]

    def retrieve(
        self,
        query: Union[str, np.ndarray, Sequence[float]],
        *,
        top_n: int = 10,
        k_per_silo: int = 5,
        epsilon: float = 1.0,
        top_silos: Optional[int] = None,
        centroid_noise_std: Optional[float] = None,
        query_noise_std: Optional[float] = None,
    ) -> List[FusedEvidence]:
        """Broadcast a query vector (optionally DistanceDP-noised once) and fuse via RRF.

        When ``query_noise_std > 0``, ``q_vec`` is L2-normalized, perturbed once
        with ``N(0, sigma_q^2 I_d)``, and re-normalized to ``q_dp``; that single
        ``q_dp`` is passed identically to both ``route_top_silos`` and every
        ``silo.query(...)`` call. Note that cosine utility decays as ``O(1 / (sigma_q * sqrt(d)))``.
        """
        q_std = self.query_noise_std if query_noise_std is None else float(query_noise_std)
        if not math.isfinite(q_std) or q_std < 0.0:
            raise ValueError("query_noise_std must be >= 0 and finite")
        if isinstance(query, str):
            if self.embedder is None:
                raise ValueError("embedder is required when querying with text")
            q_vec = np.asarray(self.embedder.embed(query), dtype=np.float64)
        else:
            q_vec = np.asarray(query, dtype=np.float64)
        if q_vec.ndim != 1 or q_vec.size == 0 or not np.all(np.isfinite(q_vec)):
            raise ValueError("query_vec must be a finite non-empty 1D vector")

        if q_std > 0.0:
            q_norm_val = float(np.linalg.norm(q_vec))
            q_unit = q_vec / q_norm_val if q_norm_val > 0.0 else q_vec.copy()
            noisy = q_unit + self._rng.normal(0.0, q_std, size=q_unit.shape[0])
            dp_norm = float(np.linalg.norm(noisy))
            q_effective = noisy / dp_norm if dp_norm > 0.0 else noisy
        else:
            q_effective = q_vec

        selected = (
            self.route_top_silos(q_effective, top_silos=top_silos, noise_std=centroid_noise_std)
            if top_silos is not None
            else list(self._silos)
        )
        silo_results: Dict[str, Sequence[RankedHit]] = {
            silo.silo_id: silo.query(q_effective, k=k_per_silo, epsilon=epsilon) for silo in selected
        }
        return reciprocal_rank_fusion(
            silo_results,
            rrf_k=self.rrf_k,
            silo_weights=self.silo_weights,
            min_silo_quorum=self.min_silo_quorum,
            top_n=top_n,
        )

    @staticmethod
    def render_fot_context(
        evidence: Sequence[FusedEvidence], *, max_chars: Optional[int] = None
    ) -> str:
        """Format fused evidence snippets as grounded context blocks for fedlearn.fot."""
        if max_chars is not None and max_chars < 0:
            raise ValueError("max_chars must be >= 0")
        if not evidence:
            return ""
        blocks: List[str] = ["Grounded federated evidence (use for factual context):"]
        for idx, ev in enumerate(evidence, start=1):
            silos = ", ".join(ev.support_silos) if ev.support_silos else "?"
            blocks.append(
                f"[{idx}] hash={ev.content_hash[:10]} "
                f"(support={len(ev.support_silos)} silos: {silos}; "
                f"min_rank={ev.min_rank}; rrf={ev.rrf_score:.4f})\n{ev.text}"
            )
        rendered = "\n".join(blocks)
        if max_chars is not None and len(rendered) > max_chars:
            return rendered[:max_chars].rstrip()
        return rendered
