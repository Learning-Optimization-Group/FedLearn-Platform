"""Scoreless cross-silo Reciprocal Rank Fusion (RRF) over canonical content hashes."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from fedlearn.fedrag.local_index import RankedHit, canonical_content_hash

SiloResults = Union[
    Mapping[str, Sequence[RankedHit]],
    Sequence[Sequence[RankedHit]],
    Sequence[RankedHit],
]


@dataclass(frozen=True)
class FusedEvidence:
    """Quorum-checked evidence item produced by scoreless rank fusion across silos."""

    content_hash: str
    text: str
    rrf_score: float
    support_silos: Tuple[str, ...]
    min_rank: int


def _iter_hits(silo_results: SiloResults) -> Iterable[Tuple[str, RankedHit]]:
    if isinstance(silo_results, Mapping):
        for map_silo_id, hits in silo_results.items():
            for hit in hits:
                yield (hit.silo_id or str(map_silo_id)).strip(), hit
        return
    for entry in silo_results:
        if isinstance(entry, RankedHit):
            yield entry.silo_id.strip(), entry
        else:
            for hit in entry:
                yield hit.silo_id.strip(), hit


def reciprocal_rank_fusion(
    silo_results: SiloResults,
    *,
    rrf_k: int = 60,
    silo_weights: Optional[Mapping[str, float]] = None,
    min_silo_quorum: int = 1,
    top_n: int = 10,
) -> List[FusedEvidence]:
    """Fuse ranked hits across silos with one vote per silo per canonical content hash."""
    if rrf_k < 0 or min_silo_quorum < 1 or top_n < 0:
        raise ValueError("require rrf_k >= 0, min_silo_quorum >= 1, and top_n >= 0")
    if silo_weights is not None:
        for sid, weight in silo_weights.items():
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"weight for silo '{sid}' must be >= 0 and finite")
    if top_n == 0:
        return []

    per_hash_ranks: Dict[str, Dict[str, int]] = {}
    best_text: Dict[str, Tuple[int, str, str]] = {}

    for silo_id, hit in _iter_hits(silo_results):
        if not silo_id:
            continue
        rank = int(hit.rank)
        if rank < 1:
            raise ValueError(f"hit rank must be >= 1, got {hit.rank}")
        if not hit.text.strip() or hit.text.strip() == "[REDACTED]":
            continue
        chash = hit.content_hash or canonical_content_hash(hit.text)
        silo_ranks = per_hash_ranks.setdefault(chash, {})
        if silo_id not in silo_ranks or rank < silo_ranks[silo_id]:
            silo_ranks[silo_id] = rank
        candidate = (rank, silo_id, hit.text)
        if chash not in best_text or candidate < best_text[chash]:
            best_text[chash] = candidate

    fused: List[FusedEvidence] = []
    for chash, silo_ranks in per_hash_ranks.items():
        if len(silo_ranks) < min_silo_quorum:
            continue
        score = sum(
            (float(silo_weights.get(sid, 1.0)) if silo_weights is not None else 1.0)
            / float(rrf_k + rank)
            for sid, rank in silo_ranks.items()
        )
        fused.append(
            FusedEvidence(
                content_hash=chash,
                text=best_text[chash][2],
                rrf_score=score,
                support_silos=tuple(sorted(silo_ranks)),
                min_rank=min(silo_ranks.values()),
            )
        )

    fused.sort(
        key=lambda item: (
            -item.rrf_score,
            item.min_rank,
            -len(item.support_silos),
            item.content_hash,
        )
    )
    return fused[:top_n]
