"""Three-tier hierarchical edge combiners and global cloud reducer."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch

from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator


@dataclass
class PartialAggregate:
    """Tier-2 cluster summary transmitted from an edge combiner to the root reducer."""

    combiner_id: str
    params: "OrderedDict[str, torch.Tensor]"
    total_examples: int
    client_count: int


class _ClusterFedAvgAggregator(FedAvgAggregator):
    """FedAvgAggregator preserving large cluster-level example sums."""

    MAX_SAMPLES = 1 << 60


def _run_aggregator(aggregator: Any, updates: Sequence[tuple]) -> "OrderedDict[str, torch.Tensor]":
    cloned = [
        (cid, OrderedDict((k, v.detach().clone()) for k, v in p.items()), n)
        for cid, p, n in updates
    ]
    return aggregator.aggregate(cloned) if hasattr(aggregator, "aggregate") else aggregator(cloned)


class EdgeCombiner:
    """Tier-2 cluster combiner aggregating local client updates into PartialAggregate."""

    def __init__(self, combiner_id: str, aggregator: Optional[Any] = None) -> None:
        self.combiner_id = str(combiner_id)
        self.aggregator = aggregator if aggregator is not None else FedAvgAggregator()
        self.edge_round: int = 0
        self.latest_aggregate: Optional[PartialAggregate] = None

    def combine(self, updates: Sequence[tuple]) -> PartialAggregate:
        """Aggregate cluster client updates into a weighted PartialAggregate."""
        if not updates:
            raise ValueError(f"EdgeCombiner {self.combiner_id!r} received empty updates.")
        valid = [(cid, p, int(n)) for cid, p, n in normalize_updates(list(updates)) if n > 0]
        if not valid:
            raise ValueError(f"EdgeCombiner {self.combiner_id!r} has no valid updates (n > 0).")
        cap = getattr(self.aggregator, "MAX_SAMPLES", None)
        total_examples = sum(min(n, cap) if cap is not None else n for _, _, n in valid)
        partial = PartialAggregate(
            combiner_id=self.combiner_id,
            params=_run_aggregator(self.aggregator, valid),
            total_examples=total_examples,
            client_count=len(valid),
        )
        self.edge_round += 1
        self.latest_aggregate = partial
        return partial


class HierarchicalReducer:
    """Tier-3 root reducer combining edge PartialAggregates every tau_edge edge rounds."""

    def __init__(self, tau_edge: int = 1, aggregator: Optional[Any] = None) -> None:
        if int(tau_edge) < 1:
            raise ValueError(f"tau_edge must be >= 1, got {tau_edge}")
        self.tau_edge = int(tau_edge)
        self.aggregator = aggregator if aggregator is not None else _ClusterFedAvgAggregator()

    def should_global_sync(self, edge_round: int) -> bool:
        """Return True when the root should synchronize after `edge_round` edge rounds."""
        if edge_round < 0:
            raise ValueError(f"edge_round must be >= 0, got {edge_round}")
        return edge_round > 0 and (edge_round % self.tau_edge == 0)

    def reduce_combiners(
        self, partial_aggregates: Sequence[PartialAggregate]
    ) -> "OrderedDict[str, torch.Tensor]":
        """Reduce Tier-2 PartialAggregates into a global parameter state dict."""
        if not partial_aggregates:
            raise ValueError("Cannot reduce an empty list of PartialAggregate items.")
        updates = []
        for pa in partial_aggregates:
            if pa.total_examples <= 0:
                raise ValueError(
                    f"PartialAggregate {pa.combiner_id!r} has non-positive total_examples."
                )
            updates.append((pa.combiner_id, pa.params, int(pa.total_examples)))
        return _run_aggregator(self.aggregator, updates)
