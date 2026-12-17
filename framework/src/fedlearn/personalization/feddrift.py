"""FedDrift multi-cluster concept-drift strategy (Jothimurugesan et al., AISTATS 2023 Alg. 4)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Dict, Optional, Tuple

import torch

from fedlearn.personalization.ditto import PersonalizedStrategy, _clone_state
from fedlearn.server._update_normalize import normalize_update, normalize_updates


def _lookup_cross_loss(cross_losses, i: int, j: int) -> Optional[float]:
    if cross_losses is None:
        return None
    if (i, j) in cross_losses:
        return float(cross_losses[(i, j)])
    row = cross_losses.get(i)
    return float(row[j]) if isinstance(row, dict) and j in row else None


class FedDriftStrategy(PersonalizedStrategy):
    """FedDrift strategy with eager concept-drift splitting and lazy max-linkage merging."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        drift_delta: float = 0.5,
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
    ):
        if drift_delta < 0.0:
            raise ValueError(f"FedDrift drift_delta must be non-negative, got {drift_delta}")
        super().__init__(initial_parameters, evaluate_fn, min_fit_clients, clients_per_round)
        self.drift_delta = float(drift_delta)
        self.cluster_models: Dict[int, OrderedDict[str, torch.Tensor]] = {
            0: _clone_state(initial_parameters)
        }
        self.assignments: Dict[str, int] = {}
        self.prev_min_loss: Dict[str, float] = {}
        self._next_cluster_id: int = 1

    def get_client_parameters(
        self, client_id: str
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        model = self.cluster_models.get(self.assignments.get(client_id, 0), self._global)
        return None if model is None else _clone_state(model)

    def _extract_client_update(
        self, cluster_updates, cid: str
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if isinstance(cluster_updates, dict):
            if cid in cluster_updates:
                entry = cluster_updates[cid]
                return entry[0] if isinstance(entry, tuple) else entry
            for entries in cluster_updates.values():
                if isinstance(entries, (list, tuple)) and not (
                    len(entries) == 2 and isinstance(entries[0], dict)
                ):
                    for item in entries:
                        item_cid, params, _n = normalize_update(item)
                        if item_cid == cid:
                            return params
        elif isinstance(cluster_updates, list):
            for item in cluster_updates:
                item_cid, params, _n = normalize_update(item)
                if item_cid == cid:
                    return params
        return None

    def _group_updates(
        self, cluster_updates, split_clients: set[str], merge_map: Dict[int, int]
    ) -> Dict[int, list]:
        grouped: Dict[int, list] = {}
        if cluster_updates is None:
            return grouped
        if isinstance(cluster_updates, dict) and cluster_updates and all(
            isinstance(k, int) for k in cluster_updates
        ):
            for orig_m, entries in cluster_updates.items():
                for item in entries:
                    cid, params, n = normalize_update(item)
                    target = (
                        self.assignments[cid]
                        if cid in split_clients
                        else merge_map.get(orig_m, orig_m)
                    )
                    grouped.setdefault(target, []).append((cid, OrderedDict(params), n))
            return grouped

        items = (
            [
                (cid, v[0], v[1]) if isinstance(v, tuple) else (cid, v, 1)
                for cid, v in cluster_updates.items()
            ]
            if isinstance(cluster_updates, dict)
            else normalize_updates(cluster_updates)
        )
        for cid, params, n in items:
            m = self.assignments.get(cid, 0)
            grouped.setdefault(m, []).append((cid, OrderedDict(params), n))
        return grouped

    def step_drift(
        self,
        client_losses: Dict[str, Dict[int, float] | float],
        cross_losses,
        cluster_updates=None,
    ) -> Dict[int, OrderedDict[str, torch.Tensor]]:
        """Execute one FedDrift round: eager split, lazy max-linkage merge, cluster FedAvg."""
        split_clients: set[str] = set()
        for cid, raw_losses in client_losses.items():
            loss_map = (
                {self.assignments.get(cid, 0): float(raw_losses)}
                if isinstance(raw_losses, (int, float))
                else {int(m): float(v) for m, v in raw_losses.items()}
            )
            if not loss_map:
                continue
            best_m = min(loss_map, key=loss_map.__getitem__)
            min_loss = loss_map[best_m]
            prev = self.prev_min_loss.get(cid)
            if prev is not None and min_loss > prev + self.drift_delta:
                new_m = self._next_cluster_id
                self._next_cluster_id += 1
                seed_state = self._extract_client_update(cluster_updates, cid)
                if seed_state is None:
                    fallback_m = self.assignments.get(cid, best_m)
                    seed_state = self.cluster_models.get(fallback_m, self._global)
                self.cluster_models[new_m] = _clone_state(seed_state)
                self.assignments[cid] = new_m
                split_clients.add(cid)
            else:
                self.assignments[cid] = best_m
            self.prev_min_loss[cid] = min_loss

        active = sorted(self.cluster_models)
        merge_map: Dict[int, int] = {m: m for m in active}
        merged_snapshots: Dict[int, list[OrderedDict[str, torch.Tensor]]] = {}
        dist: Dict[Tuple[int, int], float] = {}
        for idx, i in enumerate(active):
            for j in active[idx + 1:]:
                vals = [
                    _lookup_cross_loss(cross_losses, a, b)
                    for a, b in ((i, i), (j, j), (i, j), (j, i))
                ]
                dist[(i, j)] = (
                    float("inf") if None in vals else max(vals[2] - vals[0], vals[3] - vals[1], 0.0)
                )

        while len(active) > 1:
            pairs = [(dist[(i, j)], i, j) for idx, i in enumerate(active) for j in active[idx + 1:]]
            best_d, keep, drop = min(pairs, key=lambda x: x[0])
            if best_d >= self.drift_delta:
                break
            for orig, cur in list(merge_map.items()):
                if cur == drop:
                    merge_map[orig] = keep
            for cid, m in list(self.assignments.items()):
                if m == drop:
                    self.assignments[cid] = keep
            for k in active:
                if k not in (keep, drop):
                    d_keep = dist[(min(keep, k), max(keep, k))]
                    d_drop = dist[(min(drop, k), max(drop, k))]
                    dist[(min(keep, k), max(keep, k))] = max(d_keep, d_drop)
            bucket = merged_snapshots.setdefault(keep, [_clone_state(self.cluster_models[keep])])
            bucket.extend(merged_snapshots.pop(drop, [_clone_state(self.cluster_models[drop])]))
            active.remove(drop)
            self.cluster_models.pop(drop, None)

        grouped = self._group_updates(cluster_updates, split_clients, merge_map)
        for m, snaps in merged_snapshots.items():
            if m in self.cluster_models and not grouped.get(m):
                self.cluster_models[m] = self.aggregator.aggregate(
                    [(f"m{idx}", s, 1) for idx, s in enumerate(snaps)]
                )
        flat_updates = []
        for m, upds in grouped.items():
            if upds:
                flat_updates.extend((cid, OrderedDict(p), n) for cid, p, n in upds)
                self.cluster_models[m] = self.aggregator.aggregate(upds)
        if flat_updates:
            self._global = self.aggregator.aggregate(flat_updates)
        return {m: _clone_state(sd) for m, sd in self.cluster_models.items()}

    def aggregate_fit(
        self,
        server_round: int,
        results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None
        grouped: Dict[int, list] = {}
        all_copied = []
        for cid, params, n in normalize_updates(results):
            m = self.assignments.get(cid, 0)
            grouped.setdefault(m, []).append((cid, OrderedDict(params), n))
            all_copied.append((cid, OrderedDict(params), n))
        for m, upds in grouped.items():
            self.cluster_models[m] = self.aggregator.aggregate(upds)
        self._global = self.aggregator.aggregate(all_copied)
        return _clone_state(self._global)
