"""Oort utility- and system-aware client selection (Lai et al., OSDI '21)."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from fedlearn.selection import ClientTelemetry, RoundOutcome


class OortSelector:
    """Selects clients balancing statistical utility, exploration, and Pacer speed control."""

    requires_private_telemetry: bool = True
    is_uniform_poisson: bool = False

    def __init__(
        self,
        exploration_factor: float = 0.2,
        explore_fraction: float = 0.2,
        target_duration_s: float | None = None,
        straggler_alpha: float = 2.0,
        pacer_window: int = 5,
        pacer_step_s: float = 1.0,
        cutoff_ratio: float = 0.95,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= explore_fraction <= 1.0:
            raise ValueError("explore_fraction must be in [0, 1]")
        if not 0.0 <= cutoff_ratio <= 1.0:
            raise ValueError("cutoff_ratio must be in [0, 1]")
        if pacer_window < 1:
            raise ValueError("pacer_window must be >= 1")
        self.exploration_factor = float(exploration_factor)
        self.explore_fraction = float(explore_fraction)
        self.target_duration_s = float(target_duration_s) if target_duration_s is not None else None
        self.straggler_alpha = float(straggler_alpha)
        self.pacer_window = int(pacer_window)
        self.pacer_step_s = float(pacer_step_s)
        self.cutoff_ratio = float(cutoff_ratio)
        self._rng = np.random.default_rng(seed)
        self._telemetry: dict[str, ClientTelemetry] = {}
        self._last_selected_round: dict[str, int] = {}
        self._selection_counts: dict[str, int] = {}
        self._round_utilities: list[float] = []
        self._rounds_since_pace = 0

    def _baseline_loss(self) -> float:
        losses = [t.loss_rms for t in self._telemetry.values() if t.loss_rms is not None]
        return float(np.mean(losses)) if losses else 1.0

    def _statistical_utility(self, t: ClientTelemetry, fallback_loss: float) -> float:
        loss = t.loss_rms if t.loss_rms is not None else fallback_loss
        return float(t.num_samples) * float(loss)

    def _score(self, client_id: str, round_num: int, fallback_loss: float) -> float:
        t = self._telemetry[client_id]
        base_u = self._statistical_utility(t, fallback_loss)
        count = max(1, self._selection_counts.get(client_id, 1))
        bonus = self.exploration_factor * math.sqrt(math.log(max(1, round_num)) / count)
        penalty = 1.0
        if self.target_duration_s is not None and self.target_duration_s > 0.0:
            if t.duration_s > self.target_duration_s:
                penalty = (self.target_duration_s / t.duration_s) ** self.straggler_alpha
        return (base_u + bonus) * penalty

    def select(self, round_num: int, available_ids: Sequence[str], num_select: int) -> list[str]:
        """Select up to num_select clients combining exploitation cutoff and exploration."""
        if num_select <= 0 or not available_ids:
            return []
        pool = list(dict.fromkeys(available_ids))
        k = min(num_select, len(pool))
        explored = [
            cid for cid in pool
            if cid in self._telemetry and cid in self._last_selected_round
        ]
        unexplored = [cid for cid in pool if cid not in set(explored)]

        k_explore = (
            min(len(unexplored), int(k * self.explore_fraction + 0.5))
            if unexplored
            else 0
        )
        k_exploit = min(len(explored), k - k_explore)
        if k_exploit + k_explore < k:
            k_explore = min(len(unexplored), k - k_exploit)

        chosen: list[str] = []
        if k_exploit > 0:
            fallback = self._baseline_loss()
            scored = sorted(
                ((self._score(cid, round_num, fallback), cid) for cid in explored),
                key=lambda pair: (-pair[0], pair[1]),
            )
            cutoff = self.cutoff_ratio * scored[k_exploit - 1][0]
            candidates = [(s, cid) for s, cid in scored if s >= cutoff]
            if len(candidates) < k_exploit:
                candidates = scored[:k_exploit]
            weights = np.array([max(s, 0.0) for s, _ in candidates], dtype=np.float64)
            pos_indices = np.flatnonzero(weights > 0.0)
            if len(pos_indices) >= k_exploit:
                probs = weights / float(weights.sum())
                idx = self._rng.choice(len(candidates), size=k_exploit, replace=False, p=probs)
                chosen.extend(candidates[int(i)][1] for i in idx)
            elif len(pos_indices) > 0:
                chosen.extend(candidates[int(i)][1] for i in pos_indices)
                zero_indices = np.flatnonzero(weights <= 0.0)
                rem = k_exploit - len(pos_indices)
                pick = self._rng.choice(zero_indices, size=rem, replace=False)
                chosen.extend(candidates[int(i)][1] for i in pick)
            else:
                idx = self._rng.choice(len(candidates), size=k_exploit, replace=False)
                chosen.extend(candidates[int(i)][1] for i in idx)

        if k_explore > 0:
            idx = self._rng.choice(len(unexplored), size=k_explore, replace=False)
            chosen.extend(unexplored[int(i)] for i in idx)

        return chosen

    def observe(self, outcome: RoundOutcome) -> None:
        """Update client utilities, selection recency, and sliding-window Pacer."""
        tmap = outcome.telemetry_map()
        for cid, telem in tmap.items():
            self._telemetry[cid] = telem
        round_tag = max(1, int(outcome.round_num))
        for cid in dict.fromkeys((*outcome.selected_ids, *outcome.participated_ids)):
            self._last_selected_round[cid] = round_tag
            self._selection_counts[cid] = self._selection_counts.get(cid, 0) + 1

        if self.target_duration_s is None and tmap:
            self.target_duration_s = float(np.median([t.duration_s for t in tmap.values()]))

        fallback = self._baseline_loss()
        round_util = sum(
            self._statistical_utility(tmap[cid], fallback)
            for cid in outcome.participated_ids
            if cid in tmap
        )
        self._round_utilities.append(round_util)
        self._rounds_since_pace += 1

        w = self.pacer_window
        if (
            self.target_duration_s is not None
            and len(self._round_utilities) >= 2 * w
            and self._rounds_since_pace >= w
        ):
            prev_sum = sum(self._round_utilities[-2 * w : -w])
            curr_sum = sum(self._round_utilities[-w:])
            if curr_sum <= prev_sum:
                self.target_duration_s += self.pacer_step_s
                self._rounds_since_pace = 0
