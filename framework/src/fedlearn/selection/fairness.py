"""Fairness-enforcing client selection wrapper with starvation guard and sliding-window quotas."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from fedlearn.selection import ClientSelector, RoundOutcome


def _detect_requires_private_telemetry(selector: Any) -> bool:
    from fedlearn.selection.oort import OortSelector

    cur = selector
    seen: set[int] = set()
    depth = 0
    while cur is not None and id(cur) not in seen and depth < 16:
        seen.add(id(cur))
        depth += 1
        if isinstance(cur, OortSelector):
            return True
        if (
            getattr(cur, "requires_private_telemetry", False) is True
            or getattr(cur, "uses_private_telemetry", False) is True
        ):
            return True
        if hasattr(cur, "assert_called"):
            break
        nxt = getattr(cur, "inner_selector", None)
        if nxt is None:
            nxt = getattr(cur, "_inner", None)
        cur = nxt
    return False


class FairnessQuotaSelector:
    """Wrap a selector to prevent starvation and bound per-window selection concentration.

    Intended for non-DP runs or central-DP runs at full participation (``q=1.0``) around
    ``BRFLThompsonSelector``. Propagates inner privacy metadata so DP/SecAgg gates cannot be
    bypassed by wrapping a private-telemetry selector.
    """

    is_uniform_poisson: bool = False

    def __init__(
        self,
        inner_selector: ClientSelector,
        *,
        max_starvation_rounds: Optional[int] = 10,
        window_size: int = 10,
        max_selections_per_window: Optional[int] = None,
        fairness_fraction: float = 0.0,
        seed: int = 42,
    ) -> None:
        if inner_selector is None or not (
            hasattr(inner_selector, "select") and hasattr(inner_selector, "observe")
        ):
            raise ValueError("inner_selector must implement select() and observe()")
        if max_starvation_rounds is not None and (
            isinstance(max_starvation_rounds, bool)
            or not isinstance(max_starvation_rounds, int)
            or max_starvation_rounds < 1
        ):
            raise ValueError(
                f"max_starvation_rounds must be an int >= 1 or None, got {max_starvation_rounds!r}"
            )
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError(f"window_size must be an int >= 1, got {window_size!r}")
        if max_selections_per_window is not None and (
            isinstance(max_selections_per_window, bool)
            or not isinstance(max_selections_per_window, int)
            or max_selections_per_window < 1
        ):
            raise ValueError(
                "max_selections_per_window must be an int >= 1 or None, "
                f"got {max_selections_per_window!r}"
            )
        if (
            isinstance(fairness_fraction, bool)
            or not isinstance(fairness_fraction, (int, float))
            or not math.isfinite(fairness_fraction)
            or not (0.0 <= float(fairness_fraction) <= 1.0)
        ):
            raise ValueError(
                f"fairness_fraction must be finite and in [0, 1], got {fairness_fraction!r}"
            )

        self.inner_selector = inner_selector
        self.max_starvation_rounds = max_starvation_rounds
        self.window_size = int(window_size)
        self.max_selections_per_window = max_selections_per_window
        self.fairness_fraction = float(fairness_fraction)
        self.requires_private_telemetry: bool = _detect_requires_private_telemetry(inner_selector)
        self.is_uniform_poisson = False

        self._rng = np.random.default_rng(seed)
        self._first_seen_round: dict[str, int] = {}
        self._last_selected_round: dict[str, int] = {}
        self._total_selections: dict[str, int] = {}
        self._round_history: list[tuple[int, set[str]]] = []
        self._recorded_rounds: set[int] = set()

    @property
    def target_duration_s(self) -> Optional[float]:
        val = getattr(self.inner_selector, "target_duration_s", None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
        return None

    def _wait_rounds(self, cid: str, round_num: int) -> int:
        ref = self._last_selected_round.get(cid, self._first_seen_round.get(cid, round_num))
        return max(0, round_num - ref)

    def _window_counts(self, pool: Sequence[str], round_num: int) -> dict[str, int]:
        recent = [cids for r, cids in self._round_history if r < round_num][-self.window_size:]
        counts = {cid: 0 for cid in pool}
        for cids in recent:
            for cid in pool:
                if cid in cids:
                    counts[cid] += 1
        return counts

    def _record_round(self, round_num: int, chosen: Sequence[str]) -> None:
        rnd = int(round_num)
        chosen_unique = list(dict.fromkeys(chosen))
        if rnd in self._recorded_rounds:
            # Replace prior selection for same round without double-counting totals.
            prev_cids: set[str] = set()
            for idx, (r, cids) in enumerate(self._round_history):
                if r == rnd:
                    prev_cids = cids
                    self._round_history[idx] = (rnd, set(chosen_unique))
                    break
            for cid in prev_cids:
                self._total_selections[cid] = max(0, self._total_selections.get(cid, 0) - 1)
        else:
            self._recorded_rounds.add(rnd)
            self._round_history.append((rnd, set(chosen_unique)))
            if len(self._round_history) > max(self.window_size * 4, 64):
                del self._round_history[: len(self._round_history) - max(self.window_size * 2, 32)]

        for cid in chosen_unique:
            self._last_selected_round[cid] = max(self._last_selected_round.get(cid, rnd), rnd)
            self._total_selections[cid] = self._total_selections.get(cid, 0) + 1

    def select(
        self,
        round_num: int,
        available_ids: Sequence[str],
        num_select: int,
    ) -> list[str]:
        """Select ``min(num_select, len(pool))`` clients enforcing starvation & window quotas."""
        if num_select <= 0 or not available_ids:
            return []
        rnd = int(round_num)
        pool = list(dict.fromkeys(available_ids))
        k = min(int(num_select), len(pool))
        for cid in pool:
            self._first_seen_round.setdefault(cid, rnd)

        idx_map = {cid: idx for idx, cid in enumerate(pool)}
        tie = {cid: float(self._rng.random()) for cid in pool}
        win_counts = self._window_counts(pool, rnd)
        waits = {cid: self._wait_rounds(cid, rnd) for cid in pool}

        if self.max_selections_per_window is not None:
            uncapped = [cid for cid in pool if win_counts[cid] < self.max_selections_per_window]
            capped = [cid for cid in pool if win_counts[cid] >= self.max_selections_per_window]
        else:
            uncapped = list(pool)
            capped = []
        uncapped_set = set(uncapped)

        chosen: list[str] = []
        chosen_set: set[str] = set()

        def _add(cid: str) -> None:
            if cid not in chosen_set and len(chosen) < k:
                chosen.append(cid)
                chosen_set.add(cid)

        # 1. Rescue clients waiting >= max_starvation_rounds (uncapped prioritized first).
        if self.max_starvation_rounds is not None:
            starved = [cid for cid in pool if waits[cid] >= self.max_starvation_rounds]
            starved.sort(
                key=lambda cid: (
                    0 if cid in uncapped_set else 1,
                    -waits[cid],
                    win_counts[cid],
                    self._total_selections.get(cid, 0),
                    tie[cid],
                    idx_map[cid],
                )
            )
            for cid in starved:
                if len(chosen) >= k:
                    break
                _add(cid)

        # 2. Dedicated fairness exploration slots from remaining uncapped clients.
        if self.fairness_fraction > 0.0 and len(chosen) < k:
            target_fair = int(k * self.fairness_fraction + 0.5)
            fair_needed = max(0, min(k - len(chosen), target_fair - len(chosen)))
            if fair_needed > 0:
                fair_cands = [cid for cid in uncapped if cid not in chosen_set]
                fair_cands.sort(
                    key=lambda cid: (
                        -waits[cid],
                        self._total_selections.get(cid, 0),
                        win_counts[cid],
                        tie[cid],
                        idx_map[cid],
                    )
                )
                for cid in fair_cands[:fair_needed]:
                    _add(cid)

        # 3. Delegate remaining slots to inner selector over remaining uncapped clients.
        if len(chosen) < k:
            inner_pool = [cid for cid in uncapped if cid not in chosen_set]
            if inner_pool:
                rem = k - len(chosen)
                inner_picks = self.inner_selector.select(rnd, inner_pool, rem)
                inner_set = set(inner_pool)
                for cid in inner_picks:
                    if cid in inner_set:
                        _add(cid)
                if len(chosen) < k:
                    rem_uncapped = [cid for cid in inner_pool if cid not in chosen_set]
                    rem_uncapped.sort(
                        key=lambda cid: (
                            win_counts[cid],
                            -waits[cid],
                            self._total_selections.get(cid, 0),
                            tie[cid],
                            idx_map[cid],
                        )
                    )
                    for cid in rem_uncapped:
                        if len(chosen) >= k:
                            break
                        _add(cid)

        # 4. Liveness-preserving soft backfill from capped clients when len(uncapped) < k.
        if len(chosen) < k and capped:
            backfill = [cid for cid in capped if cid not in chosen_set]
            backfill.sort(
                key=lambda cid: (
                    win_counts[cid],
                    -waits[cid],
                    self._total_selections.get(cid, 0),
                    tie[cid],
                    idx_map[cid],
                )
            )
            for cid in backfill:
                if len(chosen) >= k:
                    break
                _add(cid)

        self._record_round(rnd, chosen)
        return chosen

    def observe(self, outcome: RoundOutcome) -> None:
        """Forward outcome to inner selector and record history if round was not pre-selected."""
        self.inner_selector.observe(outcome)
        rnd = int(outcome.round_num)
        for cid in (*outcome.selected_ids, *outcome.participated_ids):
            self._first_seen_round.setdefault(cid, rnd)
        if rnd not in self._recorded_rounds:
            recorded = list(dict.fromkeys((*outcome.selected_ids, *outcome.participated_ids)))
            self._record_round(rnd, recorded)
