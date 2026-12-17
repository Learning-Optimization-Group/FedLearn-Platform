"""SecAgg/DP-safe Byzantine-robust client selection via Thompson Sampling."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from fedlearn.selection import RoundOutcome


class BRFLThompsonSelector:
    """Beta-Bernoulli Thompson Sampling driven strictly by aggregate validation rewards."""

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        decay: float = 0.9,
        ema_alpha: float = 0.3,
        dropout_penalty: float = 1.0,
        reward_weight: float = 1.0,
        target_duration_s: float | None = None,
        straggler_alpha: float = 2.0,
        seed: int = 42,
    ) -> None:
        if prior_alpha <= 0.0 or prior_beta <= 0.0:
            raise ValueError("Beta priors must be > 0")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.decay = float(decay)
        self.ema_alpha = float(ema_alpha)
        self.dropout_penalty = float(dropout_penalty)
        self.reward_weight = float(reward_weight)
        self.target_duration_s = float(target_duration_s) if target_duration_s is not None else None
        self.straggler_alpha = float(straggler_alpha)
        self._rng = np.random.default_rng(seed)
        self._alpha: dict[str, float] = {}
        self._beta: dict[str, float] = {}
        self._last_duration_s: dict[str, float] = {}
        self._ema_reward: float | None = None
        self._ema_abs_delta: float = 0.0

    def _ensure(self, client_id: str) -> None:
        if client_id not in self._alpha:
            self._alpha[client_id] = self.prior_alpha
            self._beta[client_id] = self.prior_beta

    def posterior(self, client_id: str) -> tuple[float, float]:
        """Return current (alpha, beta) parameters for client_id."""
        self._ensure(client_id)
        return self._alpha[client_id], self._beta[client_id]

    def select(self, round_num: int, available_ids: Sequence[str], num_select: int) -> list[str]:
        """Sample Beta posteriors with optional transport-timing straggler pacing."""
        del round_num
        if num_select <= 0 or not available_ids:
            return []
        pool = list(dict.fromkeys(available_ids))
        k = min(num_select, len(pool))
        scored: list[tuple[float, int, str]] = []
        for idx, cid in enumerate(pool):
            a, b = self.posterior(cid)
            sample = float(self._rng.beta(a, b))
            if (
                self.target_duration_s is not None
                and self.target_duration_s > 0.0
                and cid in self._last_duration_s
            ):
                dur = self._last_duration_s[cid]
                if dur > self.target_duration_s:
                    sample *= (self.target_duration_s / dur) ** self.straggler_alpha
            scored.append((sample, idx, cid))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [cid for _, _, cid in scored[:k]]

    def observe(self, outcome: RoundOutcome) -> None:
        """Update posteriors from aggregate validation reward and silent dropouts only."""
        tmap = outcome.telemetry_map()
        for cid, telem in tmap.items():
            self._last_duration_s[cid] = telem.duration_s

        if self.decay < 1.0:
            for cid in list(self._alpha):
                self._alpha[cid] = self.prior_alpha + self.decay * (
                    self._alpha[cid] - self.prior_alpha
                )
                self._beta[cid] = self.prior_beta + self.decay * (
                    self._beta[cid] - self.prior_beta
                )

        selected = list(dict.fromkeys(outcome.selected_ids))
        participated = list(dict.fromkeys(outcome.participated_ids))
        participated_set = set(participated)

        for cid in selected:
            self._ensure(cid)
            if cid not in participated_set:
                self._beta[cid] += self.dropout_penalty

        for cid in participated:
            self._ensure(cid)

        if outcome.aggregate_reward is not None and math.isfinite(outcome.aggregate_reward):
            reward = float(outcome.aggregate_reward)
            if self._ema_reward is None:
                self._ema_reward = reward
            else:
                delta = reward - self._ema_reward
                self._ema_abs_delta = (
                    self.ema_alpha * abs(delta) + (1.0 - self.ema_alpha) * self._ema_abs_delta
                )
                self._ema_reward = (
                    self.ema_alpha * reward + (1.0 - self.ema_alpha) * self._ema_reward
                )
                if participated and delta != 0.0:
                    scale = max(self._ema_abs_delta, abs(delta), 1e-8)
                    magnitude = min(1.0, abs(delta) / scale)
                    credit = (self.reward_weight * magnitude) / len(participated)
                    target = self._alpha if delta > 0.0 else self._beta
                    for cid in participated:
                        target[cid] += credit
