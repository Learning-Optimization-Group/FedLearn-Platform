"""Utility-aware and privacy-compatible client selection primitives."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable


@dataclass
class ClientTelemetry:
    """Per-client execution metadata reported for selection; loss_rms is None under SecAgg/DP."""

    client_id: str
    num_samples: int
    duration_s: float
    loss_rms: float | None = None

    def __post_init__(self) -> None:
        if self.num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {self.num_samples}")
        if not math.isfinite(self.duration_s) or self.duration_s < 0.0:
            raise ValueError(f"duration_s must be finite and >= 0, got {self.duration_s}")
        if self.loss_rms is not None and (not math.isfinite(self.loss_rms) or self.loss_rms < 0.0):
            raise ValueError(f"loss_rms must be finite and >= 0, got {self.loss_rms}")


@dataclass
class RoundOutcome:
    """Round completion feedback consumed by client selectors."""

    round_num: int
    selected_ids: Sequence[str]
    participated_ids: Sequence[str]
    telemetry: Mapping[str, ClientTelemetry] | Sequence[ClientTelemetry]
    aggregate_reward: float | None = None

    def telemetry_map(self) -> dict[str, ClientTelemetry]:
        """Return telemetry keyed by client_id regardless of input container."""
        if isinstance(self.telemetry, Mapping):
            return dict(self.telemetry)
        return {item.client_id: item for item in self.telemetry}


@runtime_checkable
class ClientSelector(Protocol):
    """Protocol implemented by federated client selection policies."""

    def select(
        self,
        round_num: int,
        available_ids: Sequence[str],
        num_select: int,
    ) -> list[str]:
        """Select up to num_select client IDs from available_ids for round_num."""
        ...

    def observe(self, outcome: RoundOutcome) -> None:
        """Update internal selector state from a completed round outcome."""
        ...


from fedlearn.selection.brfl_ts import BRFLThompsonSelector  # noqa: E402
from fedlearn.selection.fairness import FairnessQuotaSelector  # noqa: E402
from fedlearn.selection.oort import OortSelector  # noqa: E402

__all__ = [
    "BRFLThompsonSelector",
    "ClientSelector",
    "ClientTelemetry",
    "FairnessQuotaSelector",
    "OortSelector",
    "RoundOutcome",
]
