"""Seeded deterministic fault injection and structured OTel-style metric sink."""
from __future__ import annotations

import copy
import inspect
import json
import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

FaultKind = Literal[
    "packet_drop",
    "mid_round_crash",
    "byzantine_burst",
    "latency_spike",
    "stale_replay",
]
VALID_FAULT_KINDS = frozenset(
    {"packet_drop", "mid_round_crash", "byzantine_burst", "latency_spike", "stale_replay"}
)


@dataclass(frozen=True)
class FaultRule:
    """Round-windowed fault specification applied by :class:`ChaosEngine`."""

    kind: FaultKind
    start_round: int
    end_round: int
    client_fraction: float = 0.25
    probability: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in VALID_FAULT_KINDS:
            raise ValueError(f"Unsupported fault kind {self.kind!r}")
        if self.start_round < 0 or self.end_round < self.start_round:
            raise ValueError(f"Invalid round window [{self.start_round}, {self.end_round}]")
        if not 0.0 <= self.client_fraction <= 1.0 or not 0.0 <= self.probability <= 1.0:
            raise ValueError("client_fraction and probability must be in [0, 1]")
        object.__setattr__(self, "params", dict(self.params))

    def is_active(self, round_num: int) -> bool:
        return self.start_round <= round_num <= self.end_round


@dataclass(frozen=True)
class MetricEvent:
    """One structured telemetry event emitted during a round."""

    timestamp_utc: str
    name: str
    round_num: int
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc,
            "name": self.name,
            "round_num": int(self.round_num),
            "attributes": dict(self.attributes),
        }


class StructuredMetricSink:
    """Zero-dependency JSONL collector using OTel semantic attributes."""

    def __init__(
        self,
        *,
        path: Optional[Union[str, Path]] = None,
        max_events: int = 10_000,
    ) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError(f"max_events must be an int >= 1, got {max_events!r}")
        self._path = Path(path) if path is not None else None
        self._max_events = int(max_events)
        self._events: Deque[MetricEvent] = deque(maxlen=self._max_events)
        self._lock = threading.RLock()

    @property
    def events(self) -> List[MetricEvent]:
        with self._lock:
            return list(self._events)

    def emit(
        self,
        name: str,
        round_num: int,
        attributes: Optional[Dict[str, Any]] = None,
        *,
        timestamp_utc: Optional[str] = None,
    ) -> MetricEvent:
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        event = MetricEvent(ts, name, int(round_num), dict(attributes or {}))
        with self._lock:
            self._events.append(event)
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
        return event

    def to_jsonl(self) -> str:
        with self._lock:
            if not self._events:
                return ""
            return "\n".join(json.dumps(ev.to_dict(), sort_keys=True) for ev in self._events) + "\n"

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            events = list(self._events)
        by_name = Counter(ev.name for ev in events)
        by_kind = Counter(
            str(ev.attributes["fl.chaos.kind"])
            for ev in events if "fl.chaos.kind" in ev.attributes
        )
        clients = sorted({
            str(ev.attributes["fl.client_id"])
            for ev in events if "fl.client_id" in ev.attributes
        })
        return {
            "total_events": len(events),
            "by_name": dict(sorted(by_name.items())),
            "by_chaos_kind": dict(sorted(by_kind.items())),
            "affected_clients": clients,
            "rounds_touched": sorted({ev.round_num for ev in events}),
        }

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


def _clone_value(val: Any) -> Any:
    if hasattr(val, "detach") and hasattr(val, "clone"):
        return val.detach().clone()
    return val.copy() if hasattr(val, "copy") else copy.deepcopy(val)


def _clone_state(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return type(state_dict)((k, _clone_value(v)) for k, v in state_dict.items())


def _is_floating(val: Any) -> bool:
    if hasattr(val, "is_floating_point"):
        return bool(val.is_floating_point())
    if isinstance(val, np.ndarray):
        return bool(np.issubdtype(val.dtype, np.floating))
    return isinstance(val, float)


def _default_byzantine_mutate(
    state_dict: Dict[str, Any], rng: np.random.Generator, params: Dict[str, Any]
) -> Dict[str, Any]:
    mode = str(params.get("mode", "sign_flip"))
    scale, noise_std = float(params.get("scale", -5.0)), float(params.get("noise_std", 1.0))
    out = type(state_dict)()
    for k, v in state_dict.items():
        cloned = _clone_value(v)
        if not _is_floating(cloned):
            out[k] = cloned
        elif mode == "zero":
            out[k] = cloned * 0.0
        elif mode == "gaussian_noise":
            noise = rng.normal(0.0, noise_std, size=getattr(cloned, "shape", ()))
            delta = cloned.new_tensor(noise) if hasattr(cloned, "new_tensor") else noise
            out[k] = cloned + delta
        else:
            out[k] = cloned * scale
    return out


def _invoke_byzantine(
    fn: Callable[..., Any],
    cid: Any,
    state: Dict[str, Any],
    n_ex: int,
    rnd: int,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], int]:
    argc = len(inspect.signature(fn).parameters)
    if argc <= 3:
        res = fn(cid, state, n_ex)
    elif argc == 4:
        res = fn(cid, state, n_ex, rnd)
    else:
        res = fn(cid, state, n_ex, rnd, dict(params))
    return (res[0], int(res[1])) if isinstance(res, tuple) and len(res) == 2 else (res, n_ex)


class ChaosEngine:
    """Seeded round-windowed fault injector for FLCoordinator & SimulatedFederation."""

    def __init__(
        self,
        rules: Sequence[FaultRule],
        *,
        seed: int = 0,
        sink: Optional[StructuredMetricSink] = None,
        max_replay_history: int = 16,
    ) -> None:
        self.rules = list(rules)
        self.seed = int(seed)
        self.sink = sink if sink is not None else StructuredMetricSink()
        self._max_history = max(1, int(max_replay_history))
        self._history: Dict[str, List[Tuple[int, Dict[str, Any], int]]] = {}

    def _select_indices(
        self,
        current: Sequence[Tuple[Any, Dict[str, Any], int]],
        rule: FaultRule,
        rng: np.random.Generator,
    ) -> List[int]:
        if not current or rule.client_fraction <= 0.0 or rng.random() > rule.probability:
            return []
        ordered = sorted(range(len(current)), key=lambda i: str(current[i][0]))
        count = min(len(ordered), max(1, int(round(rule.client_fraction * len(ordered)))))
        picked = sorted(rng.choice(len(ordered), size=count, replace=False))
        return [ordered[int(idx)] for idx in picked]

    def _emit_fault(
        self, rnd: int, cid: str, kind: str, extra: Optional[Dict[str, Any]] = None
    ) -> int:
        attrs: Dict[str, Any] = {"fl.client_id": cid, "fl.chaos.kind": kind, "fl.round": rnd}
        if extra:
            attrs.update(extra)
        self.sink.emit("fl.chaos.fault_injected", rnd, attrs)
        return 1

    def intercept_round(
        self,
        round_num: int,
        updates: Sequence[Tuple[Any, Dict[str, Any], int]],
        *,
        apply_byzantine: Optional[Callable[..., Any]] = None,
    ) -> Tuple[List[Tuple[Any, Dict[str, Any], int]], Dict[str, Any]]:
        rnd = int(round_num)
        current = [(cid, _clone_state(st), int(n)) for cid, st, n in updates]
        for cid, state, n_ex in current:
            hist = self._history.setdefault(str(cid), [])
            if not hist or hist[-1][0] != rnd:
                hist.append((rnd, _clone_state(state), n_ex))
                if len(hist) > self._max_history:
                    del hist[0 : len(hist) - self._max_history]

        diag: Dict[str, Any] = {
            "round": rnd, "input_count": len(updates), "surviving_count": len(current),
            "active_rules": [], "dropped_clients": [], "crashed_clients": [],
            "byzantine_clients": [], "latency_ms_by_client": {}, "timed_out_clients": [],
            "stale_replays": [], "stale_replay_skipped": [], "events_emitted": 0,
        }
        emitted = 0

        for rule_idx, rule in enumerate(self.rules):
            if not rule.is_active(rnd):
                continue
            diag["active_rules"].append(rule.kind)
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, rnd, rule_idx]))
            targets = set(self._select_indices(current, rule, rng))
            if not targets:
                continue

            if rule.kind in ("packet_drop", "mid_round_crash"):
                extra = (
                    None if rule.kind == "packet_drop" else {
                        "fl.chaos.crash_stage": str(rule.params.get("stage", "local_train")),
                        "fl.chaos.exit_code": int(rule.params.get("exit_code", 137)),
                    }
                )
                key = "dropped_clients" if rule.kind == "packet_drop" else "crashed_clients"
                kept: List[Tuple[Any, Dict[str, Any], int]] = []
                for idx, item in enumerate(current):
                    if idx not in targets:
                        kept.append(item)
                    else:
                        diag[key].append(str(item[0]))
                        emitted += self._emit_fault(rnd, str(item[0]), rule.kind, extra)
                current = kept
            elif rule.kind == "byzantine_burst":
                mode = str(rule.params.get("mode", "sign_flip"))
                for idx in sorted(targets):
                    cid, state, n_ex = current[idx]
                    mutated, new_n = (
                        _invoke_byzantine(apply_byzantine, cid, state, n_ex, rnd, rule.params)
                        if apply_byzantine is not None
                        else (_default_byzantine_mutate(state, rng, rule.params), n_ex)
                    )
                    current[idx] = (cid, mutated, new_n)
                    diag["byzantine_clients"].append(str(cid))
                    emitted += self._emit_fault(
                        rnd, str(cid), "byzantine_burst", {"fl.chaos.mode": mode}
                    )
            elif rule.kind == "latency_spike":
                drop_indices: set[int] = set()
                timeout_ms = rule.params.get("timeout_ms")
                for idx in sorted(targets):
                    cid_str = str(current[idx][0])
                    if "delay_ms" in rule.params:
                        delay_ms = float(rule.params["delay_ms"])
                    else:
                        delay_ms = float(rng.uniform(
                            float(rule.params.get("min_ms", 100.0)),
                            float(rule.params.get("max_ms", 1500.0)),
                        ))
                    delay_ms = round(max(0.0, delay_ms), 3)
                    timed_out = timeout_ms is not None and delay_ms > float(timeout_ms)
                    diag["latency_ms_by_client"][cid_str] = delay_ms
                    if timed_out:
                        drop_indices.add(idx)
                        diag["timed_out_clients"].append(cid_str)
                    emitted += self._emit_fault(
                        rnd, cid_str, "latency_spike",
                        {"fl.chaos.delay_ms": delay_ms, "fl.chaos.timed_out": timed_out},
                    )
                if drop_indices:
                    current = [item for idx, item in enumerate(current) if idx not in drop_indices]
            elif rule.kind == "stale_replay":
                staleness = max(1, int(rule.params.get("staleness_rounds", 1)))
                replay_n = bool(rule.params.get("replay_num_examples", False))
                for idx in sorted(targets):
                    cid, _, n_ex = current[idx]
                    cid_str = str(cid)
                    prior = [e for e in self._history.get(cid_str, []) if e[0] < rnd]
                    if not prior:
                        diag["stale_replay_skipped"].append(cid_str)
                        continue
                    src_round, stale_st, stale_n = min(
                        prior, key=lambda e: (abs(e[0] - (rnd - staleness)), e[0])
                    )
                    current[idx] = (cid, _clone_state(stale_st), stale_n if replay_n else n_ex)
                    diag["stale_replays"].append({"client_id": cid_str, "source_round": src_round})
                    emitted += self._emit_fault(
                        rnd, cid_str, "stale_replay", {"fl.chaos.source_round": src_round}
                    )

        diag["surviving_count"] = len(current)
        diag["events_emitted"] = emitted
        return current, diag

    def as_round_hook(
        self, *, apply_byzantine: Optional[Callable[..., Any]] = None
    ) -> Callable[..., Tuple[List[Tuple[Any, Dict[str, Any], int]], Dict[str, Any]]]:
        """Return a ``SimulatedFederation(..., round_hook=...)`` adapter."""
        def _hook(
            round_num: int, collected: Sequence[Tuple[Any, Dict[str, Any], int]], *_args: Any
        ):
            surviving, diag = self.intercept_round(
                round_num, collected, apply_byzantine=apply_byzantine
            )
            return surviving, {"chaos": diag}
        return _hook
