"""FedBuff: Buffered Asynchronous Federated Learning (Nguyen et al., AISTATS 2022)."""
from __future__ import annotations

import logging
import math
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from fedlearn.server._update_normalize import normalize_update
from fedlearn.server.strategy import Strategy

log = logging.getLogger(__name__)


def _clone_state(params: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (k, v.detach().clone().to(torch.float32) if v.is_floating_point() else v.detach().clone())
        for k, v in params.items()
    )


class FedBuff(Strategy):
    """Buffered asynchronous aggregation with polynomial staleness decay.

    Incoming client updates accumulate in an async buffer until ``buffer_size`` (K)
    arrivals have been collected, then aggregate as::

        w_{t+1} = w_t + eta_g * (1 / K) * sum_{i in B} s(tau_i) * (w_i - w_{r_i})

    where ``tau_i = max(0, server_round - trained_on_round_i)`` and
    ``s(tau) = 1 / (1 + tau)^alpha``.
    """

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        buffer_size: Optional[int] = None,
        staleness_alpha: float = 0.5,
        server_learning_rate: float = 1.0,
        max_staleness: Optional[int] = None,
        max_history_rounds: int = 128,
    ):
        if not initial_parameters:
            raise ValueError("FedBuff requires non-empty initial_parameters")
        if min_fit_clients < 1:
            raise ValueError(f"min_fit_clients must be >= 1, got {min_fit_clients}")
        resolved_buffer = (
            int(buffer_size)
            if buffer_size is not None
            else int(clients_per_round if clients_per_round is not None else min_fit_clients)
        )
        if resolved_buffer < 1:
            raise ValueError(f"buffer_size must be >= 1, got {resolved_buffer}")
        if not math.isfinite(staleness_alpha) or staleness_alpha < 0.0:
            raise ValueError(f"staleness_alpha must be finite and >= 0, got {staleness_alpha}")
        if not math.isfinite(server_learning_rate) or server_learning_rate <= 0.0:
            raise ValueError(f"server_learning_rate must be finite and > 0, got {server_learning_rate}")
        if max_staleness is not None and int(max_staleness) < 0:
            raise ValueError(f"max_staleness must be >= 0 or None, got {max_staleness}")
        if int(max_history_rounds) < 1:
            raise ValueError(f"max_history_rounds must be >= 1, got {max_history_rounds}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self.buffer_size = resolved_buffer
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else self.buffer_size
        )
        self.staleness_alpha = float(staleness_alpha)
        self.server_learning_rate = float(server_learning_rate)
        self.max_staleness = None if max_staleness is None else int(max_staleness)
        self.max_history_rounds = int(max_history_rounds)

        self._global: OrderedDict[str, torch.Tensor] = _clone_state(initial_parameters)
        self._round_models: Dict[int, OrderedDict[str, torch.Tensor]] = {1: _clone_state(self._global)}
        self._buffer: List[Tuple[str, OrderedDict[str, torch.Tensor], int, int]] = []
        self.current_round: int = 1
        self.last_round_stats: Dict[str, object] = {}

    @property
    def pending_count(self) -> int:
        return len(self._buffer)

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def staleness_weight(self, staleness: int) -> float:
        """Compute polynomial staleness decay ``1 / (1 + staleness)^alpha``."""
        tau = max(0, int(staleness))
        return float(1.0 / ((1.0 + tau) ** self.staleness_alpha))

    def _record_round_snapshot(self, round_number: int, state: OrderedDict[str, torch.Tensor]) -> None:
        self._round_models[int(round_number)] = _clone_state(state)
        while len(self._round_models) > self.max_history_rounds:
            oldest = min(self._round_models)
            if oldest == int(round_number):
                break
            del self._round_models[oldest]

    def _parse_entry(
        self, entry, default_round: int
    ) -> Tuple[str, OrderedDict[str, torch.Tensor], int, int]:
        if isinstance(entry, dict):
            cid = str(entry.get("client_id", "unknown"))
            raw_params = entry.get("parameters", entry.get("params"))
            num_examples = int(entry["num_examples"])
            trained_on_round = int(entry.get("trained_on_round", default_round))
            _, params, num_ex = normalize_update((cid, raw_params, num_examples))
            return cid, params, num_ex, trained_on_round
        if isinstance(entry, (tuple, list)) and len(entry) == 4:
            cid, raw_params, num_examples, trained_on_round = entry
            norm_cid, params, num_ex = normalize_update((cid, raw_params, num_examples))
            return norm_cid, params, num_ex, int(trained_on_round)
        norm_cid, params, num_ex = normalize_update(entry)
        return norm_cid, params, num_ex, int(default_round)

    def _validate_client_params(self, cid: str, params: OrderedDict[str, torch.Tensor]) -> None:
        if set(params.keys()) != set(self._global.keys()):
            raise ValueError(f"FedBuff client {cid!r} parameter keys mismatch global model")
        for key, ref in self._global.items():
            tensor = params[key]
            if tuple(tensor.shape) != tuple(ref.shape):
                raise ValueError(
                    f"FedBuff client {cid!r} shape mismatch on '{key}': "
                    f"{tuple(tensor.shape)} vs {tuple(ref.shape)}"
                )
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor.to(torch.float32)).all()):
                raise ValueError(f"FedBuff client {cid!r} update contains non-finite '{key}'")

    def buffer_update(
        self,
        client_id: str,
        params: OrderedDict[str, torch.Tensor],
        num_examples: int,
        trained_on_round: Optional[int] = None,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        """Buffer one async update and trigger aggregation once ``buffer_size`` arrivals accumulate."""
        if int(num_examples) <= 0:
            raise ValueError(f"num_examples must be positive, got {num_examples}")
        self._validate_client_params(client_id, params)
        base_round = self.current_round if trained_on_round is None else int(trained_on_round)
        staleness = max(0, self.current_round - base_round)
        if self.max_staleness is not None and staleness > self.max_staleness:
            log.warning(
                "FedBuff dropping stale update from %s (trained=%d, current=%d, staleness=%d > %d)",
                client_id, base_round, self.current_round, staleness, self.max_staleness,
            )
            return None

        self._buffer.append((str(client_id), _clone_state(params), int(num_examples), base_round))
        if len(self._buffer) < self.buffer_size:
            return None

        batch = self._buffer[:self.buffer_size]
        del self._buffer[:self.buffer_size]
        aggregated = self.aggregate_fit(self.current_round, batch)
        if aggregated is not None:
            self.current_round += 1
        return aggregated

    def flush_buffer(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        """Aggregate all currently buffered updates regardless of buffer threshold."""
        if not self._buffer:
            return None
        batch = list(self._buffer)
        self._buffer.clear()
        aggregated = self.aggregate_fit(self.current_round, batch)
        if aggregated is not None:
            self.current_round += 1
        return aggregated

    def aggregate_fit(
        self,
        server_round: int,
        results: Sequence,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        parsed: List[Tuple[str, OrderedDict[str, torch.Tensor], int, int]] = []
        for entry in results:
            cid, params, num_ex, trained_on_round = self._parse_entry(entry, server_round)
            if num_ex <= 0:
                continue
            self._validate_client_params(cid, params)
            staleness = max(0, int(server_round) - int(trained_on_round))
            if self.max_staleness is not None and staleness > self.max_staleness:
                log.warning(
                    "FedBuff ignoring stale update from %s (staleness=%d > max=%d)",
                    cid, staleness, self.max_staleness,
                )
                continue
            parsed.append((cid, params, num_ex, trained_on_round))

        if not parsed:
            return None

        first_tensor = next(
            (t for _, p, _, _ in parsed for t in p.values() if isinstance(t, torch.Tensor)),
            None,
        )
        device = first_tensor.device if first_tensor is not None else next(iter(self._global.values())).device
        first_global = next(iter(self._global.values()), None)
        if first_global is not None and first_global.device != device:
            self._global = OrderedDict((k, v.to(device)) for k, v in self._global.items())
            self._round_models = {
                r: OrderedDict((k, v.to(device)) for k, v in state.items())
                for r, state in self._round_models.items()
            }

        delta_accum: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, ref in self._global.items():
            if ref.is_floating_point():
                delta_accum[key] = torch.zeros_like(ref, dtype=torch.float32, device=device)

        staleness_values: List[int] = []
        weights: List[float] = []
        for _cid, params, _num_ex, trained_on_round in parsed:
            staleness = max(0, int(server_round) - int(trained_on_round))
            weight = self.staleness_weight(staleness)
            staleness_values.append(staleness)
            weights.append(weight)
            ref_model = self._round_models.get(int(trained_on_round), self._global)
            for key in delta_accum:
                delta = params[key].to(device=device, dtype=torch.float32) - ref_model[key].to(device=device, dtype=torch.float32)
                delta_accum[key].add_(delta, alpha=weight)

        scale = self.server_learning_rate / float(len(parsed))
        new_global: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, old in self._global.items():
            if key in delta_accum:
                updated = old + delta_accum[key] * scale
                if "running_var" in key or key.endswith(".var"):
                    updated = torch.clamp(updated, min=1e-6)
                new_global[key] = updated
            else:
                new_global[key] = parsed[-1][1][key].detach().to(device).clone()

        self._global = new_global
        self._record_round_snapshot(int(server_round) + 1, new_global)
        self.last_round_stats = {
            "round": int(server_round),
            "buffer_count": len(parsed),
            "mean_staleness": sum(staleness_values) / len(staleness_values),
            "mean_staleness_weight": sum(weights) / len(weights),
        }
        return OrderedDict((k, v.clone()) for k, v in new_global.items())

    def evaluate(
        self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedBuff eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


FedBuffStrategy = FedBuff
