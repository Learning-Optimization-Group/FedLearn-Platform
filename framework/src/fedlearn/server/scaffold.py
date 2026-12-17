"""SCAFFOLD: Stochastic Controlled Averaging for Federated Learning (Karimireddy et al., ICML 2020)."""
from __future__ import annotations

import logging
import math
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from fedlearn.server._update_normalize import normalize_update
from fedlearn.server.strategy import Strategy

log = logging.getLogger(__name__)


def _is_buffer_key(key: str, tensor: torch.Tensor, buffer_names: frozenset[str]) -> bool:
    return (
        key in buffer_names
        or not tensor.is_floating_point()
        or key.endswith((".running_mean", ".running_var", "num_batches_tracked"))
    )


class SCAFFOLD(Strategy):
    """SCAFFOLD server strategy maintaining server (`c`) and per-client (`c_i`) control variates.

    Mitigates non-IID client drift across local SGD steps. Supports both explicit
    per-client control deltas ``(client_id, params, num_examples, delta_c_i)`` and
    standard ``Strategy.aggregate_fit`` updates ``(client_id, params, num_examples)``
    via SCAFFOLD Option II (``delta_c_i = -c - (y_i - x) / (K * eta_l)``).
    """

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        server_learning_rate: float = 1.0,
        learning_rate: float = 0.01,
        local_epochs: int = 1,
        num_clients: Optional[int] = None,
        buffer_names: Iterable[str] = (),
    ):
        if not initial_parameters:
            raise ValueError("SCAFFOLD requires non-empty initial_parameters")
        if min_fit_clients < 1:
            raise ValueError(f"min_fit_clients must be >= 1, got {min_fit_clients}")
        if not math.isfinite(server_learning_rate) or server_learning_rate <= 0.0:
            raise ValueError(f"server_learning_rate must be finite and > 0, got {server_learning_rate}")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate}")
        if int(local_epochs) < 1:
            raise ValueError(f"local_epochs must be >= 1, got {local_epochs}")
        if num_clients is not None and int(num_clients) < 1:
            raise ValueError(f"num_clients must be >= 1 or None, got {num_clients}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else self.min_fit_clients
        )
        self.server_learning_rate = float(server_learning_rate)
        self.learning_rate = float(learning_rate)
        self.local_epochs = int(local_epochs)
        self.num_clients = None if num_clients is None else int(num_clients)
        self.buffer_names = frozenset(buffer_names)
        if not self.buffer_names.issubset(initial_parameters):
            raise ValueError("SCAFFOLD buffer_names must be present in initial_parameters")

        self._global: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, v.detach().clone().to(torch.float32) if v.is_floating_point() else v.detach().clone())
            for k, v in initial_parameters.items()
        )
        self._param_keys: List[str] = [
            k for k, v in self._global.items() if not _is_buffer_key(k, v, self.buffer_names)
        ]
        self._buffer_keys: List[str] = [k for k in self._global if k not in self._param_keys]

        self.server_control: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, torch.zeros_like(self._global[k], dtype=torch.float32)) for k in self._param_keys
        )
        self.client_controls: Dict[str, OrderedDict[str, torch.Tensor]] = {}

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def get_client_config(self) -> dict:
        """Per-round client hyperparameters passed through proto map<string, string>."""
        return {
            "learning_rate": str(self.learning_rate),
            "local_epochs": str(self.local_epochs),
            "proximal_mu": "0.0",
        }

    def get_server_control(self) -> OrderedDict[str, torch.Tensor]:
        return OrderedDict((k, v.clone()) for k, v in self.server_control.items())

    def get_client_control(self, client_id: str) -> OrderedDict[str, torch.Tensor]:
        cid = str(client_id)
        if cid not in self.client_controls:
            self.client_controls[cid] = OrderedDict(
                (k, torch.zeros_like(self.server_control[k])) for k in self._param_keys
            )
        return OrderedDict((k, v.clone()) for k, v in self.client_controls[cid].items())

    def compute_control_correction(self, client_id: str) -> OrderedDict[str, torch.Tensor]:
        """Return drift correction ``c - c_i`` to add to client ``i``'s local gradient."""
        ci = self.get_client_control(client_id)
        return OrderedDict((k, self.server_control[k] - ci[k]) for k in self._param_keys)

    def _move_state_to(self, device: torch.device) -> None:
        first = next(iter(self._global.values()), None)
        if first is not None and first.device == device:
            return
        self._global = OrderedDict((k, v.to(device)) for k, v in self._global.items())
        self.server_control = OrderedDict((k, v.to(device)) for k, v in self.server_control.items())
        self.client_controls = {
            cid: OrderedDict((k, v.to(device)) for k, v in ctrl.items())
            for cid, ctrl in self.client_controls.items()
        }

    def _validate_client_params(self, cid: str, params: OrderedDict[str, torch.Tensor]) -> None:
        if set(params.keys()) != set(self._global.keys()):
            raise ValueError(f"SCAFFOLD client {cid!r} parameter keys mismatch global model")
        for key, ref in self._global.items():
            tensor = params[key]
            if tuple(tensor.shape) != tuple(ref.shape):
                raise ValueError(
                    f"SCAFFOLD client {cid!r} shape mismatch on '{key}': "
                    f"{tuple(tensor.shape)} vs {tuple(ref.shape)}"
                )
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor.to(torch.float32)).all()):
                raise ValueError(f"SCAFFOLD client {cid!r} update contains non-finite '{key}'")

    def aggregate_fit(
        self,
        server_round: int,
        results: Sequence,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        parsed: List[Tuple[str, OrderedDict[str, torch.Tensor], int, Optional[dict]]] = []
        for idx, entry in enumerate(results):
            explicit_delta_c = None
            if isinstance(entry, (tuple, list)) and len(entry) == 4:
                cid, raw_params, num_examples, explicit_delta_c = entry
                norm_cid, params, num_ex = normalize_update((cid, raw_params, num_examples))
            else:
                norm_cid, params, num_ex = normalize_update(entry)
                if norm_cid == "unknown":
                    norm_cid = f"client_{idx}"
            if num_ex <= 0:
                continue
            self._validate_client_params(norm_cid, params)
            parsed.append((norm_cid, params, num_ex, explicit_delta_c))

        if not parsed:
            return None

        first_tensor = next(
            (t for _, p, _, _ in parsed for t in p.values() if isinstance(t, torch.Tensor)),
            None,
        )
        device = first_tensor.device if first_tensor is not None else next(iter(self._global.values())).device
        self._move_state_to(device)

        n_participating = len(parsed)
        inv_s = 1.0 / float(n_participating)
        total_population = max(n_participating, self.num_clients or n_participating)
        inv_n = 1.0 / float(total_population)
        option2_inv_tau = 1.0 / max(1e-12, float(self.local_epochs) * self.learning_rate)

        sum_delta_y: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, torch.zeros_like(self._global[k], dtype=torch.float32)) for k in self._param_keys
        )
        sum_delta_c: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, torch.zeros_like(self.server_control[k], dtype=torch.float32)) for k in self._param_keys
        )

        for cid, params, _num_ex, explicit_delta_c in parsed:
            if cid not in self.client_controls:
                self.client_controls[cid] = OrderedDict(
                    (k, torch.zeros_like(self.server_control[k])) for k in self._param_keys
                )
            ci = self.client_controls[cid]
            for k in self._param_keys:
                y_i = params[k].to(device=device, dtype=torch.float32)
                delta_y = y_i - self._global[k]
                sum_delta_y[k].add_(delta_y)

                if explicit_delta_c is not None and k in explicit_delta_c:
                    dc = explicit_delta_c[k].to(device=device, dtype=torch.float32)
                    if not bool(torch.isfinite(dc).all()):
                        raise ValueError(f"SCAFFOLD client {cid!r} control update contains non-finite '{k}'")
                else:
                    # Option II: c_i^+ = c_i - c + (x - y_i) / (K * eta_l)
                    dc = -self.server_control[k] - delta_y * option2_inv_tau

                ci[k] = ci[k] + dc
                sum_delta_c[k].add_(dc)

        new_global: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k in self._global:
            if k in sum_delta_y:
                new_global[k] = self._global[k] + sum_delta_y[k] * (self.server_learning_rate * inv_s)
            elif self._global[k].is_floating_point():
                stacked = torch.stack(
                    [p[k].to(device=device, dtype=torch.float32) for _, p, _, _ in parsed], dim=0
                )
                val = stacked.mean(dim=0)
                if "running_var" in k or k.endswith(".var"):
                    val = torch.clamp(val, min=1e-6)
                new_global[k] = val
            else:
                new_global[k] = parsed[-1][1][k].detach().to(device).clone()

        for k in self._param_keys:
            self.server_control[k] = self.server_control[k] + sum_delta_c[k] * inv_n

        self._global = new_global
        return OrderedDict((k, v.clone()) for k, v in new_global.items())

    def evaluate(
        self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("SCAFFOLD eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


SCAFFOLDStrategy = SCAFFOLD
