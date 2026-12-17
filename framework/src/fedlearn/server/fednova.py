"""FedNova: Normalized Averaging for Heterogeneous Federated Optimization (Wang et al., NeurIPS 2020)."""
from __future__ import annotations

import logging
import math
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from fedlearn.server._update_normalize import normalize_update
from fedlearn.server.strategy import Strategy

log = logging.getLogger(__name__)


class FedNova(Strategy):
    """Normalized federated averaging eliminating objective inconsistency from heterogeneous local steps.

    Given client updates ``(w_i, n_i, tau_i)`` starting from ``w_t``, computes dataset
    weights ``p_i = n_i / sum_j n_j``, normalization factors ``a_i`` (``tau_i`` for plain SGD,
    or the momentum-adjusted sum for ``0 < momentum < 1``), effective step budget
    ``tau_eff = sum_i p_i * a_i``, and updates::

        w_{t+1} = w_t + eta_g * tau_eff * sum_i (p_i / a_i) * (w_i - w_t)
    """

    MAX_SAMPLES = 100_000

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        server_learning_rate: float = 1.0,
        learning_rate: float = 0.01,
        local_epochs: int = 1,
        default_tau: float = 1.0,
        momentum: float = 0.0,
        weighted: bool = True,
    ):
        if not initial_parameters:
            raise ValueError("FedNova requires non-empty initial_parameters")
        if min_fit_clients < 1:
            raise ValueError(f"min_fit_clients must be >= 1, got {min_fit_clients}")
        if not math.isfinite(server_learning_rate) or server_learning_rate <= 0.0:
            raise ValueError(f"server_learning_rate must be finite and > 0, got {server_learning_rate}")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0, got {learning_rate}")
        if int(local_epochs) < 1:
            raise ValueError(f"local_epochs must be >= 1, got {local_epochs}")
        if not math.isfinite(default_tau) or default_tau <= 0.0:
            raise ValueError(f"default_tau must be finite and > 0, got {default_tau}")
        if not math.isfinite(momentum) or not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0.0, 1.0), got {momentum}")

        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = int(min_fit_clients)
        self.clients_per_round = (
            int(clients_per_round) if clients_per_round is not None else self.min_fit_clients
        )
        self.server_learning_rate = float(server_learning_rate)
        self.learning_rate = float(learning_rate)
        self.local_epochs = int(local_epochs)
        self.default_tau = float(default_tau)
        self.momentum = float(momentum)
        self.weighted = bool(weighted)

        self._global: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, v.detach().clone().to(torch.float32) if v.is_floating_point() else v.detach().clone())
            for k, v in initial_parameters.items()
        )
        self._client_taus: Dict[str, float] = {}
        self.last_tau_eff: Optional[float] = None
        self.last_round_stats: Dict[str, object] = {}

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def get_client_config(self) -> dict:
        return {
            "learning_rate": str(self.learning_rate),
            "local_epochs": str(self.local_epochs),
            "proximal_mu": "0.0",
        }

    def record_client_steps(self, client_id: str, tau_i: float) -> None:
        """Register the local SGD step count ``tau_i`` for ``client_id``."""
        tau_val = float(tau_i)
        if not math.isfinite(tau_val) or tau_val <= 0.0:
            raise ValueError(f"tau_i must be finite and > 0, got {tau_i}")
        self._client_taus[str(client_id)] = tau_val

    def normalization_factor(self, tau_i: float) -> float:
        """Compute client normalization factor ``a_i`` for ``tau_i`` local steps."""
        tau = float(tau_i)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"tau_i must be finite and > 0, got {tau_i}")
        rho = self.momentum
        if rho == 0.0:
            return tau
        return float((tau - rho * (1.0 - (rho ** tau)) / (1.0 - rho)) / (1.0 - rho))

    def _parse_entry(
        self, entry
    ) -> Tuple[str, OrderedDict[str, torch.Tensor], int, float]:
        if isinstance(entry, dict):
            cid = str(entry.get("client_id", "unknown"))
            raw_params = entry.get("parameters", entry.get("params"))
            num_examples = int(entry["num_examples"])
            raw_tau = entry.get("tau_i", entry.get("tau", entry.get("local_steps")))
            norm_cid, params, num_ex = normalize_update((cid, raw_params, num_examples))
            tau_val = float(raw_tau) if raw_tau is not None else self._client_taus.get(norm_cid, self.default_tau)
            return norm_cid, params, num_ex, tau_val
        if isinstance(entry, (tuple, list)) and len(entry) == 4:
            cid, raw_params, num_examples, tau_i = entry
            norm_cid, params, num_ex = normalize_update((cid, raw_params, num_examples))
            return norm_cid, params, num_ex, float(tau_i)
        norm_cid, params, num_ex = normalize_update(entry)
        tau_val = self._client_taus.get(norm_cid, self.default_tau)
        return norm_cid, params, num_ex, tau_val

    def _validate_client_params(self, cid: str, params: OrderedDict[str, torch.Tensor]) -> None:
        if set(params.keys()) != set(self._global.keys()):
            raise ValueError(f"FedNova client {cid!r} parameter keys mismatch global model")
        for key, ref in self._global.items():
            tensor = params[key]
            if tuple(tensor.shape) != tuple(ref.shape):
                raise ValueError(
                    f"FedNova client {cid!r} shape mismatch on '{key}': "
                    f"{tuple(tensor.shape)} vs {tuple(ref.shape)}"
                )
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor.to(torch.float32)).all()):
                raise ValueError(f"FedNova client {cid!r} update contains non-finite '{key}'")

    def aggregate_fit(
        self,
        server_round: int,
        results: Sequence,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None

        parsed: List[Tuple[str, OrderedDict[str, torch.Tensor], int, float]] = []
        for idx, entry in enumerate(results):
            cid, params, num_ex, tau_i = self._parse_entry(entry)
            if cid == "unknown":
                cid = f"client_{idx}"
            if num_ex <= 0:
                continue
            num_ex = min(int(num_ex), self.MAX_SAMPLES)
            self._validate_client_params(cid, params)
            a_i = self.normalization_factor(tau_i)
            parsed.append((cid, params, num_ex, a_i))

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

        if self.weighted:
            total_examples = sum(n for _, _, n, _ in parsed)
            p_weights = [n / float(total_examples) for _, _, n, _ in parsed]
        else:
            inv_n = 1.0 / float(len(parsed))
            p_weights = [inv_n for _ in parsed]

        tau_eff = sum(p_i * a_i for p_i, (_, _, _, a_i) in zip(p_weights, parsed))
        self.last_tau_eff = float(tau_eff)

        new_global: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, old in self._global.items():
            if not old.is_floating_point():
                new_global[key] = parsed[-1][1][key].detach().to(device).clone()
                continue
            norm_delta = torch.zeros_like(old, dtype=torch.float32, device=device)
            for p_i, (_cid, params, _n, a_i) in zip(p_weights, parsed):
                delta = params[key].to(device=device, dtype=torch.float32) - old
                norm_delta.add_(delta, alpha=p_i / a_i)
            updated = old + norm_delta * (self.server_learning_rate * tau_eff)
            if "running_var" in key or key.endswith(".var"):
                updated = torch.clamp(updated, min=1e-6)
            new_global[key] = updated

        self._global = new_global
        self.last_round_stats = {
            "round": int(server_round),
            "tau_eff": self.last_tau_eff,
            "num_clients": len(parsed),
            "client_a": {cid: a_i for cid, _, _, a_i in parsed},
        }
        return OrderedDict((k, v.clone()) for k, v in new_global.items())

    def evaluate(
        self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedNova eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


FedNovaStrategy = FedNova
