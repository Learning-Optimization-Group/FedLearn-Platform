"""Ditto personalization strategy and client (Li et al., ICML 2021)."""
from __future__ import annotations

from collections import OrderedDict
import logging
from typing import Callable, Iterable, Optional, Tuple

import torch
import torch.nn as nn

from fedlearn.client.local_trainer import LocalTrainer
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator, Strategy

log = logging.getLogger(__name__)


def _clone_state(state: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().clone()) for k, v in state.items())


def _move_inputs(inputs, device: str):
    if isinstance(inputs, dict):
        return {k: v.to(device) for k, v in inputs.items()}
    return inputs.to(device)


class PersonalizedStrategy(Strategy):
    """Base strategy extending :class:`Strategy` with per-client parameter lookup."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
    ):
        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = (
            clients_per_round if clients_per_round is not None else min_fit_clients
        )
        self.aggregator = FedAvgAggregator()
        self._global = _clone_state(initial_parameters)

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None
        copied = [(cid, OrderedDict(p), n) for cid, p, n in normalize_updates(results)]
        self._global = self.aggregator.aggregate(copied)
        return _clone_state(self._global)

    def evaluate(
        self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info(
            "%s eval round=%d loss=%.4f metrics=%s",
            type(self).__name__, server_round, loss, metrics,
        )
        return loss, metrics

    def get_client_parameters(
        self, client_id: str
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        del client_id
        return None if self._global is None else _clone_state(self._global)

    @staticmethod
    def _weighted_state(
        valid: list[Tuple[str, OrderedDict[str, torch.Tensor], int]],
        weights: torch.Tensor,
        keys: Iterable[str],
        ref_params: OrderedDict[str, torch.Tensor],
    ) -> OrderedDict[str, torch.Tensor]:
        agg: OrderedDict[str, torch.Tensor] = OrderedDict()
        for k in keys:
            t_ref = ref_params[k]
            if not t_ref.is_floating_point():
                agg[k] = t_ref.detach().clone()
                continue
            dev = t_ref.device
            acc = torch.zeros_like(t_ref, dtype=torch.float32, device=dev)
            for j, (_cid_j, params_j, _n_j) in enumerate(valid):
                t_j = params_j[k].detach().to(device=dev, dtype=torch.float32)
                acc.add_(t_j, alpha=float(weights[j]))
            agg[k] = acc
        return agg


class DittoStrategy(PersonalizedStrategy):
    """FedAvg coordinator with Ditto client config plumbing."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        lam: float = 0.1,
        learning_rate: float = 0.01,
        local_epochs: int = 1,
    ):
        super().__init__(initial_parameters, evaluate_fn, min_fit_clients, clients_per_round)
        if lam < 0.0:
            raise ValueError(f"Ditto lam must be non-negative, got {lam}")
        self.lam = float(lam)
        self.learning_rate = float(learning_rate)
        self.local_epochs = int(local_epochs)

    def get_client_config(self) -> dict:
        return {
            "ditto_lambda": str(self.lam),
            "learning_rate": str(self.learning_rate),
            "local_epochs": str(self.local_epochs),
        }


class DittoClient(LocalTrainer):
    """Ditto client maintaining persistent ``self.personalized_state`` across rounds."""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        device: str = "cpu",
        criterion: Optional[nn.Module] = None,
        lam: float = 0.1,
        personalized_epochs: Optional[int] = None,
    ):
        super().__init__(model, train_loader, device=device, criterion=criterion)
        if lam < 0.0:
            raise ValueError(f"Ditto lam must be non-negative, got {lam}")
        self.lam = float(lam)
        self.personalized_epochs = personalized_epochs
        self.personalized_state: Optional[OrderedDict[str, torch.Tensor]] = None

    def fit(
        self,
        parameters: Optional[OrderedDict[str, torch.Tensor]],
        config: dict,
    ) -> Tuple[OrderedDict[str, torch.Tensor], int]:
        if parameters is not None:
            self.model.load_state_dict(parameters)

        w_anchor = OrderedDict(
            (name, p.detach().clone()) for name, p in self.model.named_parameters()
        )
        if self.personalized_state is None:
            self.personalized_state = OrderedDict(
                (k, v.detach().cpu().clone()) for k, v in self.model.state_dict().items()
            )

        global_params, num_examples = super().fit(None, {**config, "proximal_mu": 0.0})
        if self.grpc_client is not None and self.grpc_client.should_stop_training():
            return global_params, num_examples

        lr = float(config.get("personalized_learning_rate", config.get("learning_rate", 0.01)))
        lam = float(config.get("ditto_lambda", config.get("lam", self.lam)))
        if lam < 0.0:
            raise ValueError(f"Ditto lam must be non-negative, got {lam}")
        local_epochs = int(config.get("local_epochs", 1))
        p_epochs = int(
            config.get(
                "personalized_epochs",
                self.personalized_epochs if self.personalized_epochs is not None else local_epochs,
            )
        )

        self.model.load_state_dict(self.personalized_state)
        aligned_anchor = {
            name: w_anchor[name].to(device=param.device, dtype=param.dtype)
            for name, param in self.model.named_parameters()
            if name in w_anchor
        }
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        self.model.train()
        for _ in range(p_epochs):
            for inputs, targets in self.train_loader:
                if self.grpc_client is not None and self.grpc_client.should_stop_training():
                    return global_params, num_examples
                optimizer.zero_grad()
                logits = self.model(_move_inputs(inputs, self.device))
                loss = self.criterion(logits, targets.to(self.device))
                loss.backward()
                if lam > 0.0:
                    grads, p_det, w0s = [], [], []
                    for name, param in self.model.named_parameters():
                        if param.grad is not None and name in aligned_anchor:
                            anchor_t = aligned_anchor[name]
                            if anchor_t.device != param.device or anchor_t.dtype != param.dtype:
                                anchor_t = anchor_t.to(device=param.device, dtype=param.dtype)
                                aligned_anchor[name] = anchor_t
                            grads.append(param.grad)
                            p_det.append(param.detach())
                            w0s.append(anchor_t)
                    if grads:
                        if len({t.device for t in grads}) == 1:
                            diffs = torch._foreach_sub(p_det, w0s)
                            torch._foreach_add_(grads, diffs, alpha=lam)
                        else:
                            for g, pd, w0 in zip(grads, p_det, w0s):
                                g.add_(pd - w0, alpha=lam)
                optimizer.step()

        self.personalized_state = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in self.model.state_dict().items()
        )
        return global_params, num_examples
