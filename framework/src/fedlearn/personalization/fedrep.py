"""FedRep representation-learning strategy and client (Collins et al., ICML 2021)."""
from __future__ import annotations

from collections import OrderedDict
import logging
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn

from fedlearn.client.local_trainer import LocalTrainer
from fedlearn.personalization.ditto import _move_inputs
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator, Strategy

log = logging.getLogger(__name__)

_DEFAULT_HEAD_NAMES = frozenset({"head", "fc", "classifier", "linear_head", "cls_head"})


def default_head_key_predicate(key: str) -> bool:
    """Return True if parameter key belongs to a private classifier head."""
    parts = key.split(".")
    scope = parts[:-1] if len(parts) > 1 else parts
    return any(p in _DEFAULT_HEAD_NAMES or p.endswith("_head") for p in scope)


class FedRepStrategy(Strategy):
    """FedRep server strategy filtering out private head keys during aggregation."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        head_key_predicate: Optional[Callable[[str], bool]] = None,
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        head_epochs: int = 5,
        rep_epochs: int = 1,
        learning_rate: float = 0.01,
    ):
        self.initial_parameters = initial_parameters
        self.head_key_predicate = head_key_predicate or default_head_key_predicate
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = (
            clients_per_round if clients_per_round is not None else min_fit_clients
        )
        self.head_epochs = int(head_epochs)
        self.rep_epochs = int(rep_epochs)
        self.learning_rate = float(learning_rate)
        self.aggregator = FedAvgAggregator()

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.initial_parameters

    def aggregate_fit(
        self,
        server_round: int,
        results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None
        filtered = [
            (cid, OrderedDict((k, v) for k, v in p.items() if not self.head_key_predicate(k)), n)
            for cid, p, n in normalize_updates(results)
        ]
        if not any(backbone for _cid, backbone, _n in filtered):
            raise ValueError(
                "FedRepStrategy received no backbone parameters after filtering head keys."
            )
        return self.aggregator.aggregate(filtered)

    def get_client_config(self) -> dict:
        return {
            "head_epochs": str(self.head_epochs),
            "rep_epochs": str(self.rep_epochs),
            "learning_rate": str(self.learning_rate),
        }

    def evaluate(
        self, server_round: int, parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        if self.evaluate_fn is None:
            return None
        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info("FedRep eval round=%d loss=%.4f metrics=%s", server_round, loss, metrics)
        return loss, metrics


class FedRepClient(LocalTrainer):
    """FedRep client alternating frozen-backbone head updates and frozen-head backbone updates."""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        device: str = "cpu",
        criterion: Optional[nn.Module] = None,
        head_key_predicate: Optional[Callable[[str], bool]] = None,
        head_epochs: int = 5,
        rep_epochs: int = 1,
    ):
        super().__init__(model, train_loader, device=device, criterion=criterion)
        self.head_key_predicate = head_key_predicate or default_head_key_predicate
        self.head_epochs = int(head_epochs)
        self.rep_epochs = int(rep_epochs)

    def _run_phase(
        self, epochs: int, lr: float, train_head: bool, orig_grad: dict[str, bool]
    ) -> None:
        if epochs <= 0:
            return
        trainable = []
        for name, param in self.model.named_parameters():
            active = orig_grad[name] and (bool(self.head_key_predicate(name)) == train_head)
            param.requires_grad_(active)
            if active:
                trainable.append(param)
        if not trainable:
            return
        optimizer = torch.optim.SGD(trainable, lr=lr)
        self.model.train()
        for _ in range(epochs):
            for inputs, targets in self.train_loader:
                if self.grpc_client is not None and self.grpc_client.should_stop_training():
                    return
                optimizer.zero_grad()
                logits = self.model(_move_inputs(inputs, self.device))
                loss = self.criterion(logits, targets.to(self.device))
                loss.backward()
                optimizer.step()

    def fit(
        self,
        parameters: Optional[OrderedDict[str, torch.Tensor]],
        config: dict,
    ) -> Tuple[OrderedDict[str, torch.Tensor], int]:
        if parameters is not None:
            backbone_in = OrderedDict(
                (k, v) for k, v in parameters.items() if not self.head_key_predicate(k)
            )
            self.model.load_state_dict(backbone_in, strict=False)

        lr = float(config.get("learning_rate", 0.01))
        head_lr = float(config.get("head_learning_rate", lr))
        head_epochs = int(config.get("head_epochs", self.head_epochs))
        rep_epochs = int(config.get("rep_epochs", config.get("local_epochs", self.rep_epochs)))

        orig_grad = {name: p.requires_grad for name, p in self.model.named_parameters()}
        try:
            self._run_phase(head_epochs, head_lr, train_head=True, orig_grad=orig_grad)
            self._run_phase(rep_epochs, lr, train_head=False, orig_grad=orig_grad)
        finally:
            for name, param in self.model.named_parameters():
                param.requires_grad_(orig_grad[name])

        backbone_out = OrderedDict(
            (k, v.detach().cpu().clone())
            for k, v in self.model.state_dict().items()
            if not self.head_key_predicate(k)
        )
        return backbone_out, len(self.train_loader.dataset)
