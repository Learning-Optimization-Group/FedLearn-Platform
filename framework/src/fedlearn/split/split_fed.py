"""SplitFed (SFLV1 and SFLV2) cut-layer orchestration for split neural modules."""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator


def _clone_state(state: Mapping[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().clone()) for k, v in state.items())


class SplitFedClient:
    """Client-side bottom model wrapper supporting cut-layer autograd chaining."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        client_id: str = "client-0",
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.client_id = str(client_id)
        self._pending_cut: Optional[torch.Tensor] = None

    def forward_cut(self, x: torch.Tensor) -> torch.Tensor:
        """Compute cut activation and return a detached contiguous leaf tensor for the server."""
        cut = self.model(x)
        self._pending_cut = cut
        return cut.detach().clone().contiguous().requires_grad_(True)

    def backward_cut(self, cut_grad: torch.Tensor, *, step: bool = True) -> None:
        """Backpropagate cut-layer gradients through the bottom model."""
        if self._pending_cut is None:
            raise RuntimeError("No pending forward cut activation to backpropagate.")
        cut, self._pending_cut = self._pending_cut, None
        if self.optimizer is not None and step:
            self.optimizer.zero_grad()
        cut.backward(cut_grad.to(device=cut.device, dtype=cut.dtype))
        if self.optimizer is not None and step:
            self.optimizer.step()

    def state_dict(self) -> OrderedDict[str, torch.Tensor]:
        return _clone_state(self.model.state_dict())

    def load_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        self.model.load_state_dict(OrderedDict((k, v) for k, v in state.items()))


class SplitFedCoordinator:
    """Server-side SplitFed coordinator for SFLV1 (parallel branches) and SFLV2 (shared trunk)."""

    def __init__(
        self,
        server_model: nn.Module,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        mode: str = "sflv1",
        optimizer_fn: Optional[Callable[[nn.Module], torch.optim.Optimizer]] = None,
        server_optimizer: Optional[torch.optim.Optimizer] = None,
        aggregator: Optional[FedAvgAggregator] = None,
    ) -> None:
        mode_norm = str(mode).lower()
        if mode_norm not in ("sflv1", "sflv2"):
            raise ValueError(f"mode must be 'sflv1' or 'sflv2', got {mode!r}")
        if mode_norm == "sflv1" and server_optimizer is not None:
            raise ValueError("SFLV1 uses per-client branches; pass optimizer_fn instead.")
        self.server_model, self.loss_fn, self.mode = server_model, loss_fn, mode_norm
        self._optimizer_fn = optimizer_fn
        self._server_optimizer = (
            server_optimizer if server_optimizer is not None
            else (optimizer_fn(server_model) if mode_norm == "sflv2" and optimizer_fn else None)
        )
        self.aggregator = aggregator if aggregator is not None else FedAvgAggregator()
        self._branches: Dict[str, nn.Module] = {}
        self._branch_optimizers: Dict[str, Optional[torch.optim.Optimizer]] = {}
        self._branch_examples: Dict[str, int] = {}

    def _branch_and_opt(self, client_id: str) -> Tuple[nn.Module, Optional[torch.optim.Optimizer]]:
        if self.mode == "sflv2":
            return self.server_model, self._server_optimizer
        cid = str(client_id)
        if cid not in self._branches:
            branch = copy.deepcopy(self.server_model)
            self._branches[cid] = branch
            self._branch_optimizers[cid] = (
                self._optimizer_fn(branch) if self._optimizer_fn else None
            )
            self._branch_examples[cid] = 0
        return self._branches[cid], self._branch_optimizers[cid]

    def forward_backward(
        self,
        cut_activation: torch.Tensor,
        targets: torch.Tensor,
        client_id: str = "client-0",
        *,
        step: bool = True,
    ) -> Tuple[torch.Tensor, float]:
        """Run server forward, loss, and backward on a cut leaf, returning (cut_grad, loss)."""
        branch, opt = self._branch_and_opt(client_id)
        cut_leaf = (
            cut_activation if (cut_activation.is_leaf and cut_activation.requires_grad)
            else cut_activation.detach().clone().contiguous().requires_grad_(True)
        )
        if cut_leaf.grad is not None:
            cut_leaf.grad.zero_()
        if opt is not None and step:
            opt.zero_grad()
        loss_tensor = self.loss_fn(branch(cut_leaf), targets)
        loss_tensor.backward()
        if cut_leaf.grad is None:
            raise RuntimeError("Cut activation received no gradient during server backward.")
        cut_grad = cut_leaf.grad.detach().clone().contiguous()
        if opt is not None and step:
            opt.step()
        if self.mode == "sflv1":
            n = int(targets.shape[0]) if hasattr(targets, "shape") and targets.ndim > 0 else 1
            self._branch_examples[str(client_id)] += max(1, n)
        return cut_grad, float(loss_tensor.detach().item())

    def train_step(
        self,
        client: SplitFedClient,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        *,
        step: bool = True,
    ) -> float:
        """Execute one end-to-end client->server->client cut-layer training step."""
        cut_act = client.forward_cut(inputs)
        cut_grad, loss = self.forward_backward(cut_act, targets, client.client_id, step=step)
        client.backward_cut(cut_grad, step=step)
        return loss

    def aggregate_clients(self, client_updates: Sequence[tuple]) -> OrderedDict[str, torch.Tensor]:
        """Weighted-average client state dicts using cloned buffers."""
        cloned = [(c, _clone_state(p), n) for c, p, n in normalize_updates(list(client_updates))]
        return self.aggregator.aggregate(cloned)

    def aggregate_server_branches(
        self, client_weights: Optional[Mapping[str, int]] = None
    ) -> OrderedDict[str, torch.Tensor]:
        """Aggregate SFLV1 parallel server branches into server_model; no-op in SFLV2."""
        if self.mode == "sflv2" or not self._branches:
            return _clone_state(self.server_model.state_dict())
        weights = client_weights or {}
        updates = [
            (
                cid,
                _clone_state(br.state_dict()),
                int(weights.get(cid, self._branch_examples.get(cid, 1))),
            )
            for cid, br in self._branches.items()
        ]
        self.server_model.load_state_dict(self.aggregator.aggregate(updates))
        self._branches.clear()
        self._branch_optimizers.clear()
        self._branch_examples.clear()
        return _clone_state(self.server_model.state_dict())

    def aggregate_round(
        self,
        client_updates: Sequence[tuple],
        *,
        sync_clients: Optional[Sequence[SplitFedClient]] = None,
    ) -> Tuple[OrderedDict[str, torch.Tensor], OrderedDict[str, torch.Tensor]]:
        """Aggregate round parameters for clients (always) and server branches (SFLV1)."""
        norm = normalize_updates(list(client_updates))
        global_client = self.aggregate_clients(norm)
        weights = {str(c): int(n) for c, _, n in norm if c is not None}
        global_server = self.aggregate_server_branches(weights)
        if sync_clients is not None:
            for client in sync_clients:
                client.load_state_dict(global_client)
        return global_client, global_server

    def server_state_dict(self) -> OrderedDict[str, torch.Tensor]:
        return _clone_state(self.server_model.state_dict())

    def load_server_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        self.server_model.load_state_dict(OrderedDict((k, v) for k, v in state.items()))
