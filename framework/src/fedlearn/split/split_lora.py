"""SplitLoRA (Lin et al., 2024) with FFA-LoRA parity and exact cut-layer leaf chaining."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Callable, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator
from fedlearn.split.split_fed import SplitFedClient, SplitFedCoordinator, _clone_state


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 4, lora_alpha: float = 1.0) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.r, self.scaling = int(r), float(lora_alpha) / int(r)
        kw = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, **kw))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, **kw))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


def _apply_lora_freeze(model: nn.Module, *, freeze_a: bool, freeze_base: bool) -> None:
    has_lora = any("lora_" in name for name, _ in model.named_parameters())
    for name, param in model.named_parameters():
        if freeze_a and "lora_A" in name:
            param.requires_grad = False
        elif freeze_base and has_lora and "lora_" not in name:
            param.requires_grad = False


def _select_lora_state(
    model: nn.Module, *, freeze_a: bool = False, include_frozen_a: bool = False
) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, param.detach().clone())
        for name, param in model.named_parameters()
        if "lora_B" in name or ("lora_A" in name and (not freeze_a or include_frozen_a))
    )


class SplitLoRAClient(SplitFedClient):
    """Client-side SplitLoRA module with optional FFA-LoRA frozen lora_A parity."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        client_id: str = "client-0",
        *,
        freeze_a: bool = False,
        freeze_base: bool = True,
    ) -> None:
        self.freeze_a = bool(freeze_a)
        _apply_lora_freeze(model, freeze_a=self.freeze_a, freeze_base=bool(freeze_base))
        super().__init__(model=model, optimizer=optimizer, client_id=client_id)

    def lora_state_dict(self, *, include_frozen_a: bool = False) -> OrderedDict[str, torch.Tensor]:
        """Return trainable LoRA parameters (excludes frozen lora_A when freeze_a=True)."""
        return _select_lora_state(
            self.model, freeze_a=self.freeze_a, include_frozen_a=include_frozen_a
        )

    def load_lora_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load LoRA adapter tensors in-place without disturbing frozen base weights."""
        named = dict(self.model.named_parameters())
        with torch.no_grad():
            for key, tensor in state.items():
                if key not in named:
                    raise KeyError(f"Unknown LoRA parameter key: {key!r}")
                named[key].copy_(tensor.to(device=named[key].device, dtype=named[key].dtype))


class SplitLoRAServer(SplitFedCoordinator):
    """Server-side SplitLoRA coordinator supporting SFLV1 and SFLV2."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        mode: str = "sflv1",
        *,
        freeze_a: bool = False,
        freeze_base: bool = False,
        optimizer_fn: Optional[Callable[[nn.Module], torch.optim.Optimizer]] = None,
        server_optimizer: Optional[torch.optim.Optimizer] = None,
        aggregator: Optional[FedAvgAggregator] = None,
    ) -> None:
        self.freeze_a = bool(freeze_a)
        _apply_lora_freeze(model, freeze_a=self.freeze_a, freeze_base=bool(freeze_base))
        self._frozen_server_a = OrderedDict(
            (k, v.detach().clone()) for k, v in model.named_parameters()
            if self.freeze_a and "lora_A" in k
        )
        super().__init__(
            model, loss_fn, mode=mode, optimizer_fn=optimizer_fn,
            server_optimizer=server_optimizer, aggregator=aggregator,
        )
        self.model = self.server_model

    def lora_state_dict(self, *, include_frozen_a: bool = False) -> OrderedDict[str, torch.Tensor]:
        """Return server LoRA adapter parameters."""
        return _select_lora_state(
            self.server_model, freeze_a=self.freeze_a, include_frozen_a=include_frozen_a
        )

    def aggregate_client_loras(
        self, client_loras: Sequence[tuple], *, aggregate_server: bool = True
    ) -> OrderedDict[str, torch.Tensor]:
        """Aggregate client LoRA adapters and (in SFLV1) parallel server branches."""
        norm = normalize_updates(list(client_loras))
        filtered = []
        for cid, params, n in norm:
            kept = OrderedDict(
                (k, v) for k, v in params.items() if not (self.freeze_a and "lora_A" in k)
            )
            if not kept:
                raise ValueError(f"Client {cid} LoRA update has no aggregatable keys.")
            filtered.append((cid, kept, n))
        global_client = self.aggregate_clients(filtered)
        if aggregate_server and self.mode == "sflv1" and self._branches:
            weights = {str(cid): int(n) for cid, _, n in norm if cid is not None}
            self.aggregate_server_branches(weights)
            named = dict(self.server_model.named_parameters())
            with torch.no_grad():
                for k, v in self._frozen_server_a.items():
                    named[k].copy_(v.to(device=named[k].device, dtype=named[k].dtype))
        return _clone_state(global_client)
