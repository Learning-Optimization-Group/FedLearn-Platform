"""EF21, EF21-PP (partial participation), and EF21-SGDM error feedback."""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from fedlearn.compression.topk_qsgd import CompressedPayload, Compressor, TensorOrStateDict


def _zeros_like_delta(delta: TensorOrStateDict) -> TensorOrStateDict:
    if isinstance(delta, torch.Tensor):
        return torch.zeros_like(delta, dtype=torch.float32)
    return OrderedDict((k, torch.zeros_like(v, dtype=torch.float32)) for k, v in delta.items())


def _clone_float(delta: TensorOrStateDict) -> TensorOrStateDict:
    if isinstance(delta, torch.Tensor):
        if not torch.isfinite(delta).all():
            raise ValueError("update tensor contains non-finite values (NaN/Inf)")
        return delta.detach().to(dtype=torch.float32)
    if not delta:
        raise ValueError("update state dict must not be empty")
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in delta.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"update key {k!r} contains non-finite values (NaN/Inf)")
        out[k] = v.detach().to(dtype=torch.float32)
    return out


class EF21ClientState:
    """Client-side EF21 / EF21-PP / EF21-SGDM tracker and compressor."""

    def __init__(self, compressor: Compressor, momentum_eta: float = 1.0) -> None:
        if not math.isfinite(momentum_eta) or not (0.0 < momentum_eta <= 1.0):
            raise ValueError(f"momentum_eta must be in (0, 1], got {momentum_eta!r}")
        self.compressor = compressor
        self.momentum_eta = float(momentum_eta)
        self.g: Optional[TensorOrStateDict] = None
        self.v: Optional[TensorOrStateDict] = None

    def reset(self) -> None:
        """Clear client momentum and error-feedback tracker state."""
        self.g = None
        self.v = None

    def step(
        self,
        update: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        """Apply momentum, compress innovation (v - g), and update g += c."""
        u = _clone_float(update)
        if self.g is None:
            self.g = _zeros_like_delta(u)
            self.v = _zeros_like_delta(u)
        elif isinstance(u, torch.Tensor) != isinstance(self.g, torch.Tensor):
            raise TypeError("update container type changed relative to existing EF21ClientState")
        elif isinstance(u, torch.Tensor):
            if tuple(u.shape) != tuple(self.g.shape):
                raise ValueError(
                    f"update tensor shape {tuple(u.shape)} does not match EF21 state {tuple(self.g.shape)}"
                )
        else:
            if set(u.keys()) != set(self.g.keys()):
                raise ValueError("update state dict keys do not match existing EF21ClientState")
            for k, val in u.items():
                if tuple(val.shape) != tuple(self.g[k].shape):
                    raise ValueError(
                        f"update key {k!r} shape {tuple(val.shape)} != {tuple(self.g[k].shape)}"
                    )
        eta = self.momentum_eta
        if isinstance(u, torch.Tensor):
            self.v = u if eta == 1.0 else (1.0 - eta) * self.v + eta * u
            diff: TensorOrStateDict = self.v - self.g
        else:
            v_dict = self.v
            g_dict = self.g
            diff = OrderedDict()
            for k, val in u.items():
                v_dict[k] = val if eta == 1.0 else (1.0 - eta) * v_dict[k] + eta * val
                diff[k] = v_dict[k] - g_dict[k]

        payload = self.compressor.compress(diff, seed=seed)
        c = self.compressor.decompress(payload)
        if isinstance(self.g, torch.Tensor):
            self.g = self.g + c.to(self.g.device)
        else:
            for k, val in c.items():
                self.g[k] = self.g[k] + val.to(self.g[k].device)
        return payload

    def compress(
        self,
        update: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        """Alias for :meth:`step`."""
        return self.step(update, seed=seed)


class EF21ServerState:
    """Server-side O(d) EF21 / EF21-PP aggregate tracker and SGD stepper."""

    def __init__(self, num_clients: int, compressor: Compressor) -> None:
        if num_clients < 1:
            raise ValueError(f"num_clients must be >= 1, got {num_clients!r}")
        self.num_clients = int(num_clients)
        self.compressor = compressor
        self.g: Optional[TensorOrStateDict] = None

    def reset(self) -> None:
        """Clear server aggregate tracker state."""
        self.g = None

    def step(
        self,
        params: TensorOrStateDict,
        payloads: Union[Sequence[CompressedPayload], Mapping[Any, CompressedPayload]],
        lr: float = 1.0,
    ) -> TensorOrStateDict:
        """Update O(d) tracker g += (1/N) * sum(c_i) and return x - lr * g."""
        if not math.isfinite(lr):
            raise ValueError(f"lr must be finite, got {lr!r}")
        base = _clone_float(params)
        if self.g is None:
            self.g = _zeros_like_delta(base)
        elif isinstance(base, torch.Tensor) != isinstance(self.g, torch.Tensor):
            raise TypeError("params container type changed relative to existing EF21ServerState")
        elif isinstance(base, torch.Tensor):
            if tuple(base.shape) != tuple(self.g.shape):
                raise ValueError(
                    f"params tensor shape {tuple(base.shape)} != EF21 state {tuple(self.g.shape)}"
                )
        else:
            if set(base.keys()) != set(self.g.keys()):
                raise ValueError("params state dict keys do not match existing EF21ServerState")
            for k, val in base.items():
                if tuple(val.shape) != tuple(self.g[k].shape):
                    raise ValueError(
                        f"params key {k!r} shape {tuple(val.shape)} != {tuple(self.g[k].shape)}"
                    )

        items = list(payloads.values()) if isinstance(payloads, Mapping) else list(payloads)
        inv_n = 1.0 / float(self.num_clients)
        if isinstance(base, torch.Tensor):
            if items:
                acc = torch.zeros_like(base)
                for p in items:
                    c = self.compressor.decompress(p)
                    if not isinstance(c, torch.Tensor):
                        raise TypeError("Expected tensor payload to match tensor params")
                    if tuple(c.shape) != tuple(base.shape):
                        raise ValueError(
                            f"Payload tensor shape {tuple(c.shape)} != server params {tuple(base.shape)}"
                        )
                    acc = acc + c.detach().float().to(base.device)
                self.g = self.g + acc * inv_n
            return base - float(lr) * self.g

        if items:
            acc_dict: OrderedDict[str, torch.Tensor] = OrderedDict(
                (k, torch.zeros_like(v)) for k, v in self.g.items()
            )
            for p in items:
                c = self.compressor.decompress(p)
                if not isinstance(c, Mapping):
                    raise TypeError("Expected state-dict payload to match state-dict params")
                if set(c.keys()) != set(acc_dict.keys()):
                    raise KeyError("Payload keys do not match server params")
                for k, val in c.items():
                    if tuple(val.shape) != tuple(acc_dict[k].shape):
                        raise ValueError(
                            f"Payload key {k!r} shape {tuple(val.shape)} != {tuple(acc_dict[k].shape)}"
                        )
                    acc_dict[k] = acc_dict[k] + val.detach().float().to(self.g[k].device)
            for k, val in acc_dict.items():
                self.g[k] = self.g[k] + val * inv_n

        step_lr = float(lr)
        return OrderedDict(
            (k, val - step_lr * self.g[k].to(val.device)) for k, val in base.items()
        )
