"""Sparsification and stochastic quantization wire compressors."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple, Union, runtime_checkable

import torch

TensorOrStateDict = Union[torch.Tensor, Mapping[str, torch.Tensor]]

_BIT_WEIGHTS = (1, 2, 4, 8, 16, 32, 64, 128)


@dataclass
class CompressedPayload:
    """Wire-ready compressed representation of a model delta."""

    codec: str
    shapes: OrderedDict[str, Tuple[int, ...]]
    tensors: Dict[str, torch.Tensor]
    metadata: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Compressor(Protocol):
    """Protocol implemented by all parameter/update compressors."""

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        """Compress a tensor or state-dict delta into a compact payload."""

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        """Reconstruct a float32 tensor or OrderedDict state dict from a payload."""


def _flatten_delta(
    delta: TensorOrStateDict,
) -> Tuple[torch.Tensor, OrderedDict[str, Tuple[int, ...]], bool]:
    if isinstance(delta, torch.Tensor):
        if not torch.isfinite(delta).all():
            raise ValueError("delta tensor contains non-finite values (NaN/Inf)")
        flat = delta.detach().reshape(-1).to(dtype=torch.float32)
        return flat, OrderedDict([("__tensor__", tuple(delta.shape))]), True
    if isinstance(delta, Mapping):
        if not delta:
            raise ValueError("delta state dict must not be empty")
        shapes: OrderedDict[str, Tuple[int, ...]] = OrderedDict()
        parts: List[torch.Tensor] = []
        for name, tensor in delta.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"delta key {name!r} contains non-finite values (NaN/Inf)")
            shapes[name] = tuple(tensor.shape)
            parts.append(tensor.detach().reshape(-1).to(dtype=torch.float32))
        flat = torch.cat(parts) if len(parts) > 1 else parts[0]
        return flat, shapes, False
    raise TypeError(f"Expected torch.Tensor or Mapping, got {type(delta).__name__}")


def _unflatten_delta(
    flat: torch.Tensor,
    shapes: Mapping[str, Tuple[int, ...]],
    single_tensor: bool,
) -> TensorOrStateDict:
    if single_tensor:
        return flat.reshape(next(iter(shapes.values())))
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    offset = 0
    for name, shape in shapes.items():
        numel = math.prod(shape) if shape else 1
        out[name] = flat[offset : offset + numel].reshape(shape)
        offset += numel
    return out


def _make_generator(seed: Optional[int]) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    if seed is None:
        gen.seed()
    else:
        gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return gen


def _sample_randk_indices(
    d: int, k: int, seed: int, device: torch.device
) -> torch.Tensor:
    if k <= 0 or d <= 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    if k >= d:
        return torch.arange(d, dtype=torch.int64, device=device)
    gen = _make_generator(seed)
    return torch.randperm(d, generator=gen, dtype=torch.int64)[:k].to(device)


def _pack_bits(bits: torch.Tensor) -> torch.Tensor:
    length = bits.numel()
    if length == 0:
        return torch.empty(0, dtype=torch.uint8, device=bits.device)
    pad = (-length) % 8
    if pad:
        bits = torch.cat([bits, torch.zeros(pad, dtype=torch.bool, device=bits.device)])
    weights = torch.tensor(_BIT_WEIGHTS, dtype=torch.uint8, device=bits.device)
    return (bits.reshape(-1, 8).to(torch.uint8) * weights).sum(dim=1).to(torch.uint8)


def _unpack_bits(packed: torch.Tensor, length: int) -> torch.Tensor:
    if length == 0:
        return torch.empty(0, dtype=torch.bool, device=packed.device)
    weights = torch.tensor(_BIT_WEIGHTS, dtype=torch.uint8, device=packed.device)
    return ((packed.unsqueeze(1) & weights) != 0).reshape(-1)[:length]


class TopKCompressor:
    """Top-k magnitude sparsification transmitting (indices, values)."""

    def __init__(self, k_ratio: float = 0.01, fp16_values: bool = False) -> None:
        if not math.isfinite(k_ratio) or not (0.0 < k_ratio <= 1.0):
            raise ValueError(f"k_ratio must be in (0, 1], got {k_ratio!r}")
        self.k_ratio = float(k_ratio)
        self.fp16_values = bool(fp16_values)

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        del seed
        flat, shapes, single = _flatten_delta(delta)
        d = flat.numel()
        k = 0 if d == 0 else max(1, min(d, int(math.ceil(d * self.k_ratio))))
        if k > 0:
            _, idx = torch.topk(flat.abs(), k, sorted=False)
            vals = flat.index_select(0, idx)
        else:
            idx = torch.empty(0, dtype=torch.int64, device=flat.device)
            vals = torch.empty(0, dtype=torch.float32, device=flat.device)
        idx_dtype = torch.int32 if d < (1 << 31) else torch.int64
        if self.fp16_values:
            vals = vals.to(torch.float16)
        return CompressedPayload(
            codec="topk",
            shapes=shapes,
            tensors={"indices": idx.to(idx_dtype), "values": vals},
            metadata={"d": d, "single_tensor": single},
        )

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        if payload.codec != "topk":
            raise ValueError(f"Expected codec 'topk', got {payload.codec!r}")
        vals = payload.tensors["values"].to(torch.float32)
        idx = payload.tensors["indices"].to(torch.int64)
        out = torch.zeros(int(payload.metadata["d"]), dtype=torch.float32, device=vals.device)
        if idx.numel() > 0:
            out.scatter_(0, idx, vals)
        return _unflatten_delta(out, payload.shapes, bool(payload.metadata["single_tensor"]))


class RandKCompressor:
    """Seed-synchronized random-k sparsification (transmits values only)."""

    def __init__(self, k_ratio: float = 0.1, scale_unbiased: bool = True) -> None:
        if not math.isfinite(k_ratio) or not (0.0 < k_ratio <= 1.0):
            raise ValueError(f"k_ratio must be in (0, 1], got {k_ratio!r}")
        self.k_ratio = float(k_ratio)
        self.scale_unbiased = bool(scale_unbiased)

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        flat, shapes, single = _flatten_delta(delta)
        d = flat.numel()
        k = 0 if d == 0 else max(1, min(d, int(math.ceil(d * self.k_ratio))))
        eff_seed = (
            int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
        )
        idx = _sample_randk_indices(d, k, eff_seed, flat.device)
        vals = (
            flat.index_select(0, idx)
            if k > 0
            else torch.empty(0, dtype=torch.float32, device=flat.device)
        )
        return CompressedPayload(
            codec="randk",
            shapes=shapes,
            tensors={"values": vals},
            metadata={
                "d": d,
                "k": k,
                "seed": eff_seed,
                "scale_unbiased": self.scale_unbiased,
                "single_tensor": single,
            },
        )

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        if payload.codec != "randk":
            raise ValueError(f"Expected codec 'randk', got {payload.codec!r}")
        meta = payload.metadata
        d, k = int(meta["d"]), int(meta["k"])
        vals = payload.tensors["values"].to(torch.float32)
        out = torch.zeros(d, dtype=torch.float32, device=vals.device)
        if k > 0:
            idx = _sample_randk_indices(d, k, int(meta["seed"]), vals.device)
            scale = (float(d) / float(k)) if meta["scale_unbiased"] else 1.0
            out.scatter_(0, idx, vals * scale)
        return _unflatten_delta(out, payload.shapes, bool(meta["single_tensor"]))


class QSGDCompressor:
    """Unbiased stochastic quantization (Alistarh et al., NeurIPS 2017, Lemma 3.1)."""

    def __init__(self, num_levels: int = 15) -> None:
        if not isinstance(num_levels, int) or not (1 <= num_levels <= 255):
            raise ValueError(f"num_levels must be an int in [1, 255], got {num_levels!r}")
        self.num_levels = num_levels

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        flat, shapes, single = _flatten_delta(delta)
        d = flat.numel()
        if d == 0:
            levels = torch.zeros(d, dtype=torch.uint8, device=flat.device)
            signs = _pack_bits(torch.ones(d, dtype=torch.bool, device=flat.device))
            norm_t = torch.zeros(1, dtype=torch.float32, device=flat.device)
        elif flat.device.type == "mps":
            flat64 = flat.detach().cpu().double()
            norm = torch.linalg.vector_norm(flat64)
            if float(norm.item()) == 0.0:
                levels = torch.zeros(d, dtype=torch.uint8, device=flat.device)
                signs = _pack_bits(torch.ones(d, dtype=torch.bool, device=flat.device))
                norm_t = torch.zeros(1, dtype=torch.float32, device=flat.device)
            else:
                gen = _make_generator(seed)
                scaled = (float(self.num_levels) / norm) * flat64.abs()
                lower = torch.floor(scaled)
                prob = scaled - lower
                rand = torch.rand(d, generator=gen, dtype=torch.float64)
                levels = (
                    (lower + (rand < prob).to(torch.float64))
                    .clamp(0, self.num_levels)
                    .to(torch.uint8)
                    .to(flat.device)
                )
                signs = _pack_bits(flat >= 0)
                norm_t = norm.reshape(1).to(device=flat.device, dtype=torch.float32)
        else:
            norm = torch.linalg.vector_norm(flat.double())
            if float(norm.item()) == 0.0:
                levels = torch.zeros(d, dtype=torch.uint8, device=flat.device)
                signs = _pack_bits(torch.ones(d, dtype=torch.bool, device=flat.device))
                norm_t = torch.zeros(1, dtype=torch.float32, device=flat.device)
            else:
                gen = _make_generator(seed)
                scaled = (float(self.num_levels) / norm) * flat.double().abs()
                lower = torch.floor(scaled)
                prob = scaled - lower
                rand = torch.rand(d, generator=gen, dtype=torch.float64).to(flat.device)
                levels = (
                    (lower + (rand < prob).to(torch.float64))
                    .clamp(0, self.num_levels)
                    .to(torch.uint8)
                )
                signs = _pack_bits(flat >= 0)
                norm_t = norm.reshape(1).to(torch.float32)
        return CompressedPayload(
            codec="qsgd",
            shapes=shapes,
            tensors={"levels": levels, "signs": signs, "norm": norm_t},
            metadata={"d": d, "num_levels": self.num_levels, "single_tensor": single},
        )

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        if payload.codec != "qsgd":
            raise ValueError(f"Expected codec 'qsgd', got {payload.codec!r}")
        meta = payload.metadata
        d = int(meta["d"])
        levels = payload.tensors["levels"].to(torch.float32)
        signs = torch.where(_unpack_bits(payload.tensors["signs"], d), 1.0, -1.0)
        norm_t = payload.tensors["norm"].to(torch.float32)
        flat = signs * (norm_t / float(meta["num_levels"])) * levels
        return _unflatten_delta(flat, payload.shapes, bool(meta["single_tensor"]))


class Sign1BitCompressor:
    """Scaled 1-bit sign compression (EF-SignSGD: sign(x) * ||x||_1 / d)."""

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        del seed
        flat, shapes, single = _flatten_delta(delta)
        d = flat.numel()
        if d > 0:
            scale64 = (
                flat.detach().cpu().double().abs().mean()
                if flat.device.type == "mps"
                else flat.double().abs().mean()
            )
            scale = scale64.reshape(1).to(device=flat.device, dtype=torch.float32)
        else:
            scale = torch.zeros(1, dtype=torch.float32, device=flat.device)
        return CompressedPayload(
            codec="sign1bit",
            shapes=shapes,
            tensors={"packed_signs": _pack_bits(flat >= 0), "scale": scale},
            metadata={"d": d, "single_tensor": single},
        )

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        if payload.codec != "sign1bit":
            raise ValueError(f"Expected codec 'sign1bit', got {payload.codec!r}")
        meta = payload.metadata
        d = int(meta["d"])
        signs = torch.where(_unpack_bits(payload.tensors["packed_signs"], d), 1.0, -1.0)
        flat = signs * payload.tensors["scale"].to(torch.float32)
        return _unflatten_delta(flat, payload.shapes, bool(meta["single_tensor"]))
