"""Zero-index-leakage differentially private sparse and normalized compression."""

from __future__ import annotations

import math
from typing import List, Mapping, Optional, Sequence

import torch

from fedlearn.compression.topk_qsgd import (
    CompressedPayload,
    Compressor,
    TensorOrStateDict,
    _flatten_delta,
    _make_generator,
    _sample_randk_indices,
    _unflatten_delta,
)
from fedlearn.privacy.dp_accountant import DEFAULT_ORDERS, compute_rdp
from fedlearn.privacy.dp_mechanism import ADJACENCY_SENSITIVITY_FACTOR

_VALID_MODES = ("public_randk_dp", "norm_ec", "postprocess_dp")


def smoothed_normalize(delta: TensorOrStateDict, alpha: float = 1.0) -> TensorOrStateDict:
    """Fed-alpha-NormEC smooth normalization: u / (alpha + ||u||_2) with ||out||_2 < 1."""
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be positive and finite, got {alpha!r}")
    if isinstance(delta, torch.Tensor):
        if not torch.isfinite(delta).all():
            raise ValueError("delta tensor contains non-finite values (NaN/Inf)")
        t = delta.detach().to(dtype=torch.float32)
        if t.device.type == "mps":
            t64 = t.cpu().double()
            denom = float(alpha) + float(torch.linalg.vector_norm(t64).item())
            return (t64 / denom).to(device=t.device, dtype=torch.float32)
        denom = float(alpha) + float(torch.linalg.vector_norm(t.double()).item())
        return t / denom
    if isinstance(delta, Mapping):
        flat, shapes, single = _flatten_delta(delta)
        if flat.device.type == "mps":
            flat64 = flat.detach().cpu().double()
            denom = float(alpha) + float(torch.linalg.vector_norm(flat64).item())
            normed = (flat64 / denom).to(device=flat.device, dtype=torch.float32)
            return _unflatten_delta(normed, shapes, single)
        denom = float(alpha) + float(torch.linalg.vector_norm(flat.double()).item())
        return _unflatten_delta(flat / denom, shapes, single)
    raise TypeError(f"Expected torch.Tensor or Mapping, got {type(delta).__name__}")


def _clip_flat_l2(vec: torch.Tensor, max_norm: float) -> torch.Tensor:
    if vec.numel() == 0:
        return vec
    if vec.device.type == "mps":
        vec64 = vec.detach().cpu().double()
        norm = float(torch.linalg.vector_norm(vec64).item())
        if norm <= max_norm:
            return vec
        return (vec64 * (max_norm / (norm + 1e-12))).to(device=vec.device, dtype=torch.float32)
    norm = float(torch.linalg.vector_norm(vec.double()).item())
    return vec if norm <= max_norm else vec * (max_norm / (norm + 1e-12))


def _add_gaussian_noise(
    vec: torch.Tensor, std: float, generator: torch.Generator
) -> torch.Tensor:
    if std <= 0.0 or vec.numel() == 0:
        return vec
    noise = torch.empty(vec.shape, dtype=torch.float32, device="cpu")
    noise.normal_(mean=0.0, std=std, generator=generator)
    return vec + noise.to(vec.device)


class DPCompressedClient:
    """DP client compressor guaranteeing zero index leakage across three modes."""

    def __init__(
        self,
        clip_or_alpha: float,
        noise_std: float,
        compressor: Optional[Compressor] = None,
        mode: str = "public_randk_dp",
        beta: float = 1.0,
        randk_ratio: float = 0.1,
    ) -> None:
        if not math.isfinite(clip_or_alpha) or clip_or_alpha <= 0.0:
            raise ValueError(f"clip_or_alpha must be positive and finite, got {clip_or_alpha!r}")
        if not math.isfinite(noise_std) or noise_std < 0.0:
            raise ValueError(f"noise_std must be non-negative and finite, got {noise_std!r}")
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta must be non-negative and finite, got {beta!r}")
        if not math.isfinite(randk_ratio) or not (0.0 < randk_ratio <= 1.0):
            raise ValueError(f"randk_ratio must be in (0, 1], got {randk_ratio!r}")

        self.clip_or_alpha = float(clip_or_alpha)
        self.noise_std = float(noise_std)
        self.compressor = compressor
        self.mode = mode
        self.beta = float(beta)
        self.randk_ratio = float(randk_ratio)
        self._error: Optional[torch.Tensor] = None

    def reset(self) -> None:
        """Clear client error-feedback memory used in norm_ec mode."""
        self._error = None

    @property
    def sensitivity(self) -> float:
        """Per-client add/remove L2 sensitivity bound."""
        return 1.0 if self.mode == "norm_ec" else self.clip_or_alpha

    @property
    def noise_multiplier(self) -> float:
        """Gaussian noise multiplier sigma = noise_std / sensitivity."""
        return self.noise_std / self.sensitivity

    def compute_rdp(
        self,
        steps: int = 1,
        sample_rate: float = 1.0,
        adjacency: str = "add_remove",
        orders: Sequence[float] = DEFAULT_ORDERS,
    ) -> List[float]:
        """Compute RDP curve via fedlearn.privacy.dp_accountant.compute_rdp."""
        if adjacency not in ADJACENCY_SENSITIVITY_FACTOR:
            raise ValueError(
                f"adjacency must be one of {sorted(ADJACENCY_SENSITIVITY_FACTOR)}, got {adjacency!r}"
            )
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps!r}")
        order_list = [float(o) for o in orders]
        if not order_list or any(o <= 1.0 or not math.isfinite(o) for o in order_list):
            raise ValueError("orders must be non-empty with finite alpha > 1")
        if self.noise_multiplier <= 0.0:
            return [math.inf] * len(order_list)
        adj_factor = ADJACENCY_SENSITIVITY_FACTOR[adjacency]
        return compute_rdp(
            sample_rate, self.noise_multiplier / adj_factor, steps, orders=order_list
        )

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        round_seed: Optional[int] = None,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> CompressedPayload:
        """Privatize and compress delta without exposing data-dependent indices."""
        flat, shapes, single = _flatten_delta(delta)
        d = flat.numel()
        eff_seed = 0 if (round_seed is None and seed is None) else int(
            round_seed if round_seed is not None else seed
        )
        noise_gen = generator if generator is not None else _make_generator(None)

        if self.mode == "public_randk_dp":
            k = 0 if d == 0 else max(1, min(d, int(math.ceil(d * self.randk_ratio))))
            idx = _sample_randk_indices(d, k, eff_seed, flat.device)
            z = flat.index_select(0, idx) if k > 0 else flat.new_empty(0)
            z = _clip_flat_l2(z, self.clip_or_alpha)
            z = _add_gaussian_noise(z, self.noise_std, noise_gen)
            meta = {"d": d, "k": k, "round_seed": eff_seed, "single_tensor": single}
            if self.compressor is None:
                return CompressedPayload("public_randk_dp", shapes, {"values": z}, meta)
            inner = self.compressor.compress(z)
            meta.update(
                inner_codec=inner.codec,
                inner_shapes=inner.shapes,
                inner_metadata=inner.metadata,
            )
            return CompressedPayload("public_randk_dp", shapes, inner.tensors, meta)

        if self.mode == "norm_ec":
            if self._error is not None and self._error.numel() != d:
                raise ValueError(
                    f"norm_ec dimension mismatch: expected {self._error.numel()}, got {d}"
                )
            u = flat if self._error is None else flat + self.beta * self._error.to(flat.device)
            w = smoothed_normalize(u, self.clip_or_alpha)
            self._error = (u - w).detach()
            noisy = _add_gaussian_noise(w, self.noise_std, noise_gen)
        else:
            clipped = _clip_flat_l2(flat, self.clip_or_alpha)
            noisy = _add_gaussian_noise(clipped, self.noise_std, noise_gen)

        if self.compressor is None:
            return CompressedPayload(
                "dense_dp", shapes, {"values": noisy}, {"single_tensor": single}
            )
        return self.compressor.compress(_unflatten_delta(noisy, shapes, single))

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        """Reconstruct privatized tensor or OrderedDict from payload."""
        meta = payload.metadata
        if payload.codec == "public_randk_dp":
            if "inner_codec" in meta:
                if self.compressor is None:
                    raise ValueError("Cannot decompress inner payload without a compressor")
                inner = CompressedPayload(
                    meta["inner_codec"],
                    meta["inner_shapes"],
                    payload.tensors,
                    meta["inner_metadata"],
                )
                z_hat = self.compressor.decompress(inner)
            else:
                z_hat = payload.tensors["values"]
            d, k = int(meta["d"]), int(meta["k"])
            full = torch.zeros(d, dtype=torch.float32, device=z_hat.device)
            if k > 0:
                idx = _sample_randk_indices(d, k, int(meta["round_seed"]), z_hat.device)
                full.scatter_(0, idx, z_hat.to(torch.float32))
            return _unflatten_delta(full, payload.shapes, bool(meta["single_tensor"]))
        if payload.codec == "dense_dp":
            return _unflatten_delta(
                payload.tensors["values"].to(torch.float32),
                payload.shapes,
                bool(meta["single_tensor"]),
            )
        if self.compressor is None:
            raise ValueError(f"Unexpected codec {payload.codec!r} without a compressor")
        return self.compressor.decompress(payload)
