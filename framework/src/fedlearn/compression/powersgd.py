"""PowerSGD low-rank orthogonal-iteration compression with error feedback."""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Mapping, Optional, Tuple

import torch

from fedlearn.compression.topk_qsgd import (
    CompressedPayload,
    TensorOrStateDict,
    _make_generator,
)


def _safe_qr(mat: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Reduced QR orthonormalization with rank-deficient / zero-matrix jitter guard."""
    if mat.numel() == 0:
        return mat
    mat_norm = float(torch.linalg.vector_norm(mat).item())
    if mat_norm > 0.0:
        try:
            q, r = torch.linalg.qr(mat, mode="reduced")
            diag = torch.abs(torch.diagonal(r))
            if torch.isfinite(q).all() and bool((diag > 1e-10 * mat_norm).all().item()):
                return q
        except RuntimeError:
            pass
    jitter_scale = 1e-6 * max(mat_norm, 1.0)
    jitter = torch.randn(mat.shape, generator=gen, dtype=torch.float32).to(mat.device)
    q, _ = torch.linalg.qr(mat + jitter_scale * jitter, mode="reduced")
    return q


class PowerSGDCompressor:
    """PowerSGD low-rank matrix compressor with client error feedback and Q warm-start."""

    def __init__(
        self,
        rank: int = 4,
        num_iters: int = 1,
        min_matrix_dim: int = 64,
    ) -> None:
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank!r}")
        if num_iters < 1:
            raise ValueError(f"num_iters must be >= 1, got {num_iters!r}")
        if min_matrix_dim < 0:
            raise ValueError(f"min_matrix_dim must be >= 0, got {min_matrix_dim!r}")
        self.rank = int(rank)
        self.num_iters = int(num_iters)
        self.min_matrix_dim = int(min_matrix_dim)
        self._errors: Dict[str, torch.Tensor] = {}
        self._q_buffers: Dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        """Clear accumulated client error feedback E and warm-start factors Q."""
        self._errors.clear()
        self._q_buffers.clear()

    def compress(
        self,
        delta: TensorOrStateDict,
        *,
        seed: Optional[int] = None,
    ) -> CompressedPayload:
        """Compress matrices with min(n, m) > min_matrix_dim into (P_hat, Q_plus)."""
        if isinstance(delta, torch.Tensor):
            items: List[Tuple[str, torch.Tensor]] = [("__tensor__", delta)]
            single = True
        elif isinstance(delta, Mapping):
            if not delta:
                raise ValueError("delta state dict must not be empty")
            items = list(delta.items())
            single = False
        else:
            raise TypeError(f"Expected torch.Tensor or Mapping, got {type(delta).__name__}")

        gen = _make_generator(seed)
        shapes: OrderedDict[str, Tuple[int, ...]] = OrderedDict()
        tensors: Dict[str, torch.Tensor] = {}
        specs: List[Tuple[str, bool]] = []

        for idx, (name, tensor) in enumerate(items):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"delta key {name!r} contains non-finite values (NaN/Inf)")
            t = tensor.detach().to(dtype=torch.float32)
            shape = tuple(t.shape)
            shapes[name] = shape

            if t.ndim >= 2:
                mat = t.reshape(shape[0], -1)
                n, m = mat.shape
            else:
                mat = None
                n, m = 0, 0

            if mat is not None and min(n, m) > self.min_matrix_dim:
                r = min(self.rank, n, m)
                err = self._errors.get(name)
                if err is not None and err.shape != (n, m):
                    raise ValueError(
                        f"PowerSGD error buffer shape mismatch for {name!r}: "
                        f"expected {tuple(err.shape)}, got {(n, m)} (call reset() on shape change)"
                    )
                mat_fb = mat + err.to(mat.device) if err is not None else mat
                q = self._q_buffers.get(name)
                if q is not None and q.shape != (m, r):
                    raise ValueError(
                        f"PowerSGD Q buffer shape mismatch for {name!r}: "
                        f"expected {tuple(q.shape)}, got {(m, r)} (call reset() on shape change)"
                    )
                if q is None or q.device != mat.device:
                    init = torch.randn((m, r), generator=gen, dtype=torch.float32).to(mat.device)
                    q = _safe_qr(init, gen)

                p_hat = mat_fb.new_empty((n, r))
                q_plus = mat_fb.new_empty((m, r))
                for it in range(self.num_iters):
                    if it > 0:
                        q = _safe_qr(q_plus, gen)
                    p_hat = _safe_qr(mat_fb @ q, gen)
                    q_plus = mat_fb.T @ p_hat

                self._q_buffers[name] = _safe_qr(q_plus.detach(), gen)
                self._errors[name] = (mat_fb - p_hat @ q_plus.T).detach()
                tensors[f"p_{idx}"] = p_hat
                tensors[f"q_{idx}"] = q_plus
                specs.append((name, True))
            else:
                tensors[f"raw_{idx}"] = t
                specs.append((name, False))

        return CompressedPayload(
            codec="powersgd",
            shapes=shapes,
            tensors=tensors,
            metadata={"specs": specs, "single_tensor": single},
        )

    def decompress(self, payload: CompressedPayload) -> TensorOrStateDict:
        """Reconstruct tensor or OrderedDict from (P_hat, Q_plus) and raw buffers."""
        if payload.codec != "powersgd":
            raise ValueError(f"Expected codec 'powersgd', got {payload.codec!r}")
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        for idx, (name, is_lowrank) in enumerate(payload.metadata["specs"]):
            shape = payload.shapes[name]
            if is_lowrank:
                p_hat = payload.tensors[f"p_{idx}"].to(torch.float32)
                q_plus = payload.tensors[f"q_{idx}"].to(torch.float32)
                if p_hat.ndim != 2 or q_plus.ndim != 2 or p_hat.shape[1] != q_plus.shape[1]:
                    raise ValueError(
                        f"Invalid PowerSGD factors for {name!r}: {p_hat.shape} and {q_plus.shape}"
                    )
                out[name] = (p_hat @ q_plus.T).reshape(shape)
            else:
                out[name] = payload.tensors[f"raw_{idx}"].to(torch.float32).reshape(shape)
        if payload.metadata["single_tensor"]:
            return next(iter(out.values()))
        return out
