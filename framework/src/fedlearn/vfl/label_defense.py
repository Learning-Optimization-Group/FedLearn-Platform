"""Label-leakage defenses and passive attack diagnostics for vertical FL."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

DefenseMode = Literal["marvell", "maxnorm", "dp_grad", "none"]
_VALID_MODES = frozenset({"marvell", "maxnorm", "dp_grad", "none"})
_PHI = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class VFLDefenseConfig:
    """Configuration for forward embedding and backward gradient defenses."""

    mode: DefenseMode = "none"
    marvell_budget: float = 4.0
    grad_clip_norm: float = 1.0
    grad_noise_std: float = 0.0
    embed_clip_norm: float | None = None
    embed_noise_std: float = 0.0
    label_smoothing: float = 0.0
    use_passport: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {self.mode!r}")
        if self.marvell_budget < 0.0:
            raise ValueError("marvell_budget must be non-negative")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive")
        if self.grad_noise_std < 0.0 or self.embed_noise_std < 0.0:
            raise ValueError("noise standard deviations must be non-negative")
        if self.embed_clip_norm is not None and self.embed_clip_norm <= 0.0:
            raise ValueError("embed_clip_norm must be positive when provided")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError("label_smoothing must satisfy 0.0 <= label_smoothing < 1.0")


def _validate_binary_grads(
    grads: np.ndarray,
    binary_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(grads, dtype=np.float64)
    y = np.asarray(binary_labels, dtype=np.int64)
    if g.ndim != 2:
        raise ValueError(f"grads must be 2D, got shape {g.shape}")
    if y.shape != (g.shape[0],):
        raise ValueError(f"binary_labels must have shape {(g.shape[0],)}, got {y.shape}")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("binary_labels must contain only 0 and 1")
    return g, y


def _golden_section_min(fn, lo: float, hi: float, iters: int = 48) -> float:
    c = hi - _PHI * (hi - lo)
    d = lo + _PHI * (hi - lo)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - _PHI * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + _PHI * (hi - lo)
            fd = fn(d)
    return 0.5 * (lo + hi)


def marvell_perturb(
    grads: np.ndarray,
    binary_labels: np.ndarray,
    budget: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply MARVEL sumKL-optimal anisotropic Gaussian perturbation to cut-layer gradients."""
    if budget < 0.0:
        raise ValueError("budget must be non-negative")
    g, y = _validate_binary_grads(grads, binary_labels)
    if budget == 0.0 or g.shape[0] == 0:
        return g.copy()
    pos, neg = g[y == 1], g[y == 0]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        return g.copy()

    mu1, mu0 = pos.mean(axis=0), neg.mean(axis=0)
    delta = mu1 - mu0
    delta2 = float(np.sum(delta * delta))
    if delta2 <= 1e-24:
        return g.copy()

    dim = g.shape[1]
    u = delta / math.sqrt(delta2)
    p = pos.shape[0] / g.shape[0]
    q = 1.0 - p
    eps = 1e-8 * delta2 + 1e-16
    r1, r0 = pos - mu1, neg - mu0
    a1 = max(float(np.mean(np.sum(r1 * u, axis=1) ** 2)), eps)
    a0 = max(float(np.mean(np.sum(r0 * u, axis=1) ** 2)), eps)

    total_budget = budget * delta2
    v1 = v0 = 0.0
    if dim > 1:
        b1 = max(float((np.mean(np.sum(r1 * r1, axis=1)) - a1) / (dim - 1)), eps)
        b0 = max(float((np.mean(np.sum(r0 * r0, axis=1)) - a0) / (dim - 1)), eps)
        if b1 > b0:
            v0 = min(b1 - b0, 0.5 * total_budget / (q * (dim - 1)))
        elif b0 > b1:
            v1 = min(b0 - b1, 0.5 * total_budget / (p * (dim - 1)))
    par_budget = max(total_budget - (dim - 1) * (p * v1 + q * v0), 0.0)

    def sum_kl(u1: float) -> float:
        u0 = (par_budget - p * u1) / q
        t1, t0 = a1 + u1, a0 + u0
        return t1 / t0 + t0 / t1 - 2.0 + delta2 * (1.0 / t1 + 1.0 / t0)

    u1_opt = _golden_section_min(sum_kl, 0.0, par_budget / p) if par_budget > 0.0 else 0.0
    u0_opt = max((par_budget - p * u1_opt) / q, 0.0)

    gen = rng if rng is not None else np.random.default_rng()
    noise = np.empty_like(g)
    for mask, s_par, s_orth in (
        (y == 1, math.sqrt(u1_opt), math.sqrt(v1)),
        (y == 0, math.sqrt(u0_opt), math.sqrt(v0)),
    ):
        z = gen.normal(size=(int(mask.sum()), dim))
        z_par = np.sum(z * u, axis=1)[:, None] * u[None, :]
        noise[mask] = s_par * z_par + s_orth * (z - z_par)
    return g + noise


def maxnorm_perturb(
    grads: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Equalize expected squared L2 norms across all samples via isotropic Gaussian noise."""
    g = np.asarray(grads, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"grads must be 2D, got shape {g.shape}")
    if g.shape[0] == 0:
        return g.copy()
    norms_sq = np.sum(g * g, axis=1)
    max_sq = float(np.max(norms_sq))
    if max_sq <= 0.0:
        return g.copy()
    gen = rng if rng is not None else np.random.default_rng()
    sigmas = np.sqrt(np.maximum(0.0, max_sq - norms_sq) / g.shape[1])
    return g + sigmas[:, None] * gen.normal(size=g.shape)


def clip_and_noise(
    tensor: np.ndarray,
    clip_norm: float | None = None,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply per-sample L2 clipping and additive Gaussian noise."""
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    if clip_norm is not None and clip_norm <= 0.0:
        raise ValueError("clip_norm must be positive when provided")
    out = np.array(tensor, dtype=np.float64, copy=True)
    if clip_norm is not None and out.size > 0:
        if out.ndim == 1:
            norm = float(np.linalg.norm(out))
            if norm > clip_norm:
                out *= clip_norm / norm
        else:
            axes = tuple(range(1, out.ndim))
            norms = np.sqrt(np.sum(out * out, axis=axes, keepdims=True))
            scale = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
            out *= scale
    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        out += gen.normal(0.0, noise_std, size=out.shape)
    return out


class FedPassPassport:
    """Private per-coordinate affine obfuscation for cut-layer embeddings."""

    def __init__(
        self,
        dim: int,
        seed: int | None = None,
        scale: np.ndarray | None = None,
        bias: np.ndarray | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        gen = np.random.default_rng(seed)
        if scale is None:
            signs = gen.choice(np.array([-1.0, 1.0]), size=dim)
            self.scale = signs * gen.uniform(0.5, 1.5, size=dim)
        else:
            self.scale = np.array(scale, dtype=np.float64, copy=True)
        if bias is None:
            self.bias = gen.normal(0.0, 0.5, size=dim)
        else:
            self.bias = np.array(bias, dtype=np.float64, copy=True)
        if self.scale.shape != (dim,) or self.bias.shape != (dim,):
            raise ValueError(f"scale and bias must have shape {(dim,)}")

    def forward(self, h: np.ndarray) -> np.ndarray:
        """Apply private affine transform ``scale * h + bias``."""
        arr = np.asarray(h, dtype=np.float64)
        return arr * self.scale + self.bias

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        """Propagate upstream gradients through the private scaling factor."""
        return np.asarray(grad_out, dtype=np.float64) * self.scale

    def __call__(self, h: np.ndarray) -> np.ndarray:
        return self.forward(h)


def _symmetric_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    n1 = int(np.sum(labels == 1))
    n0 = int(np.sum(labels == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    i = 0
    n = scores.shape[0]
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    u_stat = float(np.sum(ranks[labels == 1])) - n1 * (n1 + 1) / 2.0
    auc = u_stat / (n1 * n0)
    return max(auc, 1.0 - auc)


def label_leak_auc(grads: np.ndarray, binary_labels: np.ndarray) -> dict[str, float]:
    """Measure empirical passive norm and cosine-direction label-leakage AUCs."""
    g, y = _validate_binary_grads(grads, binary_labels)
    norms = np.linalg.norm(g, axis=1)
    norm_auc = _symmetric_roc_auc(y, norms)
    pos, neg = g[y == 1], g[y == 0]
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        return {"norm_auc": norm_auc, "direction_auc": 0.5}
    delta = pos.mean(axis=0) - neg.mean(axis=0)
    dnorm = float(np.linalg.norm(delta))
    if dnorm <= 1e-12:
        return {"norm_auc": norm_auc, "direction_auc": 0.5}
    u = delta / dnorm
    cos_sim = np.sum(g * u[None, :], axis=1) / np.maximum(norms, 1e-12)
    return {"norm_auc": norm_auc, "direction_auc": _symmetric_roc_auc(y, cos_sim)}
