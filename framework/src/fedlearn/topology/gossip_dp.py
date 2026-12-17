"""DECOR correlated-noise RDP accounting and DSpodFL sporadic gossip updates."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from fedlearn.privacy.dp_accountant import DEFAULT_ORDERS


def _validate_adj(adj: Any, *, binary: bool = False) -> np.ndarray:
    arr = np.asarray(adj, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValueError(f"adj must be a non-empty square 2D array, got shape {arr.shape}")
    if not np.isfinite(arr).all() or np.any(arr < 0.0) or not np.allclose(arr, arr.T, atol=1e-10):
        raise ValueError("adj must be finite, non-negative, and symmetric.")
    out = arr.copy()
    np.fill_diagonal(out, 0.0)
    return (out > 0.0).astype(float) if binary else out


def laplacian(adj: Any) -> np.ndarray:
    """Unnormalized graph Laplacian L = D - A with zero self-loops."""
    arr = _validate_adj(adj)
    return np.diag(arr.sum(axis=1)) - arr


def algebraic_connectivity(adj: Any) -> float:
    """Fiedler value lambda_2(L) of the graph Laplacian."""
    lap = laplacian(adj)
    return 0.0 if lap.shape[0] <= 1 else float(max(0.0, np.linalg.eigvalsh(lap)[1]))


def metropolis_hastings_weights(adj: Any) -> np.ndarray:
    """Symmetric doubly stochastic Metropolis-Hastings gossip matrix on active edges."""
    arr = _validate_adj(adj, binary=True)
    deg = arr.sum(axis=1)
    weights = np.where(arr > 0.0, 1.0 / (1.0 + np.maximum(deg[:, None], deg[None, :])), 0.0)
    np.fill_diagonal(weights, 0.0)
    np.fill_diagonal(weights, 1.0 - weights.sum(axis=1))
    return weights


def _subgraph_gamma(sub_adj: np.ndarray, sigma_ind: float, sigma_cor: float, exact: bool) -> float:
    m, s2_ind = sub_adj.shape[0], sigma_ind * sigma_ind
    if m <= 1 or sigma_cor == 0.0:
        return 1.0 / s2_ind
    if exact:
        cov = s2_ind * np.eye(m, dtype=float) + (sigma_cor * sigma_cor) * laplacian(sub_adj)
        evals, evecs = np.linalg.eigh(cov)
        return float(np.max((evecs * evecs) @ (1.0 / evals)))
    lam2 = algebraic_connectivity(sub_adj)
    return float(1.0 / (m * s2_ind) + (1.0 - 1.0 / m) / (s2_ind + sigma_cor * sigma_cor * lam2))


def decor_rdp_per_round(
    adj: Any,
    clip_norm: float,
    sigma_ind: float,
    sigma_cor: float,
    orders: Sequence[float] = DEFAULT_ORDERS,
    adjacency: str = "replace_one",
    threat: str = "eavesdropper",
    exact: bool = True,
) -> List[float]:
    """Per-round RDP of DECOR (Allouah et al., ICML 2024 Theorem 1)."""
    if not math.isfinite(clip_norm) or clip_norm <= 0.0:
        raise ValueError(f"clip_norm must be finite and > 0, got {clip_norm}")
    if not math.isfinite(sigma_ind) or sigma_ind <= 0.0:
        raise ValueError(f"sigma_ind must be finite and > 0, got {sigma_ind}")
    if not math.isfinite(sigma_cor) or sigma_cor < 0.0:
        raise ValueError(f"sigma_cor must be finite and >= 0, got {sigma_cor}")
    if adjacency not in ("replace_one", "add_remove"):
        raise ValueError(f"adjacency must be 'replace_one' or 'add_remove', got {adjacency!r}")
    if threat not in ("eavesdropper", "honest_but_curious"):
        raise ValueError(f"threat must be 'eavesdropper' or 'honest_but_curious', got {threat!r}")
    order_list = [float(a) for a in orders]
    if not order_list or any(a <= 1.0 for a in order_list):
        raise ValueError("orders must be non-empty with all alpha > 1.")

    adj_bin = _validate_adj(adj, binary=True)
    n = adj_bin.shape[0]
    sens = (2.0 if adjacency == "replace_one" else 1.0) * float(clip_norm)
    if threat == "eavesdropper" or n == 1:
        gamma = _subgraph_gamma(adj_bin, float(sigma_ind), float(sigma_cor), bool(exact))
    else:
        gamma = max(
            _subgraph_gamma(
                np.delete(np.delete(adj_bin, c, axis=0), c, axis=1),
                float(sigma_ind),
                float(sigma_cor),
                bool(exact),
            )
            for c in range(n)
        )
    return [0.5 * alpha * (sens * sens) * gamma for alpha in order_list]


def _flatten_one(
    item: Any, keys: Optional[Sequence[Any]], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if isinstance(item, Mapping):
        order = keys if keys is not None else list(item.keys())
        if keys is not None and set(item.keys()) != set(order):
            raise ValueError("Mapping parameter keys do not match expected schema")
        t = torch.cat([item[k].reshape(-1).to(device=device, dtype=dtype) for k in order])
    elif isinstance(item, torch.Tensor):
        t = item.reshape(-1).to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(item, device=device, dtype=dtype).reshape(-1)
    if not torch.isfinite(t).all():
        raise ValueError("Non-finite values (NaN/Inf) are not permitted in gossip models or gradients")
    return t


def _item_device(item: Any) -> torch.device:
    if isinstance(item, Mapping):
        return next(
            (v.device for v in item.values() if isinstance(v, torch.Tensor)), torch.device("cpu")
        )
    return item.device if isinstance(item, torch.Tensor) else torch.device("cpu")


def _flatten_models(items: Sequence[Any]):
    s = items[0]
    device = _item_device(s)
    work_dtype = torch.float32 if device.type == "mps" else torch.float64
    if isinstance(s, Mapping):
        kind, specs = "dict", [(k, v.shape, v.dtype, v.device, v.numel()) for k, v in s.items()]
        keys = [k for k, *_ in specs]
    elif isinstance(s, torch.Tensor):
        kind, specs, keys = "tensor", [(None, s.shape, s.dtype, s.device, s.numel())], None
    else:
        arr = np.asarray(s)
        kind, specs, keys = "numpy", [(None, arr.shape, arr.dtype, device, int(arr.size))], None
    mat = torch.stack([_flatten_one(it, keys, work_dtype, device) for it in items], dim=0)
    return mat, specs, keys, kind, work_dtype, device


def _unflatten_models(mat: torch.Tensor, specs: list, kind: str) -> list:
    out = []
    for row in mat:
        if kind == "dict":
            d, off = OrderedDict(), 0
            for k, shape, dtype, dev, numel in specs:
                d[k] = row[off:off + numel].reshape(shape).to(device=dev, dtype=dtype)
                off += numel
            out.append(d)
        elif kind == "tensor":
            _, shape, dtype, dev, _ = specs[0]
            out.append(row.reshape(shape).to(device=dev, dtype=dtype))
        else:
            _, shape, dtype, _, _ = specs[0]
            out.append(row.detach().cpu().numpy().reshape(shape).astype(dtype))
    return out


class DecorSporadicGossip:
    """DSpodFL sporadic compute/edge masks combined with DECOR pairwise correlated noise."""

    def __init__(
        self,
        base_adj: Any,
        clip_norm: float,
        sigma_ind: float,
        sigma_cor: float,
        edge_seeds: Optional[Mapping[Tuple[int, int], int]] = None,
        seed: int = 0,
    ) -> None:
        if (
            not math.isfinite(clip_norm) or clip_norm <= 0.0
            or not math.isfinite(sigma_ind) or sigma_ind < 0.0
            or not math.isfinite(sigma_cor) or sigma_cor < 0.0
        ):
            raise ValueError("clip_norm must be > 0; sigma_ind, sigma_cor must be >= 0 (finite).")
        self.base_adj = _validate_adj(base_adj, binary=True)
        self.num_nodes = self.base_adj.shape[0]
        self.clip_norm = float(clip_norm)
        self.sigma_ind = float(sigma_ind)
        self.sigma_cor = float(sigma_cor)
        self.seed = int(seed)
        self.edge_seeds: Dict[Tuple[int, int], int] = {
            (min(int(i), int(j)), max(int(i), int(j))): int(s)
            for (i, j), s in (edge_seeds or {}).items() if int(i) != int(j)
        }
        self.last_correlated_noise: Optional[torch.Tensor] = None
        self.last_weights: Optional[np.ndarray] = None

    def _derive_seed(self, tag: str, *parts: int) -> int:
        payload = f"{self.seed}:{tag}:" + ":".join(str(p) for p in parts)
        digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF

    def edge_noise(
        self,
        i: int,
        j: int,
        dim: int,
        round_idx: int,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """Deterministic pairwise anti-symmetric correlated noise v_ij = -v_ji."""
        if i == j or self.sigma_cor == 0.0:
            return torch.zeros(dim, dtype=dtype, device=device)
        u, v = (i, j) if i < j else (j, i)
        edge_seed = self.edge_seeds.get((u, v), self._derive_seed("edge", u, v))
        seed = self._derive_seed("round_edge", edge_seed, int(round_idx))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        vec = torch.randn(dim, generator=gen, dtype=torch.float64) * self.sigma_cor
        return (-vec if i > j else vec).to(device=device, dtype=dtype)

    def step(
        self,
        models: Sequence[Any],
        grads: Sequence[Any],
        lr: float,
        round_idx: int,
        comp_mask: Optional[Sequence[bool]] = None,
        active_adj: Optional[Any] = None,
    ) -> list:
        """Apply sporadic clipped gradient + independent/correlated DP noise + MH gossip mixing."""
        if not math.isfinite(lr) or float(lr) < 0.0:
            raise ValueError(f"lr must be finite and >= 0, got {lr!r}")
        n = self.num_nodes
        if len(models) != n or len(grads) != n:
            raise ValueError(f"Expected {n} models and grads, got {len(models)} and {len(grads)}.")
        mask = np.ones(n, dtype=bool) if comp_mask is None else np.asarray(comp_mask, dtype=bool)
        if mask.shape != (n,):
            raise ValueError(f"comp_mask must have shape ({n},), got {mask.shape}")

        if active_adj is None:
            sym_adj = self.base_adj.copy()
        else:
            act = np.asarray(active_adj, dtype=float)
            if act.shape != (n, n) or not np.isfinite(act).all() or np.any(act < 0.0):
                raise ValueError(f"active_adj must be finite non-negative shape ({n}, {n}).")
            sym_adj = ((act > 0.0) & (act.T > 0.0) & (self.base_adj > 0.0)).astype(float)
            np.fill_diagonal(sym_adj, 0.0)

        flat_models, specs, keys, kind, work_dtype, device = _flatten_models(models)
        d = flat_models.shape[1]
        eff_grads = torch.zeros((n, d), dtype=work_dtype, device=device)
        for i in range(n):
            if not mask[i]:
                continue
            if grads[i] is None:
                raise ValueError(f"Missing gradient for compute-active node {i}.")
            g_i = _flatten_one(grads[i], keys, work_dtype, device)
            norm = torch.linalg.vector_norm(g_i, ord=2)
            if norm > self.clip_norm:
                g_i = g_i * (self.clip_norm / norm)
            if self.sigma_ind > 0.0:
                seed = self._derive_seed("ind", i, int(round_idx))
                gen = torch.Generator(device="cpu").manual_seed(seed)
                xi = torch.randn(d, generator=gen, dtype=torch.float64).to(
                    device=device, dtype=work_dtype
                )
                g_i = g_i + xi * self.sigma_ind
            eff_grads[i] = g_i

        corr = torch.zeros((n, d), dtype=work_dtype, device=device)
        if self.sigma_cor > 0.0:
            for u in range(n):
                for v in range(u + 1, n):
                    if sym_adj[u, v] > 0.0:
                        v_uv = self.edge_noise(u, v, d, round_idx, dtype=work_dtype, device=device)
                        corr[u] += v_uv
                        corr[v] -= v_uv
        self.last_correlated_noise = corr.detach().clone()

        weights = metropolis_hastings_weights(sym_adj)
        self.last_weights = weights
        x_half = flat_models - float(lr) * (eff_grads + corr)
        x_next = torch.from_numpy(weights).to(device=device, dtype=work_dtype) @ x_half
        return _unflatten_models(x_next, specs, kind)
