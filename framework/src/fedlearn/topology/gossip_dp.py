"""DECOR correlated-noise RDP accounting and DSpodFL sporadic gossip updates."""

from __future__ import annotations

import functools
import hashlib
import math
import os
import secrets
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from fedlearn.privacy.dp_accountant import DEFAULT_ORDERS, get_epsilon

if TYPE_CHECKING:
    import torch


def _get_torch():
    import torch

    return torch


def _csprng_standard_normal(dim: int) -> np.ndarray:
    """Draw ``dim`` i.i.d. N(0, 1) variates directly from ``os.urandom`` via Box-Muller."""
    if dim <= 0:
        return np.empty(0, dtype=np.float64)
    pairs = (dim + 1) // 2
    raw = np.frombuffer(os.urandom(pairs * 16), dtype=np.uint64)
    u = ((raw >> np.uint64(11)).astype(np.float64) + 0.5) * (2.0 ** -53)
    u1 = u[0::2]
    u2 = u[1::2]
    radius = np.sqrt(-2.0 * np.log(u1))
    theta = (2.0 * math.pi) * u2
    out = np.empty(pairs * 2, dtype=np.float64)
    out[0::2] = radius * np.cos(theta)
    out[1::2] = radius * np.sin(theta)
    return out[:dim]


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


def _mh_spectral_gap(adj_bin: np.ndarray) -> float:
    """Metropolis-Hastings mixing spectral gap ``1 - SLEM(W)`` using pure ``eigvalsh``."""
    n = adj_bin.shape[0]
    if n <= 1:
        return 0.0
    weights = metropolis_hastings_weights(adj_bin)
    evals = np.linalg.eigvalsh(weights)
    slem = float(np.max(np.abs(evals[:-1])))
    return float(max(0.0, 1.0 - slem))


def _laplacian_spectrum_stats(adj_bin: np.ndarray) -> Tuple[int, float]:
    """Return ``(num_components, fiedler_lambda2)`` using pure ``np.linalg.eigvalsh``."""
    n = adj_bin.shape[0]
    if n <= 1:
        return 1, 0.0
    evals = np.linalg.eigvalsh(laplacian(adj_bin))
    num_comp = int(np.sum(evals <= 1e-9))
    lam2 = float(max(0.0, evals[1]))
    return num_comp, lam2


def _vertex_removal_diagnostics(adj_bin: np.ndarray) -> Tuple[int, float, List[int]]:
    """Return ``(max_sub_components, min_sub_fiedler, critical_vertices)`` over single-vertex cuts."""
    n = adj_bin.shape[0]
    if n <= 2:
        return 1, 0.0, []
    max_comp = 1
    min_fiedler = math.inf
    critical: List[int] = []
    for c in range(n):
        sub = np.delete(np.delete(adj_bin, c, axis=0), c, axis=1)
        comp_c, lam2_c = _laplacian_spectrum_stats(sub)
        if comp_c > max_comp:
            max_comp = comp_c
        if lam2_c < min_fiedler:
            min_fiedler = lam2_c
        if lam2_c <= 1e-9:
            critical.append(c)
    return max_comp, float(min_fiedler), critical


class _ClassOrInstanceMethod:
    """Descriptor allowing ``analyze_topology`` on either class or configured instance."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        functools.update_wrapper(self, fn)

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        target = instance if instance is not None else owner()
        bound = functools.partial(self._fn, target)
        bound.__name__ = self._fn.__name__
        bound.__doc__ = self._fn.__doc__
        return bound


class SpectralTopologyAdvisor:
    """Pure-NumPy spectral advisor for DECOR gossip topologies (zero torch/scipy).

    Inspects Laplacian algebraic connectivity ``lambda_2(L)``, Metropolis-Hastings
    spectral gap ``gamma_W``, single-vertex HBC collapse (e.g. ``star_5`` hubs or
    interior path cut-vertices), and proposes greedy chord edges using ``eigvalsh``.
    Strictly advisory: never mutates caller adjacency or raises on sparse graphs.
    """

    def __init__(
        self,
        *,
        min_fiedler: float = 0.5,
        min_mh_gap: float = 0.25,
        max_chords: int = 3,
        clip_norm: float = 1.0,
    ) -> None:
        if not math.isfinite(min_fiedler) or min_fiedler < 0.0:
            raise ValueError("min_fiedler must be finite and >= 0")
        if not math.isfinite(min_mh_gap) or min_mh_gap < 0.0:
            raise ValueError("min_mh_gap must be finite and >= 0")
        if isinstance(max_chords, bool) or int(max_chords) < 0:
            raise ValueError("max_chords must be an integer >= 0")
        if not math.isfinite(clip_norm) or clip_norm <= 0.0:
            raise ValueError("clip_norm must be finite and > 0")
        self.min_fiedler = float(min_fiedler)
        self.min_mh_gap = float(min_mh_gap)
        self.max_chords = int(max_chords)
        self.clip_norm = float(clip_norm)

    def _candidate_edges(self, adj_bin: np.ndarray) -> List[Tuple[int, int]]:
        n = adj_bin.shape[0]
        missing = [
            (u, v) for u in range(n) for v in range(u + 1, n) if adj_bin[u, v] == 0.0
        ]
        if n <= 20 or len(missing) <= 64:
            return missing
        _, evecs = np.linalg.eigh(laplacian(adj_bin))
        fvec = evecs[:, 1]
        missing.sort(key=lambda uv: (-abs(float(fvec[uv[0]] - fvec[uv[1]])), uv[0], uv[1]))
        return missing[:64]

    @_ClassOrInstanceMethod
    def analyze_topology(
        self,
        adj: Any,
        *,
        sigma_ind: float = 1.0,
        sigma_cor: float = 1.0,
        threat: str = "eavesdropper",
        clip_norm: Optional[float] = None,
        max_chords: Optional[int] = None,
        orders: Sequence[float] = DEFAULT_ORDERS,
        adjacency: str = "replace_one",
    ) -> Dict[str, Any]:
        """Analyze connectivity, HBC vertex-removal collapse, and greedy chord fixes."""
        adj_bin = _validate_adj(adj, binary=True)
        c_norm = self.clip_norm if clip_norm is None else float(clip_norm)
        k_chords = self.max_chords if max_chords is None else int(max_chords)
        if isinstance(k_chords, bool) or k_chords < 0:
            raise ValueError("max_chords must be an integer >= 0")

        rdp_eav = decor_rdp_per_round(
            adj_bin,
            clip_norm=c_norm,
            sigma_ind=sigma_ind,
            sigma_cor=sigma_cor,
            orders=orders,
            adjacency=adjacency,
            threat="eavesdropper",
            exact=True,
        )
        rdp_hbc = decor_rdp_per_round(
            adj_bin,
            clip_norm=c_norm,
            sigma_ind=sigma_ind,
            sigma_cor=sigma_cor,
            orders=orders,
            adjacency=adjacency,
            threat="honest_but_curious",
            exact=True,
        )
        rdp_active = rdp_eav if threat == "eavesdropper" else rdp_hbc

        n = adj_bin.shape[0]
        num_edges = int(np.sum(adj_bin > 0.0)) // 2
        num_comp, fiedler = _laplacian_spectrum_stats(adj_bin)
        connected = num_comp == 1
        mh_gap = _mh_spectral_gap(adj_bin)
        max_hbc_comp, min_hbc_fiedler, critical_vertices = _vertex_removal_diagnostics(adj_bin)
        hbc_collapse = (not connected) or (n >= 3 and len(critical_vertices) > 0)

        warnings: List[str] = []
        if not connected:
            warnings.append(f"disconnected_topology: {num_comp} components (lambda_2=0.0)")
        if critical_vertices:
            warnings.append(
                f"hbc_vertex_collapse: removing vertex in {critical_vertices} disconnects topology"
            )
        elif threat == "honest_but_curious" and n == 2 and sigma_cor > 0.0:
            warnings.append("hbc_two_node_limit: single honest node retains no correlated neighbor")
        if connected and fiedler < self.min_fiedler:
            warnings.append(f"low_fiedler: lambda_2={fiedler:.4f} < {self.min_fiedler:.4f}")
        if n > 1 and mh_gap < self.min_mh_gap:
            warnings.append(f"low_mh_gap: gamma_W={mh_gap:.4f} < {self.min_mh_gap:.4f}")

        cur_adj = adj_bin.copy()
        cur_comp = num_comp
        cur_fiedler = fiedler
        cur_mh_gap = mh_gap
        cur_min_hbc = min_hbc_fiedler
        cur_hbc_collapse = hbc_collapse
        recommended_chords: List[Tuple[int, int]] = []

        def _needs_chords() -> bool:
            if n <= 2:
                return not (cur_comp == 1)
            return cur_hbc_collapse or cur_fiedler < self.min_fiedler or cur_mh_gap < self.min_mh_gap

        for _ in range(k_chords):
            if not _needs_chords():
                break
            candidates = self._candidate_edges(cur_adj)
            if not candidates:
                break
            best_score: Optional[Tuple[int, int, float, float, float, int, int]] = None
            best_edge: Optional[Tuple[int, int]] = None
            best_state: Optional[Tuple[int, float, float, int, float, List[int]]] = None
            for u, v in candidates:
                trial = cur_adj.copy()
                trial[u, v] = 1.0
                trial[v, u] = 1.0
                t_comp, t_fiedler = _laplacian_spectrum_stats(trial)
                t_mh_gap = _mh_spectral_gap(trial)
                t_max_hbc_comp, t_min_hbc, t_crit = _vertex_removal_diagnostics(trial)
                score = (
                    -t_comp,
                    -t_max_hbc_comp,
                    round(t_min_hbc, 11),
                    round(t_fiedler, 11),
                    round(t_mh_gap, 11),
                    -u,
                    -v,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_edge = (u, v)
                    best_state = (t_comp, t_fiedler, t_mh_gap, t_max_hbc_comp, t_min_hbc, t_crit)
            if best_edge is None or best_state is None:
                break
            u_best, v_best = best_edge
            cur_adj[u_best, v_best] = 1.0
            cur_adj[v_best, u_best] = 1.0
            recommended_chords.append(best_edge)
            cur_comp, cur_fiedler, cur_mh_gap, _, cur_min_hbc, cur_crit = best_state
            cur_hbc_collapse = (cur_comp > 1) or (n >= 3 and len(cur_crit) > 0)

        order_list = [float(a) for a in orders]
        idx_a2 = min(range(len(order_list)), key=lambda idx: abs(order_list[idx] - 2.0))
        rdp_eav_a2 = float(rdp_eav[idx_a2])
        rdp_hbc_a2 = float(rdp_hbc[idx_a2])

        return {
            "num_nodes": n,
            "num_edges": num_edges,
            "threat": threat,
            "connected": connected,
            "fiedler_value": float(fiedler),
            "mh_spectral_gap": float(mh_gap),
            "min_hbc_fiedler": float(min_hbc_fiedler),
            "hbc_collapse": bool(hbc_collapse),
            "critical_vertices": critical_vertices,
            "rdp_per_round": rdp_active,
            "rdp_eavesdropper_alpha2": rdp_eav_a2,
            "rdp_honest_but_curious_alpha2": rdp_hbc_a2,
            "rdp_hbc_inflation": rdp_hbc_a2 / max(rdp_eav_a2, 1e-18),
            "recommended_chords": recommended_chords,
            "projected_fiedler": float(cur_fiedler),
            "projected_mh_spectral_gap": float(cur_mh_gap),
            "projected_min_hbc_fiedler": float(cur_min_hbc),
            "projected_hbc_collapse": bool(cur_hbc_collapse),
            "warnings": warnings,
            "advisory": True,
        }


def _flatten_one(
    item: Any, keys: Optional[Sequence[Any]], dtype: Any, device: Any
) -> "torch.Tensor":
    torch = _get_torch()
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


def _item_device(item: Any) -> Any:
    torch = _get_torch()
    if isinstance(item, Mapping):
        return next(
            (v.device for v in item.values() if isinstance(v, torch.Tensor)), torch.device("cpu")
        )
    return item.device if isinstance(item, torch.Tensor) else torch.device("cpu")


def _flatten_models(items: Sequence[Any]):
    torch = _get_torch()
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


def _unflatten_models(mat: "torch.Tensor", specs: list, kind: str) -> list:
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
        seed: Optional[int] = None,
        *,
        orders: Sequence[float] = DEFAULT_ORDERS,
        adjacency: str = "replace_one",
        threat: str = "eavesdropper",
        strict_dp: bool = False,
        exact_rdp: bool = True,
    ) -> None:
        if (
            not math.isfinite(clip_norm) or clip_norm <= 0.0
            or not math.isfinite(sigma_ind) or sigma_ind < 0.0
            or not math.isfinite(sigma_cor) or sigma_cor < 0.0
        ):
            raise ValueError("clip_norm must be > 0; sigma_ind, sigma_cor must be >= 0 (finite).")
        if adjacency not in ("replace_one", "add_remove"):
            raise ValueError(f"adjacency must be 'replace_one' or 'add_remove', got {adjacency!r}")
        if threat not in ("eavesdropper", "honest_but_curious"):
            raise ValueError(f"threat must be 'eavesdropper' or 'honest_but_curious', got {threat!r}")
        order_list = tuple(float(a) for a in orders)
        if not order_list or any(not math.isfinite(a) or a <= 1.0 for a in order_list):
            raise ValueError("orders must be non-empty with all finite alpha > 1.")
        if bool(strict_dp) and float(sigma_ind) <= 0.0:
            raise ValueError("strict_dp=True requires sigma_ind > 0.0")

        self.base_adj = _validate_adj(base_adj, binary=True)
        self.num_nodes = self.base_adj.shape[0]
        self.clip_norm = float(clip_norm)
        self.sigma_ind = float(sigma_ind)
        self.sigma_cor = float(sigma_cor)
        self._explicit_seed: Optional[int] = None if seed is None else int(seed)
        self.seed: int = secrets.randbits(64) if seed is None else int(seed)
        self.edge_seeds: Dict[Tuple[int, int], int] = {
            (min(int(i), int(j)), max(int(i), int(j))): int(s)
            for (i, j), s in (edge_seeds or {}).items() if int(i) != int(j)
        }
        self.orders = order_list
        self.adjacency = str(adjacency)
        self.threat = str(threat)
        self.strict_dp = bool(strict_dp)
        self.exact_rdp = bool(exact_rdp)
        self.last_correlated_noise: Optional["torch.Tensor"] = None
        self.last_weights: Optional[np.ndarray] = None
        self._rdp_cumulative: np.ndarray = np.zeros(len(self.orders), dtype=np.float64)
        self._round_rdp_history: List[Dict[str, Any]] = []
        self._seen_rounds: set[int] = set()

    @property
    def rdp(self) -> List[float]:
        """Copy of the cumulative per-order RDP odometer across completed steps."""
        return list(self._rdp_cumulative)

    @property
    def cumulative_rdp(self) -> List[float]:
        """Alias for ``rdp`` (cumulative realized-topology RDP across steps)."""
        return list(self._rdp_cumulative)

    @property
    def step_history(self) -> List[Dict[str, Any]]:
        """Per-step realized topology and RDP records."""
        return [dict(entry, step_rdp=list(entry["step_rdp"])) for entry in self._round_rdp_history]

    def get_privacy_spent(self, delta: float) -> Tuple[float, float]:
        """Convert accumulated realized-topology RDP to ``(epsilon, best_order)``."""
        return get_epsilon(list(self._rdp_cumulative), delta, self.orders)

    def reset_odometer(self) -> None:
        """Reset cumulative RDP odometer and seen-round nonce tracking."""
        self._rdp_cumulative = np.zeros(len(self.orders), dtype=np.float64)
        self._round_rdp_history.clear()
        self._seen_rounds.clear()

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
        dtype: Any = None,
        device: Any = None,
    ) -> "torch.Tensor":
        """Deterministic pairwise anti-symmetric correlated noise v_ij = -v_ji."""
        torch = _get_torch()
        t_dtype = torch.float64 if dtype is None else dtype
        t_device = torch.device("cpu") if device is None else device
        if i == j or self.sigma_cor == 0.0:
            return torch.zeros(dim, dtype=t_dtype, device=t_device)
        u, v = (i, j) if i < j else (j, i)
        edge_seed = self.edge_seeds.get((u, v), self._derive_seed("edge", u, v))
        seed = self._derive_seed("round_edge", edge_seed, int(round_idx))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        vec = torch.randn(dim, generator=gen, dtype=torch.float64) * self.sigma_cor
        return (-vec if i > j else vec).to(device=t_device, dtype=t_dtype)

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
        torch = _get_torch()
        if not math.isfinite(lr) or float(lr) < 0.0:
            raise ValueError(f"lr must be finite and >= 0, got {lr!r}")
        r_idx = int(round_idx)
        if self.strict_dp and r_idx in self._seen_rounds:
            raise ValueError(f"Duplicate round_idx={r_idx} rejected under strict_dp=True (nonce reuse)")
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
                if self._explicit_seed is not None:
                    ind_seed = self._derive_seed("ind", i, r_idx)
                    gen = torch.Generator(device="cpu").manual_seed(ind_seed)
                    xi = torch.randn(d, generator=gen, dtype=torch.float64).to(
                        device=device, dtype=work_dtype
                    )
                else:
                    xi = torch.from_numpy(_csprng_standard_normal(d)).to(
                        device=device, dtype=work_dtype
                    )
                g_i = g_i + xi * self.sigma_ind
            eff_grads[i] = g_i

        corr = torch.zeros((n, d), dtype=work_dtype, device=device)
        if self.sigma_cor > 0.0:
            for u in range(n):
                for v in range(u + 1, n):
                    if sym_adj[u, v] > 0.0:
                        v_uv = self.edge_noise(u, v, d, r_idx, dtype=work_dtype, device=device)
                        corr[u] += v_uv
                        corr[v] -= v_uv
        self.last_correlated_noise = corr.detach().clone()

        weights = metropolis_hastings_weights(sym_adj)
        self.last_weights = weights
        x_half = flat_models - float(lr) * (eff_grads + corr)
        x_next = torch.from_numpy(weights).to(device=device, dtype=work_dtype) @ x_half
        out = _unflatten_models(x_next, specs, kind)

        if not np.any(mask):
            step_rdp = [0.0] * len(self.orders)
        elif self.sigma_ind == 0.0:
            step_rdp = [math.inf] * len(self.orders)
        else:
            if np.all(mask):
                eval_adj = sym_adj
            else:
                active_idx = np.flatnonzero(mask)
                eval_adj = sym_adj[np.ix_(active_idx, active_idx)]
            step_rdp = decor_rdp_per_round(
                eval_adj,
                clip_norm=self.clip_norm,
                sigma_ind=self.sigma_ind,
                sigma_cor=self.sigma_cor,
                orders=self.orders,
                adjacency=self.adjacency,
                threat=self.threat,
                exact=self.exact_rdp,
            )

        self._seen_rounds.add(r_idx)
        self._rdp_cumulative = self._rdp_cumulative + np.asarray(step_rdp, dtype=np.float64)
        self._round_rdp_history.append(
            {
                "round_idx": r_idx,
                "active_nodes": int(np.sum(mask)),
                "num_active_edges": int(np.sum(sym_adj > 0.0)) // 2,
                "step_rdp": list(step_rdp),
            }
        )
        return out
