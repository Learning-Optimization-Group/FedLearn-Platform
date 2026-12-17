"""IDFT-inspired orthogonal-projection influence disentanglement for federated unlearning."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Sequence

import numpy as np

from .sifu import _to_numpy_dict

if TYPE_CHECKING:
    from fedlearn.server.update_recorder import ClientUpdateRecorder


@dataclass(frozen=True)
class IDFTConfig:
    """Configuration for orthogonal-projection influence disentanglement."""

    mode: Literal["disentangled", "orthogonal_complement", "naive_subtract"] = "disentangled"
    perp_strength: float = 1.0
    parallel_damping: float = 0.0
    rcond: float = 1e-7
    layerwise: bool = False
    granularity: Literal["per_client", "per_round"] = "per_client"

    def __post_init__(self) -> None:
        if self.mode not in ("disentangled", "orthogonal_complement", "naive_subtract"):
            raise ValueError("mode must be 'disentangled', 'orthogonal_complement', or 'naive_subtract'")
        if not 0.0 <= self.perp_strength <= 2.0 or not math.isfinite(self.perp_strength):
            raise ValueError("perp_strength must be finite in [0, 2]")
        if not 0.0 <= self.parallel_damping <= 1.0 or not math.isfinite(self.parallel_damping):
            raise ValueError("parallel_damping must be finite in [0, 1]")
        if self.rcond < 0.0 or not math.isfinite(self.rcond):
            raise ValueError("rcond must be finite and non-negative")
        if self.granularity not in ("per_client", "per_round"):
            raise ValueError("granularity must be 'per_client' or 'per_round'")


@dataclass(frozen=True)
class IDFTResult:
    """Structured result and geometric diagnostics from IDFT influence disentanglement."""

    forgotten_clients: tuple[str, ...]
    retained_clients: tuple[str, ...]
    mode: str
    forgotten_norm: float
    orthogonal_removed_norm: float
    retained_aligned_norm: float
    disentanglement_ratio: float
    retained_subspace_rank: int
    orthogonality_residual: float
    unlearned_parameters: Dict[str, np.ndarray]
    certified: bool = False
    epsilon: Optional[float] = None
    delta: Optional[float] = None
    sigma: float = 0.0

    def to_dict(self) -> dict:
        return {
            "method": "IDFT",
            "forgotten_clients": list(self.forgotten_clients),
            "retained_clients": list(self.retained_clients),
            "mode": self.mode,
            "forgotten_norm": self.forgotten_norm,
            "orthogonal_removed_norm": self.orthogonal_removed_norm,
            "retained_aligned_norm": self.retained_aligned_norm,
            "disentanglement_ratio": self.disentanglement_ratio,
            "retained_subspace_rank": self.retained_subspace_rank,
            "orthogonality_residual": self.orthogonality_residual,
            "certified": self.certified,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "sigma": self.sigma,
        }


def _orthonormal_basis(columns: list[np.ndarray], *, rcond: float) -> np.ndarray:
    """Compute an orthonormal basis Q (D, rank) for span(columns) via thin SVD in float64."""
    if not columns:
        return np.zeros((0, 0), dtype=np.float64)
    mat = np.column_stack([np.asarray(c, dtype=np.float64).reshape(-1) for c in columns])
    if mat.size == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    tol = max(rcond * s[0], np.finfo(np.float64).eps * max(mat.shape) * s[0])
    rank = int(np.sum(s > tol))
    return u[:, :rank]


def _flatten_params(params: Dict[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    return np.concatenate([params[k].astype(np.float64).reshape(-1) for k in keys])


def _unflatten_params(
    vec: np.ndarray, keys: Sequence[str], shapes: Dict[str, tuple[int, ...]]
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    offset = 0
    for k in keys:
        shape = shapes[k]
        size = int(np.prod(shape, dtype=np.int64))
        out[k] = vec[offset : offset + size].reshape(shape).astype(np.float32)
        offset += size
    return out


class IDFTUnlearner:
    """Disentangles forgotten clients' updates from the retained client subspace via SVD projection."""

    def __init__(self, config: Optional[IDFTConfig] = None) -> None:
        self.config = config if config is not None else IDFTConfig()
        # List of (round_number, client_id, weight, delta_dict)
        self._records: list[tuple[int, str, float, Dict[str, np.ndarray]]] = []

    def record_update(
        self,
        round_number: int,
        client_id: str,
        update_delta: Dict[str, Any],
        *,
        weight: float = 1.0,
    ) -> None:
        """Register one client's parameter update delta (with aggregation weight) for round `round_number`."""
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("weight must be finite and non-negative")
        self._records.append((int(round_number), str(client_id), w, _to_numpy_dict(update_delta)))

    @classmethod
    def from_recorder(
        cls,
        recorder: ClientUpdateRecorder,
        *,
        config: Optional[IDFTConfig] = None,
        updates_are_deltas: bool = False,
        weight_by_examples: bool = True,
    ) -> IDFTUnlearner:
        """Construct an IDFTUnlearner from a ClientUpdateRecorder with model updates and checkpoints."""
        unlearner = cls(config=config)
        all_rounds = sorted(
            {
                d.round_number
                for cid in recorder.all_client_ids()
                for d in recorder.get_client_history(cid)
            }
        )
        for r in all_rounds:
            digests = [d for d in recorder.get_round_digests(r) if d.kind == "model"]
            if not digests:
                continue
            total_ex = sum(max(1, d.num_examples) for d in digests)
            prior_state: Optional[Dict[str, np.ndarray]] = None
            if not updates_are_deltas:
                ckpt = recorder.get_checkpoint(r - 1)
                if ckpt is None:
                    raise ValueError(
                        f"checkpoint for round {r - 1} is required to recover client deltas when updates_are_deltas=False"
                    )
                _, prior_state = recorder.rollback_to_checkpoint(r - 1)

            for d in digests:
                client_state = recorder.load_client_update(r, d.client_id)
                if prior_state is not None:
                    if set(client_state.keys()) != set(prior_state.keys()):
                        raise ValueError(
                            f"parameter keys mismatch in round {r} for client {d.client_id!r}: "
                            f"expected {sorted(prior_state.keys())}, got {sorted(client_state.keys())}"
                        )
                    for k in client_state:
                        if tuple(client_state[k].shape) != tuple(prior_state[k].shape):
                            raise ValueError(
                                f"parameter shape mismatch for {k!r} in round {r} for client {d.client_id!r}: "
                                f"{tuple(client_state[k].shape)} != {tuple(prior_state[k].shape)}"
                            )
                    delta = {k: client_state[k] - prior_state[k] for k in client_state}
                else:
                    delta = client_state
                weight = (max(1, d.num_examples) / float(total_ex)) if weight_by_examples else (1.0 / len(digests))
                unlearner.record_update(r, d.client_id, delta, weight=weight)
        return unlearner

    def _collect_subspace_vectors(
        self,
        forgotten: set[str],
        keys: Sequence[str],
    ) -> tuple[list[np.ndarray], list[np.ndarray], tuple[str, ...]]:
        forgotten_cols: list[np.ndarray] = []
        retained_cols: list[np.ndarray] = []
        retained_ids: set[str] = set()

        if self.config.granularity == "per_client":
            by_client: dict[str, np.ndarray] = {}
            for _, cid, weight, delta in self._records:
                vec = weight * _flatten_params(delta, keys)
                if cid in by_client:
                    by_client[cid] = by_client[cid] + vec
                else:
                    by_client[cid] = vec
            for cid, vec in sorted(by_client.items()):
                if cid in forgotten:
                    forgotten_cols.append(vec)
                else:
                    retained_cols.append(vec)
                    retained_ids.add(cid)
        else:
            for _, cid, weight, delta in self._records:
                vec = weight * _flatten_params(delta, keys)
                if cid in forgotten:
                    forgotten_cols.append(vec)
                else:
                    retained_cols.append(vec)
                    retained_ids.add(cid)
        return forgotten_cols, retained_cols, tuple(sorted(retained_ids))

    def _disentangle_vectors(
        self,
        global_vec: np.ndarray,
        forgotten_cols: list[np.ndarray],
        retained_cols: list[np.ndarray],
        anchor_vec: Optional[np.ndarray],
    ) -> tuple[np.ndarray, float, float, float, int, float]:
        dim = global_vec.shape[0]
        u_f = np.sum(forgotten_cols, axis=0) if forgotten_cols else np.zeros(dim, dtype=np.float64)
        forgotten_norm = float(np.linalg.norm(u_f))

        q_r = _orthonormal_basis(retained_cols, rcond=self.config.rcond) if retained_cols else np.zeros((dim, 0))
        rank_r = q_r.shape[1]

        if rank_r > 0:
            u_f_parallel = q_r @ (q_r.T @ u_f)
        else:
            u_f_parallel = np.zeros(dim, dtype=np.float64)
        u_f_perp = u_f - u_f_parallel

        if self.config.mode == "naive_subtract":
            removed = u_f
            orth_removed_norm = float(np.linalg.norm(u_f_perp))
            residual = float(np.linalg.norm(q_r.T @ u_f_perp)) if rank_r > 0 else 0.0
        elif self.config.mode == "disentangled":
            removed = self.config.perp_strength * u_f_perp + self.config.parallel_damping * u_f_parallel
            orth_removed_norm = float(np.linalg.norm(u_f_perp))
            residual = float(np.linalg.norm(q_r.T @ u_f_perp)) if rank_r > 0 else 0.0
        else:
            # orthogonal_complement: project out the orthogonal forgotten subspace from (w_global - w_anchor).
            if rank_r > 0:
                orth_f_cols = [col - q_r @ (q_r.T @ col) for col in forgotten_cols]
            else:
                orth_f_cols = list(forgotten_cols)
            q_f_perp = _orthonormal_basis(orth_f_cols, rcond=self.config.rcond) if orth_f_cols else np.zeros((dim, 0))
            delta_global = global_vec - anchor_vec if anchor_vec is not None else global_vec
            removed = q_f_perp @ (q_f_perp.T @ delta_global) if q_f_perp.shape[1] > 0 else np.zeros(dim, dtype=np.float64)
            orth_removed_norm = float(np.linalg.norm(removed))
            residual = float(np.linalg.norm(q_r.T @ removed)) if rank_r > 0 else 0.0

        unlearned = global_vec - removed
        retained_aligned_norm = float(np.linalg.norm(u_f_parallel))
        return unlearned, forgotten_norm, orth_removed_norm, retained_aligned_norm, rank_r, residual

    def unlearn(
        self,
        global_parameters: Dict[str, Any],
        target_clients: Sequence[str] | str,
        *,
        anchor_parameters: Optional[Dict[str, Any]] = None,
    ) -> IDFTResult:
        """Disentangle and remove forgotten client influence from `global_parameters`."""
        forgotten = (target_clients,) if isinstance(target_clients, str) else tuple(str(c) for c in target_clients)
        if not forgotten:
            raise ValueError("target_clients must be non-empty")
        forgotten_set = set(forgotten)

        g_dict = _to_numpy_dict(global_parameters)
        keys = sorted(g_dict.keys())
        shapes = {k: tuple(g_dict[k].shape) for k in keys}
        a_dict = _to_numpy_dict(anchor_parameters) if anchor_parameters is not None else None
        if a_dict is not None and set(a_dict.keys()) != set(keys):
            raise ValueError("anchor_parameters keys must match global_parameters")

        if not self._records:
            raise ValueError("no client update records available for IDFT unlearning")
        for _, _, _, delta in self._records:
            if set(delta.keys()) != set(keys) or any(tuple(delta[k].shape) != shapes[k] for k in keys):
                raise ValueError("client update parameter keys/shapes do not match global_parameters")

        if not self.config.layerwise:
            forgotten_cols, retained_cols, retained_ids = self._collect_subspace_vectors(forgotten_set, keys)
            if not forgotten_cols:
                raise ValueError("none of the target_clients participated in recorded updates")
            global_vec = _flatten_params(g_dict, keys)
            anchor_vec = _flatten_params(a_dict, keys) if a_dict is not None else None
            unlearned_vec, f_norm, orth_norm, par_norm, rank_r, residual = self._disentangle_vectors(
                global_vec, forgotten_cols, retained_cols, anchor_vec
            )
            unlearned_dict = _unflatten_params(unlearned_vec, keys, shapes)
        else:
            unlearned_dict = {}
            f_sq = 0.0
            orth_sq = 0.0
            par_sq = 0.0
            res_sq = 0.0
            max_rank = 0
            retained_ids_set: set[str] = set()
            has_forgotten = False
            for k in keys:
                f_cols, r_cols, r_ids = self._collect_subspace_vectors(forgotten_set, [k])
                retained_ids_set.update(r_ids)
                if f_cols:
                    has_forgotten = True
                g_vec = g_dict[k].astype(np.float64).reshape(-1)
                a_vec = a_dict[k].astype(np.float64).reshape(-1) if a_dict is not None else None
                u_vec, fn, on, pn, rk, rs = self._disentangle_vectors(g_vec, f_cols, r_cols, a_vec)
                unlearned_dict[k] = u_vec.reshape(shapes[k]).astype(np.float32)
                f_sq += fn * fn
                orth_sq += on * on
                par_sq += pn * pn
                res_sq += rs * rs
                max_rank = max(max_rank, rk)
            if not has_forgotten:
                raise ValueError("none of the target_clients participated in recorded updates")
            retained_ids = tuple(sorted(retained_ids_set))
            f_norm = math.sqrt(f_sq)
            orth_norm = math.sqrt(orth_sq)
            par_norm = math.sqrt(par_sq)
            rank_r = max_rank
            residual = math.sqrt(res_sq)

        ratio = orth_norm / max(f_norm, 1e-12)
        return IDFTResult(
            forgotten_clients=forgotten,
            retained_clients=retained_ids,
            mode=self.config.mode,
            forgotten_norm=f_norm,
            orthogonal_removed_norm=orth_norm,
            retained_aligned_norm=par_norm,
            disentanglement_ratio=min(1.0, ratio),
            retained_subspace_rank=rank_r,
            orthogonality_residual=residual,
            unlearned_parameters=unlearned_dict,
        )
