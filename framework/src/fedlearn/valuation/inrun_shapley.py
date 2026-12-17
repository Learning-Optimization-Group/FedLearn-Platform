"""Zero-retraining first- and second-order In-Run Data Shapley (Wang et al., ICLR '25)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Literal, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from fedlearn.server.update_recorder import ClientUpdateRecorder


def _to_numpy_dict(parameters: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty mapping of parameter names to arrays/tensors")
    out: Dict[str, np.ndarray] = {}
    for key, value in parameters.items():
        arr = value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value, dtype=np.float32)
        out[str(key)] = np.ascontiguousarray(arr, dtype=np.float32)
    return out


def _flatten_any(value: Any, keys: Optional[Sequence[str]] = None) -> tuple[np.ndarray, Optional[tuple[str, ...]]]:
    """Flatten a numpy array, torch-like tensor, or parameter dict to a 1D float64 vector."""
    if isinstance(value, dict):
        ordered_keys = tuple(keys) if keys is not None else tuple(sorted(value.keys()))
        if set(value.keys()) != set(ordered_keys):
            raise ValueError("parameter dict keys do not match expected parameter layout")
        converted = _to_numpy_dict(value)
        vec = np.concatenate([converted[k].astype(np.float64).reshape(-1) for k in ordered_keys])
        return vec, ordered_keys
    if hasattr(value, "detach"):
        arr = value.detach().cpu().numpy().astype(np.float64).reshape(-1)
    else:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return arr, None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


@dataclass(frozen=True)
class ValuationConfig:
    """Configuration for In-Run Data Shapley attribution and anomaly detection."""

    order: Literal[1, 2] = 2
    update_kind: Literal["delta", "gradient"] = "delta"
    default_step_scale: float = 1.0
    fd_epsilon: float = 1e-4
    freerider_norm_ratio: float = 0.05
    freerider_shapley_ratio: float = 0.05
    min_update_norm: float = 1e-8
    enable_copycat_detection: bool = True
    copycat_cosine_threshold: float = 0.9995
    poisoner_negative_fraction: float = 0.60
    poisoner_cosine_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.order not in (1, 2):
            raise ValueError("In-Run Data Shapley order must be 1 or 2")
        if self.update_kind not in ("delta", "gradient"):
            raise ValueError("update_kind must be 'delta' or 'gradient'")
        if self.default_step_scale <= 0.0 or not math.isfinite(self.default_step_scale):
            raise ValueError("default_step_scale must be finite and positive")
        if self.fd_epsilon <= 0.0 or not math.isfinite(self.fd_epsilon):
            raise ValueError("fd_epsilon must be finite and positive")
        if not 0.0 <= self.freerider_norm_ratio <= 1.0:
            raise ValueError("freerider_norm_ratio must lie in [0, 1]")
        if not 0.0 <= self.freerider_shapley_ratio <= 1.0:
            raise ValueError("freerider_shapley_ratio must lie in [0, 1]")
        if not 0.0 < self.poisoner_negative_fraction <= 1.0:
            raise ValueError("poisoner_negative_fraction must lie in (0, 1]")


@dataclass(frozen=True)
class RoundValuation:
    """Per-round Shapley values and Taylor efficiency diagnostics."""

    round_number: int
    order_used: int
    client_shapley: Dict[str, float]
    first_order_shapley: Dict[str, float]
    second_order_shapley: Dict[str, float]
    predicted_val_utility_gain: float
    val_gradient_norm: float
    client_norms: Dict[str, float]
    client_val_alignments: Dict[str, float]

    def to_dict(self) -> dict:
        return {
            "round_number": self.round_number,
            "order_used": self.order_used,
            "client_shapley": dict(self.client_shapley),
            "first_order_shapley": dict(self.first_order_shapley),
            "second_order_shapley": dict(self.second_order_shapley),
            "predicted_val_utility_gain": self.predicted_val_utility_gain,
            "val_gradient_norm": self.val_gradient_norm,
            "client_norms": dict(self.client_norms),
            "client_val_alignments": dict(self.client_val_alignments),
        }


@dataclass(frozen=True)
class ClientValuation:
    """Cumulative attribution, normalized share, and contributor classification for one client."""

    client_id: str
    rounds_participated: int
    cumulative_shapley: float
    first_order_shapley: float
    second_order_shapley: float
    positive_share: float
    signed_share: float
    reward_share: float
    mean_update_norm: float
    mean_val_alignment: float
    negative_round_fraction: float
    mean_peer_cosine: float
    status: Literal["CONTRIBUTOR", "FREE_RIDER", "POISONER"]
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "client_id": self.client_id,
            "rounds_participated": self.rounds_participated,
            "cumulative_shapley": self.cumulative_shapley,
            "first_order_shapley": self.first_order_shapley,
            "second_order_shapley": self.second_order_shapley,
            "positive_share": self.positive_share,
            "signed_share": self.signed_share,
            "reward_share": self.reward_share,
            "mean_update_norm": self.mean_update_norm,
            "mean_val_alignment": self.mean_val_alignment,
            "negative_round_fraction": self.negative_round_fraction,
            "mean_peer_cosine": self.mean_peer_cosine,
            "status": self.status,
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class ShapleySummary:
    """Complete multi-round In-Run Data Shapley valuation report."""

    rounds_evaluated: int
    clients: Dict[str, ClientValuation]
    free_riders: tuple[str, ...]
    poisoners: tuple[str, ...]
    contributors: tuple[str, ...]
    total_cumulative_shapley: float
    per_round: tuple[RoundValuation, ...]

    def to_dict(self) -> dict:
        return {
            "rounds_evaluated": self.rounds_evaluated,
            "clients": {cid: cv.to_dict() for cid, cv in self.clients.items()},
            "free_riders": list(self.free_riders),
            "poisoners": list(self.poisoners),
            "contributors": list(self.contributors),
            "total_cumulative_shapley": self.total_cumulative_shapley,
            "per_round": [rv.to_dict() for rv in self.per_round],
        }


class InRunDataShapley:
    """Accumulates first- and second-order In-Run Data Shapley values across FL rounds."""

    def __init__(self, config: Optional[ValuationConfig] = None) -> None:
        self.config = config if config is not None else ValuationConfig()
        self._round_valuations: list[RoundValuation] = []
        self._cum_total: dict[str, float] = {}
        self._cum_first: dict[str, float] = {}
        self._cum_second: dict[str, float] = {}
        self._norms: dict[str, list[float]] = {}
        self._val_aligns: dict[str, list[float]] = {}
        self._peer_cosines: dict[str, list[float]] = {}
        self._round_scores: dict[str, list[float]] = {}
        self._param_keys: Optional[tuple[str, ...]] = None
        self._last_dim: int = 0

    def _compute_hvp(
        self,
        u_agg: np.ndarray,
        *,
        val_hessian: Optional[Any] = None,
        val_hessian_diag: Optional[Any] = None,
        hvp_fn: Optional[Callable[[np.ndarray], Any]] = None,
        val_grad_fn: Optional[Callable[[Any], Any]] = None,
        current_parameters: Optional[Any] = None,
    ) -> tuple[np.ndarray, int]:
        dim = u_agg.shape[0]
        if self.config.order == 1:
            return np.zeros(dim, dtype=np.float64), 1
        if val_hessian is not None:
            h_mat = np.asarray(val_hessian, dtype=np.float64)
            if h_mat.shape != (dim, dim):
                raise ValueError(f"val_hessian shape {h_mat.shape} does not match parameter dim {dim}")
            return h_mat @ u_agg, 2
        if val_hessian_diag is not None:
            h_diag, _ = _flatten_any(val_hessian_diag, self._param_keys)
            if h_diag.shape != (dim,):
                raise ValueError("val_hessian_diag dimension mismatch")
            return h_diag * u_agg, 2
        if hvp_fn is not None:
            hv_raw = hvp_fn(u_agg)
            hv, _ = _flatten_any(hv_raw, self._param_keys)
            return hv, 2
        if val_grad_fn is not None and current_parameters is not None:
            u_norm = float(np.linalg.norm(u_agg))
            if u_norm <= 1e-15:
                return np.zeros(dim, dtype=np.float64), 2
            d = u_agg / u_norm
            eps = self.config.fd_epsilon
            if isinstance(current_parameters, dict):
                base = _to_numpy_dict(current_parameters)
                keys = self._param_keys or tuple(sorted(base.keys()))
                pos_dict: dict[str, np.ndarray] = {}
                neg_dict: dict[str, np.ndarray] = {}
                offset = 0
                for k in keys:
                    sz = int(base[k].size)
                    delta_k = (eps * d[offset : offset + sz]).reshape(base[k].shape)
                    pos_dict[k] = (base[k].astype(np.float64) + delta_k).astype(np.float32)
                    neg_dict[k] = (base[k].astype(np.float64) - delta_k).astype(np.float32)
                    offset += sz
                g_pos, _ = _flatten_any(val_grad_fn(pos_dict), keys)
                g_neg, _ = _flatten_any(val_grad_fn(neg_dict), keys)
            else:
                base_vec, _ = _flatten_any(current_parameters)
                g_pos, _ = _flatten_any(val_grad_fn(base_vec + eps * d))
                g_neg, _ = _flatten_any(val_grad_fn(base_vec - eps * d))
            return u_norm * (g_pos - g_neg) / (2.0 * eps), 2
        return np.zeros(dim, dtype=np.float64), 1

    def record_round(
        self,
        round_number: int,
        client_updates: Dict[str, Any],
        val_gradient: Any,
        *,
        client_weights: Optional[Dict[str, float]] = None,
        step_scale: Optional[float] = None,
        val_hessian: Optional[Any] = None,
        val_hessian_diag: Optional[Any] = None,
        hvp_fn: Optional[Callable[[np.ndarray], Any]] = None,
        val_grad_fn: Optional[Callable[[Any], Any]] = None,
        current_parameters: Optional[Any] = None,
    ) -> RoundValuation:
        """Compute and accumulate first- and second-order In-Run Data Shapley for one round."""
        if not client_updates:
            raise ValueError("client_updates must be non-empty")

        g_val, keys = _flatten_any(val_gradient, self._param_keys)
        if keys is not None and self._param_keys is None:
            self._param_keys = keys
        dim = g_val.shape[0]
        self._last_dim = dim
        if not np.isfinite(g_val).all():
            raise ValueError("validation gradient contains non-finite values")

        scale = self.config.default_step_scale if step_scale is None else float(step_scale)
        effective_steps: dict[str, np.ndarray] = {}
        raw_norms: dict[str, float] = {}

        for cid, upd in sorted(client_updates.items()):
            vec, upd_keys = _flatten_any(upd, self._param_keys)
            if upd_keys is not None and self._param_keys is None:
                self._param_keys = upd_keys
            if vec.shape != (dim,):
                raise ValueError(f"client {cid!r} update dimension {vec.shape[0]} != {dim}")
            if not np.isfinite(vec).all():
                raise ValueError(f"client {cid!r} update contains non-finite values")
            w = 1.0 if client_weights is None else float(client_weights.get(cid, 1.0))
            if w < 0.0 or not math.isfinite(w):
                raise ValueError(f"invalid aggregation weight for client {cid!r}")
            raw_norms[cid] = float(np.linalg.norm(vec))
            u_i = (-scale * w * vec) if self.config.update_kind == "gradient" else (scale * w * vec)
            effective_steps[cid] = u_i

        u_agg = np.sum(list(effective_steps.values()), axis=0)
        hv, order_used = self._compute_hvp(
            u_agg,
            val_hessian=val_hessian,
            val_hessian_diag=val_hessian_diag,
            hvp_fn=hvp_fn,
            val_grad_fn=val_grad_fn,
            current_parameters=current_parameters,
        )

        descent_dir = -g_val
        g_norm = float(np.linalg.norm(g_val))
        num_clients = len(effective_steps)

        round_first: dict[str, float] = {}
        round_second: dict[str, float] = {}
        round_total: dict[str, float] = {}
        round_align: dict[str, float] = {}

        for cid, u_i in effective_steps.items():
            # First-order Shapley: -<nabla L_val(w_t), u_i>.
            phi1 = float(np.dot(descent_dir, u_i))
            # Second-order Shapley (Wang et al., ICLR '25): -0.5 <u_i, H_val u_agg>.
            phi2 = float(-0.5 * np.dot(u_i, hv)) if order_used == 2 else 0.0
            phi = phi1 + phi2
            align = _cosine(u_i, descent_dir)

            round_first[cid] = phi1
            round_second[cid] = phi2
            round_total[cid] = phi
            round_align[cid] = align

            self._cum_first[cid] = self._cum_first.get(cid, 0.0) + phi1
            self._cum_second[cid] = self._cum_second.get(cid, 0.0) + phi2
            self._cum_total[cid] = self._cum_total.get(cid, 0.0) + phi
            self._norms.setdefault(cid, []).append(raw_norms[cid])
            self._val_aligns.setdefault(cid, []).append(align)
            self._round_scores.setdefault(cid, []).append(phi)

            if num_clients >= 2:
                peer_sum = u_agg - u_i
                self._peer_cosines.setdefault(cid, []).append(_cosine(u_i, peer_sum))
            else:
                self._peer_cosines.setdefault(cid, []).append(0.0)

        predicted_gain = float(np.dot(descent_dir, u_agg) - 0.5 * np.dot(u_agg, hv))
        rv = RoundValuation(
            round_number=int(round_number),
            order_used=order_used,
            client_shapley=round_total,
            first_order_shapley=round_first,
            second_order_shapley=round_second,
            predicted_val_utility_gain=predicted_gain,
            val_gradient_norm=g_norm,
            client_norms=raw_norms,
            client_val_alignments=round_align,
        )
        self._round_valuations.append(rv)
        return rv

    def evaluate_from_recorder(
        self,
        recorder: ClientUpdateRecorder,
        val_gradients_by_round: Dict[int, Any],
        *,
        updates_are_deltas: bool = True,
        weight_by_examples: bool = True,
        hessian_diags_by_round: Optional[Dict[int, Any]] = None,
    ) -> ShapleySummary:
        """Compute In-Run Data Shapley directly over rounds recorded in a ClientUpdateRecorder."""
        rounds = sorted(val_gradients_by_round.keys())
        for r in rounds:
            digests = [d for d in recorder.get_round_digests(r) if d.kind == "model"]
            if not digests:
                continue
            total_ex = sum(max(1, d.num_examples) for d in digests)
            prior_state = None
            if not updates_are_deltas:
                _, prior_state = recorder.rollback_to_checkpoint(r - 1)
            updates: dict[str, dict[str, np.ndarray]] = {}
            weights: dict[str, float] = {}
            for d in digests:
                state = recorder.load_client_update(r, d.client_id)
                updates[d.client_id] = (
                    {k: state[k] - prior_state[k] for k in state} if prior_state is not None else state
                )
                weights[d.client_id] = (
                    max(1, d.num_examples) / float(total_ex) if weight_by_examples else 1.0 / len(digests)
                )
            h_diag = hessian_diags_by_round.get(r) if hessian_diags_by_round is not None else None
            self.record_round(
                r,
                updates,
                val_gradients_by_round[r],
                client_weights=weights,
                val_hessian_diag=h_diag,
            )
        return self.summarize()

    def summarize(self) -> ShapleySummary:
        """Compute cumulative Shapley shares, normalize attributions, and flag free-riders and poisoners."""
        if not self._cum_total:
            raise ValueError("no rounds have been evaluated yet")

        client_ids = sorted(self._cum_total.keys())
        mean_norms = {cid: float(np.mean(self._norms[cid])) for cid in client_ids}
        mean_peer_cosines = {
            cid: (float(np.mean(self._peer_cosines[cid])) if self._peer_cosines[cid] else 0.0)
            for cid in client_ids
        }
        median_norm = float(np.median(list(mean_norms.values()))) if mean_norms else 0.0
        median_peer_cos = float(np.median(list(mean_peer_cosines.values()))) if mean_peer_cosines else 0.0
        max_pos_phi = max((max(0.0, self._cum_total[cid]) for cid in client_ids), default=0.0)
        pos_sum = sum(max(0.0, self._cum_total[cid]) for cid in client_ids)
        abs_sum = sum(abs(self._cum_total[cid]) for cid in client_ids)

        preliminary_status: dict[str, Literal["CONTRIBUTOR", "FREE_RIDER", "POISONER"]] = {}
        client_flags: dict[str, tuple[str, ...]] = {}

        for cid in client_ids:
            cum_phi = self._cum_total[cid]
            scores = self._round_scores[cid]
            neg_frac = float(np.mean([s < 0.0 for s in scores])) if scores else 0.0
            mean_align = float(np.mean(self._val_aligns[cid])) if self._val_aligns[cid] else 0.0
            mean_peer_cos = mean_peer_cosines[cid]
            m_norm = mean_norms[cid]

            flags: list[str] = []
            status: Literal["CONTRIBUTOR", "FREE_RIDER", "POISONER"] = "CONTRIBUTOR"

            is_poisoner = (
                cum_phi < -1e-12
                and (
                    neg_frac >= self.config.poisoner_negative_fraction
                    or mean_align <= -self.config.poisoner_cosine_threshold
                )
            )
            if is_poisoner:
                status = "POISONER"
                flags.append("negative_cumulative_shapley")
                if neg_frac >= self.config.poisoner_negative_fraction:
                    flags.append("destructive_round_majority")
                if mean_align <= -self.config.poisoner_cosine_threshold:
                    flags.append("persistent_negative_val_alignment")
            else:
                norm_cutoff = max(self.config.min_update_norm, self.config.freerider_norm_ratio * median_norm)
                phi_cutoff = max(1e-12, self.config.freerider_shapley_ratio * max(max_pos_phi, 1e-12))
                near_zero = m_norm <= norm_cutoff and abs(cum_phi) <= phi_cutoff
                copycat = (
                    self.config.enable_copycat_detection
                    and self._last_dim >= 3
                    and len(client_ids) >= 3
                    and mean_peer_cos >= self.config.copycat_cosine_threshold
                    and median_peer_cos < self.config.copycat_cosine_threshold
                )
                if near_zero:
                    status = "FREE_RIDER"
                    flags.append("near_zero_contribution")
                if copycat:
                    status = "FREE_RIDER"
                    flags.append("collinear_copycat_redundancy")

            preliminary_status[cid] = status
            client_flags[cid] = tuple(flags)

        eligible_pos_sum = sum(
            max(0.0, self._cum_total[cid])
            for cid in client_ids
            if preliminary_status[cid] == "CONTRIBUTOR"
        )

        clients_out: dict[str, ClientValuation] = {}
        free_riders: list[str] = []
        poisoners: list[str] = []
        contributors: list[str] = []

        for cid in client_ids:
            cum_phi = self._cum_total[cid]
            scores = self._round_scores[cid]
            neg_frac = float(np.mean([s < 0.0 for s in scores])) if scores else 0.0
            mean_align = float(np.mean(self._val_aligns[cid])) if self._val_aligns[cid] else 0.0
            mean_peer_cos = float(np.mean(self._peer_cosines[cid])) if self._peer_cosines[cid] else 0.0
            status = preliminary_status[cid]

            pos_share = (max(0.0, cum_phi) / pos_sum) if pos_sum > 0.0 else 0.0
            signed_share = (cum_phi / abs_sum) if abs_sum > 0.0 else 0.0
            if status == "CONTRIBUTOR" and eligible_pos_sum > 0.0:
                reward_share = max(0.0, cum_phi) / eligible_pos_sum
            else:
                reward_share = 0.0

            if status == "FREE_RIDER":
                free_riders.append(cid)
            elif status == "POISONER":
                poisoners.append(cid)
            else:
                contributors.append(cid)

            clients_out[cid] = ClientValuation(
                client_id=cid,
                rounds_participated=len(scores),
                cumulative_shapley=cum_phi,
                first_order_shapley=self._cum_first[cid],
                second_order_shapley=self._cum_second[cid],
                positive_share=pos_share,
                signed_share=signed_share,
                reward_share=reward_share,
                mean_update_norm=mean_norms[cid],
                mean_val_alignment=mean_align,
                negative_round_fraction=neg_frac,
                mean_peer_cosine=mean_peer_cos,
                status=status,
                flags=client_flags[cid],
            )

        return ShapleySummary(
            rounds_evaluated=len(self._round_valuations),
            clients=clients_out,
            free_riders=tuple(free_riders),
            poisoners=tuple(poisoners),
            contributors=tuple(contributors),
            total_cumulative_shapley=float(sum(self._cum_total.values())),
            per_round=tuple(self._round_valuations),
        )
