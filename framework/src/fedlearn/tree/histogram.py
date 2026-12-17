"""Federated shared-histogram split aggregation, quantile sketches, and DP split histograms."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Sequence

import numpy as np

from .data import validate_features_and_labels
from .model import (
    MAX_TREE_DEPTH,
    canonical,
    extract_model_metadata,
    inject_trees,
    load_model,
)
from .schema import BINARY_OBJECTIVE, objective_task_type

_F32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class FeatureSketch:
    """Compact quantile summary of one client's non-missing values for a single feature."""

    quantiles: tuple[float, ...]
    min_val: float
    max_val: float
    count: int
    nan_count: int

    def to_dict(self) -> dict:
        return {
            "quantiles": list(self.quantiles),
            "min_val": self.min_val,
            "max_val": self.max_val,
            "count": self.count,
            "nan_count": self.nan_count,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> FeatureSketch:
        return cls(
            quantiles=tuple(float(v) for v in payload["quantiles"]),
            min_val=float(payload["min_val"]),
            max_val=float(payload["max_val"]),
            count=int(payload["count"]),
            nan_count=int(payload["nan_count"]),
        )


def build_feature_sketches(
    features: np.ndarray,
    *,
    sketch_points: int = 256,
    missing_policy: str = "reject",
) -> list[FeatureSketch]:
    """Compute per-feature quantile sketches on local client data without exporting raw rows."""
    if type(sketch_points) is not int or not 2 <= sketch_points <= 4096:
        raise ValueError("sketch_points must be an integer in [2, 4096]")
    x, _ = validate_features_and_labels(features, None, missing_policy=missing_policy)
    sketches: list[FeatureSketch] = []
    for col_idx in range(x.shape[1]):
        col = x[:, col_idx].astype("float64")
        nan_mask = np.isnan(col)
        nan_count = int(np.sum(nan_mask))
        valid = col[~nan_mask]
        count = int(valid.size)
        if count == 0:
            sketches.append(FeatureSketch(quantiles=(), min_val=0.0, max_val=0.0, count=0, nan_count=nan_count))
            continue
        sorted_vals = np.sort(valid)
        if count <= sketch_points:
            pts = sorted_vals
        else:
            probs = np.linspace(0.0, 1.0, sketch_points)
            pts = np.quantile(sorted_vals, probs, method="linear")
        sketches.append(
            FeatureSketch(
                quantiles=tuple(float(v) for v in pts),
                min_val=float(sorted_vals[0]),
                max_val=float(sorted_vals[-1]),
                count=count,
                nan_count=nan_count,
            )
        )
    return sketches


def merge_sketches_to_bins(
    client_sketches: Sequence[Sequence[FeatureSketch]],
    *,
    max_bins: int = 32,
) -> list[list[float]]:
    """Merge per-client quantile sketches into global split threshold edges per feature."""
    if type(max_bins) is not int or not 2 <= max_bins <= 512:
        raise ValueError("max_bins must be an integer in [2, 512]")
    if not client_sketches:
        raise ValueError("cannot merge empty client sketches")
    num_features = len(client_sketches[0])
    if num_features < 1 or any(len(s) != num_features for s in client_sketches):
        raise ValueError("all client sketches must match the feature count")

    bin_edges: list[list[float]] = []
    for feat_idx in range(num_features):
        pooled_vals: list[float] = []
        pooled_weights: list[float] = []
        for sketches in client_sketches:
            sk = sketches[feat_idx]
            if sk.count <= 0 or not sk.quantiles:
                continue
            weight = float(sk.count) / float(len(sk.quantiles))
            pooled_vals.extend(sk.quantiles)
            pooled_weights.extend([weight] * len(sk.quantiles))
        if not pooled_vals:
            bin_edges.append([])
            continue
        vals = np.asarray(pooled_vals, dtype="float64")
        weights = np.asarray(pooled_weights, dtype="float64")
        order = np.argsort(vals, kind="mergesort")
        vals = vals[order]
        weights = weights[order]
        unique_vals, inverse = np.unique(vals, return_inverse=True)
        if unique_vals.size <= 1:
            bin_edges.append([])
            continue
        if unique_vals.size <= max_bins:
            # Exact midpoints between adjacent distinct values.
            mids = 0.5 * (unique_vals[:-1] + unique_vals[1:])
            bin_edges.append([float(v) for v in mids])
            continue
        agg_weights = np.bincount(inverse, weights=weights)
        cum = np.cumsum(agg_weights)
        total = cum[-1]
        targets = np.linspace(0.0, total, max_bins + 1)[1:-1]
        indices = np.searchsorted(cum, targets, side="left")
        indices = np.clip(indices, 0, unique_vals.size - 2)
        mids = 0.5 * (unique_vals[indices] + unique_vals[indices + 1])
        deduped = np.unique(mids)
        bin_edges.append([float(v) for v in deduped])
    return bin_edges


def encode_sketch_payload(sketches: Sequence[FeatureSketch]) -> bytes:
    """Serialize client feature sketches into compact deterministic JSON bytes."""
    payload = {"codec": "histogram-sketch-v1", "sketches": [s.to_dict() for s in sketches]}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def decode_sketch_payload(blob: bytes) -> list[FeatureSketch]:
    """Deserialize and validate client feature sketches."""
    payload = json.loads(blob.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("codec") != "histogram-sketch-v1":
        raise ValueError("invalid histogram sketch payload codec")
    raw_sketches = payload.get("sketches")
    if not isinstance(raw_sketches, list) or not raw_sketches:
        raise ValueError("histogram sketch payload missing feature sketches")
    return [FeatureSketch.from_dict(item) for item in raw_sketches]


def compute_gradients_hessians(
    margins: np.ndarray,
    labels: np.ndarray,
    *,
    objective: str = BINARY_OBJECTIVE,
    num_classes: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sample first and second derivatives (G, H) of shape (N, output_dim)."""
    task = objective_task_type(objective)
    y = np.asarray(labels, dtype="float64")
    if task == "binary":
        m = np.asarray(margins, dtype="float64").reshape(-1)
        p = 1.0 / (1.0 + np.exp(-np.clip(m, -80.0, 80.0)))
        g = (p - y).reshape(-1, 1)
        h = np.maximum(p * (1.0 - p), 1e-16).reshape(-1, 1)
        return g, h
    if task == "regression":
        m = np.asarray(margins, dtype="float64").reshape(-1)
        g = (m - y).reshape(-1, 1)
        h = np.ones((len(y), 1), dtype="float64")
        return g, h
    k = num_classes if num_classes >= 2 else int(np.max(y)) + 1
    m = np.asarray(margins, dtype="float64").reshape(len(y), k)
    shifted = m - np.max(m, axis=1, keepdims=True)
    exp_m = np.exp(np.clip(shifted, -80.0, 80.0))
    probs = exp_m / np.sum(exp_m, axis=1, keepdims=True)
    y_int = y.astype(np.int64)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y_int] = 1.0
    g = probs - one_hot
    # Diagonal softmax Hessian matches XGBoost's standard 2 * p_k * (1 - p_k) upper bound.
    h = np.maximum(2.0 * probs * (1.0 - probs), 1e-16)
    return g, h


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def calibrate_gaussian_sigma_analytic(
    sensitivity: float,
    epsilon: float,
    delta: float,
) -> float:
    """Exact Balle & Wang (ICML '18) analytic Gaussian mechanism calibration using stdlib math."""
    if sensitivity < 0.0 or not math.isfinite(sensitivity):
        raise ValueError("sensitivity must be non-negative and finite")
    if sensitivity == 0.0:
        return 0.0
    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    if not 0.0 < delta < 1.0 or not math.isfinite(delta):
        raise ValueError("delta must lie strictly in (0, 1)")

    def delta_at(alpha: float) -> float:
        if alpha <= 0.0:
            return 0.0
        term1 = _normal_cdf(alpha * 0.5 - epsilon / alpha)
        term2 = math.exp(epsilon) * _normal_cdf(-alpha * 0.5 - epsilon / alpha)
        return term1 - term2

    lo = 0.0
    hi = max(1.0, math.sqrt(2.0 * epsilon))
    while delta_at(hi) <= delta:
        lo = hi
        hi *= 2.0
        if hi > 1e6:
            break
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if delta_at(mid) <= delta:
            lo = mid
        else:
            hi = mid
    alpha_star = max(lo, 1e-12)
    return float(sensitivity / alpha_star)


@dataclass(frozen=True)
class DPHistogramConfig:
    """Differential privacy configuration for federated split-histogram aggregation."""

    mechanism: str = "none"
    epsilon: float = 0.0
    delta: float = 0.0
    max_grad_abs: float = 1.0
    max_hess_abs: float = 1.0
    epsilon_split_ratio: float = 0.7
    clamp_hessian_nonneg: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.mechanism not in ("none", "laplace", "gaussian"):
            raise ValueError("DP mechanism must be 'none', 'laplace', or 'gaussian'")
        if self.max_grad_abs <= 0.0 or self.max_hess_abs <= 0.0:
            raise ValueError("sensitivity clipping bounds max_grad_abs and max_hess_abs must be > 0")
        if not 0.0 < self.epsilon_split_ratio < 1.0:
            raise ValueError("epsilon_split_ratio must lie strictly in (0, 1)")
        if self.mechanism != "none":
            if self.epsilon <= 0.0 or not math.isfinite(self.epsilon):
                raise ValueError("DP epsilon must be positive when DP is enabled")
            if self.mechanism == "gaussian" and not 0.0 < self.delta < 1.0:
                raise ValueError("Gaussian DP requires delta strictly in (0, 1)")
            if self.mechanism == "laplace" and self.delta < 0.0:
                raise ValueError("Laplace DP delta must be non-negative")


@dataclass
class DPPrivacyAccountant:
    """Tracks cumulative (epsilon, delta) expenditure across histogram queries."""

    mechanism: str
    epsilon_spent: float = 0.0
    delta_spent: float = 0.0
    rho_spent: float = 0.0
    steps: list[dict] = field(default_factory=list)

    def allocate_step_noise(
        self,
        config: DPHistogramConfig,
        *,
        num_queries: int,
        target_delta: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Compute (sigma_g, sigma_h, step_eps, step_delta) for `num_queries` composed histograms.

        Within a single tree depth level, samples partition disjointly across active nodes
        (parallel composition), whereas features x outputs x queries compose sequentially.
        """
        if num_queries < 1:
            raise ValueError("num_queries must be >= 1")
        if config.mechanism == "none":
            return 0.0, 0.0, 0.0, 0.0

        if config.mechanism == "laplace":
            eps_per_query = config.epsilon / float(num_queries)
            eps_g = eps_per_query * config.epsilon_split_ratio
            eps_h = eps_per_query * (1.0 - config.epsilon_split_ratio)
            scale_g = config.max_grad_abs / eps_g
            scale_h = config.max_hess_abs / eps_h
            self.epsilon_spent += config.epsilon
            self.steps.append(
                {
                    "mechanism": "laplace",
                    "num_queries": num_queries,
                    "scale_g": scale_g,
                    "scale_h": scale_h,
                    "step_epsilon": config.epsilon,
                    "step_delta": 0.0,
                }
            )
            return scale_g, scale_h, config.epsilon, 0.0

        # Gaussian mechanism with exact zCDP composition over sequential queries.
        eff_delta = config.delta if target_delta is None else target_delta
        if not 0.0 < eff_delta < 1.0:
            raise ValueError("target_delta must lie in (0, 1) for Gaussian DP")
        # Solve rho + 2 * sqrt(rho * ln(1/delta)) = epsilon -> exact zCDP budget per round.
        log_inv_d = math.log(1.0 / eff_delta)
        # Quadratic formula in sqrt(rho): x^2 + 2*sqrt(L)*x - eps = 0 -> x = -sqrt(L) + sqrt(L + eps)
        sqrt_rho_total = -math.sqrt(log_inv_d) + math.sqrt(log_inv_d + config.epsilon)
        rho_total = max(sqrt_rho_total * sqrt_rho_total, 1e-16)
        rho_per_query = rho_total / float(num_queries)
        rho_g = rho_per_query * config.epsilon_split_ratio
        rho_h = rho_per_query * (1.0 - config.epsilon_split_ratio)
        # In zCDP, Gaussian mechanism with sensitivity Delta and noise sigma satisfies rho = Delta^2 / (2 * sigma^2).
        sigma_g = config.max_grad_abs / math.sqrt(2.0 * rho_g)
        sigma_h = config.max_hess_abs / math.sqrt(2.0 * rho_h)

        self.rho_spent += rho_total
        self.delta_spent = eff_delta
        self.epsilon_spent = self.rho_spent + 2.0 * math.sqrt(self.rho_spent * log_inv_d)
        self.steps.append(
            {
                "mechanism": "gaussian",
                "num_queries": num_queries,
                "sigma_g": sigma_g,
                "sigma_h": sigma_h,
                "step_rho": rho_total,
                "cumulative_epsilon": self.epsilon_spent,
                "delta": self.delta_spent,
            }
        )
        return sigma_g, sigma_h, config.epsilon, eff_delta


@dataclass
class NodeHistogram:
    """Aggregated or local (G, H) bin histograms for one (node_id, output_idx) pair."""

    node_id: int
    output_idx: int
    g_bins: list[list[float]]
    h_bins: list[list[float]]
    g_nan: list[float]
    h_nan: list[float]
    counts: list[list[int]] | None = None
    nan_counts: list[int] | None = None

    def to_dict(self) -> dict:
        data = {
            "node_id": self.node_id,
            "output_idx": self.output_idx,
            "g_bins": self.g_bins,
            "h_bins": self.h_bins,
            "g_nan": self.g_nan,
            "h_nan": self.h_nan,
        }
        if self.counts is not None:
            data["counts"] = self.counts
        if self.nan_counts is not None:
            data["nan_counts"] = self.nan_counts
        return data

    @classmethod
    def from_dict(cls, payload: dict) -> NodeHistogram:
        return cls(
            node_id=int(payload["node_id"]),
            output_idx=int(payload["output_idx"]),
            g_bins=[[float(v) for v in row] for row in payload["g_bins"]],
            h_bins=[[float(v) for v in row] for row in payload["h_bins"]],
            g_nan=[float(v) for v in payload["g_nan"]],
            h_nan=[float(v) for v in payload["h_nan"]],
            counts=[[int(v) for v in row] for row in payload["counts"]] if "counts" in payload else None,
            nan_counts=[int(v) for v in payload["nan_counts"]] if "nan_counts" in payload else None,
        )


@dataclass
class ClientHistogramBatch:
    """Client's local histogram contribution for one tree depth frontier."""

    round_number: int
    depth: int
    node_histograms: list[NodeHistogram]
    num_examples: int
    dp_applied: bool = False
    dp_epsilon_step: float = 0.0
    dp_delta_step: float = 0.0

    def to_dict(self) -> dict:
        return {
            "codec": "histogram-json-v1",
            "round_number": self.round_number,
            "depth": self.depth,
            "num_examples": self.num_examples,
            "dp_applied": self.dp_applied,
            "dp_epsilon_step": self.dp_epsilon_step,
            "dp_delta_step": self.dp_delta_step,
            "node_histograms": [nh.to_dict() for nh in self.node_histograms],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> ClientHistogramBatch:
        if payload.get("codec") != "histogram-json-v1":
            raise ValueError("invalid histogram batch codec")
        return cls(
            round_number=int(payload["round_number"]),
            depth=int(payload["depth"]),
            num_examples=int(payload["num_examples"]),
            dp_applied=bool(payload.get("dp_applied", False)),
            dp_epsilon_step=float(payload.get("dp_epsilon_step", 0.0)),
            dp_delta_step=float(payload.get("dp_delta_step", 0.0)),
            node_histograms=[NodeHistogram.from_dict(item) for item in payload["node_histograms"]],
        )


def encode_histogram_payload(batch: ClientHistogramBatch) -> bytes:
    """Encode a ClientHistogramBatch as deterministic JSON bytes."""
    return json.dumps(batch.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def decode_histogram_payload(blob: bytes) -> ClientHistogramBatch:
    """Decode and validate a ClientHistogramBatch from JSON bytes."""
    payload = json.loads(blob.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("histogram payload must be a JSON object")
    return ClientHistogramBatch.from_dict(payload)


def assign_samples_to_partial_tree(features: np.ndarray, partial_nodes: Sequence[dict]) -> np.ndarray:
    """Route feature rows through a partial tree structure to their current frontier node IDs."""
    n = features.shape[0]
    if not partial_nodes:
        return np.zeros(n, dtype=np.int64)
    node_map = {int(node["node_id"]): node for node in partial_nodes}
    assigned = np.zeros(n, dtype=np.int64)
    for row_idx in range(n):
        cur = 0
        while True:
            node = node_map.get(cur)
            if node is None or node.get("is_leaf", True) or node.get("left_child", -1) == -1:
                assigned[row_idx] = cur
                break
            feat_idx = int(node["split_feature"])
            val = float(features[row_idx, feat_idx])
            if math.isnan(val):
                cur = int(node["left_child"] if node["default_left"] else node["right_child"])
            elif val < float(node["threshold"]):
                cur = int(node["left_child"])
            else:
                cur = int(node["right_child"])
    return assigned


def privatize_node_histogram(
    hist: NodeHistogram,
    *,
    mechanism: str,
    scale_g: float,
    scale_h: float,
    rng: np.random.Generator,
    clamp_hessian_nonneg: bool = True,
    strip_counts: bool = True,
) -> NodeHistogram:
    """Inject calibrated Laplace or Gaussian DP noise into a NodeHistogram."""
    if mechanism == "none":
        return hist
    draw = rng.laplace if mechanism == "laplace" else rng.normal
    noised_g_bins: list[list[float]] = []
    noised_h_bins: list[list[float]] = []
    for row_g, row_h in zip(hist.g_bins, hist.h_bins):
        g_arr = np.asarray(row_g, dtype="float64") + draw(0.0, scale_g, size=len(row_g))
        h_arr = np.asarray(row_h, dtype="float64") + draw(0.0, scale_h, size=len(row_h))
        if clamp_hessian_nonneg:
            h_arr = np.maximum(h_arr, 0.0)
        noised_g_bins.append([float(v) for v in g_arr])
        noised_h_bins.append([float(v) for v in h_arr])
    g_nan_arr = np.asarray(hist.g_nan, dtype="float64") + draw(0.0, scale_g, size=len(hist.g_nan))
    h_nan_arr = np.asarray(hist.h_nan, dtype="float64") + draw(0.0, scale_h, size=len(hist.h_nan))
    if clamp_hessian_nonneg:
        h_nan_arr = np.maximum(h_nan_arr, 0.0)
    return NodeHistogram(
        node_id=hist.node_id,
        output_idx=hist.output_idx,
        g_bins=noised_g_bins,
        h_bins=noised_h_bins,
        g_nan=[float(v) for v in g_nan_arr],
        h_nan=[float(v) for v in h_nan_arr],
        counts=None if strip_counts else hist.counts,
        nan_counts=None if strip_counts else hist.nan_counts,
    )


def build_local_histograms(
    features: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    bin_edges: Sequence[Sequence[float]],
    *,
    active_node_ids: Sequence[int],
    sample_node_ids: np.ndarray | None = None,
    round_number: int = 1,
    depth: int = 0,
    output_indices: Sequence[int] | None = None,
    dp_config: DPHistogramConfig | None = None,
    rng: np.random.Generator | None = None,
    include_counts: bool = True,
    step_scales: tuple[float, float] | None = None,
) -> ClientHistogramBatch:
    """Build local (G, H) histograms per feature and active frontier node, with optional DP clipping + noise."""
    x = np.asarray(features, dtype="float32")
    g = np.asarray(gradients, dtype="float64")
    h = np.asarray(hessians, dtype="float64")
    if g.ndim == 1:
        g = g.reshape(-1, 1)
    if h.ndim == 1:
        h = h.reshape(-1, 1)
    n, num_features = x.shape
    out_dim = g.shape[1]
    if len(bin_edges) != num_features:
        raise ValueError("bin_edges length must match feature count")
    if sample_node_ids is None:
        sample_node_ids = np.zeros(n, dtype=np.int64)

    use_dp = dp_config is not None and dp_config.mechanism != "none"
    if use_dp:
        assert dp_config is not None
        g = np.clip(g, -dp_config.max_grad_abs, dp_config.max_grad_abs)
        h = np.clip(h, 0.0, dp_config.max_hess_abs)

    target_outputs = list(range(out_dim)) if output_indices is None else list(output_indices)
    edges_arrays = [np.asarray(edges, dtype="float64") for edges in bin_edges]

    raw_histograms: list[NodeHistogram] = []
    for node_id in active_node_ids:
        node_mask = sample_node_ids == node_id
        x_node = x[node_mask]
        for out_idx in target_outputs:
            g_node = g[node_mask, out_idx]
            h_node = h[node_mask, out_idx]
            g_bins: list[list[float]] = []
            h_bins: list[list[float]] = []
            g_nan: list[float] = []
            h_nan: list[float] = []
            counts: list[list[int]] = []
            nan_counts: list[int] = []
            for feat_idx in range(num_features):
                edges = edges_arrays[feat_idx]
                num_bins = len(edges) + 1
                if x_node.shape[0] == 0:
                    g_bins.append([0.0] * num_bins)
                    h_bins.append([0.0] * num_bins)
                    g_nan.append(0.0)
                    h_nan.append(0.0)
                    counts.append([0] * num_bins)
                    nan_counts.append(0)
                    continue
                col = x_node[:, feat_idx].astype("float64")
                nan_mask = np.isnan(col)
                valid_mask = ~nan_mask
                if np.any(valid_mask):
                    # Side="right" puts val < edge[b] in bin <= b, matching XGBoost's val < threshold left routing.
                    bin_ids = np.searchsorted(edges, col[valid_mask], side="right")
                    gb = np.bincount(bin_ids, weights=g_node[valid_mask], minlength=num_bins)
                    hb = np.bincount(bin_ids, weights=h_node[valid_mask], minlength=num_bins)
                    cb = np.bincount(bin_ids, minlength=num_bins)
                else:
                    gb = np.zeros(num_bins, dtype="float64")
                    hb = np.zeros(num_bins, dtype="float64")
                    cb = np.zeros(num_bins, dtype=np.int64)
                g_bins.append([float(v) for v in gb])
                h_bins.append([float(v) for v in hb])
                g_nan.append(float(np.sum(g_node[nan_mask])) if np.any(nan_mask) else 0.0)
                h_nan.append(float(np.sum(h_node[nan_mask])) if np.any(nan_mask) else 0.0)
                counts.append([int(v) for v in cb])
                nan_counts.append(int(np.sum(nan_mask)))

            raw_histograms.append(
                NodeHistogram(
                    node_id=int(node_id),
                    output_idx=int(out_idx),
                    g_bins=g_bins,
                    h_bins=h_bins,
                    g_nan=g_nan,
                    h_nan=h_nan,
                    counts=counts if include_counts else None,
                    nan_counts=nan_counts if include_counts else None,
                )
            )

    eps_step = 0.0
    delta_step = 0.0
    if use_dp:
        assert dp_config is not None
        local_rng = rng if rng is not None else np.random.default_rng(dp_config.seed)
        if step_scales is not None:
            scale_g, scale_h = step_scales
        else:
            acc = DPPrivacyAccountant(dp_config.mechanism)
            num_queries = max(1, num_features * len(target_outputs))
            scale_g, scale_h, eps_step, delta_step = acc.allocate_step_noise(
                dp_config, num_queries=num_queries
            )
        final_histograms = [
            privatize_node_histogram(
                nh,
                mechanism=dp_config.mechanism,
                scale_g=scale_g,
                scale_h=scale_h,
                rng=local_rng,
                clamp_hessian_nonneg=dp_config.clamp_hessian_nonneg,
                strip_counts=True,
            )
            for nh in raw_histograms
        ]
    else:
        final_histograms = raw_histograms

    return ClientHistogramBatch(
        round_number=round_number,
        depth=depth,
        node_histograms=final_histograms,
        num_examples=n,
        dp_applied=use_dp,
        dp_epsilon_step=eps_step,
        dp_delta_step=delta_step,
    )


def aggregate_histograms(batches: Sequence[ClientHistogramBatch]) -> dict[tuple[int, int], NodeHistogram]:
    """Sum client (G, H) bin histograms across the cohort for every (node_id, output_idx)."""
    if not batches:
        raise ValueError("cannot aggregate empty histogram batch list")
    totals: dict[tuple[int, int], NodeHistogram] = {}
    for batch in batches:
        for nh in batch.node_histograms:
            key = (nh.node_id, nh.output_idx)
            if key not in totals:
                totals[key] = NodeHistogram(
                    node_id=nh.node_id,
                    output_idx=nh.output_idx,
                    g_bins=[list(row) for row in nh.g_bins],
                    h_bins=[list(row) for row in nh.h_bins],
                    g_nan=list(nh.g_nan),
                    h_nan=list(nh.h_nan),
                    counts=[list(row) for row in nh.counts] if nh.counts is not None else None,
                    nan_counts=list(nh.nan_counts) if nh.nan_counts is not None else None,
                )
                continue
            acc = totals[key]
            if len(nh.g_bins) != len(acc.g_bins):
                raise ValueError("client histogram feature count mismatch")
            for f_idx in range(len(acc.g_bins)):
                if len(nh.g_bins[f_idx]) != len(acc.g_bins[f_idx]):
                    raise ValueError("client histogram bin count mismatch")
                for b_idx in range(len(acc.g_bins[f_idx])):
                    acc.g_bins[f_idx][b_idx] += nh.g_bins[f_idx][b_idx]
                    acc.h_bins[f_idx][b_idx] += nh.h_bins[f_idx][b_idx]
                acc.g_nan[f_idx] += nh.g_nan[f_idx]
                acc.h_nan[f_idx] += nh.h_nan[f_idx]
                if acc.counts is not None and nh.counts is not None:
                    for b_idx in range(len(acc.counts[f_idx])):
                        acc.counts[f_idx][b_idx] += nh.counts[f_idx][b_idx]
                else:
                    acc.counts = None
                if acc.nan_counts is not None and nh.nan_counts is not None:
                    acc.nan_counts[f_idx] += nh.nan_counts[f_idx]
                else:
                    acc.nan_counts = None
    return totals


def _soft_threshold(g_sum: float, reg_alpha: float) -> float:
    if g_sum > reg_alpha:
        return g_sum - reg_alpha
    if g_sum < -reg_alpha:
        return g_sum + reg_alpha
    return 0.0


def _leaf_score(g_sum: float, h_sum: float, reg_lambda: float, reg_alpha: float) -> float:
    denom = h_sum + reg_lambda
    if denom <= 0.0:
        return 0.0
    st = _soft_threshold(g_sum, reg_alpha)
    return 0.5 * (st * st) / denom


def _leaf_weight(g_sum: float, h_sum: float, reg_lambda: float, reg_alpha: float) -> float:
    denom = h_sum + reg_lambda
    if denom <= 0.0:
        return 0.0
    return -_soft_threshold(g_sum, reg_alpha) / denom


@dataclass(frozen=True)
class SplitCandidate:
    """Best split found for a tree node from aggregated (G, H) histograms."""

    node_id: int
    output_idx: int
    feature_idx: int
    threshold: float
    default_left: int
    gain: float
    g_parent: float
    h_parent: float
    g_left: float
    h_left: float
    g_right: float
    h_right: float


def node_totals(hist: NodeHistogram) -> tuple[float, float]:
    """Compute total (G, H) for a node histogram; averages across features under DP to cut variance."""
    num_features = len(hist.g_bins)
    if num_features == 0:
        return 0.0, 0.0
    if hist.counts is not None:
        g_total = sum(hist.g_bins[0]) + hist.g_nan[0]
        h_total = sum(hist.h_bins[0]) + hist.h_nan[0]
        return float(g_total), float(h_total)
    g_mean = sum(sum(hist.g_bins[f]) + hist.g_nan[f] for f in range(num_features)) / float(num_features)
    h_mean = sum(sum(hist.h_bins[f]) + hist.h_nan[f] for f in range(num_features)) / float(num_features)
    return float(g_mean), float(h_mean)


def find_best_split(
    hist: NodeHistogram,
    bin_edges: Sequence[Sequence[float]],
    *,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    min_child_weight: float = 1.0,
    min_split_loss: float = 0.0,
) -> SplitCandidate | None:
    """Evaluate exact XGBoost split gain over aggregated histograms with NaN branch optimization."""
    num_features = len(hist.g_bins)
    if len(bin_edges) != num_features:
        raise ValueError("bin_edges length disagrees with histogram feature count")

    best: SplitCandidate | None = None

    for feat_idx in range(num_features):
        edges = bin_edges[feat_idx]
        if not edges:
            continue
        g_row = hist.g_bins[feat_idx]
        h_row = hist.h_bins[feat_idx]
        g_nan = hist.g_nan[feat_idx]
        h_nan = hist.h_nan[feat_idx]
        g_nonnan_total = sum(g_row)
        h_nonnan_total = sum(h_row)
        g_parent_f = g_nonnan_total + g_nan
        h_parent_f = h_nonnan_total + h_nan
        parent_score_f = _leaf_score(g_parent_f, h_parent_f, reg_lambda, reg_alpha)
        c_row = hist.counts[feat_idx] if hist.counts is not None else None
        c_nan = hist.nan_counts[feat_idx] if hist.nan_counts is not None else 0
        c_nonnan_total = sum(c_row) if c_row is not None else 0

        g_prefix = 0.0
        h_prefix = 0.0
        c_prefix = 0
        for b_idx, threshold in enumerate(edges):
            g_prefix += g_row[b_idx]
            h_prefix += h_row[b_idx]
            if c_row is not None:
                c_prefix += c_row[b_idx]
            g_nonnan_right = g_nonnan_total - g_prefix
            h_nonnan_right = h_nonnan_total - h_prefix
            c_nonnan_right = c_nonnan_total - c_prefix if c_row is not None else 0

            # Evaluate both NaN -> left (default_left=1) and NaN -> right (default_left=0).
            for default_left in (1, 0):
                if default_left == 1:
                    g_l = g_prefix + g_nan
                    h_l = h_prefix + h_nan
                    c_l = c_prefix + c_nan
                    g_r = g_nonnan_right
                    h_r = h_nonnan_right
                    c_r = c_nonnan_right
                else:
                    g_l = g_prefix
                    h_l = h_prefix
                    c_l = c_prefix
                    g_r = g_nonnan_right + g_nan
                    h_r = h_nonnan_right + h_nan
                    c_r = c_nonnan_right + c_nan

                if c_row is not None and (c_l <= 0 or c_r <= 0):
                    continue
                if h_l < min_child_weight or h_r < min_child_weight:
                    continue
                gain = (
                    _leaf_score(g_l, h_l, reg_lambda, reg_alpha)
                    + _leaf_score(g_r, h_r, reg_lambda, reg_alpha)
                    - parent_score_f
                    - min_split_loss
                )
                if gain <= 1e-12:
                    continue
                if best is None or gain > best.gain:
                    best = SplitCandidate(
                        node_id=hist.node_id,
                        output_idx=hist.output_idx,
                        feature_idx=feat_idx,
                        threshold=float(threshold),
                        default_left=default_left,
                        gain=float(gain),
                        g_parent=float(g_parent_f),
                        h_parent=float(h_parent_f),
                        g_left=float(g_l),
                        h_left=float(h_l),
                        g_right=float(g_r),
                        h_right=float(h_r),
                    )
    return best


def build_xgb_tree_json(
    nodes: Sequence[dict],
    *,
    num_features: int,
    learning_rate: float,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    tree_id: int = 0,
) -> dict:
    """Convert grown tree node dicts into a canonical XGBoost 3.4.1 JSON tree dictionary."""
    ordered = sorted(nodes, key=lambda n: int(n["node_id"]))
    count = len(ordered)
    if count < 1 or [int(n["node_id"]) for n in ordered] != list(range(count)):
        raise ValueError("tree node IDs must be contiguous 0..N-1")

    base_weights: list[float] = []
    loss_changes: list[float] = []
    split_conditions: list[float] = []
    sum_hessian: list[float] = []
    default_left: list[int] = []
    left_children: list[int] = []
    right_children: list[int] = []
    parents: list[int] = []
    split_indices: list[int] = []
    split_type: list[int] = []

    for node in ordered:
        g_val = float(node["g_sum"])
        h_val = max(0.0, float(node["h_sum"]))
        raw_w = _leaf_weight(g_val, h_val, reg_lambda, reg_alpha)
        scaled_w = float(learning_rate * raw_w)
        # Bound values within finite float32 range for canonical XGBoost JSON compatibility.
        raw_w = max(-_F32_MAX * 0.5, min(_F32_MAX * 0.5, raw_w))
        scaled_w = max(-_F32_MAX * 0.5, min(_F32_MAX * 0.5, scaled_w))

        is_leaf = bool(node.get("is_leaf", True)) or int(node.get("left_child", -1)) == -1
        parent_id = int(node.get("parent", 2147483647))
        parents.append(parent_id)
        sum_hessian.append(float(min(_F32_MAX * 0.5, h_val)))
        split_type.append(0)

        if is_leaf:
            base_weights.append(scaled_w)
            loss_changes.append(0.0)
            split_conditions.append(scaled_w)
            default_left.append(0)
            left_children.append(-1)
            right_children.append(-1)
            split_indices.append(0)
        else:
            base_weights.append(float(raw_w))
            loss_changes.append(float(max(0.0, node.get("gain", 0.0))))
            split_conditions.append(float(node["threshold"]))
            default_left.append(int(node["default_left"]))
            left_children.append(int(node["left_child"]))
            right_children.append(int(node["right_child"]))
            split_indices.append(int(node["split_feature"]))

    return {
        "base_weights": base_weights,
        "categories": [],
        "categories_nodes": [],
        "categories_segments": [],
        "categories_sizes": [],
        "default_left": default_left,
        "id": int(tree_id),
        "left_children": left_children,
        "loss_changes": loss_changes,
        "parents": parents,
        "right_children": right_children,
        "split_conditions": split_conditions,
        "split_indices": split_indices,
        "split_type": split_type,
        "sum_hessian": sum_hessian,
        "tree_param": {
            "num_deleted": "0",
            "num_feature": str(num_features),
            "num_nodes": str(count),
            "size_leaf_vector": "1",
        },
    }


def advance_histogram_level(
    per_output_nodes: dict[int, list[dict]],
    frontier_by_output: dict[int, list[int]],
    aggregated: dict[tuple[int, int], NodeHistogram],
    bin_edges: Sequence[Sequence[float]],
    *,
    depth: int,
    max_depth: int,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    min_child_weight: float = 1.0,
    min_split_loss: float = 0.0,
) -> dict[int, list[int]]:
    """Advance one depth level of histogram tree nodes in place and return the next frontier."""
    trees_per_round = len(per_output_nodes)
    next_frontier: dict[int, list[int]] = {out_idx: [] for out_idx in range(trees_per_round)}
    for out_idx in range(trees_per_round):
        nodes = per_output_nodes[out_idx]
        node_lookup = {n["node_id"]: n for n in nodes}
        for nid in frontier_by_output[out_idx]:
            hist = aggregated.get((nid, out_idx))
            if hist is None:
                continue
            g_tot, h_tot = node_totals(hist)
            node_lookup[nid]["g_sum"] = g_tot
            node_lookup[nid]["h_sum"] = h_tot
            if depth >= max_depth:
                continue
            split = find_best_split(
                hist,
                bin_edges,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                min_child_weight=min_child_weight,
                min_split_loss=min_split_loss,
            )
            if split is None:
                continue
            left_id = len(nodes)
            right_id = left_id + 1
            node_lookup[nid].update(
                {
                    "is_leaf": False,
                    "split_feature": split.feature_idx,
                    "threshold": split.threshold,
                    "default_left": split.default_left,
                    "gain": split.gain,
                    "left_child": left_id,
                    "right_child": right_id,
                }
            )
            nodes.append(
                {
                    "node_id": left_id,
                    "parent": nid,
                    "is_leaf": True,
                    "g_sum": split.g_left,
                    "h_sum": split.h_left,
                }
            )
            nodes.append(
                {
                    "node_id": right_id,
                    "parent": nid,
                    "is_leaf": True,
                    "g_sum": split.g_right,
                    "h_sum": split.h_right,
                }
            )
            next_frontier[out_idx].extend([left_id, right_id])
    return next_frontier


def grow_histogram_trees_from_round_fn(
    parent_model: bytes,
    bin_edges: Sequence[Sequence[float]],
    collect_histograms_fn,
    *,
    max_depth: int = 3,
    learning_rate: float = 0.3,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    min_child_weight: float = 1.0,
    min_split_loss: float = 0.0,
) -> list[dict]:
    """Grow one boosting round's trees (1 for binary/regression, K for multiclass) level by level."""
    meta = extract_model_metadata(parent_model, max_depth=MAX_TREE_DEPTH)
    trees_per_round = meta["trees_per_round"]
    num_features = len(meta["feature_names"])

    per_output_nodes: dict[int, list[dict]] = {
        out_idx: [{"node_id": 0, "parent": 2147483647, "is_leaf": True, "g_sum": 0.0, "h_sum": 0.0}]
        for out_idx in range(trees_per_round)
    }
    frontier_by_output: dict[int, list[int]] = {out_idx: [0] for out_idx in range(trees_per_round)}

    for depth in range(max_depth + 1):
        if not any(frontier_by_output.values()):
            break
        batches = collect_histograms_fn(depth, per_output_nodes, frontier_by_output)
        aggregated = aggregate_histograms(batches)
        frontier_by_output = advance_histogram_level(
            per_output_nodes,
            frontier_by_output,
            aggregated,
            bin_edges,
            depth=depth,
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            min_child_weight=min_child_weight,
            min_split_loss=min_split_loss,
        )

    return [
        build_xgb_tree_json(
            per_output_nodes[out_idx],
            num_features=num_features,
            learning_rate=learning_rate,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            tree_id=out_idx,
        )
        for out_idx in range(trees_per_round)
    ]


class FederatedHistogramBooster:
    """In-process federated shared-histogram GBDT coordinator over client partitions."""

    def __init__(
        self,
        initial_model_bytes: bytes,
        *,
        max_bins: int = 32,
        max_depth: int = 3,
        learning_rate: float = 0.3,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        min_child_weight: float = 1.0,
        min_split_loss: float = 0.0,
        missing_policy: str = "reject",
        dp_config: DPHistogramConfig | None = None,
    ) -> None:
        self.model = canonical(json.loads(initial_model_bytes.decode("utf-8")))
        self.meta = extract_model_metadata(self.model, max_depth=MAX_TREE_DEPTH)
        self.max_bins = max_bins
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.min_child_weight = min_child_weight
        self.min_split_loss = min_split_loss
        self.missing_policy = missing_policy
        self.dp_config = dp_config if dp_config is not None else DPHistogramConfig()
        self.accountant = DPPrivacyAccountant(self.dp_config.mechanism)
        self.bin_edges: list[list[float]] | None = None
        self.raw_history: list[ClientHistogramBatch] = []
        self.dp_history: list[ClientHistogramBatch] = []

    def fit(
        self,
        client_datasets: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        num_rounds: int,
        seed: int = 42,
    ) -> bytes:
        """Fit `num_rounds` federated shared-histogram boosting iterations across clients."""
        if not client_datasets:
            raise ValueError("client_datasets must be non-empty")
        validated: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for cid, (x_raw, y_raw) in sorted(client_datasets.items()):
            x, y = validate_features_and_labels(
                x_raw,
                y_raw,
                feature_names=self.meta["feature_names"],
                objective=self.meta["objective"],
                num_classes=self.meta["num_classes"] if self.meta["task_type"] == "multiclass" else None,
                missing_policy=self.missing_policy,
            )
            validated[cid] = (x, y)

        sketches = [
            build_feature_sketches(x, missing_policy=self.missing_policy)
            for _, (x, _) in sorted(validated.items())
        ]
        self.bin_edges = merge_sketches_to_bins(sketches, max_bins=self.max_bins)
        rng = np.random.default_rng(seed)

        for round_idx in range(1, num_rounds + 1):
            booster = load_model(self.model, max_depth=MAX_TREE_DEPTH)
            client_gh: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for cid, (x, y) in sorted(validated.items()):
                margins = booster.inplace_predict(x, predict_type="margin")
                client_gh[cid] = compute_gradients_hessians(
                    margins,
                    y,
                    objective=self.meta["objective"],
                    num_classes=self.meta["num_classes"],
                )

            def collect(depth: int, per_output_nodes: dict[int, list[dict]], frontier_by_output: dict[int, list[int]]):
                num_queries = len(self.meta["feature_names"]) * self.meta["trees_per_round"]
                scale_g, scale_h, eps_step, delta_step = self.accountant.allocate_step_noise(
                    self.dp_config,
                    num_queries=max(1, num_queries),
                )
                round_batches: list[ClientHistogramBatch] = []
                for cid, (x, _) in sorted(validated.items()):
                    g, h = client_gh[cid]
                    node_hists: list[NodeHistogram] = []
                    dp_hists: list[NodeHistogram] = []
                    for out_idx, active_ids in frontier_by_output.items():
                        if not active_ids:
                            continue
                        assigned = assign_samples_to_partial_tree(x, per_output_nodes[out_idx])
                        raw_batch = build_local_histograms(
                            x,
                            g,
                            h,
                            self.bin_edges,
                            active_node_ids=active_ids,
                            sample_node_ids=assigned,
                            round_number=round_idx,
                            depth=depth,
                            output_indices=[out_idx],
                            dp_config=None,
                            include_counts=True,
                        )
                        node_hists.extend(raw_batch.node_histograms)
                        if self.dp_config.mechanism != "none":
                            dp_batch = build_local_histograms(
                                x,
                                g,
                                h,
                                self.bin_edges,
                                active_node_ids=active_ids,
                                sample_node_ids=assigned,
                                round_number=round_idx,
                                depth=depth,
                                output_indices=[out_idx],
                                dp_config=self.dp_config,
                                rng=rng,
                                include_counts=False,
                                step_scales=(scale_g, scale_h),
                            )
                            dp_hists.extend(dp_batch.node_histograms)

                    raw_full = ClientHistogramBatch(
                        round_number=round_idx,
                        depth=depth,
                        node_histograms=node_hists,
                        num_examples=len(x),
                        dp_applied=False,
                    )
                    self.raw_history.append(raw_full)
                    if self.dp_config.mechanism != "none":
                        dp_full = ClientHistogramBatch(
                            round_number=round_idx,
                            depth=depth,
                            node_histograms=dp_hists,
                            num_examples=len(x),
                            dp_applied=True,
                            dp_epsilon_step=eps_step,
                            dp_delta_step=delta_step,
                        )
                        self.dp_history.append(dp_full)
                        round_batches.append(dp_full)
                    else:
                        round_batches.append(raw_full)
                return round_batches

            new_trees = grow_histogram_trees_from_round_fn(
                self.model,
                self.bin_edges,
                collect,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                min_child_weight=self.min_child_weight,
                min_split_loss=self.min_split_loss,
            )
            self.model = inject_trees(self.model, new_trees, max_depth=MAX_TREE_DEPTH)
        return self.model
