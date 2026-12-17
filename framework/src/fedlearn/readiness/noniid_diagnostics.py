"""Local non-IID/quality profiling and privacy-preserving server readiness gate."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from fedlearn.readiness.schema_harmonizer import (
    FeatureSpec,
    SchemaContract,
    scan_pii_headers_and_samples,
)

_MISSING_SENTINEL = object()
_NUMERIC_DTYPES = {"float", "float32", "float64", "double", "int", "int32", "int64"}


def jensen_shannon_divergence(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
) -> float:
    """Compute base-2 Jensen-Shannon divergence in [0, 1] using pure NumPy."""
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    if pa.ndim != 1 or qa.ndim != 1 or pa.shape != qa.shape or pa.size == 0:
        raise ValueError("p and q must be non-empty 1D arrays of matching shape")
    if (
        np.any(pa < 0.0)
        or np.any(qa < 0.0)
        or not (np.all(np.isfinite(pa)) and np.all(np.isfinite(qa)))
    ):
        raise ValueError("p and q must be finite and non-negative")
    ps, qs = float(pa.sum()), float(qa.sum())
    if ps <= 0.0 or qs <= 0.0:
        raise ValueError("p and q must have strictly positive sums")
    pa, qa = pa / ps, qa / qs
    if np.array_equal(pa, qa):
        return 0.0
    m = 0.5 * (pa + qa)
    pm, qm = pa > 0.0, qa > 0.0
    kl_pm = float(np.sum(pa[pm] * np.log2(pa[pm] / m[pm])))
    kl_qm = float(np.sum(qa[qm] * np.log2(qa[qm] / m[qm])))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


@dataclass
class LocalReadinessReport:
    """Aggregate, non-raw site metadata emitted by local dataset profiling."""

    site_id: str
    schema_hash: str
    n_samples: int
    missing_rates: dict[str, float]
    duplicate_rate: float
    class_counts: dict[Any, int]
    feature_histograms: dict[str, tuple[list[float], list[float]]]
    pii_hits: dict[str, list[str]]
    custom_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightVerdict:
    """Server readiness gate verdict with per-site non-IID diagnostics."""

    ready: bool
    contract_hash: str
    blockers: list[str]
    warnings: list[str]
    site_label_jsd: dict[str, float]
    site_feature_drift: dict[str, float]
    imbalance_ratios: dict[str, float]
    recommended_strategy: str = "FedAvg"


def _is_missing(val: Any) -> bool:
    return val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val)))


def _hashable_cell(val: Any) -> Any:
    if _is_missing(val):
        return _MISSING_SENTINEL
    if isinstance(val, np.ndarray):
        return tuple(_hashable_cell(item) for item in val.tolist())
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, list):
        return tuple(_hashable_cell(item) for item in val)
    if isinstance(val, dict):
        return tuple(sorted((str(k), _hashable_cell(v)) for k, v in val.items()))
    return val


def _dtype_compatible(spec: FeatureSpec, values: Sequence[Any]) -> bool:
    if spec.dtype.strip().lower() not in _NUMERIC_DTYPES:
        return True
    return all(
        _is_missing(v)
        or (
            not isinstance(v, (bool, np.bool_))
            and isinstance(v, (int, float, np.integer, np.floating))
        )
        for v in values
    )


def _effective_schema_hash(
    columns: Mapping[str, Sequence[Any]],
    labels: Sequence[Any],
    contract: SchemaContract,
) -> str:
    missing_cols = [f.name for f in contract.features if f.name not in columns]
    bad_dtypes = [
        f.name for f in contract.features
        if f.name in columns and not _dtype_compatible(f, columns[f.name])
    ]
    allowed = set(contract.label_classes)
    bad_labels = sorted({str(x) for x in labels if allowed and x not in allowed})
    if not (missing_cols or bad_dtypes or bad_labels):
        return contract.contract_hash()
    payload = json.dumps(
        {"cols": sorted(columns), "missing": missing_cols, "bad": bad_dtypes, "labels": bad_labels},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def profile_local_dataset(
    site_id: str,
    columns: Mapping[str, Sequence[Any]],
    labels: Sequence[Any],
    contract: SchemaContract,
    *,
    hist_bins: int = 10,
    custom_checks: Sequence[Callable[..., Any]] | Mapping[str, Callable[..., Any]] = (),
) -> LocalReadinessReport:
    """Profile a local site dataset into aggregate metadata without exposing raw rows."""
    if hist_bins < 1:
        raise ValueError("hist_bins must be >= 1")
    n_samples = len(labels)
    for col_name, col_vals in columns.items():
        if len(col_vals) != n_samples:
            raise ValueError(f"length mismatch for {col_name!r}: {len(col_vals)} != {n_samples}")

    specs = [f for f in contract.features if f.name in columns]
    missing_rates: dict[str, float] = {}
    feature_histograms: dict[str, tuple[list[float], list[float]]] = {}
    for spec in specs:
        vals = columns[spec.name]
        missing_rates[spec.name] = (
            sum(_is_missing(v) for v in vals) / n_samples if n_samples else 0.0
        )
        if spec.dtype.strip().lower() in _NUMERIC_DTYPES and _dtype_compatible(spec, vals):
            clean = np.array([float(v) for v in vals if not _is_missing(v)], dtype=np.float64)
            if clean.size > 0:
                if spec.value_range is not None:
                    lo, hi = float(spec.value_range[0]), float(spec.value_range[1])
                    edges = np.linspace(lo, hi, hist_bins + 1)
                    counts, _ = np.histogram(np.clip(clean, lo, hi), bins=edges)
                else:
                    counts, edges = np.histogram(clean, bins=hist_bins)
                feature_histograms[spec.name] = (counts.astype(float).tolist(), edges.tolist())

    dup_rate = 0.0
    if n_samples > 0 and specs:
        seen = {
            tuple(_hashable_cell(columns[s.name][i]) for s in specs)
            for i in range(n_samples)
        }
        dup_rate = (n_samples - len(seen)) / n_samples

    class_counts: dict[Any, int] = {cls: 0 for cls in contract.label_classes}
    for raw_lbl in labels:
        lbl = raw_lbl.item() if isinstance(raw_lbl, np.generic) else raw_lbl
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    custom_metrics: dict[str, Any] = {}
    items = (
        list(custom_checks.items())
        if isinstance(custom_checks, Mapping)
        else [(getattr(fn, "__name__", f"check_{i}"), fn) for i, fn in enumerate(custom_checks)]
    )
    for name, fn in items:
        res = fn(columns, labels, contract)
        if isinstance(res, Mapping):
            custom_metrics.update(res)
        else:
            custom_metrics[name] = res

    return LocalReadinessReport(
        site_id=site_id,
        schema_hash=_effective_schema_hash(columns, labels, contract),
        n_samples=n_samples,
        missing_rates=missing_rates,
        duplicate_rate=dup_rate,
        class_counts=class_counts,
        feature_histograms=feature_histograms,
        pii_hits=scan_pii_headers_and_samples(columns),
        custom_metrics=custom_metrics,
    )


def _rebin(counts: np.ndarray, edges: np.ndarray, target: np.ndarray) -> np.ndarray:
    if edges.shape == target.shape and np.allclose(edges, target):
        return counts
    out = np.zeros(target.size - 1, dtype=np.float64)
    for i in range(counts.size):
        lo, hi = float(edges[i]), float(edges[i + 1])
        width = hi - lo
        if width > 0.0 and counts[i] != 0.0:
            overlaps = np.maximum(0.0, np.minimum(hi, target[1:]) - np.maximum(lo, target[:-1]))
            out += counts[i] * (overlaps / width)
    return out


class ServerReadinessGate:
    """Validates site readiness reports and quantifies federated non-IID drift."""

    def __init__(
        self,
        contract: SchemaContract,
        *,
        max_missing_rate: float = 0.2,
        max_duplicate_rate: float = 0.2,
        min_samples: int = 1,
        block_on_pii: bool = True,
        jsd_warn_threshold: float = 0.15,
        drift_warn_threshold: float = 0.15,
        imbalance_warn_threshold: float = 5.0,
    ) -> None:
        self.contract = contract
        self.max_missing_rate = float(max_missing_rate)
        self.max_duplicate_rate = float(max_duplicate_rate)
        self.min_samples = int(min_samples)
        self.block_on_pii = bool(block_on_pii)
        self.jsd_warn_threshold = float(jsd_warn_threshold)
        self.drift_warn_threshold = float(drift_warn_threshold)
        self.imbalance_warn_threshold = float(imbalance_warn_threshold)

    def _compute_feature_drift(self, reports: Sequence[LocalReadinessReport]) -> dict[str, float]:
        drift = {r.site_id: 0.0 for r in reports}
        for fn in sorted({f for r in reports for f in r.feature_histograms}):
            entries: list[tuple[str, np.ndarray, np.ndarray | None]] = []
            for r in reports:
                raw = r.feature_histograms.get(fn)
                if raw is None:
                    continue
                if isinstance(raw, tuple) and len(raw) == 2:
                    c = np.asarray(raw[0], dtype=np.float64)
                    e = np.asarray(raw[1], dtype=np.float64)
                    if c.size > 0 and c.sum() > 0.0 and e.size == c.size + 1:
                        entries.append((r.site_id, c, e))
                else:
                    c = np.asarray(raw, dtype=np.float64)
                    if c.ndim == 1 and c.size > 0 and c.sum() > 0.0:
                        entries.append((r.site_id, c, None))
            if len(entries) < 2:
                continue
            edges_list = [e for _, _, e in entries if e is not None]
            if len(edges_list) == len(entries):
                lo, hi = min(float(e[0]) for e in edges_list), max(float(e[-1]) for e in edges_list)
                bins = max(c.size for _, c, _ in entries)
                target = np.linspace(lo, hi, bins + 1) if hi > lo else edges_list[0]
                aligned = {sid: _rebin(c, e, target) for sid, c, e in entries if e is not None}
            elif len({c.size for _, c, _ in entries}) == 1:
                aligned = {sid: c for sid, c, _ in entries}
            else:
                continue
            global_hist = np.sum(list(aligned.values()), axis=0)
            if global_hist.sum() > 0.0:
                for sid, site_hist in aligned.items():
                    if site_hist.sum() > 0.0:
                        jsd = jensen_shannon_divergence(site_hist, global_hist)
                        drift[sid] = max(drift[sid], jsd)
        return drift

    def evaluate(self, reports: Sequence[LocalReadinessReport]) -> PreflightVerdict:
        """Evaluate aggregate site reports and emit blockers, drift metrics, and strategy advice."""
        expected_hash = self.contract.contract_hash()
        if not reports:
            return PreflightVerdict(False, expected_hash, ["no_sites_reported"], [], {}, {}, {})

        blockers: list[str] = []
        warnings: list[str] = []
        for r in reports:
            if r.schema_hash != expected_hash:
                blockers.append(f"{r.site_id}:schema_mismatch")
            if r.n_samples < self.min_samples:
                blockers.append(f"{r.site_id}:insufficient_samples({r.n_samples})")
            for feat, rate in sorted(r.missing_rates.items()):
                if rate > self.max_missing_rate:
                    blockers.append(f"{r.site_id}:high_missing_rate({feat}={rate:.3f})")
            if r.duplicate_rate > self.max_duplicate_rate:
                blockers.append(f"{r.site_id}:high_duplicate_rate({r.duplicate_rate:.3f})")
            if self.block_on_pii and r.pii_hits:
                blockers.append(f"{r.site_id}:pii_detected({','.join(sorted(r.pii_hits))})")

        all_classes = list(dict.fromkeys(
            list(self.contract.label_classes) + [c for r in reports for c in r.class_counts]
        ))
        site_vecs = {
            r.site_id: np.array(
                [float(r.class_counts.get(c, 0)) for c in all_classes], dtype=np.float64
            )
            for r in reports
        }
        global_vec = np.sum(list(site_vecs.values()), axis=0)

        site_label_jsd: dict[str, float] = {}
        imbalance_ratios: dict[str, float] = {}
        for r in reports:
            vec = site_vecs[r.site_id]
            jsd = (
                jensen_shannon_divergence(vec, global_vec)
                if vec.sum() > 0.0 and global_vec.sum() > 0.0
                else 0.0
            )
            site_label_jsd[r.site_id] = jsd
            if jsd > self.jsd_warn_threshold:
                warnings.append(f"{r.site_id}:label_skew(jsd={jsd:.3f})")

            vals = [float(r.class_counts.get(c, 0)) for c in self.contract.label_classes] or [
                float(v) for v in r.class_counts.values()
            ]
            max_c, min_c = max(vals, default=0.0), min(vals, default=0.0)
            ratio = 0.0 if max_c == 0.0 else (float("inf") if min_c == 0.0 else max_c / min_c)
            imbalance_ratios[r.site_id] = ratio
            if ratio > self.imbalance_warn_threshold:
                warnings.append(f"{r.site_id}:class_imbalance(ratio={ratio:.2f})")

        site_feature_drift = self._compute_feature_drift(reports)
        for sid, d in site_feature_drift.items():
            if d > self.drift_warn_threshold:
                warnings.append(f"{sid}:feature_drift(jsd={d:.3f})")

        max_jsd = max(site_label_jsd.values(), default=0.0)
        max_drift = max(site_feature_drift.values(), default=0.0)
        max_imb = max(imbalance_ratios.values(), default=0.0)
        if max_jsd >= 0.30 or max_drift >= 0.30:
            strategy = "FedProx+BRFLThompsonSelector"
        elif (
            max_jsd > self.jsd_warn_threshold
            or max_drift > self.drift_warn_threshold
            or max_imb > self.imbalance_warn_threshold
        ):
            strategy = "FedProx"
        else:
            strategy = "FedAvg"

        return PreflightVerdict(
            ready=not blockers,
            contract_hash=expected_hash,
            blockers=blockers,
            warnings=warnings,
            site_label_jsd=site_label_jsd,
            site_feature_drift=site_feature_drift,
            imbalance_ratios=imbalance_ratios,
            recommended_strategy=strategy,
        )
