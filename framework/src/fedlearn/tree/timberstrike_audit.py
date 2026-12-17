"""TimberStrike-style privacy reconstruction auditor for federated GBDT split histograms."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .histogram import ClientHistogramBatch
from .schema import BINARY_OBJECTIVE, objective_task_type


def _normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _risk_tier(score: float) -> str:
    if score >= 0.75:
        return "CRITICAL"
    if score >= 0.50:
        return "HIGH"
    if score >= 0.20:
        return "MODERATE"
    return "LOW"


@dataclass(frozen=True)
class TimberStrikeConfig:
    """Thresholds controlling split-histogram reconstruction leakage diagnostics."""

    low_count_threshold: int = 3
    min_hess_unit: float = 0.05
    max_findings: int = 100

    def __post_init__(self) -> None:
        if type(self.low_count_threshold) is not int or self.low_count_threshold < 1:
            raise ValueError("low_count_threshold must be an integer >= 1")
        if self.min_hess_unit <= 0.0:
            raise ValueError("min_hess_unit must be > 0")
        if type(self.max_findings) is not int or self.max_findings < 1:
            raise ValueError("max_findings must be an integer >= 1")


@dataclass(frozen=True)
class TimberStrikeFinding:
    """Single bin-level reconstruction leakage finding."""

    round_number: int
    depth: int
    node_id: int
    output_idx: int
    feature_idx: int
    feature_name: str
    bin_idx: int
    interval_low: float | None
    interval_high: float | None
    is_nan_bin: bool
    estimated_count: float
    is_singleton: bool
    interval_narrowing: float
    gradient_magnitude: float
    gradient_snr: float
    label_inversion_confidence: float
    risk_score: float
    risk_level: str

    def to_dict(self) -> dict:
        return {
            "round_number": self.round_number,
            "depth": self.depth,
            "node_id": self.node_id,
            "output_idx": self.output_idx,
            "feature_idx": self.feature_idx,
            "feature_name": self.feature_name,
            "bin_idx": self.bin_idx,
            "interval_low": self.interval_low,
            "interval_high": self.interval_high,
            "is_nan_bin": self.is_nan_bin,
            "estimated_count": self.estimated_count,
            "is_singleton": self.is_singleton,
            "interval_narrowing": self.interval_narrowing,
            "gradient_magnitude": self.gradient_magnitude,
            "gradient_snr": self.gradient_snr,
            "label_inversion_confidence": self.label_inversion_confidence,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
        }


@dataclass(frozen=True)
class TimberStrikeReport:
    """Structured audit report summarizing split-histogram leakage risk."""

    objective: str
    total_histograms_audited: int
    total_bins_inspected: int
    total_nonempty_bins: int
    singleton_bin_count: int
    low_count_bin_count: int
    singleton_exposure_rate: float
    low_count_exposure_rate: float
    mean_interval_narrowing: float
    max_interval_narrowing: float
    gradient_inversion_score: float
    mean_gradient_snr: float
    dp_mitigation_applied: bool
    dp_epsilon_spent: float
    dp_delta_spent: float
    raw_risk_score: float | None
    dp_risk_score: float | None
    raw_vs_dp_leakage_reduction: float | None
    overall_risk_score: float
    risk_tier: str
    findings: tuple[TimberStrikeFinding, ...]

    def to_dict(self) -> dict:
        return {
            "objective": self.objective,
            "total_histograms_audited": self.total_histograms_audited,
            "total_bins_inspected": self.total_bins_inspected,
            "total_nonempty_bins": self.total_nonempty_bins,
            "singleton_bin_count": self.singleton_bin_count,
            "low_count_bin_count": self.low_count_bin_count,
            "singleton_exposure_rate": self.singleton_exposure_rate,
            "low_count_exposure_rate": self.low_count_exposure_rate,
            "mean_interval_narrowing": self.mean_interval_narrowing,
            "max_interval_narrowing": self.max_interval_narrowing,
            "gradient_inversion_score": self.gradient_inversion_score,
            "mean_gradient_snr": self.mean_gradient_snr,
            "dp_mitigation_applied": self.dp_mitigation_applied,
            "dp_epsilon_spent": self.dp_epsilon_spent,
            "dp_delta_spent": self.dp_delta_spent,
            "raw_risk_score": self.raw_risk_score,
            "dp_risk_score": self.dp_risk_score,
            "raw_vs_dp_leakage_reduction": self.raw_vs_dp_leakage_reduction,
            "overall_risk_score": self.overall_risk_score,
            "risk_tier": self.risk_tier,
            "findings": [f.to_dict() for f in self.findings],
        }


def _bin_interval_and_narrowing(
    edges: Sequence[float],
    bin_idx: int,
    bounds: tuple[float, float] | None,
) -> tuple[float | None, float | None, float]:
    num_edges = len(edges)
    if num_edges == 0:
        return (bounds[0], bounds[1], 0.0) if bounds is not None else (None, None, 0.0)

    low = bounds[0] if bin_idx == 0 and bounds is not None else (None if bin_idx == 0 else float(edges[bin_idx - 1]))
    high = (
        bounds[1]
        if bin_idx == num_edges and bounds is not None
        else (None if bin_idx == num_edges else float(edges[bin_idx]))
    )

    span_low = bounds[0] if bounds is not None else float(edges[0])
    span_high = bounds[1] if bounds is not None else float(edges[-1])
    total_span = max(span_high - span_low, 1e-12)

    if low is None or high is None:
        # Outer unbounded tail bin narrows only one side unless explicit bounds are known.
        return low, high, 0.25 if num_edges >= 2 else 0.0
    width = max(0.0, high - low)
    if bounds is None and num_edges >= 2:
        # Estimate exterior span by padding one median interior bin width on each tail.
        interior_widths = [max(0.0, edges[i + 1] - edges[i]) for i in range(num_edges - 1)]
        pad = float(np.median(interior_widths)) if interior_widths else width
        total_span = max((edges[-1] - edges[0]) + 2.0 * pad, width, 1e-12)
    narrowing = max(0.0, min(1.0, 1.0 - width / total_span))
    return low, high, float(narrowing)


class TimberStrikeAuditor:
    """Evaluates split-histogram reconstruction leakage before and after DP protection."""

    def __init__(self, config: TimberStrikeConfig | None = None) -> None:
        self.config = config if config is not None else TimberStrikeConfig()

    def _hess_unit(self, objective: str) -> float:
        task = objective_task_type(objective)
        if task == "regression":
            return 1.0
        if task == "multiclass":
            return max(self.config.min_hess_unit, 0.1)
        return self.config.min_hess_unit

    def audit(
        self,
        batches: Sequence[ClientHistogramBatch],
        bin_edges: Sequence[Sequence[float]],
        *,
        feature_names: Sequence[str] | None = None,
        objective: str = BINARY_OBJECTIVE,
        noise_std_g: float = 0.0,
        noise_std_h: float = 0.0,
        dp_epsilon: float = 0.0,
        dp_delta: float = 0.0,
        feature_bounds: Sequence[tuple[float, float]] | None = None,
        raw_reference_batches: Sequence[ClientHistogramBatch] | None = None,
    ) -> TimberStrikeReport:
        """Audit split-histogram leakage across a list of ClientHistogramBatch records."""
        if not batches:
            raise ValueError("batches must be non-empty for TimberStrike audit")
        num_features = len(bin_edges)
        names = (
            tuple(feature_names)
            if feature_names is not None
            else tuple(f"f{i}" for i in range(num_features))
        )
        if len(names) != num_features:
            raise ValueError("feature_names length must match bin_edges length")
        if feature_bounds is not None and len(feature_bounds) != num_features:
            raise ValueError("feature_bounds length must match bin_edges length")

        # If a raw reference is provided without explicit noise_std, measure empirical DP perturbation std.
        eff_noise_g = float(max(0.0, noise_std_g))
        eff_noise_h = float(max(0.0, noise_std_h))
        if raw_reference_batches is not None and len(raw_reference_batches) == len(batches) and eff_noise_g == 0.0:
            diffs_g: list[float] = []
            diffs_h: list[float] = []
            for raw_b, dp_b in zip(raw_reference_batches, batches):
                for raw_nh, dp_nh in zip(raw_b.node_histograms, dp_b.node_histograms):
                    for f_idx in range(len(raw_nh.g_bins)):
                        for g_r, g_d, h_r, h_d in zip(
                            raw_nh.g_bins[f_idx], dp_nh.g_bins[f_idx], raw_nh.h_bins[f_idx], dp_nh.h_bins[f_idx]
                        ):
                            diffs_g.append(g_d - g_r)
                            diffs_h.append(h_d - h_r)
            if diffs_g:
                eff_noise_g = float(np.std(diffs_g))
                eff_noise_h = float(np.std(diffs_h))

        hess_unit = self._hess_unit(objective)
        dp_applied = any(b.dp_applied for b in batches) or eff_noise_g > 0.0 or dp_epsilon > 0.0
        total_eps = float(dp_epsilon) if dp_epsilon > 0.0 else float(sum(b.dp_epsilon_step for b in batches))
        total_delta = float(dp_delta) if dp_delta > 0.0 else float(max((b.dp_delta_step for b in batches), default=0.0))

        total_histograms = 0
        total_bins = 0
        nonempty_bins = 0
        singleton_count = 0
        low_count = 0
        narrowing_vals: list[float] = []
        inversion_scores: list[float] = []
        snr_vals: list[float] = []
        findings: list[TimberStrikeFinding] = []

        for batch_idx, batch in enumerate(batches):
            raw_batch = (
                raw_reference_batches[batch_idx]
                if raw_reference_batches is not None and batch_idx < len(raw_reference_batches)
                else None
            )
            for nh_idx, nh in enumerate(batch.node_histograms):
                total_histograms += 1
                raw_nh = (
                    raw_batch.node_histograms[nh_idx]
                    if raw_batch is not None and nh_idx < len(raw_batch.node_histograms)
                    else None
                )
                for feat_idx in range(num_features):
                    edges = bin_edges[feat_idx]
                    bounds = feature_bounds[feat_idx] if feature_bounds is not None else None
                    g_row = nh.g_bins[feat_idx]
                    h_row = nh.h_bins[feat_idx]
                    c_row = nh.counts[feat_idx] if nh.counts is not None else None
                    raw_c_row = raw_nh.counts[feat_idx] if raw_nh is not None and raw_nh.counts is not None else None

                    # Inspect regular value bins plus the explicit NaN bin (-1).
                    entries = [
                        (b_idx, g_row[b_idx], h_row[b_idx], c_row[b_idx] if c_row is not None else None,
                         raw_c_row[b_idx] if raw_c_row is not None else None, False)
                        for b_idx in range(len(g_row))
                    ]
                    entries.append(
                        (
                            -1,
                            nh.g_nan[feat_idx],
                            nh.h_nan[feat_idx],
                            nh.nan_counts[feat_idx] if nh.nan_counts is not None else None,
                            raw_nh.nan_counts[feat_idx] if raw_nh is not None and raw_nh.nan_counts is not None else None,
                            True,
                        )
                    )

                    for b_idx, g_val, h_val, explicit_cnt, raw_cnt, is_nan in entries:
                        total_bins += 1
                        if explicit_cnt is not None:
                            est_cnt = float(explicit_cnt)
                            is_occupied = explicit_cnt > 0
                        else:
                            # Count-free / DP mode: infer occupancy only if signal clearly exceeds noise floor.
                            h_thresh = max(1e-9, 2.5 * eff_noise_h)
                            g_thresh = max(1e-9, 2.5 * eff_noise_g)
                            is_occupied = (h_val > h_thresh) or (abs(g_val) > g_thresh)
                            if raw_cnt is not None and raw_cnt == 0 and not is_occupied:
                                continue
                            est_cnt = max(0.0, h_val / hess_unit)
                            if not is_occupied:
                                continue

                        if not is_occupied:
                            continue
                        nonempty_bins += 1

                        # True occupancy check for singleton/low-count classification:
                        # If DP noise hides exact counts, attenuation factor accounts for DP uncertainty.
                        if explicit_cnt is not None:
                            is_singleton = explicit_cnt == 1
                            is_low = 1 <= explicit_cnt <= self.config.low_count_threshold
                        else:
                            # Under DP, adversary cannot reliably isolate singletons unless SNR > 3 and est_cnt <= 1.5.
                            snr_h = abs(h_val) / max(eff_noise_h, 1e-12) if eff_noise_h > 0.0 else float("inf")
                            is_singleton = est_cnt <= 1.5 and snr_h > 3.0
                            is_low = est_cnt <= float(self.config.low_count_threshold) and snr_h > 2.0

                        if is_singleton:
                            singleton_count += 1
                        if is_low:
                            low_count += 1

                        if is_nan:
                            low, high, narrowing = None, None, 1.0 if nh.nan_counts is None or (explicit_cnt == 1) else 0.5
                        else:
                            low, high, narrowing = _bin_interval_and_narrowing(edges, b_idx, bounds)

                        g_abs = abs(float(g_val))
                        if eff_noise_g > 0.0:
                            # Effective signal strength per sample bounded by noise std.
                            snr_g = g_abs / eff_noise_g
                            z = g_abs / (eff_noise_g * math.sqrt(max(est_cnt, 1.0)))
                            inv_conf = _normal_cdf(z)
                        else:
                            snr_g = g_abs / 1e-6 if g_abs > 0.0 else 0.0
                            if is_singleton and g_abs > 1e-9:
                                inv_conf = 1.0
                            elif is_low and g_abs > 1e-9:
                                inv_conf = 0.5 + 0.5 / max(est_cnt, 1.0)
                            else:
                                inv_conf = 0.5 + 0.25 / max(est_cnt, 1.0)

                        # Map inversion confidence [0.5, 1.0] -> inversion risk [0, 1].
                        inv_risk = max(0.0, min(1.0, 2.0 * (inv_conf - 0.5)))
                        isolation_factor = 1.0 if is_singleton else (0.6 if is_low else 1.0 / max(est_cnt, 1.0))
                        # Under DP, isolation certainty scales smoothly with Hessian SNR.
                        if explicit_cnt is None and eff_noise_h > 0.0:
                            snr_h_local = abs(h_val) / eff_noise_h
                            isolation_factor *= min(1.0, snr_h_local / 4.0)

                        bin_risk = max(
                            0.0,
                            min(1.0, 0.45 * isolation_factor + 0.30 * narrowing * isolation_factor + 0.25 * inv_risk),
                        )
                        narrowing_vals.append(narrowing)
                        inversion_scores.append(inv_risk)
                        snr_vals.append(min(snr_g, 1e6))

                        if is_low or bin_risk >= 0.25:
                            findings.append(
                                TimberStrikeFinding(
                                    round_number=batch.round_number,
                                    depth=batch.depth,
                                    node_id=nh.node_id,
                                    output_idx=nh.output_idx,
                                    feature_idx=feat_idx,
                                    feature_name=names[feat_idx],
                                    bin_idx=b_idx,
                                    interval_low=low,
                                    interval_high=high,
                                    is_nan_bin=is_nan,
                                    estimated_count=round(est_cnt, 4),
                                    is_singleton=is_singleton,
                                    interval_narrowing=round(narrowing, 6),
                                    gradient_magnitude=round(g_abs, 6),
                                    gradient_snr=round(min(snr_g, 1e6), 6),
                                    label_inversion_confidence=round(inv_conf, 6),
                                    risk_score=round(bin_risk, 6),
                                    risk_level=_risk_tier(bin_risk),
                                )
                            )

        singleton_rate = singleton_count / max(nonempty_bins, 1)
        low_count_rate = low_count / max(nonempty_bins, 1)
        mean_narrowing = float(np.mean(narrowing_vals)) if narrowing_vals else 0.0
        max_narrowing = float(np.max(narrowing_vals)) if narrowing_vals else 0.0
        grad_inv_score = float(np.mean(inversion_scores)) if inversion_scores else 0.0
        mean_snr = float(np.mean(snr_vals)) if snr_vals else 0.0

        # Composite risk score in [0, 1] combining singleton/low-count isolation, narrowing, and gradient inversion.
        overall_risk = max(
            0.0,
            min(
                1.0,
                0.40 * min(1.0, 2.0 * singleton_rate + 0.5 * low_count_rate)
                + 0.35 * grad_inv_score
                + 0.25 * (mean_narrowing * min(1.0, low_count_rate + 0.2)),
            ),
        )
        findings_sorted = tuple(
            sorted(findings, key=lambda f: (f.risk_score, f.gradient_snr), reverse=True)[: self.config.max_findings]
        )
        return TimberStrikeReport(
            objective=objective,
            total_histograms_audited=total_histograms,
            total_bins_inspected=total_bins,
            total_nonempty_bins=nonempty_bins,
            singleton_bin_count=singleton_count,
            low_count_bin_count=low_count,
            singleton_exposure_rate=round(singleton_rate, 6),
            low_count_exposure_rate=round(low_count_rate, 6),
            mean_interval_narrowing=round(mean_narrowing, 6),
            max_interval_narrowing=round(max_narrowing, 6),
            gradient_inversion_score=round(grad_inv_score, 6),
            mean_gradient_snr=round(mean_snr, 6),
            dp_mitigation_applied=dp_applied,
            dp_epsilon_spent=round(total_eps, 6),
            dp_delta_spent=total_delta,
            raw_risk_score=None,
            dp_risk_score=round(overall_risk, 6) if dp_applied else None,
            raw_vs_dp_leakage_reduction=None,
            overall_risk_score=round(overall_risk, 6),
            risk_tier=_risk_tier(overall_risk),
            findings=findings_sorted,
        )

    def compare_raw_vs_dp(
        self,
        raw_batches: Sequence[ClientHistogramBatch],
        dp_batches: Sequence[ClientHistogramBatch],
        bin_edges: Sequence[Sequence[float]],
        *,
        feature_names: Sequence[str] | None = None,
        objective: str = BINARY_OBJECTIVE,
        noise_std_g: float = 0.0,
        noise_std_h: float = 0.0,
        dp_epsilon: float = 0.0,
        dp_delta: float = 0.0,
        feature_bounds: Sequence[tuple[float, float]] | None = None,
    ) -> TimberStrikeReport:
        """Compare privacy leakage between raw non-DP histograms and DP-protected histograms."""
        raw_report = self.audit(
            raw_batches,
            bin_edges,
            feature_names=feature_names,
            objective=objective,
            feature_bounds=feature_bounds,
        )
        dp_report = self.audit(
            dp_batches,
            bin_edges,
            feature_names=feature_names,
            objective=objective,
            noise_std_g=noise_std_g,
            noise_std_h=noise_std_h,
            dp_epsilon=dp_epsilon,
            dp_delta=dp_delta,
            feature_bounds=feature_bounds,
            raw_reference_batches=raw_batches,
        )
        reduction = (
            (raw_report.overall_risk_score - dp_report.overall_risk_score)
            / max(raw_report.overall_risk_score, 1e-12)
            if raw_report.overall_risk_score > 0.0
            else 0.0
        )
        return TimberStrikeReport(
            objective=dp_report.objective,
            total_histograms_audited=dp_report.total_histograms_audited,
            total_bins_inspected=dp_report.total_bins_inspected,
            total_nonempty_bins=dp_report.total_nonempty_bins,
            singleton_bin_count=dp_report.singleton_bin_count,
            low_count_bin_count=dp_report.low_count_bin_count,
            singleton_exposure_rate=dp_report.singleton_exposure_rate,
            low_count_exposure_rate=dp_report.low_count_exposure_rate,
            mean_interval_narrowing=dp_report.mean_interval_narrowing,
            max_interval_narrowing=dp_report.max_interval_narrowing,
            gradient_inversion_score=dp_report.gradient_inversion_score,
            mean_gradient_snr=dp_report.mean_gradient_snr,
            dp_mitigation_applied=True,
            dp_epsilon_spent=dp_report.dp_epsilon_spent,
            dp_delta_spent=dp_report.dp_delta_spent,
            raw_risk_score=raw_report.overall_risk_score,
            dp_risk_score=dp_report.overall_risk_score,
            raw_vs_dp_leakage_reduction=round(reduction, 6),
            overall_risk_score=dp_report.overall_risk_score,
            risk_tier=dp_report.risk_tier,
            findings=dp_report.findings,
        )
