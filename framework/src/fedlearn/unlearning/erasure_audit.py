"""Canary-based empirical erasure verification and membership-inference auditing."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal, Optional

import numpy as np


def _to_numpy_opt(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_v = np.exp(np.clip(shifted, -80.0, 80.0))
    return exp_v / np.sum(exp_v, axis=1, keepdims=True)


def _validate_probe_array(arr: np.ndarray, name: str, expected_n: int) -> np.ndarray:
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite (no NaN or Inf)")
    if arr.ndim == 0 or arr.shape[0] != expected_n:
        got = 0 if arr.ndim == 0 else arr.shape[0]
        raise ValueError(f"{name} length {got} does not match labels length {expected_n}")
    return arr


@dataclass(frozen=True)
class ProbeOutputs:
    """Normalized model evaluation outputs on one probe split (canaries, non-members, or retained)."""

    probabilities: np.ndarray
    losses: np.ndarray
    confidences: np.ndarray
    margins: np.ndarray
    accuracies: Optional[np.ndarray] = None
    is_regression: bool = False

    @classmethod
    def from_raw(
        cls,
        raw_outputs: Any,
        labels: Any,
        *,
        task_type: str = "auto",
        input_kind: Literal["auto", "logits", "probabilities"] = "auto",
    ) -> ProbeOutputs:
        """Build ProbeOutputs from logits, probabilities, dict, or ProbeOutputs."""
        if input_kind not in ("auto", "logits", "probabilities"):
            raise ValueError(f"input_kind must be 'auto', 'logits', or 'probabilities', got {input_kind!r}")
        if task_type not in ("auto", "classification", "binary", "regression"):
            raise ValueError(f"unsupported task_type {task_type!r}")
        if isinstance(raw_outputs, ProbeOutputs):
            return raw_outputs
        y = _to_numpy_opt(labels)
        if y is None:
            raise ValueError("labels are required to build ProbeOutputs")
        y = y.reshape(-1)
        n = len(y)
        if n == 0:
            raise ValueError("labels and raw_outputs must be non-empty")
        if not np.isfinite(y).all():
            raise ValueError("labels must be finite (no NaN or Inf)")

        logits_arr: Optional[np.ndarray] = None
        probs_arr: Optional[np.ndarray] = None
        losses_arr: Optional[np.ndarray] = None
        preds_arr: Optional[np.ndarray] = None

        if isinstance(raw_outputs, dict):
            logits_arr = _to_numpy_opt(raw_outputs.get("logits"))
            probs_arr = _to_numpy_opt(raw_outputs.get("probabilities"))
            losses_arr = _to_numpy_opt(raw_outputs.get("losses"))
            preds_arr = _to_numpy_opt(raw_outputs.get("predictions"))
            if logits_arr is not None:
                _validate_probe_array(logits_arr, "logits", n)
            if probs_arr is not None:
                _validate_probe_array(probs_arr, "probabilities", n)
            if losses_arr is not None:
                _validate_probe_array(losses_arr, "losses", n)
            if preds_arr is not None:
                _validate_probe_array(preds_arr, "predictions", n)
            if logits_arr is None and probs_arr is None and losses_arr is None and preds_arr is None:
                raise ValueError(
                    "raw_outputs dict must contain at least one of 'logits', 'probabilities', 'losses', or 'predictions'"
                )
            if input_kind == "logits" and task_type != "regression":
                if logits_arr is None and preds_arr is None:
                    raise ValueError("input_kind='logits' requires 'logits' in raw_outputs dict")
                probs_arr = None
            elif input_kind == "probabilities" and task_type != "regression":
                if probs_arr is None and preds_arr is None:
                    raise ValueError("input_kind='probabilities' requires 'probabilities' in raw_outputs dict")
                logits_arr = None

            if probs_arr is not None:
                if probs_arr.ndim == 1 or (probs_arr.ndim == 2 and probs_arr.shape[1] == 1):
                    flat_p = probs_arr.reshape(-1)
                    if task_type == "regression":
                        preds_arr = flat_p
                        probs_arr = None
                    else:
                        if np.any(flat_p < -1e-6) or np.any(flat_p > 1.0 + 1e-6):
                            raise ValueError("1D probabilities must lie in [0, 1]")
                        clipped_p = np.clip(flat_p, 0.0, 1.0)
                        probs_arr = np.stack([1.0 - clipped_p, clipped_p], axis=1)
                elif probs_arr.ndim == 2 and probs_arr.shape[1] >= 2:
                    if np.any(probs_arr < -1e-6) or np.any(probs_arr > 1.0 + 1e-6):
                        raise ValueError("probabilities must lie in [0, 1]")
                    row_sums = np.sum(probs_arr, axis=1)
                    if not np.allclose(row_sums, 1.0, atol=1e-3):
                        raise ValueError("2D probability rows must sum to 1.0")
                    probs_arr = np.clip(probs_arr, 1e-12, 1.0)
                    probs_arr = probs_arr / np.sum(probs_arr, axis=1, keepdims=True)
                else:
                    raise ValueError(f"unsupported probabilities shape {probs_arr.shape}")

            if logits_arr is not None:
                if logits_arr.ndim == 1 or (logits_arr.ndim == 2 and logits_arr.shape[1] == 1):
                    flat_l = logits_arr.reshape(-1)
                    if task_type == "regression":
                        preds_arr = flat_l
                        logits_arr = None
                    else:
                        logits_arr = flat_l
                elif logits_arr.ndim != 2 or logits_arr.shape[1] < 2:
                    raise ValueError(f"unsupported logits shape {logits_arr.shape}")
        else:
            arr = _to_numpy_opt(raw_outputs)
            assert arr is not None
            _validate_probe_array(arr, "raw_outputs", n)
            if input_kind == "logits":
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    logits_arr = arr
                elif arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
                    flat = arr.reshape(-1)
                    if task_type == "regression":
                        preds_arr = flat
                    else:
                        logits_arr = flat
                else:
                    raise ValueError(f"unsupported model output shape {arr.shape}")
            elif input_kind == "probabilities":
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    if np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):
                        raise ValueError("probabilities must lie in [0, 1]")
                    row_sums = np.sum(arr, axis=1)
                    if not np.allclose(row_sums, 1.0, atol=1e-3):
                        raise ValueError("probabilities rows must sum to 1.0")
                    probs_arr = np.clip(arr, 1e-12, 1.0)
                    probs_arr = probs_arr / np.sum(probs_arr, axis=1, keepdims=True)
                elif arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
                    flat = arr.reshape(-1)
                    if task_type == "regression":
                        preds_arr = flat
                    else:
                        if np.any(flat < -1e-6) or np.any(flat > 1.0 + 1e-6):
                            raise ValueError("1D probabilities must lie in [0, 1]")
                        clipped_p = np.clip(flat, 0.0, 1.0)
                        probs_arr = np.stack([1.0 - clipped_p, clipped_p], axis=1)
                else:
                    raise ValueError(f"unsupported model output shape {arr.shape}")
            else:
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    # Detect probability simplex vs raw logits.
                    row_sums = np.sum(arr, axis=1)
                    if np.all(arr >= -1e-6) and np.all(arr <= 1.0 + 1e-6) and np.allclose(row_sums, 1.0, atol=1e-4):
                        probs_arr = np.clip(arr, 1e-12, 1.0)
                        probs_arr = probs_arr / np.sum(probs_arr, axis=1, keepdims=True)
                    else:
                        logits_arr = arr
                elif arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
                    flat = arr.reshape(-1)
                    if task_type == "regression":
                        preds_arr = flat
                    elif task_type == "binary":
                        if np.all(flat >= 0.0) and np.all(flat <= 1.0):
                            probs_arr = np.stack([1.0 - flat, flat], axis=1)
                        else:
                            logits_arr = flat
                    else:
                        # Auto-detect binary probabilities vs regression scalar predictions.
                        unique_y = set(np.unique(y).tolist())
                        if unique_y <= {0.0, 1.0} and np.all(flat >= 0.0) and np.all(flat <= 1.0):
                            probs_arr = np.stack([1.0 - flat, flat], axis=1)
                        else:
                            preds_arr = flat
                else:
                    raise ValueError(f"unsupported model output shape {arr.shape}")

        if task_type == "regression" or (
            (preds_arr is not None or losses_arr is not None)
            and probs_arr is None
            and logits_arr is None
        ):
            preds = preds_arr.reshape(n) if preds_arr is not None else np.zeros(n, dtype=np.float64)
            losses = losses_arr.reshape(n) if losses_arr is not None else (preds - y) ** 2
            abs_err = np.abs(preds - y) if preds_arr is not None else losses
            return cls(
                probabilities=preds.reshape(n, 1),
                losses=losses.reshape(n),
                confidences=np.exp(-np.clip(losses, 0.0, 50.0)),
                margins=-abs_err,
                accuracies=None,
                is_regression=True,
            )

        if probs_arr is None:
            if logits_arr is None:
                raise ValueError("could not extract logits or probabilities from raw_outputs")
            if logits_arr.ndim == 1:
                p1 = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -80.0, 80.0)))
                probs_arr = np.stack([1.0 - p1, p1], axis=1)
                logits_arr = np.stack([np.zeros_like(logits_arr), logits_arr], axis=1)
            else:
                probs_arr = _softmax(logits_arr)
        elif logits_arr is None:
            clipped = np.clip(probs_arr, 1e-12, 1.0)
            logits_arr = np.log(clipped)

        y_int = y.astype(np.int64)
        num_classes = probs_arr.shape[1]
        if np.any(y_int < 0) or np.any(y_int >= num_classes):
            raise ValueError(f"class labels out of range [0, {num_classes - 1}]")
        row_idx = np.arange(n)
        true_probs = np.clip(probs_arr[row_idx, y_int], 1e-12, 1.0)
        losses = losses_arr.reshape(n) if losses_arr is not None else -np.log(true_probs)

        true_logits = logits_arr[row_idx, y_int]
        mask_other = np.ones_like(logits_arr, dtype=bool)
        mask_other[row_idx, y_int] = False
        max_other = np.max(np.where(mask_other, logits_arr, -np.inf), axis=1)
        margins = true_logits - max_other
        acc = (np.argmax(probs_arr, axis=1) == y_int).astype(np.float64)

        return cls(
            probabilities=probs_arr,
            losses=losses,
            confidences=true_probs,
            margins=margins,
            accuracies=acc,
            is_regression=False,
        )


def compute_roc_auc(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney ROC-AUC in pure numpy in O((N1 + N0) log N0)."""
    pos = np.asarray(member_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(nonmember_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("member_scores and nonmember_scores must be non-empty")
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError("member_scores and nonmember_scores must be finite")
    neg_sorted = np.sort(neg)
    less = np.searchsorted(neg_sorted, pos, side="left")
    less_or_eq = np.searchsorted(neg_sorted, pos, side="right")
    wins = 0.5 * float(np.sum(less + less_or_eq))
    return float(wins / float(pos.size * neg.size))


def compute_mia_advantage(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> float:
    """Compute optimal threshold membership-inference advantage max_tau |TPR(tau) - FPR(tau)| in O(N log N)."""
    pos = np.asarray(member_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(nonmember_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("member_scores and nonmember_scores must be non-empty")
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError("member_scores and nonmember_scores must be finite")
    pos_sorted = np.sort(pos)
    neg_sorted = np.sort(neg)
    thresholds = np.unique(np.concatenate([pos_sorted, neg_sorted]))
    tpr = (pos.size - np.searchsorted(pos_sorted, thresholds, side="left")) / float(pos.size)
    fpr = (neg.size - np.searchsorted(neg_sorted, thresholds, side="left")) / float(neg.size)
    return float(np.max(np.abs(tpr - fpr)))


def compute_tpr_at_fpr(
    member_scores: np.ndarray,
    nonmember_scores: np.ndarray,
    *,
    target_fpr: float = 0.01,
) -> float:
    """Compute tie-safe linearly interpolated TPR at ``target_fpr`` in O(N log N)."""
    pos = np.asarray(member_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(nonmember_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("member_scores and nonmember_scores must be non-empty")
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError("member_scores and nonmember_scores must be finite")
    if not (0.0 <= target_fpr <= 1.0) or not math.isfinite(target_fpr):
        raise ValueError(f"target_fpr must lie in [0, 1], got {target_fpr!r}")

    pos_sorted = np.sort(pos)
    neg_sorted = np.sort(neg)
    thresholds = np.unique(np.concatenate([pos_sorted, neg_sorted]))[::-1]
    tprs = (pos.size - np.searchsorted(pos_sorted, thresholds, side="left")) / float(pos.size)
    fprs = (neg.size - np.searchsorted(neg_sorted, thresholds, side="left")) / float(neg.size)

    unique_fprs: list[float] = [0.0]
    unique_tprs: list[float] = [0.0]
    for f_val, t_val in zip(fprs.tolist(), tprs.tolist()):
        if math.isclose(f_val, unique_fprs[-1], abs_tol=1e-15):
            if t_val > unique_tprs[-1]:
                unique_tprs[-1] = t_val
        else:
            unique_fprs.append(f_val)
            unique_tprs.append(t_val)
    if not math.isclose(unique_fprs[-1], 1.0, abs_tol=1e-15):
        unique_fprs.append(1.0)
        unique_tprs.append(1.0)
    elif unique_tprs[-1] < 1.0:
        unique_tprs[-1] = 1.0
    return float(np.interp(float(target_fpr), unique_fprs, unique_tprs))


def _mean_kl(p_ref: np.ndarray, p_target: np.ndarray) -> float:
    p = np.clip(p_ref, 1e-12, 1.0)
    q = np.clip(p_target, 1e-12, 1.0)
    return float(np.mean(np.sum(p * np.log(p / q), axis=1)))


@dataclass(frozen=True)
class ErasureThresholds:
    """Acceptance thresholds for empirical canary erasure and utility retention."""

    max_mia_auc_deviation: float = 0.15
    max_mia_advantage: float = 0.25
    min_canary_confidence_drop: float = 0.0
    min_retained_accuracy_ratio: float = 0.90
    max_baseline_l1_distance: Optional[float] = None
    max_tpr_at_1pct_fpr: Optional[float] = None
    max_fdp_epsilon: Optional[float] = None
    fdp_delta: float = 1e-5
    fdp_confidence: float = 0.95

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_mia_auc_deviation <= 0.5:
            raise ValueError("max_mia_auc_deviation must lie in [0, 0.5]")
        if not 0.0 <= self.max_mia_advantage <= 1.0:
            raise ValueError("max_mia_advantage must lie in [0, 1]")
        if not 0.0 <= self.min_retained_accuracy_ratio <= 1.0:
            raise ValueError("min_retained_accuracy_ratio must lie in [0, 1]")
        if self.max_tpr_at_1pct_fpr is not None and (
            not math.isfinite(self.max_tpr_at_1pct_fpr) or not 0.0 <= self.max_tpr_at_1pct_fpr <= 1.0
        ):
            raise ValueError("max_tpr_at_1pct_fpr must lie in [0, 1]")
        if self.max_fdp_epsilon is not None and (
            not math.isfinite(self.max_fdp_epsilon) or self.max_fdp_epsilon < 0.0
        ):
            raise ValueError("max_fdp_epsilon must be finite and non-negative")
        if not math.isfinite(self.fdp_delta) or not 0.0 < self.fdp_delta < 1.0:
            raise ValueError("fdp_delta must lie strictly in (0, 1)")
        if not math.isfinite(self.fdp_confidence) or not 0.0 < self.fdp_confidence < 1.0:
            raise ValueError("fdp_confidence must lie strictly in (0, 1)")


@dataclass(frozen=True)
class ErasureAuditResult:
    """Complete empirical erasure audit verdict and quantitative evidence."""

    passed: bool
    verdict: str
    reasons: tuple[str, ...]
    canary_loss_before: float
    canary_loss_after: float
    canary_loss_gap: float
    canary_confidence_before: float
    canary_confidence_after: float
    canary_confidence_drop: float
    canary_margin_before: float
    canary_margin_after: float
    canary_margin_drop: float
    canary_prediction_l1_shift: float
    canary_kl_divergence: float
    nonmember_loss_before: float
    nonmember_loss_after: float
    canary_vs_nonmember_loss_gap: float
    mia_auc_before: float
    mia_auc_after: float
    mia_advantage_before: float
    mia_advantage_after: float
    retained_loss_before: Optional[float] = None
    retained_loss_after: Optional[float] = None
    retained_accuracy_before: Optional[float] = None
    retained_accuracy_after: Optional[float] = None
    retained_utility_retention: Optional[float] = None
    retained_prediction_l1_shift: Optional[float] = None
    baseline_canary_l1_distance: Optional[float] = None
    baseline_canary_kl_distance: Optional[float] = None
    baseline_nonmember_l1_distance: Optional[float] = None
    baseline_retained_l1_distance: Optional[float] = None
    tpr_at_1pct_fpr_before: Optional[float] = None
    tpr_at_1pct_fpr_after: Optional[float] = None
    fdp_epsilon_before: Optional[float] = None
    fdp_epsilon_after: Optional[float] = None
    fdp_epsilon_lower_bound: Optional[float] = None
    fdp_mu_after: Optional[float] = None
    fdp_audit_power: Optional[float] = None

    @property
    def tpr_at_1pct_fpr(self) -> Optional[float]:
        return self.tpr_at_1pct_fpr_after

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "canary_loss_before": self.canary_loss_before,
            "canary_loss_after": self.canary_loss_after,
            "canary_loss_gap": self.canary_loss_gap,
            "canary_confidence_before": self.canary_confidence_before,
            "canary_confidence_after": self.canary_confidence_after,
            "canary_confidence_drop": self.canary_confidence_drop,
            "canary_margin_before": self.canary_margin_before,
            "canary_margin_after": self.canary_margin_after,
            "canary_margin_drop": self.canary_margin_drop,
            "canary_prediction_l1_shift": self.canary_prediction_l1_shift,
            "canary_kl_divergence": self.canary_kl_divergence,
            "nonmember_loss_before": self.nonmember_loss_before,
            "nonmember_loss_after": self.nonmember_loss_after,
            "canary_vs_nonmember_loss_gap": self.canary_vs_nonmember_loss_gap,
            "mia_auc_before": self.mia_auc_before,
            "mia_auc_after": self.mia_auc_after,
            "mia_advantage_before": self.mia_advantage_before,
            "mia_advantage_after": self.mia_advantage_after,
            "retained_loss_before": self.retained_loss_before,
            "retained_loss_after": self.retained_loss_after,
            "retained_accuracy_before": self.retained_accuracy_before,
            "retained_accuracy_after": self.retained_accuracy_after,
            "retained_utility_retention": self.retained_utility_retention,
            "retained_prediction_l1_shift": self.retained_prediction_l1_shift,
            "baseline_canary_l1_distance": self.baseline_canary_l1_distance,
            "baseline_canary_kl_distance": self.baseline_canary_kl_distance,
            "baseline_nonmember_l1_distance": self.baseline_nonmember_l1_distance,
            "baseline_retained_l1_distance": self.baseline_retained_l1_distance,
            "tpr_at_1pct_fpr": self.tpr_at_1pct_fpr_after,
            "tpr_at_1pct_fpr_before": self.tpr_at_1pct_fpr_before,
            "tpr_at_1pct_fpr_after": self.tpr_at_1pct_fpr_after,
            "fdp_epsilon_before": self.fdp_epsilon_before,
            "fdp_epsilon_after": self.fdp_epsilon_after,
            "fdp_epsilon_lower_bound": self.fdp_epsilon_lower_bound,
            "fdp_mu_after": self.fdp_mu_after,
            "fdp_audit_power": self.fdp_audit_power,
        }


class ErasureAuditor:
    """Empirically verifies client unlearning using canary gaps, MIA probes, and retained utility."""

    def __init__(self, thresholds: Optional[ErasureThresholds] = None) -> None:
        self.thresholds = thresholds if thresholds is not None else ErasureThresholds()

    def audit(
        self,
        *,
        canary_before: ProbeOutputs | Any,
        canary_after: ProbeOutputs | Any,
        canary_labels: Any,
        nonmember_before: ProbeOutputs | Any,
        nonmember_after: ProbeOutputs | Any,
        nonmember_labels: Any,
        retained_before: Optional[ProbeOutputs | Any] = None,
        retained_after: Optional[ProbeOutputs | Any] = None,
        retained_labels: Optional[Any] = None,
        baseline_canary: Optional[ProbeOutputs | Any] = None,
        baseline_nonmember: Optional[ProbeOutputs | Any] = None,
        baseline_retained: Optional[ProbeOutputs | Any] = None,
        task_type: str = "auto",
        input_kind: Literal["auto", "logits", "probabilities"] = "auto",
    ) -> ErasureAuditResult:
        """Compute empirical erasure, MIA, f-DP, prediction shift, and baseline comparison metrics."""
        cb = ProbeOutputs.from_raw(canary_before, canary_labels, task_type=task_type, input_kind=input_kind)
        ca = ProbeOutputs.from_raw(canary_after, canary_labels, task_type=task_type, input_kind=input_kind)
        nb = ProbeOutputs.from_raw(nonmember_before, nonmember_labels, task_type=task_type, input_kind=input_kind)
        na = ProbeOutputs.from_raw(nonmember_after, nonmember_labels, task_type=task_type, input_kind=input_kind)

        canary_loss_b = float(np.mean(cb.losses))
        canary_loss_a = float(np.mean(ca.losses))
        canary_conf_b = float(np.mean(cb.confidences))
        canary_conf_a = float(np.mean(ca.confidences))
        canary_margin_b = float(np.mean(cb.margins))
        canary_margin_a = float(np.mean(ca.margins))

        nonmember_loss_b = float(np.mean(nb.losses))
        nonmember_loss_a = float(np.mean(na.losses))

        l1_shift = float(np.mean(np.sum(np.abs(cb.probabilities - ca.probabilities), axis=1)))
        kl_div = 0.0 if cb.is_regression else _mean_kl(cb.probabilities, ca.probabilities)

        # Attack score = negative loss (higher score indicates stronger memorization / membership).
        mia_auc_b = compute_roc_auc(-cb.losses, -nb.losses)
        mia_auc_a = compute_roc_auc(-ca.losses, -na.losses)
        mia_adv_b = compute_mia_advantage(-cb.losses, -nb.losses)
        mia_adv_a = compute_mia_advantage(-ca.losses, -na.losses)

        n_can_b, n_non_b = len(cb.losses), len(nb.losses)
        n_can_a, n_non_a = len(ca.losses), len(na.losses)
        tpr_1pct_b = (
            compute_tpr_at_fpr(-cb.losses, -nb.losses, target_fpr=0.01)
            if (n_can_b >= 2 and n_non_b >= 2)
            else None
        )
        tpr_1pct_a = (
            compute_tpr_at_fpr(-ca.losses, -na.losses, target_fpr=0.01)
            if (n_can_a >= 2 and n_non_a >= 2)
            else None
        )

        fdp_eps_b = fdp_eps_a = fdp_eps_lb = fdp_mu_a = fdp_pwr = None
        if n_can_a >= 2 and n_non_a >= 2:
            # Lazy-import keeps top-level `fedlearn.unlearning` 100% torch-free.
            from fedlearn.privacy.audit import audit_power, one_run_fdp_audit

            fdp_after = one_run_fdp_audit(
                -ca.losses,
                -na.losses,
                delta=self.thresholds.fdp_delta,
                confidence=self.thresholds.fdp_confidence,
            )
            fdp_mu_a = float(fdp_after.mu_empirical)
            fdp_eps_lb = float(fdp_after.epsilon_lower_bound)
            fdp_eps_a = float(fdp_after.epsilon_lower_bound)
            if n_can_b >= 2 and n_non_b >= 2:
                fdp_before = one_run_fdp_audit(
                    -cb.losses,
                    -nb.losses,
                    delta=self.thresholds.fdp_delta,
                    confidence=self.thresholds.fdp_confidence,
                )
                fdp_eps_b = float(fdp_before.epsilon_lower_bound)
                mu_ref = max(float(fdp_before.mu_empirical), float(fdp_before.mu_lower_bound))
            else:
                mu_ref = max(float(fdp_after.mu_empirical), float(fdp_after.mu_lower_bound))
            fdp_pwr = float(audit_power(mu_ref, 0.0, num_inserted=n_can_a, num_unseen=n_non_a))

        ret_loss_b = ret_loss_a = ret_acc_b = ret_acc_a = ret_retention = ret_l1_shift = None
        if retained_before is not None and retained_after is not None and retained_labels is not None:
            rb = ProbeOutputs.from_raw(retained_before, retained_labels, task_type=task_type, input_kind=input_kind)
            ra = ProbeOutputs.from_raw(retained_after, retained_labels, task_type=task_type, input_kind=input_kind)
            ret_loss_b = float(np.mean(rb.losses))
            ret_loss_a = float(np.mean(ra.losses))
            ret_l1_shift = float(np.mean(np.sum(np.abs(rb.probabilities - ra.probabilities), axis=1)))
            if rb.accuracies is not None and ra.accuracies is not None:
                ret_acc_b = float(np.mean(rb.accuracies))
                ret_acc_a = float(np.mean(ra.accuracies))
                if ret_acc_b == 0.0 and ret_acc_a == 0.0:
                    ret_retention = 1.0
                else:
                    ret_retention = float(ret_acc_a / max(ret_acc_b, 1e-12))
            else:
                if ret_loss_b == 0.0 and ret_loss_a == 0.0:
                    ret_retention = 1.0
                else:
                    ret_retention = float(min(1.0, max(0.0, ret_loss_b / max(ret_loss_a, 1e-12))))

        base_can_l1 = base_can_kl = base_non_l1 = base_ret_l1 = None
        if baseline_canary is not None:
            bc = ProbeOutputs.from_raw(baseline_canary, canary_labels, task_type=task_type, input_kind=input_kind)
            base_can_l1 = float(np.mean(np.sum(np.abs(ca.probabilities - bc.probabilities), axis=1)))
            base_can_kl = 0.0 if ca.is_regression else _mean_kl(bc.probabilities, ca.probabilities)
        if baseline_nonmember is not None:
            bn = ProbeOutputs.from_raw(baseline_nonmember, nonmember_labels, task_type=task_type, input_kind=input_kind)
            base_non_l1 = float(np.mean(np.sum(np.abs(na.probabilities - bn.probabilities), axis=1)))
        if baseline_retained is not None and retained_after is not None and retained_labels is not None:
            br = ProbeOutputs.from_raw(baseline_retained, retained_labels, task_type=task_type, input_kind=input_kind)
            ra = ProbeOutputs.from_raw(retained_after, retained_labels, task_type=task_type, input_kind=input_kind)
            base_ret_l1 = float(np.mean(np.sum(np.abs(ra.probabilities - br.probabilities), axis=1)))

        reasons: list[str] = []
        erased_ok = True
        utility_ok = True
        baseline_ok = True

        if abs(mia_auc_a - 0.5) > self.thresholds.max_mia_auc_deviation:
            erased_ok = False
            reasons.append(
                f"post-unlearning MIA AUC {mia_auc_a:.4f} deviates > {self.thresholds.max_mia_auc_deviation:.4f} from 0.5"
            )
        if mia_adv_a > self.thresholds.max_mia_advantage:
            erased_ok = False
            reasons.append(
                f"post-unlearning MIA advantage {mia_adv_a:.4f} exceeds {self.thresholds.max_mia_advantage:.4f}"
            )
        if (
            self.thresholds.max_tpr_at_1pct_fpr is not None
            and tpr_1pct_a is not None
            and tpr_1pct_a > self.thresholds.max_tpr_at_1pct_fpr
        ):
            erased_ok = False
            reasons.append(
                f"post-unlearning TPR@1%FPR {tpr_1pct_a:.4f} exceeds {self.thresholds.max_tpr_at_1pct_fpr:.4f}"
            )
        if (
            self.thresholds.max_fdp_epsilon is not None
            and fdp_eps_a is not None
            and fdp_eps_a > self.thresholds.max_fdp_epsilon
        ):
            erased_ok = False
            reasons.append(
                f"post-unlearning f-DP epsilon {fdp_eps_a:.4f} exceeds {self.thresholds.max_fdp_epsilon:.4f}"
            )
        if (canary_conf_b - canary_conf_a) < self.thresholds.min_canary_confidence_drop:
            erased_ok = False
            reasons.append(
                f"canary confidence drop {(canary_conf_b - canary_conf_a):.4f} below {self.thresholds.min_canary_confidence_drop:.4f}"
            )
        if ret_retention is not None and ret_retention < self.thresholds.min_retained_accuracy_ratio:
            utility_ok = False
            reasons.append(
                f"retained utility retention {ret_retention:.4f} below {self.thresholds.min_retained_accuracy_ratio:.4f}"
            )
        if (
            self.thresholds.max_baseline_l1_distance is not None
            and base_can_l1 is not None
            and base_can_l1 > self.thresholds.max_baseline_l1_distance
        ):
            baseline_ok = False
            reasons.append(
                f"baseline canary L1 distance {base_can_l1:.4f} exceeds {self.thresholds.max_baseline_l1_distance:.4f}"
            )

        passed = erased_ok and utility_ok and baseline_ok
        if passed:
            verdict = "ERASED"
        elif not erased_ok:
            verdict = "RESIDUAL_MEMORIZATION"
        elif not utility_ok:
            verdict = "UTILITY_DEGRADED"
        else:
            verdict = "BASELINE_DIVERGENCE"

        return ErasureAuditResult(
            passed=passed,
            verdict=verdict,
            reasons=tuple(reasons),
            canary_loss_before=canary_loss_b,
            canary_loss_after=canary_loss_a,
            canary_loss_gap=canary_loss_a - canary_loss_b,
            canary_confidence_before=canary_conf_b,
            canary_confidence_after=canary_conf_a,
            canary_confidence_drop=canary_conf_b - canary_conf_a,
            canary_margin_before=canary_margin_b,
            canary_margin_after=canary_margin_a,
            canary_margin_drop=canary_margin_b - canary_margin_a,
            canary_prediction_l1_shift=l1_shift,
            canary_kl_divergence=kl_div,
            nonmember_loss_before=nonmember_loss_b,
            nonmember_loss_after=nonmember_loss_a,
            canary_vs_nonmember_loss_gap=abs(canary_loss_a - nonmember_loss_a),
            mia_auc_before=mia_auc_b,
            mia_auc_after=mia_auc_a,
            mia_advantage_before=mia_adv_b,
            mia_advantage_after=mia_adv_a,
            retained_loss_before=ret_loss_b,
            retained_loss_after=ret_loss_a,
            retained_accuracy_before=ret_acc_b,
            retained_accuracy_after=ret_acc_a,
            retained_utility_retention=ret_retention,
            retained_prediction_l1_shift=ret_l1_shift,
            baseline_canary_l1_distance=base_can_l1,
            baseline_canary_kl_distance=base_can_kl,
            baseline_nonmember_l1_distance=base_non_l1,
            baseline_retained_l1_distance=base_ret_l1,
            tpr_at_1pct_fpr_before=tpr_1pct_b,
            tpr_at_1pct_fpr_after=tpr_1pct_a,
            fdp_epsilon_before=fdp_eps_b,
            fdp_epsilon_after=fdp_eps_a,
            fdp_epsilon_lower_bound=fdp_eps_lb,
            fdp_mu_after=fdp_mu_a,
            fdp_audit_power=fdp_pwr,
        )

    def audit_models(
        self,
        *,
        before_predict_fn: Callable[[Any], Any],
        after_predict_fn: Callable[[Any], Any],
        canary_inputs: Any,
        canary_labels: Any,
        nonmember_inputs: Any,
        nonmember_labels: Any,
        retained_inputs: Optional[Any] = None,
        retained_labels: Optional[Any] = None,
        baseline_predict_fn: Optional[Callable[[Any], Any]] = None,
        task_type: str = "auto",
        input_kind: Literal["auto", "logits", "probabilities"] = "auto",
    ) -> ErasureAuditResult:
        """Evaluate callable models directly on canary, non-member, and optional retained/baseline splits."""
        return self.audit(
            canary_before=before_predict_fn(canary_inputs),
            canary_after=after_predict_fn(canary_inputs),
            canary_labels=canary_labels,
            nonmember_before=before_predict_fn(nonmember_inputs),
            nonmember_after=after_predict_fn(nonmember_inputs),
            nonmember_labels=nonmember_labels,
            retained_before=before_predict_fn(retained_inputs) if retained_inputs is not None else None,
            retained_after=after_predict_fn(retained_inputs) if retained_inputs is not None else None,
            retained_labels=retained_labels,
            baseline_canary=baseline_predict_fn(canary_inputs) if baseline_predict_fn is not None else None,
            baseline_nonmember=baseline_predict_fn(nonmember_inputs) if baseline_predict_fn is not None else None,
            baseline_retained=(
                baseline_predict_fn(retained_inputs)
                if baseline_predict_fn is not None and retained_inputs is not None
                else None
            ),
            task_type=task_type,
            input_kind=input_kind,
        )
