"""Canary-based empirical erasure verification and membership-inference auditing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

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
    ) -> ProbeOutputs:
        """Build ProbeOutputs from logits, probabilities, dict, or ProbeOutputs."""
        if isinstance(raw_outputs, ProbeOutputs):
            return raw_outputs
        y = _to_numpy_opt(labels)
        if y is None:
            raise ValueError("labels are required to build ProbeOutputs")
        y = y.reshape(-1)
        n = len(y)

        logits_arr: Optional[np.ndarray] = None
        probs_arr: Optional[np.ndarray] = None
        losses_arr: Optional[np.ndarray] = None
        preds_arr: Optional[np.ndarray] = None

        if isinstance(raw_outputs, dict):
            logits_arr = _to_numpy_opt(raw_outputs.get("logits"))
            probs_arr = _to_numpy_opt(raw_outputs.get("probabilities"))
            losses_arr = _to_numpy_opt(raw_outputs.get("losses"))
            preds_arr = _to_numpy_opt(raw_outputs.get("predictions"))
        else:
            arr = _to_numpy_opt(raw_outputs)
            assert arr is not None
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
                        logits_arr = np.stack([np.zeros_like(flat), flat], axis=1)
                else:
                    # Auto-detect binary probabilities vs regression scalar predictions.
                    unique_y = set(np.unique(y).tolist())
                    if unique_y <= {0.0, 1.0} and np.all(flat >= 0.0) and np.all(flat <= 1.0):
                        probs_arr = np.stack([1.0 - flat, flat], axis=1)
                    else:
                        preds_arr = flat
            else:
                raise ValueError(f"unsupported model output shape {arr.shape}")

        if task_type == "regression" or (preds_arr is not None and probs_arr is None and logits_arr is None):
            preds = preds_arr if preds_arr is not None else np.zeros(n, dtype=np.float64)
            losses = losses_arr if losses_arr is not None else (preds - y) ** 2
            abs_err = np.abs(preds - y)
            return cls(
                probabilities=preds.reshape(n, 1),
                losses=losses.reshape(n),
                confidences=np.exp(-np.clip(losses, 0.0, 50.0)),
                margins=-abs_err,
                accuracies=None,
                is_regression=True,
            )

        if probs_arr is None:
            assert logits_arr is not None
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
    """Exact rank-based Mann-Whitney ROC-AUC in pure numpy."""
    pos = np.asarray(member_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(nonmember_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("member_scores and nonmember_scores must be non-empty")
    # Pairwise comparison matrix is exact and fast for audit probe sizes.
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return float(wins / float(pos.size * neg.size))


def compute_mia_advantage(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> float:
    """Compute optimal threshold membership-inference advantage max_tau |TPR(tau) - FPR(tau)|."""
    pos = np.asarray(member_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(nonmember_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("member_scores and nonmember_scores must be non-empty")
    thresholds = np.unique(np.concatenate([pos, neg]))
    best_adv = 0.0
    for tau in thresholds:
        tpr = float(np.mean(pos >= tau))
        fpr = float(np.mean(neg >= tau))
        best_adv = max(best_adv, abs(tpr - fpr))
    return float(best_adv)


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

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_mia_auc_deviation <= 0.5:
            raise ValueError("max_mia_auc_deviation must lie in [0, 0.5]")
        if not 0.0 <= self.max_mia_advantage <= 1.0:
            raise ValueError("max_mia_advantage must lie in [0, 1]")
        if not 0.0 <= self.min_retained_accuracy_ratio <= 1.0:
            raise ValueError("min_retained_accuracy_ratio must lie in [0, 1]")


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
    ) -> ErasureAuditResult:
        """Compute empirical erasure, MIA, prediction shift, and baseline comparison metrics."""
        cb = ProbeOutputs.from_raw(canary_before, canary_labels, task_type=task_type)
        ca = ProbeOutputs.from_raw(canary_after, canary_labels, task_type=task_type)
        nb = ProbeOutputs.from_raw(nonmember_before, nonmember_labels, task_type=task_type)
        na = ProbeOutputs.from_raw(nonmember_after, nonmember_labels, task_type=task_type)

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

        ret_loss_b = ret_loss_a = ret_acc_b = ret_acc_a = ret_retention = ret_l1_shift = None
        if retained_before is not None and retained_after is not None and retained_labels is not None:
            rb = ProbeOutputs.from_raw(retained_before, retained_labels, task_type=task_type)
            ra = ProbeOutputs.from_raw(retained_after, retained_labels, task_type=task_type)
            ret_loss_b = float(np.mean(rb.losses))
            ret_loss_a = float(np.mean(ra.losses))
            ret_l1_shift = float(np.mean(np.sum(np.abs(rb.probabilities - ra.probabilities), axis=1)))
            if rb.accuracies is not None and ra.accuracies is not None:
                ret_acc_b = float(np.mean(rb.accuracies))
                ret_acc_a = float(np.mean(ra.accuracies))
                ret_retention = float(ret_acc_a / max(ret_acc_b, 1e-12))
            else:
                ret_retention = float(min(1.0, max(0.0, ret_loss_b / max(ret_loss_a, 1e-12))))

        base_can_l1 = base_can_kl = base_non_l1 = base_ret_l1 = None
        if baseline_canary is not None:
            bc = ProbeOutputs.from_raw(baseline_canary, canary_labels, task_type=task_type)
            base_can_l1 = float(np.mean(np.sum(np.abs(ca.probabilities - bc.probabilities), axis=1)))
            base_can_kl = 0.0 if ca.is_regression else _mean_kl(bc.probabilities, ca.probabilities)
        if baseline_nonmember is not None:
            bn = ProbeOutputs.from_raw(baseline_nonmember, nonmember_labels, task_type=task_type)
            base_non_l1 = float(np.mean(np.sum(np.abs(na.probabilities - bn.probabilities), axis=1)))
        if baseline_retained is not None and retained_after is not None and retained_labels is not None:
            br = ProbeOutputs.from_raw(baseline_retained, retained_labels, task_type=task_type)
            ra = ProbeOutputs.from_raw(retained_after, retained_labels, task_type=task_type)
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
        )
