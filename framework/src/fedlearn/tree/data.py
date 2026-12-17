"""Local CSV loading and canonical numeric validation for federated tree workloads."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from .schema import (
    BINARY_OBJECTIVE,
    FEATURES,
    SUPPORTED_MISSING_POLICIES,
    objective_task_type,
    require_schema,
    resolve_classes_and_dim,
)

MAX_CSV_BYTES = 256 * 1024 * 1024
MAX_ROWS = 1_000_000
_F32_MAX = float(np.finfo(np.float32).max)
_MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})


def _canonicalize_float32_features(features, *, missing_policy: str) -> np.ndarray:
    if missing_policy not in SUPPORTED_MISSING_POLICIES:
        raise ValueError(f"missing_policy must be one of {SUPPORTED_MISSING_POLICIES}")
    raw = np.asarray(features, dtype="float64")
    if raw.ndim != 2 or not 1 <= raw.shape[0] <= MAX_ROWS or raw.shape[1] < 1:
        raise ValueError("features must be a non-empty 2D array within row limits")
    if np.isinf(raw).any():
        raise ValueError("features must not contain +/-inf values")
    nan_mask = np.isnan(raw)
    if nan_mask.any() and missing_policy == "reject":
        raise ValueError("features must be finite float32 values (missing_policy='reject')")
    finite_vals = raw[~nan_mask]
    if finite_vals.size > 0 and (np.abs(finite_vals) > _F32_MAX).any():
        raise ValueError("features must fit within finite float32 bounds")
    x = raw.astype("float32")
    if nan_mask.any():
        # Canonicalize quiet NaN bit-pattern so snapshot digests remain deterministic.
        x = np.where(nan_mask, np.float32(np.nan), x).astype("float32", copy=False)
    return np.ascontiguousarray(x, dtype="float32")


def _canonicalize_labels(
    labels,
    expected_rows: int,
    *,
    objective: str,
    classes: Sequence[str] | None,
    num_classes: int | None,
) -> np.ndarray:
    task = objective_task_type(objective)
    raw = np.asarray(labels, dtype="float64")
    if raw.ndim != 1 or len(raw) != expected_rows:
        raise ValueError("labels must be a 1D array matching the feature row count")
    if not np.isfinite(raw).all() or (np.abs(raw) > _F32_MAX).any():
        raise ValueError("labels must be finite float32 values")
    if task == "binary":
        if not np.isin(raw, [0.0, 1.0]).all():
            raise ValueError("binary:logistic requires labels in {0, 1}")
        return np.ascontiguousarray(raw.astype("float32"))
    if task == "multiclass":
        _, k, _ = resolve_classes_and_dim(objective, classes=classes, num_classes=num_classes)
        rounded = np.rint(raw)
        if not np.array_equal(raw, rounded) or (rounded < 0).any() or (rounded >= k).any():
            raise ValueError(f"multiclass objective {objective} requires integer labels in [0, {k - 1}]")
        return np.ascontiguousarray(rounded.astype("float32"))
    return np.ascontiguousarray(raw.astype("float32"))


def validate_features_and_labels(
    features,
    labels=None,
    *,
    feature_names: Sequence[str] | None = None,
    expected_width: int | None = None,
    objective: str = BINARY_OBJECTIVE,
    classes: Sequence[str] | None = None,
    num_classes: int | None = None,
    missing_policy: str = "reject",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate and canonicalize feature matrix and optional target vector."""
    if feature_names is not None:
        names = require_schema(feature_names)
        if expected_width is not None and expected_width != len(names):
            raise ValueError("expected_width disagrees with feature_names length")
        expected_width = len(names)
    x = _canonicalize_float32_features(features, missing_policy=missing_policy)
    if expected_width is not None and x.shape[1] != expected_width:
        raise ValueError(f"expected {expected_width} features, got {x.shape[1]}")
    if labels is None:
        return x, None
    y = _canonicalize_labels(
        labels,
        len(x),
        objective=objective,
        classes=classes,
        num_classes=num_classes,
    )
    return x, y


def dataset_digest(features: np.ndarray, labels: np.ndarray) -> str:
    """Compute a deterministic SHA-256 digest over canonical little-endian float32 arrays."""
    return hashlib.sha256(
        np.ascontiguousarray(features, dtype="<f4").tobytes()
        + np.ascontiguousarray(labels, dtype="<f4").tobytes()
    ).hexdigest()


def _parse_feature_cell(token: str, *, missing_policy: str) -> float:
    stripped = token.strip()
    if missing_policy == "allow" and stripped.lower() in _MISSING_TOKENS:
        return float("nan")
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"invalid numeric feature cell {token!r}") from exc
    if not np.isfinite(value) or abs(value) > _F32_MAX:
        raise ValueError("features must be finite float32 values (unless missing_policy='allow' for NaN)")
    return value


def _parse_label_cell(
    token: str,
    *,
    objective: str,
    class_index: dict[str, int] | None,
    num_classes: int,
) -> float:
    stripped = token.strip()
    task = objective_task_type(objective)
    if task == "binary":
        if stripped not in ("0", "1"):
            raise ValueError("binary CSV label must be '0' or '1'")
        return float(int(stripped))
    if task == "multiclass":
        if class_index is not None and stripped in class_index:
            return float(class_index[stripped])
        try:
            idx = int(stripped)
        except ValueError as exc:
            raise ValueError(f"invalid multiclass CSV label {token!r}") from exc
        if not 0 <= idx < num_classes:
            raise ValueError(f"multiclass CSV label {idx} out of range [0, {num_classes - 1}]")
        return float(idx)
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"invalid regression CSV label {token!r}") from exc
    if not np.isfinite(value) or abs(value) > _F32_MAX:
        raise ValueError("regression CSV label must be a finite float32 value")
    return value


def load_csv(
    path,
    *,
    feature_names: Sequence[str] = FEATURES,
    objective: str = BINARY_OBJECTIVE,
    classes: Sequence[str] | None = None,
    num_classes: int | None = None,
    missing_policy: str = "reject",
    allow_missing: bool | None = None,
    label_column: str = "label",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load and validate a local CSV dataset against the ordered feature schema and objective."""
    if allow_missing is not None:
        resolved_policy = "allow" if allow_missing else "reject"
        if missing_policy != "reject" and missing_policy != resolved_policy:
            raise ValueError("allow_missing disagrees with explicit missing_policy")
        missing_policy = resolved_policy
    if missing_policy not in SUPPORTED_MISSING_POLICIES:
        raise ValueError(f"missing_policy must be one of {SUPPORTED_MISSING_POLICIES}")

    names = require_schema(feature_names)
    if not isinstance(label_column, str) or not label_column or label_column in names:
        raise ValueError("label_column must be a non-empty column name distinct from feature_names")

    task = objective_task_type(objective)
    resolved_classes: tuple[str, ...] = ()
    k = 0
    class_index: dict[str, int] | None = None
    if task == "multiclass":
        resolved_classes, k, _ = resolve_classes_and_dim(
            objective, classes=classes, num_classes=num_classes
        )
        class_index = {name: idx for idx, name in enumerate(resolved_classes)}

    file_path = Path(path)
    if not file_path.is_file() or not 0 < file_path.stat().st_size <= MAX_CSV_BYTES:
        raise ValueError("local tree CSV must be a nonempty file of at most 256 MiB")
    raw = file_path.read_bytes()
    reader = csv.reader(raw.decode("utf-8").splitlines(), strict=True)
    if next(reader, None) != [*names, label_column]:
        raise ValueError("CSV header must match the ordered contracted features followed by label")

    rows: list[list[float]] = []
    labels: list[float] = []
    expected_cols = len(names) + 1
    for row in reader:
        if not row:
            continue
        if len(row) != expected_cols or len(rows) >= MAX_ROWS:
            raise ValueError("invalid CSV width, label or row count")
        values = [_parse_feature_cell(cell, missing_policy=missing_policy) for cell in row[:-1]]
        label_val = _parse_label_cell(
            row[-1], objective=objective, class_index=class_index, num_classes=k
        )
        rows.append(values)
        labels.append(label_val)

    if not rows:
        raise ValueError("local tree CSV contains no examples")

    x, y = validate_features_and_labels(
        rows,
        labels,
        feature_names=names,
        objective=objective,
        classes=resolved_classes if task == "multiclass" else classes,
        num_classes=k if task == "multiclass" else num_classes,
        missing_policy=missing_policy,
    )
    return x, y, dataset_digest(x, y)
