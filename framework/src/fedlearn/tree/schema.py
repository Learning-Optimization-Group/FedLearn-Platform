"""Typed, validated schemas and task specifications for federated XGBoost ensembles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

FEATURES = ("f0", "f1", "f2", "f3")
BREAST_CANCER_FEATURES = tuple(
    prefix + "_" + measure
    for prefix in ("mean", "error", "worst")
    for measure in (
        "radius",
        "texture",
        "perimeter",
        "area",
        "smoothness",
        "compactness",
        "concavity",
        "concave_points",
        "symmetry",
        "fractal_dimension",
    )
)
MODEL_SCHEMAS = {
    "xgboost_binary": FEATURES,
    "xgboost_breast_cancer": BREAST_CANCER_FEATURES,
}

MAX_FEATURES = 4096
MAX_FEATURE_NAME_LENGTH = 128

BINARY_OBJECTIVE = "binary:logistic"
MULTICLASS_OBJECTIVES = ("multi:softprob", "multi:softmax")
REGRESSION_OBJECTIVES = ("reg:squarederror",)
SUPPORTED_OBJECTIVES = (BINARY_OBJECTIVE, *MULTICLASS_OBJECTIVES, *REGRESSION_OBJECTIVES)
SUPPORTED_MISSING_POLICIES = ("reject", "allow")
SUPPORTED_CONTRIBUTION_CODECS = ("xgboost-json-v1", "xgboost-cyclic-v1", "histogram-json-v1")
STRATEGY_CODECS = {
    "XgbBagging": "xgboost-json-v1",
    "XgbCyclic": "xgboost-cyclic-v1",
    "XgbHist": "histogram-json-v1",
}

_FORBIDDEN_FEATURE_CHARS = frozenset({",", "\n", "\r", "\t", "\x00"})


def validate_feature_names(
    feature_names: Iterable[str],
    *,
    max_features: int = MAX_FEATURES,
) -> tuple[str, ...]:
    """Validate an arbitrary ordered sequence of unique, safe feature names."""
    if feature_names is None or isinstance(feature_names, (str, bytes, dict)):
        raise ValueError("feature_names must be an ordered sequence of feature name strings")
    try:
        names = tuple(feature_names)
    except TypeError as exc:
        raise ValueError("feature_names must be iterable") from exc
    if not 1 <= len(names) <= max_features:
        raise ValueError(f"feature schema must contain between 1 and {max_features} features")
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not 1 <= len(name) <= MAX_FEATURE_NAME_LENGTH:
            raise ValueError("each feature name must be a non-empty bounded string")
        if name != name.strip():
            raise ValueError(f"feature name {name!r} must not have leading or trailing whitespace")
        if any(ord(ch) < 32 or ch in _FORBIDDEN_FEATURE_CHARS for ch in name):
            raise ValueError(f"feature name {name!r} contains forbidden delimiter or control characters")
        if name in seen:
            raise ValueError(f"duplicate feature name {name!r} in ordered tree schema")
        seen.add(name)
    return names


def require_schema(feature_names: Iterable[str]) -> tuple[str, ...]:
    """Validate and canonicalize an arbitrary ordered tree feature schema."""
    return validate_feature_names(feature_names)


def model_schema(
    model_name: str,
    *,
    custom_features: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve a named model preset or validate a custom user-defined schema."""
    if model_name == "custom":
        if custom_features is None:
            raise ValueError("custom model schema requires explicit feature_names")
        return validate_feature_names(custom_features)
    try:
        return MODEL_SCHEMAS[model_name]
    except KeyError as exc:
        raise ValueError("unsupported tree model preset") from exc


def objective_task_type(objective: str) -> str:
    """Map an XGBoost objective string to its canonical task kind."""
    if objective == BINARY_OBJECTIVE:
        return "binary"
    if objective in MULTICLASS_OBJECTIVES:
        return "multiclass"
    if objective in REGRESSION_OBJECTIVES:
        return "regression"
    raise ValueError(f"unsupported tree objective: {objective!r}")


def resolve_classes_and_dim(
    objective: str,
    *,
    classes: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> tuple[tuple[str, ...], int, int]:
    """Return canonical (class_labels, xgb_num_class, output_dim) for an objective."""
    task = objective_task_type(objective)
    if task == "binary":
        resolved = tuple(classes) if classes is not None else ("0", "1")
        if list(resolved) != ["0", "1"]:
            raise ValueError("binary:logistic requires classes ['0', '1']")
        if num_classes is not None and num_classes not in (0, 2):
            raise ValueError("binary:logistic num_classes must be 0 or 2")
        return resolved, 0, 1
    if task == "regression":
        if classes is not None and len(classes) != 0:
            raise ValueError("reg:squarederror must not declare classification classes")
        if num_classes is not None and num_classes != 0:
            raise ValueError("reg:squarederror num_classes must be 0")
        return (), 0, 1
    # Multiclass classification.
    if classes is not None and len(classes) > 0:
        resolved = tuple(str(c) for c in classes)
        if len(set(resolved)) != len(resolved) or any(not c or c != c.strip() for c in resolved):
            raise ValueError("multiclass classes must be unique non-empty strings")
        k = len(resolved)
        if num_classes is not None and num_classes != k:
            raise ValueError("num_classes disagrees with provided class labels")
    elif num_classes is not None:
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("multiclass num_classes must be an integer >= 2")
        k = num_classes
        resolved = tuple(str(i) for i in range(k))
    else:
        raise ValueError("multiclass objective requires classes or num_classes >= 2")
    if k < 2 or k > 1024:
        raise ValueError("multiclass class count must be in [2, 1024]")
    return resolved, k, k


@dataclass(frozen=True)
class TreeTaskSpec:
    """Validated specification for a federated tree training or inference task."""

    feature_names: tuple[str, ...]
    objective: str = BINARY_OBJECTIVE
    classes: tuple[str, ...] = ("0", "1")
    base_score: float = 0.5
    learning_rate: float = 0.3
    max_depth: int = 3
    local_boost_rounds: int = 1
    missing_policy: str = "reject"
    contribution_codec: str = "xgboost-json-v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_names", validate_feature_names(self.feature_names))
        task = objective_task_type(self.objective)
        resolved_classes, _, _ = resolve_classes_and_dim(
            self.objective,
            classes=self.classes if self.classes or task != "multiclass" else None,
        )
        object.__setattr__(self, "classes", resolved_classes)
        if not isinstance(self.base_score, (int, float)) or isinstance(self.base_score, bool):
            raise ValueError("base_score must be a finite number")
        if task in ("binary", "multiclass") and not 0.0 < float(self.base_score) < 1.0:
            raise ValueError("classification base_score must lie strictly in (0, 1)")
        if not isinstance(self.learning_rate, (int, float)) or isinstance(self.learning_rate, bool):
            raise ValueError("learning_rate must be a finite number")
        if not 0.0 < float(self.learning_rate) <= 1.0:
            raise ValueError("learning_rate must lie in (0, 1]")
        if type(self.max_depth) is not int or not 1 <= self.max_depth <= 8:
            raise ValueError("max_depth must be an integer in [1, 8]")
        if type(self.local_boost_rounds) is not int or not 1 <= self.local_boost_rounds <= 10:
            raise ValueError("local_boost_rounds must be an integer in [1, 10]")
        if self.missing_policy not in SUPPORTED_MISSING_POLICIES:
            raise ValueError(f"missing_policy must be one of {SUPPORTED_MISSING_POLICIES}")
        if self.contribution_codec not in SUPPORTED_CONTRIBUTION_CODECS:
            raise ValueError(f"contribution_codec must be one of {SUPPORTED_CONTRIBUTION_CODECS}")

    @property
    def task_type(self) -> str:
        return objective_task_type(self.objective)

    @property
    def num_classes(self) -> int:
        return len(self.classes) if self.task_type == "multiclass" else 0

    @property
    def output_dim(self) -> int:
        return len(self.classes) if self.task_type == "multiclass" else 1
