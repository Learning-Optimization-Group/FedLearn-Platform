"""Pinned XGBoost model IO, strict JSON validation, and multi-objective tree concatenation."""
from __future__ import annotations

import copy
import json
import math
from typing import Sequence

import numpy as np

from .data import validate_features_and_labels
from .schema import (
    BINARY_OBJECTIVE,
    FEATURES,
    SUPPORTED_OBJECTIVES,
    objective_task_type,
    require_schema,
    resolve_classes_and_dim,
)

VERSION = "3.4.1"
MAX_MODEL_BYTES = 16 * 1024 * 1024
MAX_DELTA_BYTES = 2 * 1024 * 1024
MAX_TREES = 10_000
MAX_TREE_DEPTH = 8
_F32_MAX = float(np.finfo(np.float32).max)


def _xgb():
    import xgboost

    if xgboost.__version__ != VERSION:
        raise ValueError(f"XGBoost {VERSION} is required")
    return xgboost


def canonical(model: dict) -> bytes:
    """Serialize a validated XGBoost model dictionary deterministically without NaNs."""
    return json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("unsupported model fields")


def _integer(value, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("invalid tree integer")
    return value


def _finite(value, minimum: float = -_F32_MAX, maximum: float = _F32_MAX) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError("invalid tree numeric value")
    return float(value)


def _parse_base_score(raw: str, expected_len: int) -> tuple[float, ...]:
    if not isinstance(raw, str) or len(raw) < 3 or raw[0] != "[" or raw[-1] != "]":
        raise ValueError("invalid learner base_score encoding")
    parts = raw[1:-1].split(",")
    if len(parts) != expected_len:
        raise ValueError("base_score length disagrees with learner output dimension")
    values: list[float] = []
    for token in parts:
        try:
            val = float(token)
        except ValueError as exc:
            raise ValueError("non-numeric learner base_score entry") from exc
        if not math.isfinite(val) or abs(val) > _F32_MAX:
            raise ValueError("non-finite or out-of-range learner base_score")
        values.append(val)
    return tuple(values)


def _validate_objective_block(
    objective_block: dict,
    *,
    expected_objective: str | None = None,
    expected_num_classes: int | None = None,
) -> tuple[str, int, int]:
    """Validate learner['objective'] and return (objective_name, xgb_num_class, trees_per_round)."""
    if not isinstance(objective_block, dict) or "name" not in objective_block:
        raise ValueError("missing learner objective")
    name = objective_block["name"]
    if name not in SUPPORTED_OBJECTIVES:
        raise ValueError(f"unsupported objective {name!r}")
    if expected_objective is not None and name != expected_objective:
        raise ValueError("incompatible objective")

    task = objective_task_type(name)
    if task in ("binary", "regression"):
        if objective_block != {"name": name, "reg_loss_param": {"scale_pos_weight": "1"}}:
            raise ValueError("incompatible objective parameters")
        if expected_num_classes not in (None, 0, 2 if task == "binary" else 0):
            raise ValueError("incompatible class count for objective")
        return name, 0, 1

    # Multiclass softmax objective.
    _keys(objective_block, ("name", "softmax_multiclass_param"))
    param = objective_block["softmax_multiclass_param"]
    if not isinstance(param, dict) or set(param) != {"num_class"} or not isinstance(param["num_class"], str):
        raise ValueError("incompatible multiclass objective parameters")
    try:
        k = int(param["num_class"])
    except ValueError as exc:
        raise ValueError("invalid multiclass num_class") from exc
    if str(k) != param["num_class"] or not 2 <= k <= 1024:
        raise ValueError("multiclass num_class must be an integer in [2, 1024]")
    if expected_num_classes is not None and k != expected_num_classes:
        raise ValueError("multiclass num_class differs from expected class count")
    return name, k, k


def _validate_tree(tree: dict, index: int, width: int, *, max_depth: int = MAX_TREE_DEPTH) -> None:
    numeric = ("base_weights", "loss_changes", "split_conditions", "sum_hessian")
    integer = ("default_left", "left_children", "right_children", "parents", "split_indices", "split_type")
    categories = ("categories", "categories_nodes", "categories_segments", "categories_sizes")
    _keys(tree, (*numeric, *integer, *categories, "id", "tree_param"))
    if type(tree["id"]) is not int or tree["id"] != index:
        raise ValueError("tree ID is not canonical")
    param = tree["tree_param"]
    _keys(param, ("num_deleted", "num_feature", "num_nodes", "size_leaf_vector"))
    if param["num_deleted"] != "0" or param["num_feature"] != str(width) or param["size_leaf_vector"] != "1":
        raise ValueError("unsupported tree parameters")
    nodes = param["num_nodes"]
    max_nodes = (2 ** (max_depth + 1)) - 1
    if not isinstance(nodes, str) or not nodes.isdigit():
        raise ValueError("invalid tree node count")
    count = int(nodes)
    if str(count) != nodes or not 1 <= count <= max_nodes:
        raise ValueError("tree node limit exceeded")
    if any(tree[key] != [] for key in categories):
        raise ValueError("categorical splits are unsupported")
    for key in (*numeric, *integer):
        if not isinstance(tree[key], list) or len(tree[key]) != count:
            raise ValueError("inconsistent tree arrays")
        for value in tree[key]:
            if key in numeric:
                _finite(value, 0.0 if key == "sum_hessian" else -_F32_MAX)
            elif key == "default_left":
                _integer(value, 0, 1)
            elif key == "split_type":
                _integer(value, 0, 0)
            elif key == "split_indices":
                _integer(value, 0, width - 1)
            elif key == "parents":
                _integer(value, 0, 2147483647)
            else:
                _integer(value, -1, count - 1)
    if tree["parents"][0] != 2147483647:
        raise ValueError("invalid root parent")
    visited: set[int] = set()

    def visit(node: int, depth: int) -> None:
        if node in visited or depth > max_depth:
            raise ValueError("cycle, duplicate child or excessive tree depth")
        visited.add(node)
        left, right = tree["left_children"][node], tree["right_children"][node]
        if (left == -1) != (right == -1):
            raise ValueError("incomplete split")
        if left != -1:
            for child in (left, right):
                if tree["parents"][child] != node:
                    raise ValueError("inconsistent parent")
                visit(child, depth + 1)

    visit(0, 0)
    if len(visited) != count:
        raise ValueError("unreachable tree node")


def validate_model(
    blob: bytes,
    expected_trees: int | None = None,
    *,
    feature_names: Sequence[str] | None = None,
    objective: str | None = BINARY_OBJECTIVE,
    num_classes: int | None = None,
    base_score: float | None = 0.5,
    max_depth: int = 3,
    expected_rounds: int | None = None,
) -> dict:
    """Validate an XGBoost JSON model blob before native loading or merging."""
    _integer(max_depth, 1, MAX_TREE_DEPTH)
    is_delta = expected_trees == 1 or (expected_rounds is not None and expected_rounds <= 10)
    limit = MAX_DELTA_BYTES if is_delta else MAX_MODEL_BYTES
    if not isinstance(blob, bytes) or not 0 < len(blob) <= limit:
        raise ValueError("model byte limit exceeded")
    try:
        model = json.loads(blob, object_pairs_hook=_unique)
        _keys(model, ("learner", "version"))
        if model["version"] != [3, 4, 1] or any(type(value) is not int for value in model["version"]):
            raise ValueError("wrong XGBoost model version")
        learner = model["learner"]
        _keys(
            learner,
            ("attributes", "feature_names", "feature_types", "gradient_booster", "learner_model_param", "objective"),
        )
        names = require_schema(learner["feature_names"])
        if feature_names is not None and names != require_schema(feature_names):
            raise ValueError("model differs from the expected feature schema")
        width = len(names)
        if learner["attributes"] != {} or learner["feature_types"] != ["float"] * width:
            raise ValueError("incompatible feature schema")

        obj_name, xgb_num_class, trees_per_round = _validate_objective_block(
            learner["objective"],
            expected_objective=objective,
            expected_num_classes=num_classes,
        )
        lmp = learner["learner_model_param"]
        _keys(lmp, ("base_score", "boost_from_average", "num_class", "num_feature", "num_target"))
        if (
            lmp["boost_from_average"] != "0"
            or lmp["num_class"] != str(xgb_num_class)
            or lmp["num_feature"] != str(width)
            or lmp["num_target"] != "1"
        ):
            raise ValueError("incompatible base prediction or learner shape")
        parsed_base = _parse_base_score(lmp["base_score"], trees_per_round)
        if base_score is not None:
            expected_val = _finite(base_score)
            if objective_task_type(obj_name) in ("binary", "multiclass") and not 0.0 < expected_val < 1.0:
                raise ValueError("classification base_score must lie in (0, 1)")
            if not all(math.isclose(v, expected_val, rel_tol=1e-5, abs_tol=1e-6) for v in parsed_base):
                raise ValueError("incompatible base prediction or learner shape")

        booster = learner["gradient_booster"]
        _keys(booster, ("name", "model"))
        if booster["name"] != "gbtree":
            raise ValueError("unsupported booster")
        ensemble = booster["model"]
        _keys(ensemble, ("cats", "gbtree_model_param", "iteration_indptr", "tree_info", "trees"))
        if ensemble["cats"] != {"enc": [], "feature_segments": [], "sorted_idx": []}:
            raise ValueError("categorical encodings are unsupported")
        trees = ensemble["trees"]
        if not isinstance(trees, list) or len(trees) > MAX_TREES:
            raise ValueError("wrong number of contributed trees")
        count = len(trees)
        if expected_trees is not None and count != expected_trees:
            raise ValueError("wrong number of contributed trees")
        if count % trees_per_round != 0:
            raise ValueError("tree count is not a multiple of trees per round")
        num_rounds = count // trees_per_round
        if expected_rounds is not None and num_rounds != expected_rounds:
            raise ValueError("wrong number of boosting rounds in model")
        if ensemble["gbtree_model_param"] != {"num_parallel_tree": "1", "num_trees": str(count)}:
            raise ValueError("inconsistent tree count")
        expected_tree_info = list(range(trees_per_round)) * num_rounds
        expected_indptr = [i * trees_per_round for i in range(num_rounds + 1)]
        if any(type(value) is not int for value in ensemble["tree_info"] + ensemble["iteration_indptr"]):
            raise ValueError("tree groups require integers")
        if ensemble["tree_info"] != expected_tree_info or ensemble["iteration_indptr"] != expected_indptr:
            raise ValueError("inconsistent tree groups")
        for index, tree in enumerate(trees):
            _validate_tree(tree, index, width, max_depth=max_depth)
        return model
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("malformed XGBoost model") from exc


def extract_model_metadata(blob_or_dict: bytes | dict, *, max_depth: int = MAX_TREE_DEPTH) -> dict:
    """Validate and extract objective, feature schema, base_score, and round metadata from a model."""
    if isinstance(blob_or_dict, dict):
        blob = canonical(blob_or_dict)
    else:
        blob = blob_or_dict
    model = validate_model(
        blob,
        expected_trees=None,
        objective=None,
        num_classes=None,
        base_score=None,
        max_depth=max_depth,
    )
    learner = model["learner"]
    obj_name, xgb_num_class, trees_per_round = _validate_objective_block(learner["objective"])
    parsed_base = _parse_base_score(learner["learner_model_param"]["base_score"], trees_per_round)
    num_trees = len(learner["gradient_booster"]["model"]["trees"])
    return {
        "feature_names": tuple(learner["feature_names"]),
        "objective": obj_name,
        "task_type": objective_task_type(obj_name),
        "num_classes": xgb_num_class,
        "trees_per_round": trees_per_round,
        "base_score": float(parsed_base[0]),
        "num_trees": num_trees,
        "num_rounds": num_trees // trees_per_round,
    }


def load_model(
    blob: bytes,
    *,
    feature_names: Sequence[str] | None = None,
    objective: str | None = None,
    num_classes: int | None = None,
    base_score: float | None = None,
    max_depth: int = MAX_TREE_DEPTH,
):
    """Validate an XGBoost JSON model blob and load it into an isolated CPU Booster."""
    validate_model(
        blob,
        feature_names=feature_names,
        objective=objective,
        num_classes=num_classes,
        base_score=base_score,
        max_depth=max_depth,
    )
    booster = _xgb().Booster(params={"device": "cpu", "nthread": 1})
    booster.load_model(bytearray(blob))
    return booster


def initial_model(
    *,
    feature_names: Sequence[str] = FEATURES,
    objective: str = BINARY_OBJECTIVE,
    num_classes: int | None = None,
    base_score: float = 0.5,
) -> bytes:
    """Create a canonical zero-tree XGBoost model for binary, multiclass, or regression tasks."""
    names = require_schema(feature_names)
    task = objective_task_type(objective)
    _, xgb_k, _ = resolve_classes_and_dim(
        objective,
        num_classes=(num_classes if num_classes is not None else None),
    )
    base_val = _finite(base_score)
    if task in ("binary", "multiclass") and not 0.0 < base_val < 1.0:
        raise ValueError("classification base_score must lie strictly in (0, 1)")

    xgb = _xgb()
    # Zero rounds establishes the schema, objective, and intercept without fitting data.
    matrix = xgb.DMatrix(
        np.zeros((1, len(names)), dtype="float32"),
        label=[0.0],
        feature_names=list(names),
        feature_types=["float"] * len(names),
        missing=np.nan,
    )
    params = {
        "objective": objective,
        "base_score": base_val,
        "device": "cpu",
        "nthread": 1,
    }
    if task == "multiclass":
        params["num_class"] = xgb_k
    booster = xgb.train(params, matrix, num_boost_round=0)
    raw = bytes(booster.save_raw(raw_format="json"))
    return canonical(
        validate_model(
            raw,
            expected_trees=0,
            feature_names=names,
            objective=objective,
            num_classes=xgb_k,
            base_score=base_val,
        )
    )


def train_delta(
    parent: bytes,
    features,
    labels,
    *,
    cohort_size: int = 1,
    seed: int = 0,
    objective: str | None = None,
    num_classes: int | None = None,
    base_score: float | None = None,
    learning_rate: float = 0.3,
    max_depth: int = 3,
    local_boost_rounds: int = 1,
    missing_policy: str = "reject",
    scale_eta_by_cohort: bool = True,
    reg_lambda: float = 1.0,
    reg_alpha: float = 0.0,
    min_child_weight: float = 1.0,
) -> bytes:
    """Train `local_boost_rounds` on local data starting from `parent` and return only the new tree delta."""
    meta = extract_model_metadata(parent, max_depth=MAX_TREE_DEPTH)
    names = meta["feature_names"]
    obj_name = meta["objective"]
    xgb_k = meta["num_classes"]
    parent_base = meta["base_score"]
    if objective is not None and objective != obj_name:
        raise ValueError("requested objective disagrees with parent model")
    if num_classes is not None and num_classes != xgb_k and not (meta["task_type"] == "binary" and num_classes == 2):
        raise ValueError("requested num_classes disagrees with parent model")
    if base_score is not None and not math.isclose(float(base_score), parent_base, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("requested base_score disagrees with parent model")

    _integer(cohort_size, 1, 1000)
    _integer(seed, 0, 2**64 - 1)
    _integer(max_depth, 1, MAX_TREE_DEPTH)
    _integer(local_boost_rounds, 1, 10)
    lr = _finite(learning_rate, 1e-6, 1.0)
    l2 = _finite(reg_lambda, 0.0, _F32_MAX)
    l1 = _finite(reg_alpha, 0.0, _F32_MAX)
    mcw = _finite(min_child_weight, 0.0, _F32_MAX)

    x, y = validate_features_and_labels(
        features,
        labels,
        feature_names=names,
        objective=obj_name,
        num_classes=(xgb_k if meta["task_type"] == "multiclass" else None),
        missing_policy=missing_policy,
    )
    xgb = _xgb()
    prior = load_model(parent, max_depth=MAX_TREE_DEPTH)
    matrix = xgb.DMatrix(
        x,
        label=y,
        feature_names=list(names),
        feature_types=["float"] * len(names),
        missing=np.nan,
    )
    eta = lr / cohort_size if scale_eta_by_cohort else lr
    train_params = {
        "objective": obj_name,
        "base_score": parent_base,
        "max_depth": max_depth,
        "eta": eta,
        "tree_method": "hist",
        "device": "cpu",
        "nthread": 1,
        "seed": seed % (2**31),
        "subsample": 1,
        "colsample_bytree": 1,
        "lambda": l2,
        "alpha": l1,
        "min_child_weight": mcw,
    }
    if meta["task_type"] == "multiclass":
        train_params["num_class"] = xgb_k

    trained = xgb.train(train_params, matrix, num_boost_round=local_boost_rounds, xgb_model=prior)
    total_rounds = trained.num_boosted_rounds()
    delta = bytes(trained[total_rounds - local_boost_rounds : total_rounds].save_raw(raw_format="json"))
    return canonical(
        validate_model(
            delta,
            expected_trees=local_boost_rounds * meta["trees_per_round"],
            feature_names=names,
            objective=obj_name,
            num_classes=xgb_k,
            base_score=parent_base,
            max_depth=max_depth,
            expected_rounds=local_boost_rounds,
        )
    )


def _append_validated_trees(model: dict, new_trees: list[dict], trees_per_round: int) -> None:
    if not new_trees or len(new_trees) % trees_per_round != 0:
        raise ValueError("appended trees must form complete boosting rounds")
    ensemble = model["learner"]["gradient_booster"]["model"]
    num_new_rounds = len(new_trees) // trees_per_round
    for round_idx in range(num_new_rounds):
        chunk = new_trees[round_idx * trees_per_round : (round_idx + 1) * trees_per_round]
        for class_idx, tree in enumerate(chunk):
            copied = copy.deepcopy(tree)
            copied["id"] = len(ensemble["trees"])
            ensemble["trees"].append(copied)
            ensemble["tree_info"].append(class_idx)
        ensemble["iteration_indptr"].append(len(ensemble["trees"]))
    ensemble["gbtree_model_param"]["num_trees"] = str(len(ensemble["trees"]))


def merge_trees(
    parent: bytes,
    contributions,
    *,
    max_depth: int = MAX_TREE_DEPTH,
) -> bytes:
    """Deterministically concatenate client boosting round deltas onto `parent` in client-ID order."""
    meta = extract_model_metadata(parent, max_depth=max_depth)
    model = copy.deepcopy(
        validate_model(
            parent,
            feature_names=meta["feature_names"],
            objective=meta["objective"],
            num_classes=meta["num_classes"],
            base_score=meta["base_score"],
            max_depth=max_depth,
        )
    )
    ids = [client_id for client_id, _ in contributions]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate client contributions")

    trees_per_round = meta["trees_per_round"]
    for _, blob in sorted(contributions):
        delta = validate_model(
            blob,
            feature_names=meta["feature_names"],
            objective=meta["objective"],
            num_classes=meta["num_classes"],
            base_score=meta["base_score"],
            max_depth=max_depth,
        )
        delta_trees = delta["learner"]["gradient_booster"]["model"]["trees"]
        if not delta_trees or len(delta_trees) % trees_per_round != 0:
            raise ValueError("delta must contain at least one complete boosting round")
        _append_validated_trees(model, delta_trees, trees_per_round)

    blob = canonical(model)
    validate_model(
        blob,
        feature_names=meta["feature_names"],
        objective=meta["objective"],
        num_classes=meta["num_classes"],
        base_score=meta["base_score"],
        max_depth=max_depth,
    )
    return blob


def inject_trees(
    parent: bytes,
    trees: Sequence[dict],
    *,
    max_depth: int = MAX_TREE_DEPTH,
) -> bytes:
    """Append coordinator-constructed XGBoost JSON tree(s) into `parent` and return validated canonical bytes."""
    meta = extract_model_metadata(parent, max_depth=max_depth)
    model = copy.deepcopy(
        validate_model(
            parent,
            feature_names=meta["feature_names"],
            objective=meta["objective"],
            num_classes=meta["num_classes"],
            base_score=meta["base_score"],
            max_depth=max_depth,
        )
    )
    _append_validated_trees(model, list(trees), meta["trees_per_round"])
    blob = canonical(model)
    validate_model(
        blob,
        feature_names=meta["feature_names"],
        objective=meta["objective"],
        num_classes=meta["num_classes"],
        base_score=meta["base_score"],
        max_depth=max_depth,
    )
    return blob


def predict_model(
    model_or_bytes: bytes | object,
    features,
    *,
    missing_policy: str = "reject",
    classes: Sequence[str] | None = None,
    max_depth: int = MAX_TREE_DEPTH,
) -> dict:
    """Run deterministic CPU prediction for binary, multiclass, or regression XGBoost ensembles."""
    if isinstance(model_or_bytes, (bytes, bytearray)):
        raw = bytes(model_or_bytes)
        booster = load_model(raw, max_depth=max_depth)
    else:
        booster = model_or_bytes
        raw = bytes(booster.save_raw(raw_format="json"))
    meta = extract_model_metadata(raw, max_depth=max_depth)
    names = meta["feature_names"]
    obj_name = meta["objective"]
    task = meta["task_type"]

    x, _ = validate_features_and_labels(
        features,
        None,
        feature_names=names,
        objective=obj_name,
        missing_policy=missing_policy,
    )
    margins = np.asarray(booster.inplace_predict(x, predict_type="margin"), dtype="float64")
    if task == "binary":
        margins_1d = margins.reshape(-1)
        probs_pos = 1.0 / (1.0 + np.exp(-np.clip(margins_1d, -80.0, 80.0)))
        probs = np.stack([1.0 - probs_pos, probs_pos], axis=1)
        logits = np.stack([np.zeros_like(margins_1d), margins_1d], axis=1)
        indices = (probs_pos > 0.5).astype(np.int64)
        resolved_classes = tuple(classes) if classes is not None else ("0", "1")
        return {
            "objective": obj_name,
            "task_type": task,
            "classes": list(resolved_classes),
            "margins": margins_1d,
            "logits": logits,
            "probabilities": probs,
            "predicted_indices": indices,
            "predictions": probs_pos,
        }
    if task == "multiclass":
        k = meta["num_classes"]
        logits = margins.reshape(len(x), k)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(np.clip(shifted, -80.0, 80.0))
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        indices = np.argmax(probs, axis=1).astype(np.int64)
        resolved_classes = tuple(classes) if classes is not None else tuple(str(i) for i in range(k))
        if len(resolved_classes) != k:
            raise ValueError(f"expected {k} class labels, got {len(resolved_classes)}")
        return {
            "objective": obj_name,
            "task_type": task,
            "classes": list(resolved_classes),
            "margins": logits,
            "logits": logits,
            "probabilities": probs,
            "predicted_indices": indices,
            "predictions": indices if obj_name == "multi:softmax" else probs,
        }
    preds = margins.reshape(-1)
    return {
        "objective": obj_name,
        "task_type": task,
        "classes": [],
        "margins": preds,
        "logits": preds,
        "probabilities": None,
        "predicted_indices": None,
        "predictions": preds,
    }
