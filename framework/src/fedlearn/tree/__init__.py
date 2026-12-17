"""Typed CPU tree ensembles, federated shared histograms, DP accounting, and TimberStrike audit."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "FEATURES": (".schema", "FEATURES"),
    "BREAST_CANCER_FEATURES": (".schema", "BREAST_CANCER_FEATURES"),
    "MODEL_SCHEMAS": (".schema", "MODEL_SCHEMAS"),
    "TreeTaskSpec": (".schema", "TreeTaskSpec"),
    "require_schema": (".schema", "require_schema"),
    "model_schema": (".schema", "model_schema"),
    "load_csv": (".data", "load_csv"),
    "validate_features_and_labels": (".data", "validate_features_and_labels"),
    "VERSION": (".model", "VERSION"),
    "initial_model": (".model", "initial_model"),
    "load_model": (".model", "load_model"),
    "train_delta": (".model", "train_delta"),
    "merge_trees": (".model", "merge_trees"),
    "validate_model": (".model", "validate_model"),
    "extract_model_metadata": (".model", "extract_model_metadata"),
    "predict_model": (".model", "predict_model"),
    "DPHistogramConfig": (".histogram", "DPHistogramConfig"),
    "DPPrivacyAccountant": (".histogram", "DPPrivacyAccountant"),
    "FederatedHistogramBooster": (".histogram", "FederatedHistogramBooster"),
    "TimberStrikeConfig": (".timberstrike_audit", "TimberStrikeConfig"),
    "TimberStrikeFinding": (".timberstrike_audit", "TimberStrikeFinding"),
    "TimberStrikeReport": (".timberstrike_audit", "TimberStrikeReport"),
    "TimberStrikeAuditor": (".timberstrike_audit", "TimberStrikeAuditor"),
    "TreeCoordinator": (".coordinator", "TreeCoordinator"),
    "TreeService": (".transport", "TreeService"),
    "add_tree_services": (".transport", "add_tree_services"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value
