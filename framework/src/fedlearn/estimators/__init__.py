# src/fedlearn/estimators/__init__.py
from importlib import import_module

from .hiso import DiagonalCurvatureSketch, HiSoConfig, HiSoEstimator
from .perturbation import canonical_perturbation
from .zeroth_order import ZerothOrderEstimator, normalize_estimator_method

__all__ = [
    "ZerothOrderEstimator",
    "normalize_estimator_method",
    "canonical_perturbation",
    "HiSoConfig",
    "DiagonalCurvatureSketch",
    "HiSoEstimator",
    "HiSoStrategy",
]


def __getattr__(name: str):
    if name == "HiSoStrategy":
        value = getattr(import_module(".hiso_strategy", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
