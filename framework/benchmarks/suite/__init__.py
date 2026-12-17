"""Five-track reproducible federated learning benchmark suite.

Provides unified provenance tracking, defensive adapter probing for all
platform capabilities (existing and planned modules), shared deterministic
simulation drivers, and standard math helpers using NumPy and the Python standard library.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import importlib
import inspect
import math
import platform
import socket
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCHEMA_VERSION = "1.0.0"

# Ensure `framework/src` is importable regardless of the caller's working directory.
_THIS_FILE = Path(__file__).resolve()
_FRAMEWORK_ROOT = _THIS_FILE.parents[2]
_SRC_ROOT = _FRAMEWORK_ROOT / "src"
if str(_SRC_ROOT) not in sys.path and _SRC_ROOT.is_dir():
    sys.path.insert(0, str(_SRC_ROOT))


@dataclasses.dataclass(frozen=True)
class AdapterResolution:
    """Result of probing a platform symbol for live vs fallback execution."""

    name: str
    available: bool
    module_path: Optional[str]
    symbol_name: Optional[str]
    reason: str
    obj: Any = dataclasses.field(default=None, repr=False, compare=False)

    def to_provenance(self, used_fallback: Optional[bool] = None) -> Dict[str, Any]:
        source = "fedlearn" if (self.available and not used_fallback) else "deterministic_fallback"
        return {
            "symbol": self.name,
            "available": self.available,
            "module": self.module_path,
            "attr": self.symbol_name,
            "source": source,
            "detail": self.reason,
        }


# Candidate (module_path, symbol_name) resolution tables per logical capability.
# Each entry checks dedicated module paths first and consolidated package namespaces next.
MODULE_CANDIDATES: Dict[str, Sequence[Tuple[str, str]]] = {
    # Privacy engine (M3 + core)
    "DPARC": (
        ("fedlearn.privacy.dp_arc", "DPARC"),
        ("fedlearn.privacy.dp_arc", "DPAdaptiveRobustClipper"),
        ("fedlearn.privacy.dparc", "DPARC"),
        ("fedlearn.privacy.dp_mechanism", "DPARC"),
        ("fedlearn.privacy", "DPAdaptiveRobustClipper"),
        ("fedlearn.privacy", "DPARC"),
    ),
    "BandMF": (
        ("fedlearn.privacy.band_mf", "BandMF"),
        ("fedlearn.privacy.bandmf", "BandMFFactorization"),
        ("fedlearn.privacy.bandmf", "BandMF"),
        ("fedlearn.privacy.dp_mechanism", "BandMF"),
        ("fedlearn.privacy", "BandMFFactorization"),
        ("fedlearn.privacy", "BandMF"),
    ),
    "PLDAccountant": (
        ("fedlearn.privacy.pld_accountant", "PLDAccountant"),
        ("fedlearn.privacy.dp_accountant", "PLDAccountant"),
        ("fedlearn.privacy", "PLDAccountant"),
    ),
    "AdaptivePrivacyFilter": (
        ("fedlearn.privacy.adaptive_filter", "AdaptivePrivacyFilter"),
        ("fedlearn.privacy.adaptive_filter", "MartingalePrivacyFilter"),
        ("fedlearn.privacy.privacy_filter", "AdaptivePrivacyFilter"),
        ("fedlearn.privacy.adaptive_clipping", "AdaptivePrivacyFilter"),
        ("fedlearn.privacy", "MartingalePrivacyFilter"),
        ("fedlearn.privacy", "AdaptivePrivacyFilter"),
    ),
    "OneRunFDPAudit": (
        ("fedlearn.privacy.fdp_audit", "one_run_fdp_audit"),
        ("fedlearn.privacy.audit", "one_run_fdp_audit"),
        ("fedlearn.privacy.audit", "fdp_audit"),
        ("fedlearn.privacy.audit", "canary_audit"),
    ),
    "CanaryAudit": (
        ("fedlearn.privacy.audit", "canary_audit"),
    ),
    "RDPAccountant": (
        ("fedlearn.privacy.dp_accountant", "RDPAccountant"),
    ),
    "GDPAccountant": (
        ("fedlearn.privacy.gdp_accountant", "gdp_epsilon"),
    ),
    # Server / Async / Non-IID (M4 + core)
    "FedBuff": (
        ("fedlearn.server.fedbuff", "FedBuffStrategy"),
        ("fedlearn.server.fedbuff", "FedBuff"),
        ("fedlearn.server.async_strategy", "FedBuffStrategy"),
        ("fedlearn.server.strategy", "FedBuffStrategy"),
        ("fedlearn.server.strategy", "FedBuff"),
        ("fedlearn.server", "FedBuffStrategy"),
        ("fedlearn.server", "FedBuff"),
    ),
    "SCAFFOLD": (
        ("fedlearn.server.scaffold", "SCAFFOLDStrategy"),
        ("fedlearn.server.scaffold", "SCAFFOLD"),
        ("fedlearn.server.strategy", "SCAFFOLDStrategy"),
        ("fedlearn.server.strategy", "SCAFFOLD"),
        ("fedlearn.server", "SCAFFOLDStrategy"),
        ("fedlearn.server", "SCAFFOLD"),
    ),
    "FedNova": (
        ("fedlearn.server.fednova", "FedNovaStrategy"),
        ("fedlearn.server.fednova", "FedNova"),
        ("fedlearn.server.strategy", "FedNovaStrategy"),
        ("fedlearn.server.strategy", "FedNova"),
        ("fedlearn.server", "FedNovaStrategy"),
        ("fedlearn.server", "FedNova"),
    ),
    "FedAvg": (("fedlearn.server.strategy", "FedAvg"),),
    "FedProx": (("fedlearn.server.strategy", "FedProx"),),
    "FedOpt": (("fedlearn.server.strategy", "FedOpt"),),
    "SimulatedFederation": (("fedlearn.simulation.federation", "SimulatedFederation"),),
    "RobustAggregator": (("fedlearn.server.robust_aggregation", "RobustAggregator"),),
    # Security / DeComFL / SecAgg (M6 + core)
    "HiSoStrategy": (
        ("fedlearn.server.hiso", "HiSoStrategy"),
        ("fedlearn.server.hiso_strategy", "HiSoStrategy"),
        ("fedlearn.security.hiso", "HiSoStrategy"),
        ("fedlearn.server", "HiSoStrategy"),
        ("fedlearn.estimators", "HiSoStrategy"),
    ),
    "VerifiableDeComFL": (
        ("fedlearn.security.verifiable_decomfl", "VerifiableDeComFL"),
        ("fedlearn.security.verifiable_decomfl", "verify_verifiable_submission"),
        ("fedlearn.estimators.verifiable_decomfl", "VerifiableDeComFL"),
        ("fedlearn.server.decomfl_strategy", "VerifiableDeComFL"),
        ("fedlearn.security", "VerifiableDeComFL"),
        ("fedlearn.estimators", "VerifiableDeComFL"),
    ),
    "WillowSecAgg": (
        ("fedlearn.security.willow", "WillowSecAgg"),
        ("fedlearn.security.willow_secagg", "WillowSecAgg"),
        ("fedlearn.security.willow_secagg", "run_willow_round"),
        ("fedlearn.security", "WillowSecAgg"),
    ),
    "LightSecAgg": (
        ("fedlearn.security.lightsecagg", "LightSecAgg"),
        ("fedlearn.security.lightsecagg", "recover_aggregate"),
    ),
    "CodedLightSecAgg": (
        ("fedlearn.security.lightsecagg_coded", "CodedLightSecAgg"),
        ("fedlearn.security.lightsecagg_coded", "secure_sum"),
    ),
    "DeComFL": (("fedlearn.server.decomfl_strategy", "DeComFL"),),
    # Edge / LLM / LoRA (M8 + core)
    "FLoRAStrategy": (
        ("fedlearn.server.flora", "FLoRAStrategy"),
        ("fedlearn.server.lora", "FLoRAStrategy"),
        ("fedlearn.server.strategy", "FLoRAStrategy"),
        ("fedlearn.server", "FLoRAStrategy"),
    ),
    "FedSVDStrategy": (
        ("fedlearn.server.fedsvd", "FedSVDStrategy"),
        ("fedlearn.server.lora", "FedSVDStrategy"),
        ("fedlearn.server.strategy", "FedSVDStrategy"),
        ("fedlearn.server", "FedSVDStrategy"),
    ),
    "FoTRound": (("fedlearn.fot.round", "run_fot_round"),),
    # Trees / Unlearning / Valuation (M9 + core)
    "TreeDP": (
        ("fedlearn.tree.dp_tree", "DPHistogramTree"),
        ("fedlearn.tree.histogram", "HistogramTreeTrainer"),
        ("fedlearn.tree.timberstrike_audit", "TimberStrikeAuditor"),
        ("fedlearn.tree.timberstrike", "TimberStrikeAttack"),
        ("fedlearn.tree.dp", "DPHistogramTree"),
    ),
    "SIFU": (
        ("fedlearn.unlearning.sifu", "SIFUUnlearner"),
        ("fedlearn.unlearning.sifu", "sifu_unlearn"),
        ("fedlearn.privacy.sifu", "sifu_unlearn"),
        ("fedlearn.sifu", "sifu_unlearn"),
        ("fedlearn.server.sifu", "SIFUUnlearner"),
    ),
    "InRunShapley": (
        ("fedlearn.valuation.inrun_shapley", "InRunDataShapley"),
        ("fedlearn.valuation.inrun_shapley", "InRunShapley"),
        ("fedlearn.valuation.inrun_shapley", "inrun_shapley"),
        ("fedlearn.simulation.inrun_shapley", "inrun_shapley"),
        ("fedlearn.inrun_shapley", "inrun_shapley"),
        ("fedlearn.server.inrun_shapley", "InRunShapley"),
    ),
}


def probe_symbol(name: str, extra_candidates: Optional[Sequence[Tuple[str, str]]] = None) -> AdapterResolution:
    """Safely probe whether a planned or core FedLearn symbol can be imported."""
    candidates = list(extra_candidates or ()) + list(MODULE_CANDIDATES.get(name, ()))
    last_reason = "no candidate paths configured"
    for mod_path, attr in candidates:
        try:
            mod = importlib.import_module(mod_path)
        except ImportError as exc:
            last_reason = f"import {mod_path} unavailable: {exc}"
            continue
        if attr == "*":
            return AdapterResolution(name, True, mod_path, None, f"imported {mod_path}", mod)
        if hasattr(mod, attr):
            obj = getattr(mod, attr)
            return AdapterResolution(
                name,
                True,
                mod_path,
                attr,
                f"resolved {mod_path}.{attr}",
                obj,
            )
        last_reason = f"symbol {attr} absent from {mod_path}"
    return AdapterResolution(name, False, None, None, last_reason, None)


def probe_all_modules() -> Dict[str, AdapterResolution]:
    """Probe the complete suite module registry."""
    return {name: probe_symbol(name) for name in MODULE_CANDIDATES}


def try_instantiate_strategy(cls_or_fn: Any, initial_parameters: "OrderedDict[str, torch.Tensor]", **kwargs) -> Optional[Any]:
    """Attempt to construct a strategy cleanly using signature-filtered kwargs."""
    if cls_or_fn is None or not callable(cls_or_fn):
        return None
    try:
        sig = inspect.signature(cls_or_fn)
    except (TypeError, ValueError):
        return None
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = {}
    for k, v in kwargs.items():
        if accepts_var_kw or k in params:
            filtered[k] = v
    if "initial_parameters" not in params and not accepts_var_kw:
        return None
    try:
        return cls_or_fn(initial_parameters=initial_parameters, **filtered)
    except (TypeError, ValueError, NotImplementedError, RuntimeError):
        return None


def norm_cdf(x: float) -> float:
    """Standard normal CDF via math.erfc (exact double precision)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam rational approximation, max error < 1.15e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"probability p must be in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


def set_seed(seed: int) -> None:
    """Fix NumPy and PyTorch CPU RNGs for deterministic benchmark runs."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def clone_state(state: "OrderedDict[str, torch.Tensor]") -> "OrderedDict[str, torch.Tensor]":
    """Return a detached CPU copy of an ordered state dict."""
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in state.items())


def safetensors_byte_size(state: "OrderedDict[str, torch.Tensor]", num_examples: int = 0) -> int:
    """Measure exact production wire bytes using FedLearn's safetensors codec."""
    from fedlearn.communication.serializer import state_dict_to_safetensors

    return len(state_dict_to_safetensors(state, num_examples))


def evaluate_classifier(
    model_fn: Callable[[], nn.Module],
    params: "OrderedDict[str, torch.Tensor]",
    x_test: torch.Tensor,
    y_test: torch.Tensor,
) -> Dict[str, float]:
    """Evaluate classification accuracy, cross-entropy loss, and macro recall."""
    model = model_fn()
    model.load_state_dict(params, strict=False)
    model.eval()
    with torch.no_grad():
        logits = model(x_test)
        loss = float(nn.functional.cross_entropy(logits, y_test).item())
        preds = logits.argmax(dim=1)
        acc = float((preds == y_test).float().mean().item())
        classes = torch.unique(y_test)
        recalls = []
        for cls in classes:
            mask = y_test == cls
            if int(mask.sum()) > 0:
                recalls.append(float((preds[mask] == y_test[mask]).float().mean().item()))
        balanced_acc = float(sum(recalls) / len(recalls)) if recalls else acc
    return {"accuracy": round(acc, 6), "balanced_accuracy": round(balanced_acc, 6), "loss": round(loss, 6)}


def make_torch_client_factory(
    model_fn: Callable[[], nn.Module],
    client_splits: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    lr: float = 0.05,
    local_epochs: int = 2,
    batch_size: int = 32,
) -> Callable[[int, Any], Any]:
    """Build a client_factory compatible with SimulatedFederation."""

    class _LocalClient:
        def __init__(self, cid: int, client_rng: Any) -> None:
            self.cid = int(cid)
            self.rng = client_rng
            self.x, self.y = client_splits[self.cid]

        def fit(
            self,
            parameters: "OrderedDict[str, torch.Tensor]",
            config: Optional[Dict[str, Any]] = None,
        ) -> Tuple["OrderedDict[str, torch.Tensor]", int]:
            cfg = dict(config or {})
            epochs = int(cfg.get("local_epochs", local_epochs))
            step_lr = float(cfg.get("learning_rate", lr))
            mu = float(cfg.get("proximal_mu", 0.0))

            model = model_fn()
            model.load_state_dict(parameters, strict=False)
            model.train()
            anchor = [p.detach().clone() for p in model.parameters()] if mu > 0.0 else None
            opt = torch.optim.SGD(model.parameters(), lr=step_lr, momentum=0.0)
            n = int(self.x.shape[0])
            if n == 0:
                return clone_state(model.state_dict()), 0

            bs = max(1, min(batch_size, n))
            for _ in range(epochs):
                perm = torch.randperm(n)
                for start in range(0, n, bs):
                    idx = perm[start : start + bs]
                    xb, yb = self.x[idx], self.y[idx]
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(model(xb), yb)
                    if anchor is not None and mu > 0.0:
                        prox = sum((p - a).pow(2).sum() for p, a in zip(model.parameters(), anchor))
                        loss = loss + 0.5 * mu * prox
                    loss.backward()
                    opt.step()

            return clone_state(model.state_dict()), n

    return lambda cid, rng: _LocalClient(cid, rng)


def build_provenance_meta(
    *,
    seed: int,
    mode: str,
    wall_clock_s: float,
    requested_tracks: Sequence[str],
    track_results: Dict[str, Dict[str, Any]],
    availability: Dict[str, AdapterResolution],
) -> Dict[str, Any]:
    """Build the standardized suite-level `meta` provenance dictionary."""
    completed = [tid for tid, res in track_results.items() if res.get("status") == "ok"]
    failed = [tid for tid, res in track_results.items() if res.get("status") != "ok"]
    all_cells = [cell for res in track_results.values() for cell in res.get("cells", [])]
    real_cells = sum(1 for c in all_cells if c.get("execution_source") == "real_module")
    hybrid_cells = sum(1 for c in all_cells if c.get("execution_source") == "hybrid")
    fallback_cells = sum(1 for c in all_cells if c.get("execution_source") == "deterministic_fallback")

    return {
        "suite": "fedlearn-5track",
        "schema_version": SCHEMA_VERSION,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "seed": int(seed),
        "wall_clock_s": round(float(wall_clock_s), 4),
        "mode": mode,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coverage": {
            "requested_tracks": list(requested_tracks),
            "completed_tracks": completed,
            "failed_tracks": failed,
            "total_cells": len(all_cells),
            "executed_cells": len(all_cells),
            "real_module_cells": real_cells,
            "hybrid_cells": hybrid_cells,
            "fallback_cells": fallback_cells,
            "module_availability": {
                k: {
                    "available": v.available,
                    "module": v.module_path,
                    "attr": v.symbol_name,
                    "detail": v.reason,
                }
                for k, v in availability.items()
            },
        },
    }


def make_cell(
    *,
    cell_id: str,
    workload: str,
    method: str,
    execution_source: str,
    metrics: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Build a schema-compliant benchmark result cell."""
    return {
        "cell_id": cell_id,
        "workload": workload,
        "method": method,
        "execution_source": execution_source,
        "metrics": metrics,
        "notes": notes,
    }


def timed_call(fn: Callable[[], Any]) -> Tuple[Any, float]:
    """Execute `fn()` and return `(result, elapsed_seconds)`."""
    t0 = time.perf_counter()
    res = fn()
    return res, time.perf_counter() - t0


__all__ = [
    "SCHEMA_VERSION",
    "AdapterResolution",
    "MODULE_CANDIDATES",
    "probe_symbol",
    "probe_all_modules",
    "try_instantiate_strategy",
    "norm_cdf",
    "norm_ppf",
    "set_seed",
    "clone_state",
    "safetensors_byte_size",
    "evaluate_classifier",
    "make_torch_client_factory",
    "build_provenance_meta",
    "make_cell",
    "timed_call",
]
