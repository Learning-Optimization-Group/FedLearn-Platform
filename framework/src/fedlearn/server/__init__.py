# src/fedlearn/server/__init__.py

from .server import start_server, ServerConfig

# DeComFL components
from .decomfl_strategy import DeComFL

# Strategy classes
from .strategy import DPFedAvg, FedAvg, FedLoRA, FedProx, FedOpt, is_strategy_privacy_protected
from .ad_fedadam import ADFedAdam

# Robust aggregation (FR-12): coordinate-wise median / trimmed-mean + norm clipping
from .robust_aggregation import RobustAggregator

# Factory and extension exports loaded on demand so importing a privacy helper
# or lightweight module does not trigger circular imports or heavy strategy loads.
_LAZY_EXPORTS = {
    "create_strategy": (".strategy_factory", "create_strategy"),
    "STRATEGY_REGISTRY": (".strategy_factory", "STRATEGY_REGISTRY"),
    "FLoRAStrategy": (".fedlora_advanced", "FLoRAStrategy"),
    "FlexLoRAStrategy": (".fedlora_advanced", "FlexLoRAStrategy"),
    "FedSVDStrategy": (".fedlora_advanced", "FedSVDStrategy"),
    "FedBuff": (".fedbuff", "FedBuff"),
    "FedBuffStrategy": (".fedbuff", "FedBuffStrategy"),
    "SCAFFOLD": (".scaffold", "SCAFFOLD"),
    "SCAFFOLDStrategy": (".scaffold", "SCAFFOLDStrategy"),
    "FedNova": (".fednova", "FedNova"),
    "FedNovaStrategy": (".fednova", "FedNovaStrategy"),
    "HiSoStrategy": ("fedlearn.estimators.hiso_strategy", "HiSoStrategy"),
    "DittoStrategy": ("fedlearn.personalization.ditto", "DittoStrategy"),
    "FedRepStrategy": ("fedlearn.personalization.fedrep", "FedRepStrategy"),
    "PFedGraphStrategy": ("fedlearn.personalization.pfedgraph", "PFedGraphStrategy"),
    "FedDriftStrategy": ("fedlearn.personalization.feddrift", "FedDriftStrategy"),
    "FedCTTAStrategy": ("fedlearn.personalization.fedtta", "FedCTTAStrategy"),
}

__all__ = [
    "start_server", "ServerConfig", "DeComFL", "DPFedAvg", "FedAvg", "FedLoRA", "FedProx", "FedOpt",
    "ADFedAdam", "RobustAggregator", "is_strategy_privacy_protected", *_LAZY_EXPORTS.keys(),
]


def __getattr__(name):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr_name = target
    mod = import_module(module_name, __name__) if module_name.startswith(".") else import_module(module_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value
