"""Public neural entry points, loaded only when requested.

Tree workloads must not initialize PyTorch or its OpenMP runtime.
"""
from importlib import import_module

_EXPORTS = {
    "server": (".server", None), "client": (".client", None),
    "communication": (".communication", None),
    "contract": (".contract", None),
    "estimators": (".estimators", None),
    "privacy": (".privacy", None),
    "security": (".security", None),
    "simulation": (".simulation", None),
    "tree": (".tree", None),
    "unlearning": (".unlearning", None),
    "valuation": (".valuation", None),
    "fot": (".fot", None),
    "hardware": (".hardware", None),
    "personalization": (".personalization", None),
    "heterogeneous": (".heterogeneous", None),
    "compression": (".compression", None),
    "split": (".split", None),
    "topology": (".topology", None),
    "vfl": (".vfl", None),
    "fedrag": (".fedrag", None),
    "watermarking": (".watermarking", None),
    "selection": (".selection", None),
    "readiness": (".readiness", None),
    "chaos": (".chaos", None),
    "Client": (".client.client", "Client"),
    "Strategy": (".server.strategy", "Strategy"),
    "FedAvg": (".server.strategy", "FedAvg"),
    "FedProx": (".server.strategy", "FedProx"),
    "FedOpt": (".server.strategy", "FedOpt"),
    "DeComFLClient": (".client.decomfl_client", "DeComFLClient"),
    "DeComFL": (".server.decomfl_strategy", "DeComFL"),
    "LocalTrainer": (".client.local_trainer", "LocalTrainer"),
    "create_strategy": (".server.strategy_factory", "create_strategy"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attribute = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute) if attribute else module
    globals()[name] = value
    return value
