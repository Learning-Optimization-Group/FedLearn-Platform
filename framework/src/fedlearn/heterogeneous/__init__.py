"""Model-heterogeneous, prototype, and distillation federated learning algorithms."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "FedDFStrategy": (".feddf", "FedDFStrategy"),
    "PrototypeClient": (".fedproto", "PrototypeClient"),
    "PrototypePacket": (".fedproto", "PrototypePacket"),
    "PrototypeStrategy": (".fedproto", "PrototypeStrategy"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
