"""Split federated learning orchestration (SplitFed and SplitLoRA)."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "LoRALinear": (".split_lora", "LoRALinear"),
    "SplitFedClient": (".split_fed", "SplitFedClient"),
    "SplitFedCoordinator": (".split_fed", "SplitFedCoordinator"),
    "SplitLoRAClient": (".split_lora", "SplitLoRAClient"),
    "SplitLoRAServer": (".split_lora", "SplitLoRAServer"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
