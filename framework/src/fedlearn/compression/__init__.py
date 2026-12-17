"""Gradient and update compression primitives for federated optimization.

Exports are resolved lazily on first access so importing the package does not
eagerly initialize PyTorch or NumPy runtimes.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "CompressedPayload": (".topk_qsgd", "CompressedPayload"),
    "Compressor": (".topk_qsgd", "Compressor"),
    "TopKCompressor": (".topk_qsgd", "TopKCompressor"),
    "RandKCompressor": (".topk_qsgd", "RandKCompressor"),
    "QSGDCompressor": (".topk_qsgd", "QSGDCompressor"),
    "Sign1BitCompressor": (".topk_qsgd", "Sign1BitCompressor"),
    "EF21ClientState": (".ef21", "EF21ClientState"),
    "EF21ServerState": (".ef21", "EF21ServerState"),
    "PowerSGDCompressor": (".powersgd", "PowerSGDCompressor"),
    "smoothed_normalize": (".dp_sparse", "smoothed_normalize"),
    "DPCompressedClient": (".dp_sparse", "DPCompressedClient"),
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
