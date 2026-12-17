"""Security primitives for the FL framework (connection auth, SecAgg, ZKPs, and TEE)."""
from __future__ import annotations

from importlib import import_module

__all__ = [
    "verifiable_decomfl",
    "lightsecagg",
    "lightsecagg_coded",
    "willow_secagg",
    "oblivious_tee",
    "key_agreement",
    "public_key_registry",
    "secure_aggregation",
    "identity",
    "interceptor",
    "client_interceptor",
    "tls",
    "token_verify",
]


def __getattr__(name: str):
    if name in __all__:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
