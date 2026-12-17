"""Execution contract v1 reader: parsing and the shared validation rules."""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "convert_bn_to_gn": ".normalization",
    "freeze_batch_norm_buffers": ".normalization",
    "has_batch_norm": ".normalization",
    "CONTRACT_VERSION": ".validation",
    "ContractIssue": ".validation",
    "MalformedContractError": ".validation",
    "parse_contract_binary": ".validation",
    "parse_contract_json": ".validation",
    "validate_contract": ".validation",
}

__all__ = [
    "CONTRACT_VERSION",
    "ContractIssue",
    "MalformedContractError",
    "convert_bn_to_gn",
    "freeze_batch_norm_buffers",
    "has_batch_norm",
    "parse_contract_binary",
    "parse_contract_json",
    "validate_contract",
]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORTS[name], __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
