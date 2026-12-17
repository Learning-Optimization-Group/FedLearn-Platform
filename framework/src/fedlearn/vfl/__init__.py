"""Vertical federated learning primitives (ECDH-PSI, SplitNN, label defenses)."""
from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ECDHPSIParty": ("fedlearn.vfl.ecdh_psi", "ECDHPSIParty"),
    "P256Point": ("fedlearn.vfl.ecdh_psi", "P256Point"),
    "PSIAlignment": ("fedlearn.vfl.ecdh_psi", "PSIAlignment"),
    "decode_point": ("fedlearn.vfl.ecdh_psi", "decode_point"),
    "encode_point": ("fedlearn.vfl.ecdh_psi", "encode_point"),
    "hash_to_p256": ("fedlearn.vfl.ecdh_psi", "hash_to_p256"),
    "run_ecdh_psi": ("fedlearn.vfl.ecdh_psi", "run_ecdh_psi"),
    "FedPassPassport": ("fedlearn.vfl.label_defense", "FedPassPassport"),
    "LeakageAuditGate": ("fedlearn.vfl.label_defense", "LeakageAuditGate"),
    "VFLDefenseConfig": ("fedlearn.vfl.label_defense", "VFLDefenseConfig"),
    "audit_vfl_leakage": ("fedlearn.vfl.label_defense", "audit_vfl_leakage"),
    "calibrate_dp_grad_noise": ("fedlearn.vfl.label_defense", "calibrate_dp_grad_noise"),
    "clip_and_noise": ("fedlearn.vfl.label_defense", "clip_and_noise"),
    "dp_grad_epsilon": ("fedlearn.vfl.label_defense", "dp_grad_epsilon"),
    "label_leak_auc": ("fedlearn.vfl.label_defense", "label_leak_auc"),
    "marvell_perturb": ("fedlearn.vfl.label_defense", "marvell_perturb"),
    "maxnorm_perturb": ("fedlearn.vfl.label_defense", "maxnorm_perturb"),
    "rr_with_prior": ("fedlearn.vfl.label_defense", "rr_with_prior"),
    "LinearSplitBottom": ("fedlearn.vfl.splitnn", "LinearSplitBottom"),
    "LogisticSplitTop": ("fedlearn.vfl.splitnn", "LogisticSplitTop"),
    "SplitBottomModel": ("fedlearn.vfl.splitnn", "SplitBottomModel"),
    "SplitTopModel": ("fedlearn.vfl.splitnn", "SplitTopModel"),
    "VerticalSplitTrainer": ("fedlearn.vfl.splitnn", "VerticalSplitTrainer"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
