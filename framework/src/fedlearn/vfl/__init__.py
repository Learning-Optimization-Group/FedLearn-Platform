"""Vertical federated learning primitives (ECDH-PSI, SplitNN, label defenses)."""
from __future__ import annotations

from fedlearn.vfl.ecdh_psi import (
    ECDHPSIParty,
    PSIAlignment,
    decode_point,
    encode_point,
    hash_to_p256,
    run_ecdh_psi,
)
from fedlearn.vfl.label_defense import (
    FedPassPassport,
    VFLDefenseConfig,
    clip_and_noise,
    label_leak_auc,
    marvell_perturb,
    maxnorm_perturb,
)
from fedlearn.vfl.splitnn import (
    LinearSplitBottom,
    LogisticSplitTop,
    SplitBottomModel,
    SplitTopModel,
    VerticalSplitTrainer,
)

__all__ = [
    "ECDHPSIParty",
    "FedPassPassport",
    "LinearSplitBottom",
    "LogisticSplitTop",
    "PSIAlignment",
    "SplitBottomModel",
    "SplitTopModel",
    "VFLDefenseConfig",
    "VerticalSplitTrainer",
    "clip_and_noise",
    "decode_point",
    "encode_point",
    "hash_to_p256",
    "label_leak_auc",
    "marvell_perturb",
    "maxnorm_perturb",
    "run_ecdh_psi",
]
