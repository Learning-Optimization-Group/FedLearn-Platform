"""Comprehensive verification tests for FedSVDStrategy causal/PRG/public DP safety,
CSPRNG defaults across privacy/security/FoT/watermarking modules, CUDA TF32 scope
preservation, and SubspaceProjector cross-device parity.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import random

import numpy as np
import pytest
import torch

from fedlearn.fot.model import Insight
from fedlearn.fot.text_dp import TextDPConfig, TextDPMechanism, exponential_mechanism_select
from fedlearn.privacy.audit import gdp_epsilon_for_mu, one_run_fdp_audit
from fedlearn.privacy.dp_mechanism import (
    dp_aggregate,
    dp_fp32_matmul_scope,
    dp_robust_aggregate,
    sample_gaussian_noise,
)
from fedlearn.privacy.local_dp import privatize
from fedlearn.privacy.subspace import SubspaceProjector, build_orthonormal_basis
from fedlearn.privacy.subspace_dp import subspace_dp_aggregate
from fedlearn.security.willow_secagg import (
    WillowAggregator,
    WillowClient,
    WillowCommittee,
    WillowConfig,
    _prg_uniform_mod_q,
    run_willow_round,
)
from fedlearn.server.fedlora_advanced import FedSVDStrategy
from fedlearn.watermarking.fedipr import FedWatermarkRegistry
from fedlearn.watermarking.traitor_trace import TardosCodebook


def _mixed_init(seed: int = 11) -> OrderedDict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    return OrderedDict(
        [
            ("layer.lora_A.weight", torch.tensor(rng.normal(0.0, 0.2, size=(3, 10)), dtype=torch.float32)),
            ("layer.lora_B.weight", torch.tensor(rng.normal(0.0, 0.2, size=(12, 3)), dtype=torch.float32)),
            ("head.weight", torch.tensor(rng.normal(0.0, 0.2, size=(4, 12)), dtype=torch.float32)),
            ("head.bias", torch.zeros(10, dtype=torch.float32)),
            ("conv.weight", torch.zeros((2, 3, 3), dtype=torch.float32)),
        ]
    )


def _clone_params(params: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.clone()) for k, v in params.items())


def _orthogonal_canary(
    base: OrderedDict[str, torch.Tensor],
    bases: dict,
    *,
    magnitude: float = 1e6,
) -> OrderedDict[str, torch.Tensor]:
    """Build an update whose delta lies strictly in the orthogonal complement of ``bases``."""
    out = _clone_params(base)
    for key, val in out.items():
        if key not in bases:
            continue
        kind, shape, mats = bases[key]
        rng = np.random.default_rng(701)
        if kind == "2d":
            u_k, v_k = mats
            raw = rng.standard_normal(shape)
            if u_k is not None:
                raw = raw - np.dot(u_k, np.dot(u_k.T, raw))
            if v_k is not None:
                raw = raw - np.dot(np.dot(raw, v_k), v_k.T)
            norm = float(np.linalg.norm(raw))
            if norm > 0.0:
                delta = (raw / norm) * magnitude
                out[key] = val + torch.from_numpy(delta.astype(np.float32))
        elif kind == "flat":
            (b_mat,) = mats
            assert b_mat is not None
            raw = rng.standard_normal(int(np.prod(shape)))
            raw = raw - np.dot(b_mat, np.dot(b_mat.T, raw))
            norm = float(np.linalg.norm(raw))
            if norm > 0.0:
                delta = (raw / norm).reshape(shape) * magnitude
                out[key] = val + torch.from_numpy(delta.astype(np.float32))
    return out


def _assert_bases_identical(bases_a: dict, bases_b: dict) -> None:
    assert set(bases_a.keys()) == set(bases_b.keys())
    for key in bases_a:
        kind_a, shape_a, mats_a = bases_a[key]
        kind_b, shape_b, mats_b = bases_b[key]
        assert kind_a == kind_b
        assert shape_a == shape_b
        assert len(mats_a) == len(mats_b)
        for ma, mb in zip(mats_a, mats_b):
            if ma is None or mb is None:
                assert ma is None and mb is None
            else:
                np.testing.assert_array_equal(ma, mb)


def _sync_strategy_state(dst: FedSVDStrategy, src: FedSVDStrategy) -> None:
    dst._global = {k: v.copy() for k, v in src._global.items()}
    for k in src._dp_delta_history:
        dst._dp_delta_history[k].clear()
        for item in src._dp_delta_history[k]:
            dst._dp_delta_history[k].append(item.copy())
    dst.rounds_executed = src.rounds_executed
    dst.epsilon_spent = src.epsilon_spent
    dst.privacy_history = [dict(x) for x in src.privacy_history]


# ======================================================================================
# 1. FedSVDStrategy DP Leakage Fix & Sensitivity Guarantees
# ======================================================================================


@pytest.mark.parametrize("basis_mode", ["causal", "prg", "public"])
def test_fedsvd_dp_neighboring_cohort_basis_invariance_with_orthogonal_canary(basis_mode):
    init = _mixed_init(seed=13)
    public_bases = None
    if basis_mode == "public":
        rng_p = np.random.default_rng(55)
        public_bases = {
            "layer.lora_B.weight": (
                np.linalg.qr(rng_p.standard_normal((12, 2)))[0],
                np.linalg.qr(rng_p.standard_normal((3, 2)))[0],
            ),
            "head.weight": (
                np.linalg.qr(rng_p.standard_normal((4, 2)))[0],
                np.linalg.qr(rng_p.standard_normal((12, 2)))[0],
            ),
            "head.bias": np.linalg.qr(rng_p.standard_normal((10, 2)))[0],
            "conv.weight": np.linalg.qr(rng_p.standard_normal((18, 2)))[0],
        }

    common_kwargs = dict(
        min_fit_clients=4,
        clients_per_round=4,
        svd_rank=2,
        energy_threshold=0.95,
        freeze_lora_A=True,
        dp_enabled=True,
        dp_clip_norm=1.0,
        dp_noise_multiplier=1.0,
        dp_seed=101,
        dp_adjacency="replace_one",
        dp_basis_mode=basis_mode,
        public_bases=public_bases,
        subspace_seed=777,
    )
    strat_a = FedSVDStrategy(_clone_params(init), **common_kwargs)
    strat_b = FedSVDStrategy(_clone_params(init), **common_kwargs)

    rng = np.random.default_rng(202)
    for rnd in (1, 2, 3):
        _sync_strategy_state(strat_b, strat_a)
        base_dict = OrderedDict(
            (k, torch.from_numpy(strat_a._global[k].astype(np.float32))) for k in init
        )
        honest_updates = []
        for cid in ("c0", "c1", "c2", "c3"):
            p = _clone_params(base_dict)
            for k in ("layer.lora_B.weight", "head.weight", "head.bias", "conv.weight"):
                p[k] = p[k] + torch.tensor(
                    rng.normal(0.0, 0.25, size=tuple(p[k].shape)), dtype=torch.float32
                )
            honest_updates.append((cid, p, 10))

        out_a = strat_a.aggregate_fit(rnd, honest_updates)
        assert out_a is not None
        canary_params = _orthogonal_canary(base_dict, strat_a.last_bases, magnitude=1e6)
        neighbor_updates = honest_updates[:3] + [("c3", canary_params, 10)]
        out_b = strat_b.aggregate_fit(rnd, neighbor_updates)
        assert out_b is not None

        _assert_bases_identical(strat_a.last_bases, strat_b.last_bases)
        assert strat_a.last_svd_stats["per_key_ranks"] == strat_b.last_svd_stats["per_key_ranks"]
        assert torch.equal(out_a["layer.lora_A.weight"], init["layer.lora_A.weight"])
        assert torch.equal(out_b["layer.lora_A.weight"], init["layer.lora_A.weight"])

    # Contrast: non-DP cohort SVD is intentionally data-dependent and shifts under the canary.
    nodp_a = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=4,
        clients_per_round=4,
        svd_rank=2,
        energy_threshold=0.95,
        freeze_lora_A=True,
        dp_enabled=False,
    )
    nodp_b = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=4,
        clients_per_round=4,
        svd_rank=2,
        energy_threshold=0.95,
        freeze_lora_A=True,
        dp_enabled=False,
    )
    nodp_a.aggregate_fit(1, honest_updates)
    canary_nodp = _orthogonal_canary(base_dict, nodp_a.last_bases, magnitude=1e6)
    nodp_b.aggregate_fit(1, honest_updates[:3] + [("c3", canary_nodp, 10)])
    u_a = nodp_a.last_bases["head.weight"][2][0]
    u_b = nodp_b.last_bases["head.weight"][2][0]
    assert not np.allclose(np.abs(u_a), np.abs(u_b), atol=1e-2)


def test_fedsvd_dp_sensitivity_bounds_replace_one_and_add_remove():
    init = OrderedDict(
        [
            ("w2d", torch.zeros(10, 6, dtype=torch.float32)),
            ("w1d", torch.zeros(12, dtype=torch.float32)),
        ]
    )
    clip_s = 1.5
    n_cohort = 5

    # 1. replace_one sensitivity <= 2 * S / N across rounds 1..3
    s_rep_a = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=n_cohort,
        clients_per_round=n_cohort,
        svd_rank=2,
        energy_threshold=0.9,
        dp_enabled=True,
        dp_clip_norm=clip_s,
        dp_noise_multiplier=0.0,
        dp_adjacency="replace_one",
        subspace_seed=31,
    )
    s_rep_b = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=n_cohort,
        clients_per_round=n_cohort,
        svd_rank=2,
        energy_threshold=0.9,
        dp_enabled=True,
        dp_clip_norm=clip_s,
        dp_noise_multiplier=0.0,
        dp_adjacency="replace_one",
        subspace_seed=31,
    )
    rng = np.random.default_rng(404)
    for rnd in (1, 2, 3):
        _sync_strategy_state(s_rep_b, s_rep_a)
        base = OrderedDict(
            (k, torch.from_numpy(s_rep_a._global[k].astype(np.float32))) for k in init
        )
        cohort_a = []
        for i in range(n_cohort):
            p = OrderedDict(
                [
                    ("w2d", base["w2d"] + torch.tensor(rng.normal(0.0, 1.0, size=(10, 6)), dtype=torch.float32)),
                    ("w1d", base["w1d"] + torch.tensor(rng.normal(0.0, 1.0, size=(12,)), dtype=torch.float32)),
                ]
            )
            cohort_a.append((f"c{i}", p, 10))
        canary = OrderedDict(
            [
                ("w2d", base["w2d"] + torch.full((10, 6), 1e6, dtype=torch.float32)),
                ("w1d", base["w1d"] - torch.full((12,), 1e6, dtype=torch.float32)),
            ]
        )
        cohort_b = cohort_a[:-1] + [("c4", canary, 10)]

        out_a = s_rep_a.aggregate_fit(rnd, cohort_a)
        out_b = s_rep_b.aggregate_fit(rnd, cohort_b)
        diff_sq = sum(float(torch.sum((out_a[k] - out_b[k]).double() ** 2).item()) for k in init)
        assert math.sqrt(diff_sq) <= (2.0 * clip_s / float(n_cohort)) + 1e-5

    # 2. add_remove with fixed public denominator <= S / D across rounds 1..3
    fixed_denom = 5.0
    s_ar_a = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=1,
        clients_per_round=n_cohort,
        svd_rank=2,
        energy_threshold=0.9,
        dp_enabled=True,
        dp_clip_norm=clip_s,
        dp_noise_multiplier=0.0,
        dp_adjacency="add_remove",
        dp_fixed_denominator=fixed_denom,
        subspace_seed=32,
    )
    s_ar_b = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=1,
        clients_per_round=n_cohort,
        svd_rank=2,
        energy_threshold=0.9,
        dp_enabled=True,
        dp_clip_norm=clip_s,
        dp_noise_multiplier=0.0,
        dp_adjacency="add_remove",
        dp_fixed_denominator=fixed_denom,
        subspace_seed=32,
    )
    for rnd in (1, 2, 3):
        _sync_strategy_state(s_ar_b, s_ar_a)
        base = OrderedDict(
            (k, torch.from_numpy(s_ar_a._global[k].astype(np.float32))) for k in init
        )
        cohort_full = []
        for i in range(n_cohort):
            scale = 1e6 if i == n_cohort - 1 else 0.5
            p = OrderedDict(
                [
                    ("w2d", base["w2d"] + torch.tensor(rng.normal(0.0, scale, size=(10, 6)), dtype=torch.float32)),
                    ("w1d", base["w1d"] + torch.tensor(rng.normal(0.0, scale, size=(12,)), dtype=torch.float32)),
                ]
            )
            cohort_full.append((f"c{i}", p, 10))
        cohort_removed = cohort_full[:-1]

        out_full = s_ar_a.aggregate_fit(rnd, cohort_full)
        out_rem = s_ar_b.aggregate_fit(rnd, cohort_removed)
        diff_sq = sum(float(torch.sum((out_full[k] - out_rem[k]).double() ** 2).item()) for k in init)
        assert math.sqrt(diff_sq) <= (clip_s / fixed_denom) + 1e-5


def test_fedsvd_dp_one_run_fdp_audit_empirical_privacy():
    init = OrderedDict(
        [
            ("w2d", torch.zeros(8, 4, dtype=torch.float32)),
            ("w1d", torch.zeros(12, dtype=torch.float32)),
        ]
    )
    clip_s = 1.0
    z_mult = 2.0
    n_clients = 4
    delta = 1e-5
    mu_claimed = 1.0 / z_mult
    eps_claimed = gdp_epsilon_for_mu(mu_claimed, delta)

    # Probe exact round-1 orthonormal basis direction to construct worst-case aligned neighbors.
    probe = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=n_clients,
        clients_per_round=n_clients,
        svd_rank=2,
        dp_enabled=True,
        dp_clip_norm=clip_s,
        dp_noise_multiplier=0.0,
        dp_adjacency="replace_one",
        subspace_seed=91,
    )
    zeros_cohort = [(f"c{i}", _clone_params(init), 10) for i in range(n_clients)]
    probe.aggregate_fit(1, zeros_cohort)
    u_k, v_k = probe.last_bases["w2d"][2]
    # Rank-1 unit matrix strictly inside the round-1 subspace (u[:,0] @ v[:,0]^T)
    witness_2d = np.outer(u_k[:, 0], v_k[:, 0]).astype(np.float32)

    canary_pos = _clone_params(init)
    canary_pos["w2d"] = torch.from_numpy(witness_2d * 1e6)
    canary_neg = _clone_params(init)
    canary_neg["w2d"] = torch.from_numpy(-witness_2d * 1e6)

    cohort_pos = zeros_cohort[:-1] + [("canary", canary_pos, 10)]
    cohort_neg = zeros_cohort[:-1] + [("canary", canary_neg, 10)]

    n_trials = 500
    scores_pos = []
    scores_neg = []
    witness_t = torch.from_numpy(witness_2d)
    for trial in range(n_trials):
        s_pos = FedSVDStrategy(
            _clone_params(init),
            min_fit_clients=n_clients,
            clients_per_round=n_clients,
            svd_rank=2,
            dp_enabled=True,
            dp_clip_norm=clip_s,
            dp_noise_multiplier=z_mult,
            dp_adjacency="replace_one",
            dp_seed=10_000 + trial,
            subspace_seed=91,
        )
        s_neg = FedSVDStrategy(
            _clone_params(init),
            min_fit_clients=n_clients,
            clients_per_round=n_clients,
            svd_rank=2,
            dp_enabled=True,
            dp_clip_norm=clip_s,
            dp_noise_multiplier=z_mult,
            dp_adjacency="replace_one",
            dp_seed=20_000 + trial,
            subspace_seed=91,
        )
        out_p = s_pos.aggregate_fit(1, cohort_pos)
        out_n = s_neg.aggregate_fit(1, cohort_neg)
        scores_pos.append(float(torch.sum(out_p["w2d"] * witness_t).item()))
        scores_neg.append(float(torch.sum(out_n["w2d"] * witness_t).item()))

    audit_res = one_run_fdp_audit(scores_pos, scores_neg, delta=delta, confidence=0.95)
    assert math.isfinite(audit_res.mu_lower_bound)
    assert audit_res.mu_lower_bound <= mu_claimed + 0.05
    assert audit_res.epsilon_lower_bound <= eps_claimed + 0.35


def test_fedsvd_causal_adaptation_non_trapping_and_no_d2_alloc(monkeypatch):
    # 1. Causal t-1 adaptation improves alignment vs blind PRG basis on persistent signal
    init = OrderedDict(
        [
            ("w2d", torch.zeros(16, 8, dtype=torch.float32)),
            ("w1d", torch.zeros(16, dtype=torch.float32)),
        ]
    )
    strat_causal = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=2,
        clients_per_round=2,
        svd_rank=4,
        energy_threshold=0.5,
        dp_enabled=True,
        dp_clip_norm=5.0,
        dp_noise_multiplier=0.05,
        dp_seed=17,
        subspace_seed=123,
        dp_basis_mode="causal",
        dp_history_window=2,
    )
    strat_prg = FedSVDStrategy(
        _clone_params(init),
        min_fit_clients=2,
        clients_per_round=2,
        svd_rank=4,
        energy_threshold=0.5,
        dp_enabled=True,
        dp_clip_norm=5.0,
        dp_noise_multiplier=0.05,
        dp_seed=17,
        subspace_seed=123,
        dp_basis_mode="prg",
    )

    sig_1d = torch.zeros(16, dtype=torch.float32)
    sig_1d[0] = 3.0
    sig_2d = torch.zeros(16, 8, dtype=torch.float32)
    sig_2d[0, 0] = 3.0

    for rnd in range(1, 6):
        for s in (strat_causal, strat_prg):
            base_1d = torch.from_numpy(s._global["w1d"].astype(np.float32))
            base_2d = torch.from_numpy(s._global["w2d"].astype(np.float32))
            upd = OrderedDict([("w2d", base_2d + sig_2d), ("w1d", base_1d + sig_1d)])
            s.aggregate_fit(rnd, [("c0", upd, 10), ("c1", upd, 10)])
            if rnd == 2:
                # Odd rounds_executed (rounds_executed==1 at entry to round 2) must explore to svd_rank=4
                # and never collapse to rank 1 on non-2D tensors.
                assert s.last_svd_stats["per_key_ranks"]["w1d"] == (4,)

    # Bounded sliding window respected
    assert len(strat_causal._dp_delta_history["w1d"]) == 2
    assert len(strat_causal._dp_delta_history["w2d"]) == 2

    # Round 3 causal basis (after seeing rank-1 signal in prior releases) captures signal much better than PRG
    u_sig = np.zeros(16, dtype=np.float64)
    u_sig[0] = 1.0
    basis_causal = strat_causal.last_bases["w1d"][2][0]
    basis_prg = strat_prg.last_bases["w1d"][2][0]
    align_causal = float(np.linalg.norm(np.dot(basis_causal.T, u_sig)))
    align_prg = float(np.linalg.norm(np.dot(basis_prg.T, u_sig)))
    assert align_causal > align_prg

    # 2. Zero O(d^2) allocation when svd_rank is None or >= dim
    big_dim = 50_000
    qr_calls = 0
    real_qr = np.linalg.qr

    def counting_qr(*args, **kwargs):
        nonlocal qr_calls
        qr_calls += 1
        return real_qr(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "qr", counting_qr)

    for rank_opt, eth in ((None, None), (None, 1.0), (big_dim + 10, 0.99)):
        big_init = OrderedDict([("big", torch.zeros(big_dim, dtype=torch.float32))])
        s_id = FedSVDStrategy(
            big_init,
            min_fit_clients=2,
            clients_per_round=2,
            svd_rank=rank_opt,
            energy_threshold=eth,
            dp_enabled=True,
            dp_clip_norm=1.0,
            dp_noise_multiplier=0.5,
            dp_seed=5,
        )
        u_big = OrderedDict([("big", torch.ones(big_dim, dtype=torch.float32) * 0.01)])
        for rnd in (1, 2):
            out = s_id.aggregate_fit(rnd, [("c0", u_big, 5), ("c1", u_big, 5)])
            assert out is not None and torch.isfinite(out["big"]).all()
            assert s_id.last_bases["big"][0] == "flat_identity"
    assert qr_calls == 0

    # With svd_rank=None and energy_threshold=0.99, round 1 uses identity and round 2 uses thin O(d*k) basis (k=2)
    s_thin = FedSVDStrategy(
        OrderedDict([("big", torch.zeros(big_dim, dtype=torch.float32))]),
        min_fit_clients=2,
        clients_per_round=2,
        svd_rank=None,
        energy_threshold=0.99,
        dp_enabled=True,
        dp_clip_norm=1.0,
        dp_noise_multiplier=0.5,
        dp_seed=5,
    )
    u_big = OrderedDict([("big", torch.ones(big_dim, dtype=torch.float32) * 0.01)])
    s_thin.aggregate_fit(1, [("c0", u_big, 5), ("c1", u_big, 5)])
    assert s_thin.last_bases["big"][0] == "flat_identity"
    s_thin.aggregate_fit(2, [("c0", u_big, 5), ("c1", u_big, 5)])
    assert s_thin.last_bases["big"][0] == "flat"
    assert s_thin.last_bases["big"][2][0].shape == (big_dim, 2)


def test_fedsvd_fail_closed_validation_and_atomic_commit():
    init = _mixed_init(seed=19)

    with pytest.raises(ValueError, match="dp_basis_mode"):
        FedSVDStrategy(init, dp_enabled=True, dp_basis_mode="private_svd")

    with pytest.raises(ValueError, match="public_bases"):
        FedSVDStrategy(init, dp_enabled=True, dp_basis_mode="public", public_bases=None)

    with pytest.raises(ValueError, match="orthonormal"):
        FedSVDStrategy(
            OrderedDict([("v", torch.zeros(6, dtype=torch.float32))]),
            dp_enabled=True,
            dp_basis_mode="public",
            public_bases={"v": np.eye(6, 2) * 2.0},
        )

    with pytest.raises(ValueError, match="dp_history_window"):
        FedSVDStrategy(init, dp_enabled=True, dp_history_window=0)

    with pytest.raises(ValueError, match="subspace_seed"):
        FedSVDStrategy(init, dp_enabled=True, subspace_seed=True)  # type: ignore[arg-type]

    # Reject num_examples <= 0 or bool under dp_enabled=True BEFORE _sanitized_updates skips
    s_strict = FedSVDStrategy(
        OrderedDict([("v", torch.zeros(6, dtype=torch.float32))]),
        min_fit_clients=2,
        clients_per_round=2,
        svd_rank=2,
        dp_enabled=True,
        dp_clip_norm=1.0,
        dp_noise_multiplier=0.5,
        dp_delta=1e-5,
        dp_rounds=2,
        dp_seed=11,
    )
    good = OrderedDict([("v", torch.ones(6, dtype=torch.float32) * 0.1)])
    for bad_n in (0, -3, True, False):
        with pytest.raises(ValueError, match="num_examples"):
            s_strict.aggregate_fit(1, [("c0", good, 10), ("c1", good, bad_n)])

    # Enforce implicit clients_per_round when not explicitly set
    s_implicit = FedSVDStrategy(
        OrderedDict([("v", torch.zeros(6, dtype=torch.float32))]),
        dp_enabled=True,
        dp_clip_norm=1.0,
        dp_noise_multiplier=0.5,
    )
    with pytest.raises(ValueError, match="cohort size mismatch"):
        s_implicit.aggregate_fit(1, [("c0", good, 10), ("c1", good, 10)])

    # Atomic commit: round 1 succeeds, round 2 fails -> state remains identical to post-round 1
    out1 = s_strict.aggregate_fit(1, [("c0", good, 10), ("c1", good, 10)])
    assert out1 is not None
    snap_global = s_strict._global["v"].copy()
    snap_hist = [x.copy() for x in s_strict._dp_delta_history["v"]]
    snap_rounds = s_strict.rounds_executed
    snap_eps = s_strict.epsilon_spent
    snap_priv_len = len(s_strict.privacy_history)

    poison = OrderedDict([("v", torch.tensor([0.1, float("nan"), 0.1, 0.1, 0.1, 0.1]))])
    with pytest.raises(ValueError, match="non-finite"):
        s_strict.aggregate_fit(2, [("c0", good, 10), ("c1", poison, 10)])

    np.testing.assert_array_equal(s_strict._global["v"], snap_global)
    assert len(s_strict._dp_delta_history["v"]) == len(snap_hist)
    for a, b in zip(s_strict._dp_delta_history["v"], snap_hist):
        np.testing.assert_array_equal(a, b)
    assert s_strict.rounds_executed == snap_rounds
    assert s_strict.epsilon_spent == snap_eps
    assert len(s_strict.privacy_history) == snap_priv_len


# ======================================================================================
# 2. CSPRNG Defaults, TF32 Scope Save/Restore, and Cross-Device Subspace Parity
# ======================================================================================


def test_csprng_defaults_dp_mechanism_local_dp_subspace_dp():
    # sample_gaussian_noise defaults to CSPRNG when generator is None
    torch.manual_seed(4242)
    s1 = sample_gaussian_noise((128,), std=1.0)
    torch.manual_seed(4242)
    s2 = sample_gaussian_noise((128,), std=1.0)
    assert not torch.equal(s1, s2)

    # dp_aggregate defaults to CSPRNG when generator is None
    glob = OrderedDict([("w", torch.zeros(128, dtype=torch.float32))])
    upd = [("c0", OrderedDict([("w", torch.ones(128, dtype=torch.float32))]), 10)]
    torch.manual_seed(4242)
    a1 = dp_aggregate(upd, glob, ["w"], clip_norm=1.0, noise_multiplier=1.0)
    torch.manual_seed(4242)
    a2 = dp_aggregate(upd, glob, ["w"], clip_norm=1.0, noise_multiplier=1.0)
    assert not torch.equal(a1["w"], a2["w"])

    # dp_robust_aggregate defaults to CSPRNG when generator is None
    torch.manual_seed(4242)
    r1 = dp_robust_aggregate(upd, glob, ["w"], clip_norm=1.0, noise_multiplier=1.0)
    torch.manual_seed(4242)
    r2 = dp_robust_aggregate(upd, glob, ["w"], clip_norm=1.0, noise_multiplier=1.0)
    assert not torch.equal(r1["w"], r2["w"])

    # local_dp.privatize defaults to CSPRNG when generator is None
    torch.manual_seed(4242)
    l1 = privatize(OrderedDict([("w", torch.ones(128))]), clip_norm=1.0, noise_multiplier=1.0)
    torch.manual_seed(4242)
    l2 = privatize(OrderedDict([("w", torch.ones(128))]), clip_norm=1.0, noise_multiplier=1.0)
    assert not torch.equal(l1["w"], l2["w"])

    # subspace_dp_aggregate defaults to CSPRNG when generator is None
    torch.manual_seed(4242)
    sd1 = subspace_dp_aggregate(
        upd, glob, ["w"], clip_norm=1.0, noise_multiplier=1.0, subspace_dim=16, server_round=1
    )
    torch.manual_seed(4242)
    sd2 = subspace_dp_aggregate(
        upd, glob, ["w"], clip_norm=1.0, noise_multiplier=1.0, subspace_dim=16, server_round=1
    )
    assert not torch.equal(sd1["w"], sd2["w"])


def test_dp_fp32_matmul_scope_save_and_restore():
    prev_p = torch.get_float32_matmul_precision()
    prev_cm = torch.backends.cuda.matmul.allow_tf32
    prev_cn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        with dp_fp32_matmul_scope():
            assert torch.get_float32_matmul_precision() == "highest"
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False

        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True

        # Restores even when an exception occurs inside the scope
        with pytest.raises(RuntimeError, match="boom"):
            with dp_fp32_matmul_scope():
                assert torch.get_float32_matmul_precision() == "highest"
                raise RuntimeError("boom")
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(prev_p)
        torch.backends.cuda.matmul.allow_tf32 = prev_cm
        torch.backends.cudnn.allow_tf32 = prev_cn


def test_csprng_defaults_text_dp_willow_and_watermarking(monkeypatch):
    # 1. text_dp uses SystemRandom when seed=None (ignores random.seed)
    insights = [
        Insight(f"id_{i}", f"Statement {i}", support_count=1, source_client_ids=("c1",))
        for i in range(64)
    ]
    random.seed(123)
    sel_a = exponential_mechanism_select(insights, [1.0] * 64, epsilon=0.1, k=8, seed=None)
    random.seed(123)
    sel_b = exponential_mechanism_select(insights, [1.0] * 64, epsilon=0.1, k=8, seed=None)
    assert [x.insight_id for x in sel_a] != [x.insight_id for x in sel_b]

    mech_a = TextDPMechanism(TextDPConfig(total_epsilon=1.0, epsilon_per_round=0.5, max_insights=8, seed=None))
    mech_b = TextDPMechanism(TextDPConfig(total_epsilon=1.0, epsilon_per_round=0.5, max_insights=8, seed=None))
    assert isinstance(mech_a._rng, random.SystemRandom)
    assert isinstance(mech_b._rng, random.SystemRandom)

    # 2. willow_secagg uses direct os.urandom rejection samplers (never np.random.default_rng) when rng/seed=None
    prg_vals = _prg_uniform_mod_q(b"\x11" * 32, 2048, 998244353)
    assert prg_vals.shape == (2048,)
    assert np.all((prg_vals >= 0) & (prg_vals < 998244353))
    assert np.array_equal(prg_vals, _prg_uniform_mod_q(b"\x11" * 32, 2048, 998244353))

    def _forbid_pcg(*_args, **_kwargs):
        raise AssertionError("np.random.default_rng must not be called when Willow rng/seed is None")

    monkeypatch.setattr(np.random, "default_rng", _forbid_pcg)
    vec_a = [0.25, -0.5, 1.0, -0.75]
    vec_b = [0.75, 0.5, -0.25, 0.25]
    recovered, stats = run_willow_round(
        {"c0": vec_a, "c1": vec_b},
        committee_size=4,
        threshold=2,
        ring_dim=32,
        quant_scale=10_000,
        seed=None,
    )
    assert stats["num_clients"] == 2.0
    torch.testing.assert_close(recovered, torch.tensor([1.0, 0.0, 0.75, -0.5], dtype=torch.float32), atol=1e-4, rtol=1e-4)

    cfg = WillowConfig(num_clients=2, committee_size=3, threshold=2, ring_dim=32, quant_scale=1000)
    comm = WillowCommittee(cfg, rng=None)
    p0 = WillowClient("c0", comm.public_params).encrypt_submission([0.5, -0.5], rng=None)
    p1 = WillowClient("c1", comm.public_params).encrypt_submission([0.25, 0.75], rng=None)
    agg = WillowAggregator(comm.public_params)
    agg.add_submission(p0)
    agg.add_submission(p1)
    u_sum, v_sum = agg.aggregate_ahe_ciphertext()
    partials = {1: comm.partial_decrypt(1, u_sum, rng=None), 3: comm.partial_decrypt(3, u_sum, rng=None)}
    rec = agg.unmask_aggregate(comm.combine_partial_decryptions(u_sum, v_sum, partials))
    torch.testing.assert_close(rec, torch.tensor([0.75, 0.25], dtype=torch.float32), atol=1e-3, rtol=1e-3)

    monkeypatch.undo()

    # 3. Watermarking defaults to seed=None -> distinct 128-bit cryptographic seeds
    cb1 = TardosCodebook(code_len=64, max_colluders=2)
    cb2 = TardosCodebook(code_len=64, max_colluders=2)
    assert cb1.seed != cb2.seed
    assert cb1.seed.bit_length() > 64

    reg1 = FedWatermarkRegistry(param_dim=128, watermark_bits=16, fingerprint_bits=32)
    reg2 = FedWatermarkRegistry(param_dim=128, watermark_bits=16, fingerprint_bits=32)
    assert reg1.seed != reg2.seed
    assert reg1.seed.bit_length() > 64
    assert not np.array_equal(reg1.E_global, reg2.E_global)


def test_subspace_cross_device_parity_cpu_and_mps():
    d, k = 128, 16
    basis = build_orthonormal_basis(d, k, seed=77, device="cpu")
    proj = SubspaceProjector(in_dim=d, subspace_dim=k, basis=basis)

    x_cpu = torch.linspace(-2.0, 2.0, d, dtype=torch.float32)
    z_cpu = proj.project_vector(x_cpu, server_round=1)
    r_cpu = proj.reconstruct_vector(z_cpu, server_round=1)
    assert z_cpu.device.type == "cpu" and z_cpu.dtype == torch.float32
    assert r_cpu.device.type == "cpu" and r_cpu.dtype == torch.float32

    if torch.backends.mps.is_available():
        x_mps = x_cpu.to("mps")
        z_mps = proj.project_vector(x_mps, server_round=1)
        r_mps = proj.reconstruct_vector(z_mps, server_round=1)
        assert z_mps.device.type == "mps" and z_mps.dtype == torch.float32
        assert r_mps.device.type == "mps" and r_mps.dtype == torch.float32
        torch.testing.assert_close(z_mps.cpu(), z_cpu, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(r_mps.cpu(), r_cpu, atol=1e-5, rtol=1e-5)
