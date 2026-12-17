"""Comprehensive test suite for M1 safetensors wire hardening and M3 DP subsystems."""
from __future__ import annotations

import json
import math
import struct
from collections import OrderedDict

import numpy as np
import pytest
import torch

from fedlearn.communication.safetensors_codec import load_safetensors, save_safetensors
from fedlearn.privacy.adaptive_clipping import DPAdaptiveClipping, joint_noise_multiplier
from fedlearn.privacy.adaptive_filter import (
    MartingalePrivacyFilter,
    PrivacyBudgetExhausted,
    PrivacyFilterConfig,
    RoundPrivacyCharge,
    effective_dropout_params,
)
from fedlearn.privacy.audit import (
    BoundaryWitnessGenerator,
    GradientInversionDiagnostic,
    gdp_epsilon_for_mu,
    one_run_fdp_audit,
)
from fedlearn.privacy.bandmf import (
    BLTMechanism,
    BandMFNoiseCorrelator,
    build_banded_toeplitz,
    build_workload_matrix,
    calibrate_blt_parameters,
    factorize_banded_toeplitz,
)
from fedlearn.privacy.dp_accountant import (
    DEFAULT_ORDERS,
    RDPAccountant,
    compute_rdp,
    cross_validate_rdp_vs_pld,
    required_noise_multiplier,
)
from fedlearn.privacy.dp_arc import DPARCConfig, DPAdaptiveRobustClipper
from fedlearn.privacy.dp_mechanism import dp_aggregate, sample_gaussian_noise
from fedlearn.privacy.gdp_accountant import (
    cross_validate_gdp_vs_pld,
    gdp_delta,
    gdp_epsilon,
    gdp_required_noise_multiplier,
)
from fedlearn.privacy.pld_accountant import (
    DiscretizedPLD,
    GaussianPLD,
    PLDAccountant,
    SubsampledGaussianPLD,
    calibrate_noise_multiplier,
    cross_validate_accountants,
    pld_delta,
    pld_epsilon,
)
from fedlearn.privacy.sensitivity import (
    GLOBAL_SENSITIVITY_REGISTRY,
    clip_tensor_rows,
    dp_brem_add_remove_sensitivity,
    dp_brem_momentum_bound,
    dp_brem_replace_one_sensitivity,
    find_sensitivity_witness,
    validate_dp_brem_sensitivity,
)
from fedlearn.server.robust_aggregation import centered_clip, dp_brem_centered_clip, trimmed_mean


def _raw_safetensors_blob(header: object, data: bytes = b"") -> bytes:
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hjson)) + hjson + data


# ======================================================================================
# 1. M1 safetensors_codec.py
# ======================================================================================
def test_safetensors_zero_dim_scalar_round_trip():
    scalar = np.array(3.25, dtype="<f4")
    neg_zero = np.array(-0.0, dtype="<f4")
    vec = np.array([1.0, -2.5], dtype="<f4")
    blob = save_safetensors(
        [("scalar", scalar), ("neg_zero", neg_zero), ("vec", vec)],
        metadata={"round": "4"},
    )
    out, meta = load_safetensors(blob)
    assert meta == {"round": "4"}
    assert [name for name, _ in out] == ["scalar", "neg_zero", "vec"]
    assert out[0][1].shape == () and out[0][1].ndim == 0
    assert out[0][1].dtype == np.dtype("<f4")
    assert float(out[0][1]) == pytest.approx(3.25)
    assert out[1][1].shape == () and bool(np.signbit(out[1][1])) is True
    assert out[2][1].shape == (2,) and np.array_equal(out[2][1], vec)


def test_safetensors_rejects_metadata_key_and_duplicate_keys():
    arr = np.ones(2, dtype="<f4")
    with pytest.raises(ValueError, match="__metadata__"):
        save_safetensors([("__metadata__", arr)])
    with pytest.raises(ValueError, match="duplicate"):
        save_safetensors([("w", arr), ("w", arr)])


@pytest.mark.parametrize(
    "header,data,match",
    [
        ({"w": {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}}, b"\x00" * 4, "invalid shape"),
        ({"w": {"dtype": "F32", "shape": [False], "data_offsets": [0, 0]}}, b"", "invalid shape"),
        ({"w": {"dtype": "F32", "shape": [1, True], "data_offsets": [0, 4]}}, b"\x00" * 4, "invalid shape"),
        ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [False, 4]}}, b"\x00" * 4, "invalid data_offsets"),
        ({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, True]}}, b"\x00", "invalid data_offsets"),
        ({"w": {"dtype": "F32", "shape": [0], "data_offsets": [False, False]}}, b"", "invalid data_offsets"),
    ],
)
def test_safetensors_rejects_bool_values_in_shape_and_data_offsets(header, data, match):
    with pytest.raises(ValueError, match=match):
        load_safetensors(_raw_safetensors_blob(header, data))


# ======================================================================================
# 2. M3 dp_arc.py
# ======================================================================================
def test_dparc_config_validation_and_quantile_resolution():
    cfg = DPARCConfig(byzantine_fraction=0.2, arc_clip_factor=2.0)
    assert cfg.resolved_target_quantile == pytest.approx(0.6)
    cfg_override = DPARCConfig(byzantine_fraction=0.2, target_quantile=0.75)
    assert cfg_override.resolved_target_quantile == pytest.approx(0.75)

    with pytest.raises(ValueError, match="max_clip_norm"):
        DPARCConfig(mode="trimmed_quantile", max_clip_norm=None)
    with pytest.raises(ValueError, match="byzantine_fraction"):
        DPARCConfig(byzantine_fraction=0.5)
    with pytest.raises(ValueError, match="trim_outlier_fraction"):
        DPARCConfig(trim_outlier_fraction=0.5)
    with pytest.raises(ValueError, match="num_quantile_bins"):
        DPARCConfig(num_quantile_bins=1)


def test_dparc_causal_indicator_mode_and_censoring():
    cfg = DPARCConfig(
        mode="indicator",
        initial_clip_norm=1.0,
        default_quantile=0.8,
        clip_learning_rate=0.2,
        indicator_noise_multiplier=5.0,
        min_clip_norm=0.1,
        max_clip_norm=10.0,
        seed=11,
    )
    c1 = DPAdaptiveRobustClipper(cfg)
    c2 = DPAdaptiveRobustClipper(cfg)

    # prepare_round_clip_norm must be causal (independent of current-round norms)
    t1 = c1.prepare_round_clip_norm([0.01, 0.02], dp_active=True)
    t2 = c2.prepare_round_clip_norm([1e6, 1e8], dp_active=True)
    assert t1 == t2 == pytest.approx(1.0)

    nxt, stats = c1.step_from_norms([0.2, 0.5, 5.0], cohort_size=3, dp_active=True)
    assert stats["applied_clip_norm"] == pytest.approx(1.0)
    assert stats["next_clip_norm"] == pytest.approx(nxt)
    assert stats["raw_unclipped_fraction"] is None
    assert stats["noisy_unclipped_fraction"] is not None
    assert 0.1 <= nxt <= 10.0
    assert c1.round_count == 1

    # Empty cohort with explicit cohort_size advances causally
    nxt_empty, empty_stats = c1.step_from_norms([], cohort_size=3, dp_active=True)
    assert empty_stats["raw_unclipped_fraction"] is None
    assert 0.1 <= nxt_empty <= 10.0

    # Non-DP mode exposes raw_unclipped_fraction
    _, non_dp_stats = c2.step_from_norms([0.2, 0.5, 5.0], dp_active=False)
    assert non_dp_stats["raw_unclipped_fraction"] == pytest.approx(2.0 / 3.0)

    with pytest.raises(ValueError, match="indicator_noise_multiplier"):
        DPAdaptiveRobustClipper(DPARCConfig(mode="indicator", indicator_noise_multiplier=0.0)).prepare_round_clip_norm(
            [1.0], dp_active=True
        )


def test_dparc_trimmed_quantile_bounded_selection():
    # Non-DP exact trimmed quantile ignores extreme tail outliers and stays in bounds
    cfg_exact = DPARCConfig(
        mode="trimmed_quantile",
        initial_clip_norm=1.0,
        target_quantile=0.5,
        min_clip_norm=0.1,
        max_clip_norm=5.0,
        quantile_epsilon=0.0,
        trim_outlier_fraction=0.2,
    )
    exact = DPAdaptiveRobustClipper(cfg_exact)
    norms = [0.01, 0.02, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1e9, 1e10]
    selected_exact = exact.prepare_round_clip_norm(norms, dp_active=False)
    assert 0.1 <= selected_exact <= 5.0
    assert selected_exact == pytest.approx(1.5)

    # DP Exponential Mechanism stays bounded within [min_clip_norm, max_clip_norm] even under outliers
    cfg_dp = DPARCConfig(
        mode="trimmed_quantile",
        initial_clip_norm=1.0,
        target_quantile=0.7,
        min_clip_norm=0.05,
        max_clip_norm=4.0,
        quantile_epsilon=0.5,
        num_quantile_bins=64,
        trim_outlier_fraction=0.1,
        seed=7,
    )
    clipper_a = DPAdaptiveRobustClipper(cfg_dp)
    clipper_b = DPAdaptiveRobustClipper(cfg_dp)
    sampled_a = clipper_a.prepare_round_clip_norm([0.2, 0.4, 0.6, 0.8, 1e12], cohort_size=5, dp_active=True)
    sampled_b = clipper_b.prepare_round_clip_norm([0.2, 0.4, 0.6, 0.8, 1e12], cohort_size=5, dp_active=True)
    assert sampled_a == sampled_b
    assert 0.05 <= sampled_a <= 4.0

    with pytest.raises(ValueError, match="quantile_epsilon"):
        DPAdaptiveRobustClipper(cfg_exact).prepare_round_clip_norm(norms, dp_active=True)


def test_dparc_joint_noise_multiplier_and_round_rdp():
    ind = DPAdaptiveRobustClipper(DPARCConfig(mode="indicator", indicator_noise_multiplier=6.0))
    z_agg = 1.5
    z_eff = ind.joint_noise_multiplier(z_agg)
    expected_z = 1.0 / math.sqrt(1.0 / (1.5 ** 2) + 1.0 / (6.0 ** 2))
    assert z_eff == pytest.approx(expected_z)
    assert ind.round_rdp(z_agg, sample_rate=0.2) == pytest.approx(
        compute_rdp(0.2, expected_z, 1, DEFAULT_ORDERS)
    )
    assert all(math.isinf(v) for v in ind.round_rdp(0.0, sample_rate=1.0))

    eps_q = 0.2
    tq = DPAdaptiveRobustClipper(DPARCConfig(mode="trimmed_quantile", quantile_epsilon=eps_q, max_clip_norm=10.0))
    assert tq.joint_noise_multiplier(z_agg) == pytest.approx(z_agg)

    orders = [2.0, 4.0, 8.0]
    rdp_q1 = tq.round_rdp(z_agg, sample_rate=1.0, orders=orders)
    base_q1 = compute_rdp(1.0, z_agg, 1, orders)
    rho_q1 = 0.125 * eps_q * eps_q
    assert rdp_q1 == pytest.approx([b + rho_q1 * a for b, a in zip(base_q1, orders)])

    q = 0.1
    rdp_sub = tq.round_rdp(z_agg, sample_rate=q, orders=orders)
    base_sub = compute_rdp(q, z_agg, 1, orders)
    eps_amp = math.log1p(q * math.expm1(eps_q))
    rho_sub = 0.5 * eps_amp * eps_amp
    assert rdp_sub == pytest.approx([b + rho_sub * a for b, a in zip(base_sub, orders)])


# ======================================================================================
# 3. M3 sensitivity.py
# ======================================================================================
def test_sensitivity_registry_dp_brem_and_trimmed_mean_add_remove():
    assert GLOBAL_SENSITIVITY_REGISTRY.is_registered("dp_brem", "replace_one")
    assert GLOBAL_SENSITIVITY_REGISTRY.is_registered("dp_brem", "add_remove")
    assert not GLOBAL_SENSITIVITY_REGISTRY.is_registered("trimmed_mean", "add_remove")

    c_rep = GLOBAL_SENSITIVITY_REGISTRY.get_claim("dp_brem", "replace_one")
    assert c_rep.compute(num_clients=10, clip_norm=1.0, tau=0.4, iterations=2) == pytest.approx(
        2 * 2.0 * 0.4 / 10.0
    )
    c_ar = GLOBAL_SENSITIVITY_REGISTRY.get_claim("dp_brem", "add_remove")
    assert c_ar.compute(num_clients=20, clip_norm=1.0, tau=1.5, anchor_norm=0.3) == pytest.approx(
        min(1.5, 1.0 + 0.3) / 20.0
    )

    with pytest.raises(ValueError, match="not registered"):
        GLOBAL_SENSITIVITY_REGISTRY.get_claim("trimmed_mean", "add_remove")


def test_dp_brem_momentum_bound_and_validators():
    assert dp_brem_momentum_bound(2.0, momentum_beta=0.5, window_steps=3, normalized_ema=True) == pytest.approx(
        (1.0 - 0.5 ** 3) * 2.0
    )
    assert dp_brem_momentum_bound(2.0, momentum_beta=0.5, window_steps=3, normalized_ema=False) == pytest.approx(
        2.0 * (1.0 + 0.5 + 0.25)
    )
    assert dp_brem_momentum_bound(2.0, momentum_beta=1.0, window_steps=4, normalized_ema=False) == pytest.approx(8.0)
    assert dp_brem_momentum_bound(2.0, momentum_beta=0.5, window_steps=4, normalized_ema=False, momentum_clip_norm=1.5) == pytest.approx(1.5)

    req_rep = dp_brem_replace_one_sensitivity(10, 1.0, tau=0.5, iterations=2)
    assert validate_dp_brem_sensitivity(req_rep, "replace_one", 10, 1.0, tau=0.5, iterations=2) == pytest.approx(req_rep)
    with pytest.raises(ValueError, match="below required bound"):
        validate_dp_brem_sensitivity(req_rep * 0.9, "replace_one", 10, 1.0, tau=0.5, iterations=2)

    req_ar = dp_brem_add_remove_sensitivity(20, 1.0, tau=1.5, anchor_norm=0.4)
    assert validate_dp_brem_sensitivity(req_ar, "add_remove", 20, 1.0, tau=1.5, anchor_norm=0.4) == pytest.approx(req_ar)
    with pytest.raises(ValueError, match="iterations=1"):
        dp_brem_add_remove_sensitivity(20, 1.0, tau=0.5, iterations=2)
    with pytest.raises(ValueError, match="provenance"):
        dp_brem_replace_one_sensitivity(10, 1.0, anchor_provenance="private_state")


def test_dp_brem_and_trimmed_mean_falsification_witnesses():
    n, dim, clip_c, tau = 16, 12, 1.5, 0.4
    anchor = torch.zeros(dim)
    anchor[0] = 0.5

    # Sound DP-BREM K=2 replace-one around fixed anchor
    def agg_brem_k2(x: torch.Tensor) -> torch.Tensor:
        return dp_brem_centered_clip(x, anchor=anchor, tau=tau, iterations=2, clip_norm=clip_c)

    sound_k2 = dp_brem_replace_one_sensitivity(n, clip_c, tau=tau, iterations=2)
    res_sound_rep = find_sensitivity_witness(agg_brem_k2, sound_k2, n, dim, clip_c, adjacency="replace_one")
    assert not res_sound_rep.falsified
    assert res_sound_rep.breach_factor <= 1.0001

    # Defective claim omitting K=2 factor must be falsified (~2x breach)
    flawed_k1 = dp_brem_replace_one_sensitivity(n, clip_c, tau=tau, iterations=1)
    res_flawed_rep = find_sensitivity_witness(agg_brem_k2, flawed_k1, n, dim, clip_c, adjacency="replace_one")
    assert res_flawed_rep.falsified
    assert res_flawed_rep.breach_factor >= 1.9

    # Sound DP-BREM add-remove with fixed denominator D and ||anchor|| = 0.5
    d_denom = 20.0
    tau_big = 2.5

    def agg_brem_ar(x: torch.Tensor) -> torch.Tensor:
        clipped = clip_tensor_rows(x, max_norm=clip_c)
        diffs = clipped - anchor
        norms = torch.linalg.vector_norm(diffs, dim=1, keepdim=True).clamp_min(1e-12)
        cclipped = diffs * torch.clamp(tau_big / norms, max=1.0)
        return anchor + cclipped.sum(dim=0) / d_denom

    sound_ar = dp_brem_add_remove_sensitivity(int(d_denom), clip_c, tau=tau_big, anchor_norm=0.5)
    res_sound_ar = find_sensitivity_witness(agg_brem_ar, sound_ar, n, dim, clip_c, adjacency="add_remove")
    assert not res_sound_ar.falsified
    assert res_sound_ar.breach_factor <= 1.0001

    # Defective add-remove claim forgetting anchor_norm=0.5 is falsified
    flawed_ar = dp_brem_add_remove_sensitivity(int(d_denom), clip_c, tau=tau_big, anchor_norm=0.0)
    res_flawed_ar = find_sensitivity_witness(agg_brem_ar, flawed_ar, n, dim, clip_c, adjacency="add_remove")
    assert res_flawed_ar.falsified
    assert res_flawed_ar.breach_factor >= 1.3


# ======================================================================================
# 4. M3 bandmf.py
# ======================================================================================
@pytest.mark.parametrize("kind,momentum", [("prefix_sum", 0.0), ("ema", 0.9), ("sgd_momentum", 0.85)])
@pytest.mark.parametrize("bandwidth", [1, 2, 4, 8])
def test_bandmf_toeplitz_factorization_accuracy(kind, momentum, bandwidth):
    t = 16
    w = build_workload_matrix(t, kind=kind, momentum=momentum)
    fact = factorize_banded_toeplitz(w, bandwidth=bandwidth, optimize=True, max_iters=60)
    assert fact.reconstruction_error() < 1e-10
    assert fact.max_col_norm == pytest.approx(1.0)
    # Encoder B must be lower-triangular, b-banded, and Toeplitz
    b_mat = fact.encoder
    assert np.allclose(np.triu(b_mat, k=1), 0.0)
    for r in range(t):
        for c in range(t):
            if r - c >= bandwidth:
                assert b_mat[r, c] == 0.0
    for d_off in range(min(t, bandwidth)):
        diag = np.diag(b_mat, k=-d_off)
        assert np.allclose(diag, diag[0])


def test_bandmf_optimization_beats_identity_and_sensitivity_separation():
    w = build_workload_matrix(24, kind="prefix_sum")
    fact_id = factorize_banded_toeplitz(w, bandwidth=1)
    fact_opt = factorize_banded_toeplitz(w, bandwidth=6, optimize=True, max_iters=80)
    assert fact_opt.rmse_factor < fact_id.rmse_factor
    assert fact_opt.sensitivity(0.5, participations=4, min_separation=6) == pytest.approx(0.5 * 2.0)
    assert fact_opt.sensitivity(0.5, participations=4, min_separation=None) >= 0.5 * 2.0


def test_bandmf_correlator_o_b_streaming_and_finite_noise():
    t, b = 20, 4
    w = build_workload_matrix(t, kind="prefix_sum")
    fact = factorize_banded_toeplitz(w, bandwidth=b, optimize=True)
    corr = BandMFNoiseCorrelator.from_factorization(fact)

    xi_rows, z_rows = [], []
    for step in range(t):
        g1 = torch.Generator().manual_seed(500 + step)
        g2 = torch.Generator().manual_seed(500 + step)
        xi_t = corr.step_tensor((16,), base_std=1.25, generator=g1)
        z_t = sample_gaussian_noise((16,), 1.25 * corr.sensitivity_factor(), generator=g2)
        assert torch.isfinite(xi_t).all()
        assert len(corr._history) <= b - 1
        xi_rows.append(xi_t)
        z_rows.append(z_t)

    assert corr.round_count == t
    xi_mat = torch.stack(xi_rows, dim=0).numpy()
    z_mat = torch.stack(z_rows, dim=0).numpy()
    assert np.max(np.abs(np.dot(fact.encoder, xi_mat) - z_mat)) < 1e-5

    corr.reset()
    assert corr.round_count == 0 and len(corr._history) == 0
    zero_out = corr.step_tensor((4,), base_std=0.0)
    assert torch.equal(zero_out, torch.zeros(4))
    corr.reset()
    csprng_out = corr.step_tensor((64,), base_std=1.0, csprng=True, high_precision=True)
    assert torch.isfinite(csprng_out).all() and float(csprng_out.std()) > 0.0


def test_blt_passivity_and_o_b_streaming():
    # Positive-real passivity check rejects sum(w / (1 + lam)) >= 1
    with pytest.raises(ValueError, match="positive-real stability"):
        BLTMechanism(poles=[0.0], weights=[1.0])
    with pytest.raises(ValueError, match="positive-real stability"):
        BLTMechanism(poles=[0.5, 0.8], weights=[0.9, 0.9])
    with pytest.raises(ValueError, match="poles"):
        BLTMechanism(poles=[1.0], weights=[0.1])

    t, num_buf = 24, 3
    poles, weights = calibrate_blt_parameters(num_buffers=num_buf, steps=t, max_iters=30)
    assert sum(w / (1.0 + p) for p, w in zip(poles, weights)) < 1.0

    blt = BLTMechanism(poles, weights, normalize_infinite_horizon=True)
    w = build_workload_matrix(t, kind="prefix_sum")
    assert blt.factorization(w).reconstruction_error() < 1e-10

    xi_rows, z_rows = [], []
    for step in range(t):
        g1 = torch.Generator().manual_seed(900 + step)
        g2 = torch.Generator().manual_seed(900 + step)
        xi_t = blt.step_tensor((12,), base_std=1.5, generator=g1)
        z_t = sample_gaussian_noise((12,), 1.5 * blt.sensitivity_factor(), generator=g2)
        assert torch.isfinite(xi_t).all()
        assert blt._buffers is not None and len(blt._buffers) == num_buf
        xi_rows.append(xi_t)
        z_rows.append(z_t)

    b_mat = blt.encoder_matrix(t)
    assert np.max(np.abs(np.dot(b_mat, torch.stack(xi_rows).numpy()) - torch.stack(z_rows).numpy())) < 1e-5
    blt.reset()
    assert blt._buffers is None and blt.round_count == 0


# ======================================================================================
# 5. M3 pld_accountant.py + dp_accountant.py + gdp_accountant.py
# ======================================================================================
def test_pld_add_and_remove_fft_convolution_conservatism():
    sgm = SubsampledGaussianPLD(sample_rate=0.05, noise_multiplier=0.8)
    add_20 = sgm.add_pld().self_compose(20)
    rem_20 = sgm.remove_pld().self_compose(20)
    assert add_20.get_epsilon(1e-5) != pytest.approx(rem_20.get_epsilon(1e-5), rel=0.05)

    acct_up = PLDAccountant(pessimistic=True)
    acct_lo = PLDAccountant(pessimistic=False)
    for acct in (acct_up, acct_lo):
        acct.step(noise_multiplier=0.8, sample_rate=0.05, num_steps=20)
    assert acct_up.get_epsilon(1e-5) == pytest.approx(
        max(add_20.get_epsilon(1e-5), rem_20.get_epsilon(1e-5)), rel=1e-6
    )
    assert acct_up.get_epsilon(1e-5) >= acct_lo.get_epsilon(1e-5)
    assert acct_up.get_delta(2.5) >= acct_lo.get_delta(2.5)
    assert all(v >= 0.0 for v in acct_up.tail_truncation_mass.values())

    # Heterogeneous composition via FFT convolution is commutative
    a1 = PLDAccountant()
    a1.step(1.2, 0.05, 10)
    a1.step(2.0, 0.1, 5)
    a2 = PLDAccountant()
    a2.step(2.0, 0.1, 5)
    a2.step(1.2, 0.05, 10)
    assert a1.get_epsilon(1e-5) == pytest.approx(a2.get_epsilon(1e-5), abs=1e-6)


@pytest.mark.parametrize(
    "q,z,steps,delta",
    [
        (1.0, 1.5, 20, 1e-5),
        (1.0, 3.0, 50, 1e-6),
        (0.05, 1.2, 50, 1e-5),
        (0.01, 0.9, 100, 1e-6),
    ],
)
def test_cross_validation_across_pld_rdp_and_gdp(q, z, steps, delta):
    xv = cross_validate_accountants(q, z, steps, delta)
    xv_rdp = cross_validate_rdp_vs_pld(q, z, steps, delta)
    assert xv["pld_epsilon_lower"] <= xv["pld_epsilon_upper"] + 1e-9
    assert xv["pld_epsilon_upper"] <= xv["rdp_epsilon"] + 1e-9
    assert xv["rdp_conservatism_over_pld"] >= -1e-9
    assert xv_rdp["rdp_epsilon"] == pytest.approx(xv["rdp_epsilon"])

    if math.isclose(q, 1.0):
        xv_gdp = cross_validate_gdp_vs_pld(z, steps, delta)
        assert xv_gdp["gdp_epsilon"] == pytest.approx(gdp_epsilon(z, steps, delta))
        assert xv["pld_epsilon_lower"] - 1e-3 <= xv["gdp_epsilon"] <= xv["pld_epsilon_upper"] + 1e-3
        assert xv["gdp_epsilon"] <= xv["rdp_epsilon"] + 1e-9
        assert pld_delta(xv["gdp_epsilon"], 1.0, z, steps, pessimistic=True) >= gdp_delta(
            xv["gdp_epsilon"], math.sqrt(steps) / z
        ) - 1e-9
    else:
        assert xv["gdp_epsilon"] is None


def test_pld_calibrate_noise_multiplier_round_trip():
    z_pld = calibrate_noise_multiplier(target_epsilon=2.0, q=0.05, steps=50, delta=1e-5)
    eps_pld = pld_epsilon(q=0.05, noise_multiplier=z_pld, steps=50, delta=1e-5)
    assert eps_pld <= 2.0 + 1e-6
    assert z_pld <= required_noise_multiplier(2.0, 0.05, 50, 1e-5) + 1e-6


# ======================================================================================
# 6. M3 adaptive_filter.py
# ======================================================================================
@pytest.mark.parametrize("mode", ["rdp_martingale", "zcdp_martingale", "gdp_martingale"])
def test_martingale_privacy_filter_composition_and_exhaustion(mode):
    cfg = PrivacyFilterConfig(target_epsilon=3.0, target_delta=1e-5, mode=mode)
    flt = MartingalePrivacyFilter(cfg)
    spent_prev = 0.0
    for rnd in range(1, 20):
        charge = RoundPrivacyCharge(
            round_idx=rnd,
            noise_multiplier=3.0,
            sample_rate=0.5,
            quantile_epsilon=0.05,
            indicator_noise_multiplier=8.0,
        )
        ok, _ = flt.can_spend(charge)
        if not ok:
            with pytest.raises(PrivacyBudgetExhausted):
                flt.step(charge)
            break
        entry = flt.step(charge)
        assert entry.approved is True
        assert entry.cumulative_epsilon > spent_prev
        assert entry.cumulative_epsilon <= 3.0 + 1e-12
        spent_prev = entry.cumulative_epsilon

    assert flt.halted is True
    assert len(flt.refusals) == 1
    spent_after, _ = flt.get_privacy_spent()
    assert spent_after <= 3.0 + 1e-12

    # Subsequent charges (even trivial ones) fail closed permanently
    with pytest.raises(PrivacyBudgetExhausted):
        flt.step(RoundPrivacyCharge(round_idx=99, noise_multiplier=100.0, sample_rate=0.01))


def test_martingale_filter_early_stop_and_non_raising_mode():
    flt = MartingalePrivacyFilter(PrivacyFilterConfig(target_epsilon=5.0, target_delta=1e-5, fail_closed=False))
    e1 = flt.step(RoundPrivacyCharge(1, noise_multiplier=4.0, sample_rate=1.0))
    assert e1.approved is True
    flt.stop_early("converged")
    assert flt.halted is True and flt.stop_reason == "converged"
    e2 = flt.step(RoundPrivacyCharge(2, noise_multiplier=4.0, sample_rate=1.0))
    assert e2.approved is False and e2.halted is True


def test_adaptive_filter_dropout_rescaling():
    c_drop = RoundPrivacyCharge(
        round_idx=1,
        noise_multiplier=2.0,
        sample_rate=0.5,
        dropout_rate=0.2,
        expected_cohort=10,
        realized_cohort=6,
    )
    z_eff, q_eff = effective_dropout_params(c_drop, allow_dropout_rescaling=True)
    assert z_eff == pytest.approx(2.0 * (6.0 / 10.0))
    assert q_eff == pytest.approx(0.5 * 0.8)

    with pytest.raises(PrivacyBudgetExhausted):
        effective_dropout_params(c_drop, allow_dropout_rescaling=False)
    with pytest.raises(PrivacyBudgetExhausted):
        effective_dropout_params(
            RoundPrivacyCharge(1, 2.0, expected_cohort=10, realized_cohort=0),
            allow_dropout_rescaling=True,
        )

    # Fixed denominator prevents cohort dropout from shrinking effective noise multiplier
    z_fixed, _ = effective_dropout_params(
        RoundPrivacyCharge(1, 2.0, expected_cohort=10, realized_cohort=0, fixed_denominator=10.0),
        allow_dropout_rescaling=False,
    )
    assert z_fixed == pytest.approx(2.0)

    # Filter with rescaling=False fails closed on cohort dropout
    flt_strict = MartingalePrivacyFilter(
        PrivacyFilterConfig(target_epsilon=10.0, target_delta=1e-5, allow_dropout_rescaling=False)
    )
    with pytest.raises(PrivacyBudgetExhausted):
        flt_strict.step(c_drop)


# ======================================================================================
# 7. M3 adaptive_clipping.py
# ======================================================================================
def test_adaptive_clipping_strict_dp_default_and_accountant_composition():
    ac_dp = DPAdaptiveClipping(initial_clip_norm=1.0, noise_multiplier=0.5, seed=3)
    assert ac_dp.strict_dp is True
    ac_dp.step([0.4, 2.5], cohort_size=2)
    assert ac_dp.last_stats["raw_unclipped_fraction"] is None
    assert ac_dp.last_stats["noisy_unclipped_fraction"] is not None
    assert ac_dp.last_stats["indicator_noise_std"] == pytest.approx(0.5)

    ac_dp.step_with_empty_cohort(cohort_size=4)
    assert ac_dp.last_stats["raw_unclipped_fraction"] is None

    ac_nodp = DPAdaptiveClipping(initial_clip_norm=1.0, noise_multiplier=0.0, seed=3)
    assert ac_nodp.strict_dp is False
    ac_nodp.step([0.4, 2.5])
    assert ac_nodp.last_stats["raw_unclipped_fraction"] == pytest.approx(0.5)

    ac_explicit = DPAdaptiveClipping(initial_clip_norm=1.0, noise_multiplier=0.5, strict_dp=False, seed=3)
    ac_explicit.step([0.4, 2.5])
    assert ac_explicit.last_stats["raw_unclipped_fraction"] == pytest.approx(0.5)

    # joint_noise_multiplier and accountant composition
    assert joint_noise_multiplier(1.5, 6.0) == pytest.approx(1.0 / math.sqrt(1.0 / 2.25 + 1.0 / 36.0))
    rdp_acct = ac_dp.compose_into_accountant(RDPAccountant(), sample_rate=0.5, steps=3)
    assert rdp_acct.get_privacy_spent(1e-5)[0] > 0.0
    pld_acct = ac_dp.compose_into_accountant(PLDAccountant(), sample_rate=0.5, steps=3)
    assert pld_acct.steps == 3
    flt_acct = ac_dp.compose_into_accountant(
        MartingalePrivacyFilter(PrivacyFilterConfig(target_epsilon=50.0, target_delta=1e-5)),
        sample_rate=0.5,
        steps=2,
    )
    assert flt_acct.rounds_completed == 2


# ======================================================================================
# 8. M3 dp_mechanism.py
# ======================================================================================
def test_sample_gaussian_noise_csprng_and_high_precision_box_muller():
    torch.manual_seed(42)
    n1 = sample_gaussian_noise((100_000,), std=1.75, csprng=True, high_precision=True)
    torch.manual_seed(42)
    n2 = sample_gaussian_noise((100_000,), std=1.75, csprng=True, high_precision=True)
    assert n1.shape == (100_000,) and n1.dtype == torch.float32
    assert torch.isfinite(n1).all() and torch.isfinite(n2).all()
    assert not torch.equal(n1, n2)
    assert abs(float(n1.mean())) < 0.03
    assert float(n1.std(unbiased=True)) == pytest.approx(1.75, rel=0.03)

    # Odd element count and 0-dim scalar shape
    odd = sample_gaussian_noise((333,), std=2.0, csprng=True, high_precision=True, dtype=torch.float64)
    scalar = sample_gaussian_noise((), std=2.0, csprng=True, high_precision=True)
    assert odd.shape == (333,) and odd.dtype == torch.float64 and torch.isfinite(odd).all()
    assert scalar.shape == () and torch.isfinite(scalar).all()

    # Deterministic generator + float64 Box-Muller path
    hp1 = sample_gaussian_noise(
        (50_000,), std=1.25, generator=torch.Generator().manual_seed(9), csprng=False, high_precision=True
    )
    hp2 = sample_gaussian_noise(
        (50_000,), std=1.25, generator=torch.Generator().manual_seed(9), csprng=False, high_precision=True
    )
    assert torch.equal(hp1, hp2)
    assert torch.isfinite(hp1).all()
    assert float(hp1.std(unbiased=True)) == pytest.approx(1.25, rel=0.03)

    assert torch.equal(sample_gaussian_noise((4,), std=0.0, csprng=True, high_precision=True), torch.zeros(4))
    with pytest.raises(ValueError):
        sample_gaussian_noise((4,), std=-1.0, csprng=True, high_precision=True)

    # End-to-end dp_aggregate using csprng + high_precision
    glob = OrderedDict(w=torch.zeros(50_000))
    updates = [("c0", OrderedDict(w=torch.zeros(50_000)), 1), ("c1", OrderedDict(w=torch.zeros(50_000)), 1)]
    agg = dp_aggregate(
        updates, glob, ["w"], clip_norm=1.0, noise_multiplier=1.5,
        adjacency="replace_one", csprng_noise=True, high_precision_noise=True,
    )
    assert torch.isfinite(agg["w"]).all()
    assert float(agg["w"].std(unbiased=True)) == pytest.approx(2.0 * 1.5 * 1.0 / 2.0, rel=0.03)


# ======================================================================================
# 9. M3 audit.py
# ======================================================================================
def test_boundary_witness_generator_targets_k_plus_1_order_statistic():
    bw = BoundaryWitnessGenerator(num_clients=10, dim=64, clip_norm=1.0, trim_ratio=0.2, seed=0)
    assert bw.k == 2 and bw.kept == 6
    assert bw.sensitivity_mismatch_factor == pytest.approx(10.0 / 6.0)

    c_pos, c_neg, u = bw.generate_neighbour_pair(multi_axis=True, adjacency="replace_one")
    assert c_pos.shape == (10, 64) and c_neg.shape == (10, 64)
    assert torch.all(torch.linalg.vector_norm(c_pos, dim=1) <= 1.0 + 1e-6)
    diff = trimmed_mean(c_pos, trim_ratio=0.2) - trimmed_mean(c_neg, trim_ratio=0.2)
    assert float(torch.linalg.vector_norm(diff)) == pytest.approx(bw.true_sensitivity("replace_one"), rel=1e-5)

    # Check add_remove neighbour pair and to_client_updates packaging
    c_ar_pos, c_ar_base, _ = bw.generate_neighbour_pair(adjacency="add_remove")
    assert c_ar_pos.shape == (10, 64) and c_ar_base.shape == (9, 64)
    glob = OrderedDict(w=torch.zeros(64))
    packed = bw.to_client_updates(c_pos, glob)
    assert len(packed) == 10 and packed[0][0] == "witness_0"
    pwr = bw.power_analysis(noise_multiplier=1.5, steps=1, num_samples=200)
    assert pwr["mismatch_factor"] == pytest.approx(10.0 / 6.0) and pwr["power"] > 0.9


def test_one_run_fdp_audit_catches_1_67x_breach_without_saturating():
    bw = BoundaryWitnessGenerator(num_clients=10, dim=64, clip_norm=1.0, trim_ratio=0.2, seed=0)
    c_pos, c_neg, u = bw.generate_neighbour_pair(adjacency="replace_one")
    z = 1.5
    delta = 1e-6
    mu_claimed = 1.0 / z
    eps_claimed = gdp_epsilon_for_mu(mu_claimed, delta)

    # Noise calibrated to NOMINAL sensitivity 2C/N = 0.2 instead of true 2C/(N-2k) = 1/3 (1.67x breach)
    sigma_nominal = z * (2.0 * 1.0 / 10.0)
    mean_pos = trimmed_mean(c_pos, trim_ratio=0.2).numpy()
    mean_neg = trimmed_mean(c_neg, trim_ratio=0.2).numpy()

    rng = np.random.default_rng(42)
    m = 2000
    s_pos = float(mean_pos @ u.numpy()) + rng.normal(0.0, sigma_nominal, size=m)
    s_neg = float(mean_neg @ u.numpy()) + rng.normal(0.0, sigma_nominal, size=m)

    res = one_run_fdp_audit(s_pos, s_neg, delta=delta, confidence=0.95)
    assert math.isfinite(res.mu_lower_bound) and math.isfinite(res.epsilon_lower_bound)
    assert res.mu_lower_bound > mu_claimed
    assert res.epsilon_lower_bound > eps_claimed
    assert res.epsilon_lower_bound <= res.epsilon_from_mu + 1e-9
    # Does not saturate even at small delta=1e-6
    assert res.epsilon_lower_bound < 15.0

    # Honest calibrated pair (1.0x sensitivity) must not exceed claimed mu at 95% DKW lower bound
    s_honest = (float(mean_neg @ u.numpy()) + 2.0 * 1.0 / 10.0) + rng.normal(0.0, sigma_nominal, size=m)
    res_honest = one_run_fdp_audit(s_honest, s_neg, delta=delta, confidence=0.95)
    assert res_honest.mu_lower_bound <= mu_claimed + 1e-6


def test_gradient_inversion_diagnostic():
    diag = GradientInversionDiagnostic(data_range=1.0, success_cosine_threshold=0.8)
    target = OrderedDict(w=torch.tensor([1.0, -2.0, 0.5]), b=torch.tensor([0.25]))
    exact = diag.score(target, target)
    assert exact["mse"] == 0.0
    assert exact["cosine_similarity"] == pytest.approx(1.0)
    assert math.isinf(exact["psnr"]) and math.isinf(exact["snr_db"])
    assert exact["attack_success"] == 1.0

    flipped = OrderedDict(w=-target["w"], b=-target["b"])
    miss = diag.score(target, flipped)
    assert miss["cosine_similarity"] == pytest.approx(-1.0)
    assert miss["attack_success"] == 0.0
    assert math.isfinite(miss["psnr"]) and miss["l2_error"] > 0.0

    # Analytic single-sample linear gradient inversion x = dL/dW[j] / (dL/db[j])
    x_true = np.array([0.4, -1.2, 0.75, 2.0], dtype=np.float64)
    w_mat = np.array([[1.0, -0.5, 0.2, 0.3], [0.1, 0.2, -0.4, 0.5]], dtype=np.float64)
    b_vec = np.array([0.1, -0.2], dtype=np.float64)
    grad_b = w_mat @ x_true + b_vec
    grad_w = np.outer(grad_b, x_true)
    recovered = diag.invert_linear_bias_ratio(grad_w, grad_b)
    assert np.allclose(recovered, x_true, atol=1e-12)

    zero_rec = diag.invert_linear_bias_ratio(grad_w, np.zeros_like(grad_b))
    assert np.allclose(zero_rec, np.zeros_like(x_true))
