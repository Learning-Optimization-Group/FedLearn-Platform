"""Comprehensive unit and integration tests for M6 cryptography, curvature sketches,
and secure aggregation protocols.

Covers:
1. ``verifiable_decomfl``: Pedersen commitment homomorphism, NIST P-256 scalar/vector
   range ZKPs, ``verify_verifiable_submission``, ``DeComFLClient.fit_verifiable``,
   ``ScalarDPAccountant``, ``scalar_trimmed_mean``, and ``scalar_coordinate_median``.
2. ``estimators/hiso.py``, ``hiso_strategy.py``, ``zeroth_order.py``: diagonal curvature
   sketch updates, finite scale bounds, central vs forward parity, and ``_perturbed_buf``
   reuse without reallocating parameter buffers across steps.
3. ``security/lightsecagg.py`` Slice 3 & ``lightsecagg_coded.py``: Pedersen VSS polynomial
   commitments, share verification, malicious share identification, X25519+AES-GCM
   share sealing/opening, and ``CodedSecAggBridge`` round-trip with dropouts.
4. ``security/willow_secagg.py``: 3-prime CRT-NTT KAHE + threshold committee one-shot
   aggregation with client/committee dropouts, exact sum recovery, and ``benchmark_willow``.
5. ``security/oblivious_tee.py``: ``oblivious_bitonic_sort``,
   ``oblivious_bitonic_trimmed_mean``, ``oblivious_bitonic_median``, and Ed25519
   ``AttestationQuote`` / ``AttestedTranscriptEnvelope`` sealing and tamper rejection.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import math
from typing import List, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fedlearn.client.decomfl_client import DeComFLClient
from fedlearn.estimators.hiso import DiagonalCurvatureSketch, HiSoConfig, HiSoEstimator
from fedlearn.estimators.hiso_strategy import HiSoStrategy
from fedlearn.estimators.params import trainable_state
from fedlearn.estimators.zeroth_order import ZerothOrderEstimator, normalize_estimator_method
from fedlearn.privacy.distributed_skellam import plan_distributed_skellam
from fedlearn.security.key_agreement import generate_keypair
from fedlearn.security.lightsecagg import (
    PRIME as LIGHTSECAGG_PRIME,
    VSSCommitments,
    VSSShare,
    VSSVerificationError,
    aggregate_vss_commitments,
    aggregate_vss_shares,
    identify_malicious_vss_shares,
    mask_values,
    open_vss_share,
    pedersen_vss_share,
    reconstruct_vss_secret,
    recover_vss_aggregate,
    seal_vss_share,
    verify_summed_vss_share,
    verify_vss_share,
)
from fedlearn.security.lightsecagg_coded import (
    CodedParams,
    CodedSecAggBridge,
    flatten_dense_update,
    open_coded_share,
    quantize_dense_vector,
    seal_coded_share,
    unflatten_dense_update,
)
from fedlearn.security.oblivious_tee import (
    AttestationVerificationError,
    AttestedTeeAggregator,
    EnclaveMeasurement,
    oblivious_bitonic_median,
    oblivious_bitonic_sort,
    oblivious_bitonic_trimmed_mean,
    verify_attested_envelope,
)
from fedlearn.security.verifiable_decomfl import (
    P256_G,
    P256_N,
    P256_P,
    ScalarDPAccountant,
    ScalarDPConfig,
    VerifiableScalarSubmission,
    aggregate_commitments,
    aggregate_decomfl_scalars,
    apply_scalar_central_dp,
    bytes_to_point,
    is_valid_point,
    pedersen_commit,
    point_to_bytes,
    prove_scalar_range,
    prove_scalar_vector_range,
    scalar_coordinate_median,
    scalar_trimmed_mean,
    verify_pedersen_opening,
    verify_scalar_range,
    verify_scalar_vector_range,
    verify_verifiable_submission,
)
from fedlearn.security.willow_secagg import (
    WillowAggregator,
    WillowClient,
    WillowCommittee,
    WillowConfig,
    _NegacyclicNTT,
    benchmark_willow,
    run_willow_round,
)
from fedlearn.server.decomfl_strategy import DeComFL


class _TinyClassifier(nn.Module):
    """Compact deterministic classifier for DeComFL/HiSo/ZO tests."""

    def __init__(self, in_dim: int = 4, hidden: int = 3, num_classes: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


def _make_classification_loader(
    n_samples: int = 8,
    in_dim: int = 4,
    num_classes: int = 2,
    seed: int = 17,
) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    inputs = torch.randn(n_samples, in_dim, generator=gen, dtype=torch.float32)
    targets = torch.arange(n_samples, dtype=torch.int64) % num_classes
    return DataLoader(TensorDataset(inputs, targets), batch_size=n_samples, shuffle=False)


def _flip_byte(data: bytes, index: int = 0) -> bytes:
    buf = bytearray(data)
    buf[index] ^= 0x01
    return bytes(buf)


def _make_measurement(enclave_type: str = "intel_tdx", *, debug_disabled: bool = True) -> EnclaveMeasurement:
    return EnclaveMeasurement(
        enclave_type=enclave_type,
        mr_enclave=b"\x11" * 32,
        mr_signer=b"\x22" * 32,
        product_id=7,
        isv_svn=3,
        debug_disabled=debug_disabled,
        tcb_status="up_to_date",
    )


# ======================================================================================
# 1. verifiable_decomfl & DeComFLClient.fit_verifiable & Scalar DP / Robust Aggregation
# ======================================================================================


def test_pedersen_point_codec_and_commit_aggregate_homomorphism():
    assert is_valid_point(P256_G)
    assert not is_valid_point(None)
    assert not is_valid_point((0, 0))
    assert not is_valid_point((P256_P, 0))

    raw_g = point_to_bytes(P256_G)
    assert len(raw_g) == 33
    assert bytes_to_point(raw_g) == P256_G

    with pytest.raises(ValueError):
        bytes_to_point(raw_g[:-1])
    with pytest.raises(ValueError):
        bytes_to_point(b"\x04" + raw_g[1:])

    bound = 100
    values = [25, -40, 17, 0]
    commits = []
    blindings = []
    for v in values:
        c_bytes, r = pedersen_commit(v, None, bound)
        assert verify_pedersen_opening(c_bytes, v, r, bound)
        assert not verify_pedersen_opening(c_bytes, v + 1, r, bound)
        assert not verify_pedersen_opening(c_bytes, v, (r + 1) % P256_N, bound)
        assert not verify_pedersen_opening(c_bytes, v, r, bound + 1)
        commits.append(c_bytes)
        blindings.append(r)

    agg_c = aggregate_commitments(commits)
    sum_v = sum(values)
    sum_r = sum(blindings) % P256_N
    # Sum of C_i = sum_i ((v_i + B)*G + r_i*H) = (sum_i v_i + n*B)*G + (sum_i r_i)*H
    assert verify_pedersen_opening(agg_c, sum_v, sum_r, len(values) * bound)
    assert verify_pedersen_opening(agg_c, sum_v + len(values) * bound, sum_r, 0)

    # Unshifted (bound=0) homomorphism
    c_a, r_a = pedersen_commit(19, 101, 0)
    c_b, r_b = pedersen_commit(23, 202, 0)
    assert verify_pedersen_opening(aggregate_commitments([c_a, c_b]), 42, 303, 0)

    with pytest.raises(ValueError):
        aggregate_commitments([])
    with pytest.raises(ValueError):
        pedersen_commit(0, 1, -1)
    with pytest.raises(ValueError):
        pedersen_commit(0, 0, 10)
    with pytest.raises(ValueError):
        pedersen_commit(0, P256_N, 10)


@pytest.mark.parametrize("bound", [0, 15, 500])
def test_prove_and_verify_scalar_range_valid_boundaries(bound: int):
    ctx = b"round=3|client=c7"
    candidates = [0] if bound == 0 else [-bound, -1, 0, 1, bound]
    for scalar in candidates:
        c_bytes, r, proof = prove_scalar_range(scalar, None, bound, context=ctx)
        assert r != 0
        assert verify_pedersen_opening(c_bytes, scalar, r, bound)
        assert verify_scalar_range(c_bytes, proof, bound, context=ctx)
        # Context binding and bound enforcement
        assert not verify_scalar_range(c_bytes, proof, bound, context=b"other-context")
        assert not verify_scalar_range(c_bytes, proof, bound + 1, context=ctx)


def test_prove_and_verify_scalar_range_rejects_invalid_and_tampered_inputs():
    bound = 64
    ctx = b"range-test"

    # Out-of-range scalars rejected at proving time
    with pytest.raises(ValueError, match="outside"):
        prove_scalar_range(bound + 1, None, bound, context=ctx)
    with pytest.raises(ValueError, match="outside"):
        prove_scalar_range(-bound - 1, None, bound, context=ctx)

    # Zero blinding (mod P256_N) rejected
    with pytest.raises(ValueError, match="non-zero"):
        prove_scalar_range(5, 0, bound, context=ctx)
    with pytest.raises(ValueError, match="non-zero"):
        prove_scalar_range(5, P256_N, bound, context=ctx)

    c_bytes, r, proof = prove_scalar_range(12, 12345, bound, context=ctx)
    assert verify_scalar_range(c_bytes, proof, bound, context=ctx)

    # Out-of-range commitment paired with a valid proof is rejected
    c_oob, _ = pedersen_commit(bound + 5, 12345, bound)
    assert not verify_scalar_range(c_oob, proof, bound, context=ctx)

    # Swapped blinding (same scalar, different blinding -> different commitment) rejected
    c_swapped, _ = pedersen_commit(12, 54321, bound)
    assert not verify_scalar_range(c_swapped, proof, bound, context=ctx)

    # Wrong-length proof fields rejected
    assert not verify_scalar_range(
        c_bytes, replace(proof, bits_1_commitments=proof.bits_1_commitments[:-1]), bound, context=ctx
    )
    assert not verify_scalar_range(
        c_bytes, replace(proof, e0_2=proof.e0_2 + (1,)), bound, context=ctx
    )
    assert not verify_scalar_range(
        c_bytes, replace(proof, bit_width=proof.bit_width + 1), bound, context=ctx
    )

    # Tampered proof challenge / response / out-of-field scalar rejected
    bad_e0 = ((proof.e0_1[0] + 1) % P256_N,) + proof.e0_1[1:]
    assert not verify_scalar_range(c_bytes, replace(proof, e0_1=bad_e0), bound, context=ctx)

    bad_z1 = ((proof.z1_2[0] + 1) % P256_N,) + proof.z1_2[1:]
    assert not verify_scalar_range(c_bytes, replace(proof, z1_2=bad_z1), bound, context=ctx)

    oob_z = (P256_N,) + proof.z0_1[1:]
    assert not verify_scalar_range(c_bytes, replace(proof, z0_1=oob_z), bound, context=ctx)

    # Swapping bit commitments between branches rejected
    assert not verify_scalar_range(
        c_bytes,
        replace(proof, bits_1_commitments=proof.bits_2_commitments, bits_2_commitments=proof.bits_1_commitments),
        bound,
        context=ctx,
    )


def test_scalar_vector_range_and_verifiable_submission_checks():
    bound = 500
    scale = 1000
    vals = [0.125, -0.4, 0.0, 0.5]
    prefix = b"round=2|client=alpha"

    bundle = prove_scalar_vector_range(vals, bound=bound, scale=scale, context_prefix=prefix)
    assert bundle.quantized == (125, -400, 0, 500)
    assert verify_scalar_vector_range(bundle.commitments, bundle.proofs, bound, context_prefix=prefix)
    assert not verify_scalar_vector_range(bundle.commitments, bundle.proofs, bound, context_prefix=b"wrong")
    assert not verify_scalar_vector_range(bundle.commitments[:-1], bundle.proofs, bound, context_prefix=prefix)
    assert not verify_scalar_vector_range([], [], bound, context_prefix=prefix)

    # Swapping proofs across indices must fail context index binding
    swapped_proofs = (bundle.proofs[1], bundle.proofs[0]) + bundle.proofs[2:]
    assert not verify_scalar_vector_range(bundle.commitments, swapped_proofs, bound, context_prefix=prefix)

    sub = VerifiableScalarSubmission(
        client_id="alpha",
        round_index=2,
        grad_scalars=[[0.125, -0.4], [0.0, 0.5]],
        num_examples=16,
        commitments=bundle.commitments,
        proofs=bundle.proofs,
        bound=bound,
        scale=scale,
        blindings=bundle.blindings,
    )
    assert verify_verifiable_submission(sub)
    assert verify_verifiable_submission(replace(sub, blindings=None))

    # Tampering detections
    assert not verify_verifiable_submission(replace(sub, grad_scalars=[[0.126, -0.4], [0.0, 0.5]]))
    assert not verify_verifiable_submission(replace(sub, blindings=None, grad_scalars=[[0.6, -0.4], [0.0, 0.5]]))
    swapped_blindings = (sub.blindings[1], sub.blindings[0]) + sub.blindings[2:]
    assert not verify_verifiable_submission(replace(sub, blindings=swapped_blindings))
    zero_blindings = (0,) + sub.blindings[1:]
    assert not verify_verifiable_submission(replace(sub, blindings=zero_blindings))
    assert not verify_verifiable_submission(replace(sub, blindings=sub.blindings[:-1]))
    assert not verify_verifiable_submission(replace(sub, client_id="beta"))
    assert not verify_verifiable_submission(replace(sub, round_index=99))
    assert not verify_verifiable_submission(replace(sub, grad_scalars=[[float("nan"), -0.4], [0.0, 0.5]]))
    assert not verify_verifiable_submission(replace(sub, commitments=sub.commitments[:-1]))
    assert not verify_verifiable_submission(replace(sub, grad_scalars=[]))


def test_decomfl_client_fit_verifiable_and_strategy_verification():
    model = _TinyClassifier(in_dim=4, hidden=3, num_classes=2)
    loader = _make_classification_loader(n_samples=8, in_dim=4, num_classes=2)
    client = DeComFLClient(model=model, train_loader=loader, smoothing_param=0.005, grad_estimate_method="central")
    x_before = client.x_current.clone()

    init_params = trainable_state(model)
    strategy = DeComFL(
        initial_parameters=init_params,
        min_fit_clients=1,
        clients_per_round=1,
        num_local_steps=2,
        num_perturbations=3,
        learning_rate=0.01,
        smoothing_param=0.005,
        seed=7,
        grad_estimate_method="central",
        zkp_bound=200,
        zkp_scale=100,
        require_zkp=True,
    )
    seeds = strategy.get_or_create_seeds(1)
    config = {"seeds": seeds, "learning_rate": 0.01, "smoothing_param": 0.005, "grad_estimate_method": "central"}

    grad_scalars, num_examples, submission = client.fit_verifiable(
        init_params,
        config,
        zkp_bound=200,
        zkp_scale=100,
        scalar_clip_norm=0.5,
        round_index=1,
        client_id="client-a",
    )

    assert num_examples == 8
    assert len(grad_scalars) == 2 and len(grad_scalars[0]) == 3
    assert torch.allclose(client.x_current, x_before, atol=1e-7)
    assert verify_verifiable_submission(submission)

    # Tight bound clamping path preserves ZKP validity
    clamped_scalars, _, clamped_sub = client.fit_verifiable(
        init_params,
        config,
        zkp_bound=2,
        zkp_scale=1000,
        round_index=1,
        client_id="client-b",
    )
    for row in clamped_scalars:
        for val in row:
            assert abs(val) <= 0.002 + 1e-12
    assert verify_verifiable_submission(clamped_sub)

    # Strategy verifies and rejects tampered submissions
    tampered_sub = replace(clamped_sub, round_index=999)
    updated = strategy.aggregate_fit_verifiable(1, [submission, tampered_sub])
    assert updated is not None
    assert strategy.last_round_stats["verified_zkp_clients"] == 1
    assert strategy.last_round_stats["rejected_zkp_clients"] == ["client-b"]

    strategy_fail = DeComFL(
        initial_parameters=init_params,
        min_fit_clients=1,
        num_local_steps=2,
        num_perturbations=3,
        learning_rate=0.01,
        smoothing_param=0.005,
        seed=7,
        zkp_bound=200,
        zkp_scale=100,
        require_zkp=True,
    )
    strategy_fail.get_or_create_seeds(1)
    assert strategy_fail.aggregate_fit_verifiable(1, [tampered_sub]) is None
    assert strategy_fail.last_round_failed


def test_scalar_dp_accountant_gdp_rdp_and_central_dp():
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=0.0, target_epsilon=1.0, delta=1e-5)
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=1.0, target_epsilon=1.0, delta=1.0)
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=1.0, target_epsilon=1.0, delta=1e-5, sample_rate=0.0)
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=1.0, target_epsilon=1.0, delta=1e-5, rounds=0)
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=1.0, target_epsilon=1.0, delta=1e-5, adjacency="bad")
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=1.0, target_epsilon=1.0, delta=1e-5, accountant="bad")
    with pytest.raises(ValueError):
        ScalarDPConfig(clip_norm=1.0, target_epsilon=1.0, delta=1e-5, noise_multiplier=-1.0)

    # Exact GDP / analytic mode (q=1.0)
    cfg_gdp = ScalarDPConfig(clip_norm=2.0, target_epsilon=1.5, delta=1e-5, rounds=4, sample_rate=1.0, accountant="gdp")
    acc_gdp = ScalarDPAccountant(cfg_gdp)
    assert acc_gdp.current_epsilon() == 0.0
    assert acc_gdp.step(0) == 0.0
    with pytest.raises(ValueError):
        acc_gdp.step(-1)

    eps_history = [acc_gdp.step(1) for _ in range(4)]
    assert all(eps_history[i] < eps_history[i + 1] for i in range(3))
    assert eps_history[-1] == pytest.approx(1.5, rel=1e-4)

    # Subsampled RDP mode (q < 1.0)
    cfg_rdp = ScalarDPConfig(clip_norm=2.0, target_epsilon=2.0, delta=1e-5, rounds=5, sample_rate=0.5, accountant="rdp")
    acc_rdp = ScalarDPAccountant(cfg_rdp)
    eps_rdp = [acc_rdp.step(1) for _ in range(5)]
    assert all(eps_rdp[i] < eps_rdp[i + 1] for i in range(4))
    assert eps_rdp[-1] <= 2.0 + 1e-6

    # apply_scalar_central_dp with seeded RNG and CSPRNG fallback (rng=None)
    client_mats = [
        [[10.0, 0.0], [0.0, 0.0]],
        [[1.0, 1.0], [1.0, -1.0]],
        [[-1.0, 1.0], [0.5, -0.5]],
        [[0.5, -0.5], [1.5, 0.5]],
    ]
    acc_run = ScalarDPAccountant(cfg_gdp)
    noisy_seeded, stats_seeded = apply_scalar_central_dp(
        client_mats, cfg_gdp, method="mean", rng=np.random.default_rng(123), accountant=acc_run
    )
    assert len(noisy_seeded) == 2 and len(noisy_seeded[0]) == 2
    assert stats_seeded["clipped_clients"] == 1.0
    assert acc_run.steps_taken == 1
    assert stats_seeded["epsilon_spent"] == pytest.approx(acc_run.current_epsilon())

    # CSPRNG Box-Muller branch (rng=None) + trimmed_mean / median sensitivity scaling
    noisy_csprng, stats_tm = apply_scalar_central_dp(
        client_mats, cfg_gdp, method="trimmed_mean", trim_ratio=0.25, rng=None
    )
    assert np.all(np.isfinite(np.asarray(noisy_csprng)))
    assert stats_tm["noise_std_mean"] > 0.0

    noisy_med, stats_med = apply_scalar_central_dp(client_mats, cfg_gdp, method="median", rng=np.random.default_rng(9))
    assert np.all(np.isfinite(np.asarray(noisy_med)))
    assert stats_med["noise_multiplier"] > 0.0

    # 1x1 CSPRNG Box-Muller single-element edge path and analytic_gaussian_sigma
    noisy_1x1, _ = apply_scalar_central_dp([[[0.5]], [[-0.5]], [[0.25]]], cfg_gdp, method="mean", rng=None)
    assert len(noisy_1x1) == 1 and len(noisy_1x1[0]) == 1 and math.isfinite(noisy_1x1[0][0])
    from fedlearn.security.verifiable_decomfl import analytic_gaussian_sigma
    assert analytic_gaussian_sigma(1.5, 1e-5, sensitivity=4.0, rounds=4) > 0.0


def test_scalar_coordinate_median_and_trimmed_mean_byzantine_robustness():
    clean = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[2.0, 4.0], [6.0, 8.0]],
            [[3.0, 6.0], [9.0, 12.0]],
            [[4.0, 8.0], [12.0, 16.0]],
        ],
        dtype=np.float64,
    )
    poisoned = np.concatenate([clean, np.full((1, 2, 2), 1e6, dtype=np.float64)], axis=0)

    # Coordinate median over clean vs poisoned (5 clients: middle sorted value is row 2 -> [3, 6; 9, 12])
    med_np = scalar_coordinate_median(poisoned)
    med_pt = scalar_coordinate_median(torch.from_numpy(poisoned))
    expected_med = np.array([[3.0, 6.0], [9.0, 12.0]])
    np.testing.assert_allclose(med_np, expected_med)
    np.testing.assert_allclose(med_pt, expected_med)

    # Even cohort median averages two middle elements
    np.testing.assert_allclose(scalar_coordinate_median(clean), np.array([[2.5, 5.0], [7.5, 10.0]]))

    # Trimmed mean drops 1 smallest and 1 largest (k = floor(0.2 * 5) = 1) -> mean of rows 1, 2, 3
    tm_np = scalar_trimmed_mean(poisoned, trim_ratio=0.2)
    tm_pt = scalar_trimmed_mean(torch.from_numpy(poisoned), trim_ratio=0.2)
    expected_tm = np.array([[3.0, 6.0], [9.0, 12.0]])
    np.testing.assert_allclose(tm_np, expected_tm)
    np.testing.assert_allclose(tm_pt, expected_tm)

    agg_tm, stats = aggregate_decomfl_scalars(
        poisoned.tolist(), method="trimmed_mean", trim_ratio=0.2, byzantine_fraction=0.2
    )
    np.testing.assert_allclose(np.asarray(agg_tm), expected_tm)
    assert stats["num_clients"] == 5.0

    # Validation checks
    with pytest.raises(ValueError):
        scalar_coordinate_median(np.empty((0, 2)))
    with pytest.raises(ValueError):
        scalar_trimmed_mean(clean, trim_ratio=-0.1)
    with pytest.raises(ValueError):
        scalar_trimmed_mean(clean, trim_ratio=0.5)
    with pytest.raises(ValueError):
        scalar_trimmed_mean(clean, trim_ratio=float("nan"))
    with pytest.raises(ValueError):
        scalar_trimmed_mean(np.empty((0, 2)), trim_ratio=0.1)
    with pytest.raises(ValueError):
        aggregate_decomfl_scalars(clean.tolist(), method="trimmed_mean", trim_ratio=0.1, byzantine_fraction=0.2)


# ======================================================================================
# 2. estimators/hiso.py, hiso_strategy.py, zeroth_order.py
# ======================================================================================


def test_hiso_diagonal_curvature_sketch_ema_and_finite_bounds():
    with pytest.raises(ValueError):
        HiSoConfig(scale_min=5.0, scale_max=1.0)
    with pytest.raises(ValueError):
        HiSoConfig(ema_beta=1.0)
    with pytest.raises(ValueError):
        HiSoConfig(sketch_mode="invalid")
    with pytest.raises(ValueError):
        HiSoConfig(smoothing_param=0.0)
    with pytest.raises(ValueError):
        HiSoConfig(damping=0.0)
    with pytest.raises(ValueError):
        HiSoConfig(power=0.0)
    with pytest.raises(ValueError):
        HiSoConfig(warmup_steps=-1)
    with pytest.raises(ValueError):
        DiagonalCurvatureSketch(dim=0)

    cfg = HiSoConfig(
        ema_beta=0.8,
        damping=1e-4,
        scale_min=0.2,
        scale_max=5.0,
        power=0.5,
        normalize_scale=True,
        warmup_steps=1,
    )
    sketch = DiagonalCurvatureSketch(dim=6, config=cfg)

    # Warmup step_count == 0 -> all ones
    assert torch.allclose(sketch.scale_vector(), torch.ones(6))

    z1 = torch.tensor([1.0, -2.0, 0.5, 0.0, 3.0, -1.5])
    z2 = torch.tensor([-0.5, 1.0, -1.5, 0.25, -1.0, 2.0])
    s0 = sketch.scale_vector()
    h0 = sketch.update_from_zo_scalars([2.0, -1.0], [z1, z2], scale=s0)

    expected_g = 0.5 * (2.0 * z1 - 1.0 * z2) / s0
    expected_h0 = expected_g * expected_g
    assert sketch.step_count == 1
    assert torch.allclose(h0, expected_h0, atol=1e-6)

    # Second update applies EMA beta * prev + (1 - beta) * instant_h
    s1 = sketch.scale_vector()
    assert torch.all(torch.isfinite(s1))
    assert torch.all((s1 >= cfg.scale_min) & (s1 <= cfg.scale_max))

    h1 = sketch.update_from_zo_scalars([0.5, 1.5], [z1, z2], scale=s1)
    expected_g1 = 0.5 * (0.5 * z1 + 1.5 * z2) / s1
    expected_h1 = 0.8 * expected_h0 + 0.2 * (expected_g1 * expected_g1)
    assert sketch.step_count == 2
    assert torch.allclose(h1, expected_h1, atol=1e-6)

    # Extreme curvature values remain strictly finite and within [scale_min, scale_max]
    for normalize in (True, False):
        extreme_cfg = HiSoConfig(scale_min=0.15, scale_max=4.0, normalize_scale=normalize, warmup_steps=0)
        ex_sketch = DiagonalCurvatureSketch(dim=4, config=extreme_cfg)
        extreme_z = torch.tensor([1e4, 0.0, 1e-6, -5e3])
        ex_sketch.update_from_zo_scalars([1e3], [extreme_z])
        ex_scale = ex_sketch.scale_vector()
        assert torch.all(torch.isfinite(ex_scale))
        assert torch.all(ex_scale >= extreme_cfg.scale_min - 1e-7)
        assert torch.all(ex_scale <= extreme_cfg.scale_max + 1e-7)

    # Second-order finite-difference curvature update and state_dict round-trip
    sketch.update_from_second_order(loss_plus=1.5, loss_minus=1.1, loss_base=1.0, perturbation=z1, mu=0.01)
    assert sketch.step_count == 3
    with pytest.raises(ValueError):
        sketch.update_from_second_order(1.0, 1.0, 1.0, z1, mu=0.0)

    state = sketch.state_dict()
    restored = DiagonalCurvatureSketch(dim=6, config=cfg)
    restored.load_state_dict(state)
    assert restored.step_count == sketch.step_count
    assert torch.allclose(restored.diag_hessian, sketch.diag_hessian)
    sketch.reset()
    assert sketch.step_count == 0 and torch.equal(sketch.diag_hessian, torch.zeros(6))


def test_hiso_strategy_and_client_rebuild_parity():
    model = _TinyClassifier(in_dim=4, hidden=3, num_classes=2)
    loader = _make_classification_loader(n_samples=8, in_dim=4, num_classes=2)
    init_params = trainable_state(model)

    hiso_cfg = HiSoConfig(
        smoothing_param=0.002,
        ema_beta=0.7,
        damping=1e-4,
        scale_min=0.25,
        scale_max=4.0,
        power=0.5,
        estimator_method="central",
        normalize_scale=True,
        warmup_steps=1,
    )
    strategy = HiSoStrategy(
        initial_parameters=init_params,
        min_fit_clients=2,
        clients_per_round=2,
        num_local_steps=2,
        num_perturbations=3,
        learning_rate=0.01,
        seed=123,
        hiso_config=hiso_cfg,
    )

    clients = [
        DeComFLClient(
            model=_TinyClassifier(in_dim=4, hidden=3, num_classes=2),
            train_loader=loader,
            smoothing_param=0.002,
            grad_estimate_method="central",
        )
        for _ in range(2)
    ]
    for c in clients:
        c.load_global_model(init_params, synced_through_round=0)

    # Fresh observer client that starts at x_0 and catches up via rebuild_model
    observer = DeComFLClient(
        model=_TinyClassifier(in_dim=4, hidden=3, num_classes=2),
        train_loader=loader,
        smoothing_param=0.002,
        grad_estimate_method="central",
    )
    observer.load_global_model(init_params, synced_through_round=0)
    # Register observer at round 1 so server retains rebuild history for rounds 1..3
    assert strategy.get_rebuild_history("observer", 1) == []

    hiso_round_cfg = strategy.client_hiso_config()
    assert hiso_round_cfg["hiso_enabled"] == "1"
    assert hiso_round_cfg["grad_estimate_method"] == "central"

    for rnd in range(1, 4):
        seeds = strategy.get_or_create_seeds(rnd)
        round_cfg = {
            **hiso_round_cfg,
            "seeds": seeds,
            "learning_rate": strategy.eta,
            "smoothing_param": strategy.mu,
        }
        results = []
        for idx, client in enumerate(clients):
            # Sync client to current server state/sketch via rebuild before local fit
            hist = strategy.get_rebuild_history(f"c{idx}", rnd)
            client.rebuild_model(hist, strategy.eta, config=hiso_round_cfg)
            grads, n_ex = client.fit(init_params, round_cfg)
            results.append((f"c{idx}", grads, n_ex))
        updated = strategy.aggregate_fit(rnd, results)
        assert updated is not None

        stats = strategy.last_scale_stats
        assert math.isfinite(stats["scale_mean"])
        assert hiso_cfg.scale_min - 1e-6 <= stats["scale_min"] <= stats["scale_max"] <= hiso_cfg.scale_max + 1e-6
        assert stats["sketch_steps"] == float(rnd * strategy.K)

    # Observer rebuilds all 3 rounds and must match server flat params & curvature sketch
    full_history = strategy.get_rebuild_history("observer", 4)
    assert len(full_history) == 3
    observer.rebuild_model(full_history, strategy.eta, config=hiso_round_cfg)
    assert observer.hiso_sketch is not None
    assert torch.allclose(observer.x_current, strategy.global_params_flat, atol=1e-5)
    assert torch.allclose(observer.hiso_sketch.diag_hessian, strategy.curvature_sketch.diag_hessian, atol=1e-5)
    assert torch.allclose(observer.hiso_sketch.scale_vector(), strategy.current_scale_vector(), atol=1e-5)


def test_zeroth_order_and_hiso_central_vs_forward_parity():
    assert normalize_estimator_method(None) == "forward"
    assert normalize_estimator_method("ESTIMATOR_FORWARD") == "forward"
    assert normalize_estimator_method("central_difference") == "central"
    with pytest.raises(ValueError):
        normalize_estimator_method("backward")

    model = _TinyClassifier(in_dim=4, hidden=3, num_classes=2)
    loader = _make_classification_loader(n_samples=6, in_dim=4, num_classes=2)
    inputs, targets = next(iter(loader))

    mu = 1e-3
    zo_fwd = ZerothOrderEstimator(smoothing_param=mu, method="forward")
    zo_ctr = ZerothOrderEstimator(smoothing_param=mu, method="central")
    flat_x = ZerothOrderEstimator._get_flat_params(model).clone()
    z = zo_fwd.generate_perturbation(seed=11, num_params=flat_x.numel())

    # Exact autograd directional derivative <grad_x L, z>
    ZerothOrderEstimator._set_flat_params(model, flat_x)
    model.zero_grad()
    loss_0 = nn.CrossEntropyLoss()(model(inputs), targets)
    loss_0.backward()
    grad_flat = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.requires_grad])
    exact_dir_deriv = float(torch.dot(grad_flat, z).item())

    base_loss = zo_fwd.compute_base_loss(model, flat_x, inputs, targets)
    g_fwd_uncached = zo_fwd.compute_gradient_scalar(model, flat_x, z, inputs, targets)
    g_fwd_cached = zo_fwd.compute_gradient_scalar(model, flat_x, z, inputs, targets, base_loss=base_loss)
    g_ctr = zo_ctr.compute_gradient_scalar(model, flat_x, z, inputs, targets)
    g_ctr_override = zo_fwd.compute_gradient_scalar(model, flat_x, z, inputs, targets, method="central")
    g_ctr_neg = zo_ctr.compute_gradient_scalar(model, flat_x, -z, inputs, targets)

    assert g_fwd_uncached == pytest.approx(g_fwd_cached, rel=1e-6, abs=1e-7)
    assert g_ctr == pytest.approx(g_ctr_override, rel=1e-7, abs=1e-7)
    # Central difference is strictly antisymmetric in z: g(-z) == -g(z)
    assert g_ctr == pytest.approx(-g_ctr_neg, rel=1e-5, abs=1e-5)
    # Both agree closely with the exact directional derivative, with central <= forward error
    assert abs(g_fwd_cached - exact_dir_deriv) < 5e-2
    assert abs(g_ctr - exact_dir_deriv) < 5e-3

    # HiSoEstimator central vs forward parity against manual scaled directional finite differences
    hiso_ctr = HiSoEstimator(num_params=flat_x.numel(), config=HiSoConfig(smoothing_param=mu, estimator_method="central"))
    hiso_fwd = HiSoEstimator(num_params=flat_x.numel(), config=HiSoConfig(smoothing_param=mu, estimator_method="forward"))
    # Warm up sketches identically so scale != 1
    hiso_ctr.sketch.update_from_zo_scalars([1.2, -0.8], [z, 0.5 * z])
    hiso_fwd.sketch.load_state_dict(hiso_ctr.sketch.state_dict())

    scalars_ctr, delta_ctr, scale_ctr = hiso_ctr.estimate_step(model, flat_x, [11, 22], inputs, targets, update_sketch=False)
    scalars_fwd, delta_fwd, scale_fwd = hiso_fwd.estimate_step(model, flat_x, [11, 22], inputs, targets, update_sketch=False)
    assert torch.allclose(scale_ctr, scale_fwd)
    assert len(scalars_ctr) == len(scalars_fwd) == 2
    assert torch.allclose(
        delta_ctr,
        0.5 * sum(g * hiso_ctr.generate_scaled_perturbation(s, flat_x.numel(), scale=scale_ctr)[1] for g, s in zip(scalars_ctr, [11, 22])),
        atol=1e-6,
    )
    for s_val, g_c, g_f in zip([11, 22], scalars_ctr, scalars_fwd):
        _, scaled_z = hiso_ctr.generate_scaled_perturbation(s_val, flat_x.numel(), scale=scale_ctr)
        raw_z = hiso_ctr.generate_perturbation(s_val, flat_x.numel())
        assert g_c == pytest.approx(hiso_ctr.compute_gradient_scalar(model, flat_x, raw_z, inputs, targets), rel=1e-6)
        assert g_c == pytest.approx(zo_ctr.compute_gradient_scalar(model, flat_x, scaled_z, inputs, targets), rel=1e-6)
        assert g_f == pytest.approx(zo_fwd.compute_gradient_scalar(model, flat_x, scaled_z, inputs, targets), rel=1e-6)

    # hessian_diag mode also computes finite-difference scalars cleanly
    hiso_hdiag = HiSoEstimator(
        num_params=flat_x.numel(),
        config=HiSoConfig(smoothing_param=mu, estimator_method="central", sketch_mode="hessian_diag"),
    )
    hd_scalars, hd_delta, _ = hiso_hdiag.estimate_step(model, flat_x, [11, 22], inputs, targets, update_sketch=True)
    assert len(hd_scalars) == 2 and torch.all(torch.isfinite(hd_delta))
    assert hiso_hdiag.sketch.step_count == 2


def test_perturbed_buf_reused_without_allocating_per_step(monkeypatch):
    import fedlearn.estimators.zeroth_order as zo_mod

    alloc_calls = 0
    real_empty_like = torch.empty_like

    def counting_empty_like(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        nonlocal alloc_calls
        alloc_calls += 1
        return real_empty_like(tensor, *args, **kwargs)

    monkeypatch.setattr(zo_mod.torch, "empty_like", counting_empty_like)

    model = _TinyClassifier(in_dim=4, hidden=3, num_classes=2)
    loader = _make_classification_loader(n_samples=6, in_dim=4, num_classes=2)
    inputs, targets = next(iter(loader))

    est = ZerothOrderEstimator(smoothing_param=1e-3, method="forward")
    flat_x = ZerothOrderEstimator._get_flat_params(model).clone()
    assert est._perturbed_buf is None

    z0 = est.generate_perturbation(1, flat_x.numel())
    est.compute_gradient_scalar(model, flat_x, z0, inputs, targets, method="forward")
    assert alloc_calls == 1
    first_buf = est._perturbed_buf
    assert first_buf is not None
    first_ptr = first_buf.data_ptr()

    # Subsequent forward and central calls reuse the exact same tensor & storage
    for step in range(1, 10):
        z = est.generate_perturbation(step, flat_x.numel())
        est.compute_gradient_scalar(model, flat_x, z, inputs, targets, method="forward" if step % 2 else "central")
        assert est._perturbed_buf is first_buf
        assert est._perturbed_buf.data_ptr() == first_ptr
    assert alloc_calls == 1

    # HiSoEstimator also allocates _perturbed_buf once across multi-perturbation steps
    alloc_calls = 0
    hiso = HiSoEstimator(num_params=flat_x.numel(), config=HiSoConfig(smoothing_param=1e-3, estimator_method="central"))
    for step in range(4):
        hiso.estimate_step(model, flat_x, [10 + step, 20 + step, 30 + step], inputs, targets)
        if step == 0:
            hiso_buf = hiso._perturbed_buf
            hiso_ptr = hiso_buf.data_ptr()
        else:
            assert hiso._perturbed_buf is hiso_buf
            assert hiso._perturbed_buf.data_ptr() == hiso_ptr
    assert alloc_calls == 1

    # Shape/dtype change triggers exactly one fresh allocation, then reuses again
    alloc_calls = 0
    flat_f64 = flat_x.to(torch.float64)
    buf_f64_a = est._get_perturbed_buffer(flat_f64)
    buf_f64_b = est._get_perturbed_buffer(flat_f64)
    assert alloc_calls == 1
    assert buf_f64_a is buf_f64_b
    assert buf_f64_a.dtype == torch.float64


# ======================================================================================
# 3. security/lightsecagg.py Slice 3 & lightsecagg_coded.py
# ======================================================================================


def test_lightsecagg_vss_commitments_verify_and_malicious_detection():
    # Test both 3-lane packed (< 2**32) and 1-lane unpacked (>= 2**32) paths
    secret_packed = torch.tensor([11, 22, 33, 44, 55, 66, 77], dtype=torch.int64)
    shares, comms = pedersen_vss_share(secret_packed, num_shares=5, threshold=3, seed=42)
    assert comms.threshold == 3
    assert comms.lanes_per_slot == 3
    assert comms.num_elements == 7
    assert len(comms.commitments) == 3

    # Serialization round-trip
    comms_rt = VSSCommitments.from_bytes(comms.to_bytes())
    assert comms_rt == comms
    sh_rt = VSSShare.from_bytes(shares[1].to_bytes())
    assert sh_rt == shares[1]
    with pytest.raises(ValueError):
        VSSCommitments.from_bytes(b"short")
    with pytest.raises(ValueError):
        VSSShare.from_bytes(b"short")

    for h_idx, sh in shares.items():
        assert verify_vss_share(sh, comms, holder_index=h_idx)
    assert not verify_vss_share(shares[1], comms, holder_index=2)
    assert not verify_vss_share(
        replace(shares[1], blinding=(shares[1].blinding + 1) % P256_N), comms
    )
    assert not verify_vss_share(
        replace(shares[2], values=((shares[2].values[0] + 1) % P256_N,) + shares[2].values[1:]), comms
    )

    # Identify malicious shares across poisoned holders
    forged_shares = dict(shares)
    forged_shares[2] = replace(shares[2], values=((shares[2].values[0] + 99) % P256_N,) + shares[2].values[1:])
    forged_shares[5] = replace(shares[5], blinding=(shares[5].blinding + 7) % P256_N)
    valid, rejected = identify_malicious_vss_shares(forged_shares, comms)
    assert rejected == [2, 5]
    assert sorted(valid.keys()) == [1, 3, 4]

    recovered = reconstruct_vss_secret(valid, threshold=3, commitments=comms)
    assert torch.equal(recovered, secret_packed)

    with pytest.raises(VSSVerificationError):
        reconstruct_vss_secret(forged_shares, threshold=3, commitments=comms)

    # CSPRNG (seed=None) VSS sharing and aggregate mismatch checks
    cs_shares, cs_comms = pedersen_vss_share(secret_packed, num_shares=4, threshold=2, seed=None)
    assert torch.equal(reconstruct_vss_secret({1: cs_shares[1], 4: cs_shares[4]}, threshold=2, commitments=cs_comms), secret_packed)
    with pytest.raises(ValueError):
        aggregate_vss_shares([shares[1], shares[2]])
    with pytest.raises(ValueError):
        aggregate_vss_commitments([comms, cs_comms])

    # Unpacked 1-lane mode (>= 2**32 coordinate)
    large_prime = P256_N
    large_secret = torch.tensor([(1 << 35) + 123, 987654321], dtype=torch.int64)
    l_shares, l_comms = pedersen_vss_share(large_secret, num_shares=4, threshold=2, seed=9)
    assert l_comms.lanes_per_slot == 1
    assert torch.equal(reconstruct_vss_secret(l_shares, threshold=2, commitments=l_comms, prime=large_prime), large_secret)


def test_lightsecagg_vss_encrypted_transport_and_dropout_recovery():
    n_clients = 5
    threshold = 3
    round_num = 4
    round_seed = 777
    values = {
        1: [1.5, -0.25, 3.0, 0.75],
        2: [-0.5, 2.25, 1.0, -1.75],
        3: [0.25, 0.5, -2.0, 4.0],
        4: [10.0, 10.0, 10.0, 10.0],  # will drop out
        5: [-1.25, 0.5, 2.0, -1.0],
    }
    survivors = [1, 2, 3, 5]

    keypairs = {i: generate_keypair() for i in range(1, n_clients + 1)}
    masks = {}
    all_shares = {}
    dealer_comms = {}
    masked_vals = {}

    for i in range(1, n_clients + 1):
        mask = torch.randint(0, LIGHTSECAGG_PRIME, (4,), dtype=torch.int64)
        masks[i] = mask
        masked_vals[i] = mask_values(values[i], mask)
        sh_map, comms = pedersen_vss_share(mask, num_shares=n_clients, threshold=threshold, seed=round_seed + i)
        all_shares[i] = sh_map
        dealer_comms[i] = comms

    # Seal/open shares over X25519 + AES-GCM between dealers and holders
    delivered_to_holder = {h: [] for h in range(1, n_clients + 1)}
    for sender in survivors:
        s_priv, s_pub = keypairs[sender]
        for holder in range(1, n_clients + 1):
            r_priv, r_pub = keypairs[holder]
            ct = seal_vss_share(
                sender_private_key=s_priv,
                recipient_public_key=r_pub,
                share=all_shares[sender][holder],
                round_num=round_num,
                sender_partition=sender,
                recipient_partition=holder,
            )
            opened = open_vss_share(
                recipient_private_key=r_priv,
                sender_public_key=s_pub,
                ciphertext=ct,
                round_num=round_num,
                sender_partition=sender,
                recipient_partition=holder,
                commitments=dealer_comms[sender],
                expected_holder_index=holder,
            )
            assert opened == all_shares[sender][holder]
            delivered_to_holder[holder].append(opened)

    # AEAD & VSS negative checks on sealed share
    s1_priv, s1_pub = keypairs[1]
    r2_priv, r2_pub = keypairs[2]
    r3_priv, _ = keypairs[3]
    ct_12 = seal_vss_share(s1_priv, r2_pub, all_shares[1][2], round_num, 1, 2)
    with pytest.raises(InvalidTag):
        open_vss_share(r3_priv, s1_pub, ct_12, round_num, 1, 2)
    with pytest.raises(InvalidTag):
        open_vss_share(r2_priv, s1_pub, _flip_byte(ct_12, -1), round_num, 1, 2)
    with pytest.raises(InvalidTag):
        open_vss_share(r2_priv, s1_pub, ct_12, round_num + 1, 1, 2)

    # Valid AEAD wrapping a forged share must be rejected by Pedersen VSS check
    bad_share = replace(all_shares[1][2], blinding=(all_shares[1][2].blinding + 1) % P256_N)
    ct_bad = seal_vss_share(s1_priv, r2_pub, bad_share, round_num, 1, 2)
    with pytest.raises(VSSVerificationError):
        open_vss_share(
            r2_priv, s1_pub, ct_bad, round_num, 1, 2, commitments=dealer_comms[1], expected_holder_index=2
        )

    # Holders sum surviving shares and verify against aggregated commitments
    surv_comms = [dealer_comms[s] for s in survivors]
    summed = {h: aggregate_vss_shares(delivered_to_holder[h], holder_index=h) for h in (1, 3, 5)}
    for h, sh in summed.items():
        assert verify_summed_vss_share(sh, surv_comms)
    assert not verify_summed_vss_share(
        replace(summed[1], blinding=(summed[1].blinding + 1) % P256_N), surv_comms
    )

    recovered = recover_vss_aggregate(
        masked_values=[masked_vals[s] for s in survivors],
        summed_shares=summed,
        dealer_commitments=surv_comms,
        threshold=threshold,
    )
    expected_sum = torch.tensor([sum(values[s][j] for s in survivors) for j in range(4)], dtype=torch.float32)
    assert torch.allclose(recovered, expected_sum, atol=1e-5)

    # Tampered summed share raises VSSVerificationError during aggregate recovery
    corrupted_summed = dict(summed)
    corrupted_summed[3] = replace(summed[3], values=((summed[3].values[0] + 5) % P256_N,) + summed[3].values[1:])
    with pytest.raises(VSSVerificationError):
        recover_vss_aggregate(
            masked_values=[masked_vals[s] for s in survivors],
            summed_shares=corrupted_summed,
            dealer_commitments=surv_comms,
            threshold=threshold,
        )


def test_coded_secagg_bridge_dense_roundtrip_dropout_and_skellam():
    # Dense flatten/unflatten & quantize/dequantize round-trips
    template = OrderedDict([
        ("layer1.weight", torch.tensor([[0.25, -0.5, 0.75], [-1.0, 0.125, 0.0]], dtype=torch.float32)),
        ("layer1.bias", torch.tensor([0.5, -0.25], dtype=torch.float32)),
    ])
    flat, tmpl = flatten_dense_update(template)
    assert flat.shape == (8,) and tmpl is not None
    restored = unflatten_dense_update(flat, template=tmpl)
    for k in template:
        assert torch.allclose(restored[k], template[k], atol=1e-6)

    with pytest.raises(ValueError):
        quantize_dense_vector(torch.tensor([1.0, float("nan")]))

    # CodedSecAggBridge fixed-point state_dict round-trip + dropout recovery (N=6, T=2, U=4)
    prime = 2 ** 31 - 1
    params = CodedParams(num_users=6, privacy=2, target=4, prime=prime)
    bridge = CodedSecAggBridge(params, scale=1_000_000)
    rng = np.random.default_rng(2025)

    client_updates: List[OrderedDict[str, torch.Tensor]] = []
    for i in range(params.num_users):
        upd = OrderedDict([
            ("layer1.weight", torch.full((2, 3), 0.1 * (i + 1) - 0.3, dtype=torch.float32)),
            ("layer1.bias", torch.tensor([0.05 * i, -0.02 * (i + 1)], dtype=torch.float32)),
        ])
        client_updates.append(upd)

    uploads = []
    shares_per_client = []
    meta0 = None
    for upd in client_updates:
        masked, shares, _mask, meta = bridge.prepare_client_upload(upd, rng=rng)
        uploads.append(masked)
        shares_per_client.append(shares)
        meta0 = meta

    length = int(meta0["length"])
    # Simulate 2 dropouts (clients 1 and 4 drop out after share distribution -> 4 survivors == U)
    survivors = [0, 2, 3, 5]
    surv_holders = [0, 2, 4, 5]
    summed_shares = {
        h: np.mod(np.sum(np.stack([shares_per_client[c][h] for c in survivors]), axis=0), prime)
        for h in surv_holders
    }
    recovered_sum = bridge.recover_sum(
        [uploads[c] for c in survivors],
        summed_shares,
        length=length,
        average=False,
        template=meta0["template"],
    )
    recovered_avg = bridge.recover_sum(
        [uploads[c] for c in survivors],
        summed_shares,
        length=length,
        average=True,
        template=meta0["template"],
    )
    for k in template:
        expected_k = sum(client_updates[c][k] for c in survivors)
        assert torch.allclose(recovered_sum[k], expected_k, atol=1e-5)
        assert torch.allclose(recovered_avg[k], expected_k / len(survivors), atol=1e-5)

    # Fewer than U=4 summed shares raises ValueError
    with pytest.raises(ValueError, match="U=4"):
        bridge.recover_sum(
            [uploads[c] for c in survivors],
            {h: summed_shares[h] for h in surv_holders[:3]},
            length=length,
        )

    # Coded share X25519 + AES-GCM seal / open
    s_priv, s_pub = generate_keypair()
    r_priv, r_pub = generate_keypair()
    ct = seal_coded_share(s_priv, r_pub, shares_per_client[0][1], round_num=5, sender_partition=0, recipient_partition=1)
    opened = open_coded_share(r_priv, s_pub, ct, round_num=5, sender_partition=0, recipient_partition=1)
    assert np.array_equal(opened, shares_per_client[0][1])
    with pytest.raises(InvalidTag):
        open_coded_share(r_priv, s_pub, ct, round_num=5, sender_partition=0, recipient_partition=2)

    # Skellam mode round-trip with dropouts
    plan = plan_distributed_skellam(
        target_epsilon=4.0, delta=1e-5, rounds=1, clip_norm=1.0, d=6, clients=6, bits=24
    )
    sk_params = CodedParams(num_users=6, privacy=2, target=4, prime=plan.prime)
    sk_bridge = CodedSecAggBridge(sk_params, skellam_plan=plan)
    sk_vecs = [np.linspace(-0.2, 0.2, 6) * (0.5 + 0.1 * i) for i in range(6)]
    sk_uploads, sk_shares = [], []
    for vec in sk_vecs:
        mv, sh, _, sk_meta = sk_bridge.prepare_client_upload(vec, round_seed=11, rng=rng)
        sk_uploads.append(mv)
        sk_shares.append(sh)
    sk_summed = {
        h: np.mod(np.sum(np.stack([sk_shares[c][h] for c in survivors]), axis=0), plan.prime)
        for h in surv_holders
    }
    sk_rec = sk_bridge.recover_sum(
        [sk_uploads[c] for c in survivors],
        sk_summed,
        length=int(sk_meta["length"]),
        round_seed=11,
    )
    assert sk_rec.shape == (6,) and torch.all(torch.isfinite(sk_rec))
    expected_sk = sum(sk_vecs[c] for c in survivors)
    assert float(torch.max(torch.abs(sk_rec - torch.from_numpy(expected_sk).to(torch.float32)))) < 5.0 * plan.sum_noise_std + 0.1

    with pytest.raises(ValueError, match="must match"):
        CodedSecAggBridge(CodedParams(6, 2, 4, prime=65521), skellam_plan=plan)


# ======================================================================================
# 4. security/willow_secagg.py
# ======================================================================================


def test_willow_crt_ntt_and_one_shot_dropout_recovery():
    with pytest.raises(ValueError):
        WillowConfig(num_clients=0)
    with pytest.raises(ValueError):
        WillowConfig(committee_size=5, threshold=6)
    with pytest.raises(ValueError):
        WillowConfig(committee_size=13, threshold=3)
    with pytest.raises(ValueError):
        WillowConfig(ring_dim=24)

    # Negacyclic NTT correctness: X^N == -1 mod (X^N + 1)
    q = 998244353
    ntt = _NegacyclicNTT(ring_dim=16, prime=q)
    a = np.arange(1, 17, dtype=np.int64)
    assert np.array_equal(ntt.inverse(ntt.forward(a)), a)
    x_n_minus_1 = np.zeros(16, dtype=np.int64)
    x_n_minus_1[15] = 1
    x_1 = np.zeros(16, dtype=np.int64)
    x_1[1] = 1
    prod = ntt.mul_ntt_left(ntt.forward(x_n_minus_1), x_1)
    expected_neg = np.zeros(16, dtype=np.int64)
    expected_neg[0] = q - 1
    assert np.array_equal(prod, expected_neg)

    # Multi-chunk one-shot round (vector_dim=40 > ring_dim=32) with client & committee dropouts
    cfg = WillowConfig(num_clients=6, committee_size=5, threshold=3, ring_dim=32, quant_scale=1000)
    rng = np.random.default_rng(101)
    committee = WillowCommittee(cfg, rng=rng)
    pub = committee.public_params

    # Multiples of 0.001 so quantized sum is exact
    client_vecs = {
        i: (np.arange(40, dtype=np.float64) * 0.001 * ((-1) ** i) + 0.01 * i)
        for i in range(6)
    }
    payloads = {i: WillowClient(i, pub).encrypt_submission(client_vecs[i], rng=rng) for i in range(6)}

    # Constant-size AHE ciphertexts independent of payload vector length
    small_payload = WillowClient(99, pub).encrypt_submission([0.5, -0.5], rng=rng)
    assert sum(arr.size for arr in small_payload.ahe_u) == sum(arr.size for arr in payloads[0].ahe_u)

    # Clients 1 and 4 drop out before server aggregation
    survivors = [0, 2, 3, 5]
    aggregator = WillowAggregator(pub)
    for cid in survivors:
        aggregator.add_submission(payloads[cid])
    assert aggregator.count == len(survivors)

    u_sum, v_sum = aggregator.aggregate_ahe_ciphertext()
    # Scattered 3-of-5 committee subset {2, 4, 5} performs threshold decryption
    partials = {m: committee.partial_decrypt(m, u_sum, rng=rng) for m in (2, 4, 5)}
    sum_secret = committee.combine_partial_decryptions(u_sum, v_sum, partials)
    recovered = aggregator.unmask_aggregate(sum_secret)

    expected_survivors_sum = np.sum(np.stack([client_vecs[cid] for cid in survivors]), axis=0)
    assert torch.allclose(recovered, torch.from_numpy(expected_survivors_sum).to(torch.float32), atol=1e-5)

    # Below-threshold committee shares rejected
    with pytest.raises(ValueError, match="threshold"):
        committee.combine_partial_decryptions(u_sum, v_sum, {2: partials[2], 4: partials[4]})
    with pytest.raises(ValueError, match="unknown committee member"):
        committee.partial_decrypt(99, u_sum)


def test_run_willow_round_and_benchmark_willow():
    # Exact sum check on quantized cohort and post-dropout cohort
    full_vectors = {
        "c0": [0.1234, -0.5678, 1.0000, -2.0000],
        "c1": [0.8766, 0.5678, -0.2500, 0.5000],
        "c2": [-0.5000, 1.2500, 0.7500, 1.5000],
        "c3": [9.0000, -9.0000, 9.0000, -9.0000],  # dropped in second check
    }
    recovered_full, stats_full = run_willow_round(
        full_vectors, committee_size=5, threshold=3, ring_dim=64, quant_scale=10_000, seed=55
    )
    expected_full = torch.tensor([9.5, -7.75, 10.5, -9.0], dtype=torch.float32)
    assert torch.allclose(recovered_full, expected_full, atol=1e-5)
    assert stats_full["num_clients"] == 4.0
    assert stats_full["client_payload_bytes"] > 0.0

    # Surviving subset after c3 drops out
    surv_vectors = {k: v for k, v in full_vectors.items() if k != "c3"}
    recovered_surv, stats_surv = run_willow_round(
        surv_vectors, committee_size=5, threshold=3, ring_dim=64, quant_scale=10_000, seed=56
    )
    expected_surv = torch.tensor([0.5, 1.25, 1.5, 0.0], dtype=torch.float32)
    assert torch.allclose(recovered_surv, expected_surv, atol=1e-5)
    assert stats_surv["num_clients"] == 3.0

    with pytest.raises(ValueError):
        run_willow_round({})

    # benchmark_willow helper
    bench = benchmark_willow(
        client_counts=(4, 10),
        vector_dim=8,
        committee_size=5,
        threshold=3,
        ring_dim=64,
        seed=42,
    )
    assert len(bench) == 2
    assert [int(entry["num_clients"]) for entry in bench] == [4, 10]
    for entry in bench:
        assert entry["vector_dim"] == 8.0
        assert entry["max_abs_error"] < 1e-3
        assert entry["client_payload_bytes"] > 0.0
        assert entry["committee_decrypt_ms"] >= 0.0


# ======================================================================================
# 5. security/oblivious_tee.py
# ======================================================================================


def test_oblivious_bitonic_sort_and_robust_aggregators():
    # Non-power-of-two and power-of-two shapes, negative, -0.0, duplicates, large magnitudes
    for n in (1, 2, 3, 5, 7, 8):
        rng = np.random.default_rng(100 + n)
        mat = rng.normal(0.0, 50.0, size=(n, 4)).astype(np.float32)
        if n >= 3:
            mat[0, 0] = -0.0
            mat[1, 0] = 0.0
            mat[2, 1] = mat[0, 1]
        sorted_pad, m = oblivious_bitonic_sort(mat)
        expected_m = 1 << (n - 1).bit_length()
        assert m == expected_m
        assert sorted_pad.shape == (m, 4)
        np.testing.assert_array_equal(sorted_pad[:n], np.sort(mat, axis=0))
        if m > n:
            np.testing.assert_array_equal(sorted_pad[n:], np.zeros((m - n, 4), dtype=np.float32))

    # 1-D tensor input
    vec = torch.tensor([3.5, -12.0, 0.0, 99.25, -0.5], dtype=torch.float32)
    sorted_1d, m_1d = oblivious_bitonic_sort(vec)
    assert m_1d == 8
    np.testing.assert_array_equal(sorted_1d[:5, 0], np.sort(vec.numpy()))

    # NaN / Inf / empty rejection
    with pytest.raises(ValueError, match="non-finite"):
        oblivious_bitonic_sort(np.array([[1.0, float("nan")], [2.0, 3.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        oblivious_bitonic_sort(np.array([[1.0, float("inf")], [2.0, 3.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        oblivious_bitonic_sort(np.empty((0, 2), dtype=np.float32))

    # Trimmed mean & median parity against numpy / scalar_trimmed_mean + Byzantine outliers
    clean = torch.tensor(
        [
            [1.0, -4.0, 2.0],
            [2.0, -2.0, 4.0],
            [3.0, 0.0, 6.0],
            [4.0, 2.0, 8.0],
            [1e6, -1e6, 1e6],  # Byzantine outlier
        ],
        dtype=torch.float32,
    )
    tm_out = oblivious_bitonic_trimmed_mean(clean, trim_ratio=0.2)
    assert torch.allclose(tm_out, torch.from_numpy(scalar_trimmed_mean(clean, 0.2)).to(torch.float32), atol=1e-5)
    assert torch.allclose(tm_out, torch.tensor([3.0, -2.0, 6.0], dtype=torch.float32), atol=1e-5)

    med_odd = oblivious_bitonic_median(clean)
    assert torch.allclose(med_odd, torch.tensor([3.0, -2.0, 6.0], dtype=torch.float32), atol=1e-5)

    even_mat = np.array([[1.0, 10.0], [3.0, 20.0], [7.0, 30.0], [11.0, 40.0]], dtype=np.float32)
    med_even = oblivious_bitonic_median(even_mat)
    assert torch.allclose(med_even, torch.tensor([5.0, 25.0], dtype=torch.float32), atol=1e-5)

    # OrderedDict state-dict preservation
    state_updates = [
        OrderedDict([
            ("w", torch.tensor([[val, val + 1.0]], dtype=torch.float32)),
            ("b", torch.tensor([val * 2.0], dtype=torch.float32)),
        ])
        for val in (1.0, 2.0, 3.0, 4.0, 1e5)
    ]
    sd_tm = oblivious_bitonic_trimmed_mean(state_updates, trim_ratio=0.2)
    sd_med = oblivious_bitonic_median(state_updates)
    assert isinstance(sd_tm, OrderedDict) and list(sd_tm.keys()) == ["w", "b"]
    assert torch.allclose(sd_tm["w"], torch.tensor([[3.0, 4.0]]))
    assert torch.allclose(sd_med["b"], torch.tensor([6.0]))

    with pytest.raises(ValueError):
        oblivious_bitonic_trimmed_mean(clean, trim_ratio=0.5)
    with pytest.raises(ValueError):
        oblivious_bitonic_trimmed_mean(clean[:2], trim_ratio=0.5)


def test_attested_tee_envelope_sealing_and_tamper_rejection():
    with pytest.raises(ValueError):
        EnclaveMeasurement(enclave_type="unknown_tee", mr_enclave=b"\x01" * 32, mr_signer=b"\x02" * 32)
    with pytest.raises(ValueError):
        EnclaveMeasurement(enclave_type="intel_tdx", mr_enclave=b"\x01" * 16, mr_signer=b"\x02" * 32)

    measurement = _make_measurement("intel_tdx", debug_disabled=True)
    root_priv = Ed25519PrivateKey.generate()
    root_pub = root_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    hmac_key = b"session-transcript-auth-key-32b!"
    nonce = b"\xab" * 32

    agg = AttestedTeeAggregator(measurement, hardware_root_private_key=root_priv, hardware_root_id="tdx-root-1")
    updates = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
            [4.0, 8.0, 12.0],
            [1000.0, -1000.0, 500.0],
        ],
        dtype=torch.float32,
    )
    res_tm, env = agg.execute_trimmed_mean(
        updates,
        trim_ratio=0.2,
        session_id="sess-m6",
        round_index=7,
        round_nonce=nonce,
        transcript_hmac_key=hmac_key,
    )
    assert env.padded_size == 8 and env.num_clients == 5 and env.dimension == 3
    assert verify_attested_envelope(
        env,
        expected_measurement=measurement,
        root_public_key=root_pub,
        transcript_hmac_key=hmac_key,
        expected_session_id="sess-m6",
        expected_round=7,
        expected_nonce=nonce,
        expected_output=res_tm,
    )

    # Median execution + HMAC-SHA256 quote auth scheme
    sev_measurement = _make_measurement("amd_sev_snp", debug_disabled=True)
    root_hmac_key = b"hw-root-hmac-secret-key-32-bytes"
    sev_agg = AttestedTeeAggregator(sev_measurement, hardware_root_hmac_key=root_hmac_key)
    res_med, env_med = sev_agg.execute_median(updates, session_id="sev-sess", round_index=2)
    assert verify_attested_envelope(
        env_med,
        expected_measurement=sev_measurement,
        root_hmac_key=root_hmac_key,
        expected_session_id="sev-sess",
        expected_round=2,
        expected_output=res_med,
    )

    # Comprehensive tamper-rejection matrix on Ed25519 quote & transcript envelope
    wrong_root_pub = Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    assert not verify_attested_envelope(env, root_public_key=wrong_root_pub, raise_on_error=False)
    with pytest.raises(AttestationVerificationError, match="Ed25519 quote signature"):
        verify_attested_envelope(env, root_public_key=wrong_root_pub)

    tampered_cases: List[Tuple[str, object]] = [
        ("quote_signature", replace(env, quote=replace(env.quote, quote_signature=_flip_byte(env.quote.quote_signature, 0)))),
        ("report_data", replace(env, quote=replace(env.quote, report_data=_flip_byte(env.quote.report_data, 0)))),
        ("measurement", replace(env, quote=replace(env.quote, measurement=replace(measurement, isv_svn=99)))),
        ("debug_enabled", replace(env, quote=replace(env.quote, measurement=replace(measurement, debug_disabled=False)))),
        ("enclave_type", replace(env, quote=replace(env.quote, enclave_type="bogus_tee"))),
        ("auth_scheme", replace(env, quote=replace(env.quote, auth_scheme="rsa_pss"))),
        ("transcript_signature", replace(env, transcript_signature=_flip_byte(env.transcript_signature, 0))),
        ("transcript_digest", replace(env, transcript_digest=_flip_byte(env.transcript_digest, 0))),
        ("output_digest", replace(env, output_digest=_flip_byte(env.output_digest, 0))),
        ("input_digest", replace(env, input_digest=_flip_byte(env.input_digest, 0))),
        ("session_id", replace(env, session_id="tampered-session")),
        ("round_index", replace(env, round_index=8)),
        ("round_nonce", replace(env, round_nonce=_flip_byte(env.round_nonce, 0))),
        ("enclave_public_key", replace(env, enclave_public_key=_flip_byte(env.enclave_public_key, 0))),
        ("transcript_hmac_tampered", replace(env, transcript_hmac=_flip_byte(env.transcript_hmac, 0))),
        ("transcript_hmac_missing", replace(env, transcript_hmac=None)),
    ]

    for label, bad_env in tampered_cases:
        assert not verify_attested_envelope(
            bad_env,  # type: ignore[arg-type]
            root_public_key=root_pub,
            transcript_hmac_key=hmac_key,
            raise_on_error=False,
        ), f"tamper case {label!r} should have returned False"
        with pytest.raises(AttestationVerificationError):
            verify_attested_envelope(
                bad_env,  # type: ignore[arg-type]
                root_public_key=root_pub,
                transcript_hmac_key=hmac_key,
                raise_on_error=True,
            )

    # Expected output / expected constraint mismatch checks
    with pytest.raises(AttestationVerificationError, match="output_digest"):
        verify_attested_envelope(env, root_public_key=root_pub, expected_output=res_tm + 1.0)
    with pytest.raises(AttestationVerificationError, match="round_nonce"):
        verify_attested_envelope(env, root_public_key=root_pub, expected_nonce=_flip_byte(nonce, 1))
    with pytest.raises(AttestationVerificationError, match="round_index"):
        verify_attested_envelope(env, root_public_key=root_pub, expected_round=99)
    with pytest.raises(AttestationVerificationError, match="session_id"):
        verify_attested_envelope(env, root_public_key=root_pub, expected_session_id="other")
