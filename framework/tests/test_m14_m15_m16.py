"""Tests for M14 compression, M15 split/topology, and M16 vertical FL modules."""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fedlearn.compression import (
    CompressedPayload,
    DPCompressedClient,
    EF21ClientState,
    EF21ServerState,
    PowerSGDCompressor,
    QSGDCompressor,
    RandKCompressor,
    Sign1BitCompressor,
    TopKCompressor,
    smoothed_normalize,
)
from fedlearn.privacy.dp_accountant import compute_rdp
from fedlearn.privacy.dp_mechanism import ADJACENCY_SENSITIVITY_FACTOR
from fedlearn.privacy.gdp_accountant import (
    gdp_epsilon,
    gdp_required_noise_multiplier,
)
from fedlearn.split import (
    LoRALinear,
    SplitFedClient,
    SplitFedCoordinator,
    SplitLoRAClient,
    SplitLoRAServer,
)
from fedlearn.topology import (
    DecorSporadicGossip,
    EdgeCombiner,
    HierarchicalReducer,
    PartialAggregate,
    algebraic_connectivity,
    decor_rdp_per_round,
    laplacian,
    metropolis_hastings_weights,
)
from fedlearn.vfl import (
    ECDHPSIParty,
    FedPassPassport,
    LinearSplitBottom,
    LogisticSplitTop,
    P256Point,
    VFLDefenseConfig,
    VerticalSplitTrainer,
    calibrate_dp_grad_noise,
    clip_and_noise,
    decode_point,
    dp_grad_epsilon,
    encode_point,
    hash_to_p256,
    label_leak_auc,
    marvell_perturb,
    maxnorm_perturb,
    rr_with_prior,
    run_ecdh_psi,
)
from fedlearn.vfl.ecdh_psi import P256_INFINITY, _ORDER, _P


_FRAMEWORK_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run_clean_python(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        _FRAMEWORK_SRC if not existing_pp else f"{_FRAMEWORK_SRC}{os.pathsep}{existing_pp}"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _sample_state_dict() -> OrderedDict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(17)
    return OrderedDict(
        [
            ("w", torch.randn((8, 6), generator=gen, dtype=torch.float32)),
            ("b", torch.randn((6,), generator=gen, dtype=torch.float32)),
        ]
    )


def _clone_odict(state: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().clone()) for k, v in state.items())


# ==============================================================================
# M14: Compression (TopK, RandK, QSGD, Sign1Bit, EF21, PowerSGD, DPCompressed)
# ==============================================================================


def test_m14_compression_lazy_imports():
    """Importing fedlearn.compression must not eagerly initialize torch, numpy, or scipy."""
    proc = _run_clean_python(
        "import sys; import fedlearn.compression; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    assert proc.returncode == 0, proc.stderr


def test_m14_topk_tensor_and_state_dict_roundtrip():
    """TopK keeps exact largest-magnitude entries, supports fp16_values, and validates inputs."""
    vec = torch.tensor([0.1, -5.0, 0.2, 3.5, -0.05, 1.2, -0.4, 2.1], dtype=torch.float32)
    comp = TopKCompressor(k_ratio=0.375)  # ceil(8 * 0.375) = 3
    payload = comp.compress(vec)
    assert payload.codec == "topk"
    assert payload.tensors["indices"].dtype == torch.int32
    assert payload.tensors["values"].numel() == 3

    recon = comp.decompress(payload)
    expected = torch.tensor([0.0, -5.0, 0.0, 3.5, 0.0, 0.0, 0.0, 2.1], dtype=torch.float32)
    assert torch.allclose(recon, expected, atol=1e-7)

    comp_fp16 = TopKCompressor(k_ratio=1.0, fp16_values=True)
    state = _sample_state_dict()
    p_state = comp_fp16.compress(state)
    assert p_state.tensors["values"].dtype == torch.float16
    recon_state = comp_fp16.decompress(p_state)
    assert isinstance(recon_state, OrderedDict)
    assert list(recon_state.keys()) == list(state.keys())
    for k in state:
        assert recon_state[k].dtype == torch.float32
        assert torch.allclose(recon_state[k], state[k], atol=5e-3, rtol=5e-3)

    empty_recon = comp.decompress(comp.compress(torch.empty(0, dtype=torch.float32)))
    assert empty_recon.numel() == 0

    for bad_ratio in (0.0, -0.2, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TopKCompressor(k_ratio=bad_ratio)
    with pytest.raises(ValueError):
        comp.compress({})
    with pytest.raises(ValueError):
        comp.compress(torch.tensor([1.0, float("nan")]))


def test_m14_randk_seed_sync_and_unbiasedness():
    """RandK sends values only, reproduces by seed, and is unbiased when scaled."""
    vec = torch.linspace(-2.0, 3.0, 12, dtype=torch.float32)
    comp = RandKCompressor(k_ratio=0.25, scale_unbiased=True)
    p1 = comp.compress(vec, seed=42)
    p2 = comp.compress(vec, seed=42)
    p3 = comp.compress(vec, seed=99)

    assert set(p1.tensors.keys()) == {"values"}
    assert "indices" not in p1.tensors
    assert torch.equal(p1.tensors["values"], p2.tensors["values"])
    assert not torch.equal(comp.decompress(p1), comp.decompress(p3))

    # Monte Carlo expectation over seeds equals vec (d / k scaling).
    acc = torch.zeros_like(vec, dtype=torch.float64)
    trials = 1200
    for s in range(trials):
        acc += comp.decompress(comp.compress(vec, seed=s)).double()
    mean_recon = (acc / trials).float()
    assert torch.allclose(mean_recon, vec, atol=0.25)

    # Unscaled variant preserves exact values on sampled support without d/k factor.
    unscaled = RandKCompressor(k_ratio=0.25, scale_unbiased=False)
    r_unscaled = unscaled.decompress(unscaled.compress(vec, seed=42))
    nz = r_unscaled != 0
    assert nz.sum().item() <= 3
    assert torch.allclose(r_unscaled[nz], vec[nz])

    # State dict roundtrip
    state = _sample_state_dict()
    sd_recon = comp.decompress(comp.compress(state, seed=11))
    assert list(sd_recon.keys()) == list(state.keys())
    for k in state:
        assert sd_recon[k].shape == state[k].shape

    with pytest.raises(ValueError):
        RandKCompressor(k_ratio=0.0)


def test_m14_qsgd_unbiased_variance_and_float64_norm_stability():
    """QSGD satisfies unbiasedness, Alistarh Lemma 3.1 variance, and float64 norm stability."""
    gen = torch.Generator(device="cpu").manual_seed(123)
    x = torch.randn(16, generator=gen, dtype=torch.float32) * 1.5
    s = 4
    qsgd = QSGDCompressor(num_levels=s)

    # Exact coordinate-level variance from Lemma 3.1:
    # Var[Q(x)] = (||x||_2^2 / s^2) * sum_i p_i * (1 - p_i)
    x64 = x.double()
    norm_x = float(torch.linalg.vector_norm(x64).item())
    scaled = (s / norm_x) * x64.abs()
    p_frac = scaled - torch.floor(scaled)
    exact_var = float(((norm_x ** 2) / (s ** 2)) * torch.sum(p_frac * (1.0 - p_frac)).item())
    alistarh_bound = min(x.numel() / (s ** 2), math.sqrt(x.numel()) / s) * (norm_x ** 2)
    tight_bound = min(x.numel() / (4.0 * s ** 2), math.sqrt(x.numel()) / s) * (norm_x ** 2)

    trials = 2500
    sum_q = torch.zeros_like(x64)
    sum_sq_err = 0.0
    for seed in range(trials):
        q = qsgd.decompress(qsgd.compress(x, seed=seed)).double()
        sum_q += q
        diff = q - x64
        sum_sq_err += float(torch.sum(diff * diff).item())

    emp_mean = sum_q / trials
    emp_var = sum_sq_err / trials
    assert torch.allclose(emp_mean.float(), x, atol=0.12)
    assert emp_var == pytest.approx(exact_var, rel=0.12)
    assert emp_var <= tight_bound * 1.05
    assert emp_var <= alistarh_bound

    # Float64 norm stability: float32 squaring overflows at 1e20 and underflows at 1e-22,
    # whereas sqrt(sum(x^2)) in float64 stays finite and accurate.
    qsgd_hi = QSGDCompressor(num_levels=15)
    for val, expected_norm in ((1e20, 16.0 * 1e20), (1e-22, 16.0 * 1e-22)):
        extreme = torch.full((256,), val, dtype=torch.float32)
        payload = qsgd_hi.compress(extreme, seed=7)
        recon = qsgd_hi.decompress(payload)
        assert torch.isfinite(payload.tensors["norm"]).all()
        assert torch.isfinite(recon).all()
        assert payload.tensors["norm"].item() == pytest.approx(expected_norm, rel=1e-5)
        assert recon.double().mean().item() == pytest.approx(val, rel=0.05)

    # Zero vector and state-dict handling
    zero_recon = qsgd.decompress(qsgd.compress(torch.zeros(11, dtype=torch.float32), seed=1))
    assert torch.equal(zero_recon, torch.zeros(11, dtype=torch.float32))
    state = _sample_state_dict()
    sd_recon = qsgd.decompress(qsgd.compress(state, seed=5))
    assert list(sd_recon.keys()) == list(state.keys())

    for bad_levels in (0, -1, 256, 4.5):
        with pytest.raises(ValueError):
            QSGDCompressor(num_levels=bad_levels)  # type: ignore[arg-type]


def test_m14_sign1bit_and_codec_mismatch_matrix():
    """Sign1Bit reproduces sign(x)*||x||_1/d and every compressor rejects mismatched codecs."""
    x = torch.tensor([2.0, -4.0, 0.0, 1.0, -3.0, 6.0, -2.0, 1.0, -1.0, 2.0], dtype=torch.float32)
    s1 = Sign1BitCompressor()
    p_s1 = s1.compress(x)
    assert p_s1.tensors["packed_signs"].numel() == 2  # ceil(10 / 8)
    recon = s1.decompress(p_s1)
    scale = x.abs().mean().item()
    expected = torch.where(x >= 0, 1.0, -1.0) * scale
    assert torch.allclose(recon, expected, atol=1e-6)

    state = _sample_state_dict()
    sd_recon = s1.decompress(s1.compress(state))
    assert list(sd_recon.keys()) == list(state.keys())

    compressors = [
        TopKCompressor(k_ratio=0.5),
        RandKCompressor(k_ratio=0.5),
        QSGDCompressor(num_levels=7),
        Sign1BitCompressor(),
        PowerSGDCompressor(rank=2, min_matrix_dim=2),
    ]
    mat = torch.randn(6, 6, dtype=torch.float32)
    payloads = [c.compress(mat, seed=3) for c in compressors]
    for i, c in enumerate(compressors):
        for j, p in enumerate(payloads):
            if i != j:
                with pytest.raises(ValueError, match="Expected codec"):
                    c.decompress(p)


def test_m14_ef21_guards_before_mutation_and_pp_innovation_decay():
    """EF21 guards shapes/keys before state mutation and decays innovation under EF21-PP."""
    # Client guards (tensor mode)
    client = EF21ClientState(TopKCompressor(k_ratio=0.5), momentum_eta=0.5)
    u0 = torch.tensor([1.0, -2.0, 3.0, -4.0], dtype=torch.float32)
    p0 = client.step(u0)
    g_snap = client.g.clone()
    v_snap = client.v.clone()

    for bad_u, exc_type in (
        (torch.tensor([1.0, 2.0]), ValueError),
        (OrderedDict([("a", torch.ones(4))]), TypeError),
        (torch.tensor([1.0, float("nan"), 0.0, 0.0]), ValueError),
    ):
        with pytest.raises(exc_type):
            client.step(bad_u)
        assert torch.equal(client.g, g_snap)
        assert torch.equal(client.v, v_snap)

    # Client guards (state-dict mode)
    sd_client = EF21ClientState(TopKCompressor(k_ratio=0.5))
    sd0 = _sample_state_dict()
    p_sd0 = sd_client.step(sd0)
    g_sd_snap = _clone_odict(sd_client.g)
    v_sd_snap = _clone_odict(sd_client.v)

    bad_key_sd = OrderedDict([("w", sd0["w"].clone()), ("extra", torch.zeros(2))])
    bad_shape_sd = OrderedDict([("w", torch.zeros(4, 6)), ("b", sd0["b"].clone())])
    bad_nan_sd = OrderedDict([("w", sd0["w"].clone()), ("b", torch.full((6,), float("inf")))])
    for bad_sd, exc_type in (
        (torch.ones(54), TypeError),
        (bad_key_sd, ValueError),
        (bad_shape_sd, ValueError),
        (bad_nan_sd, ValueError),
    ):
        with pytest.raises(exc_type):
            sd_client.step(bad_sd)
        for k in g_sd_snap:
            assert torch.equal(sd_client.g[k], g_sd_snap[k])
            assert torch.equal(sd_client.v[k], v_sd_snap[k])

    # Server guards before state mutation (including batch with 1st valid + 2nd invalid payload)
    srv = EF21ServerState(num_clients=2, compressor=TopKCompressor(k_ratio=0.5))
    params_t = torch.zeros(4, dtype=torch.float32)
    srv.step(params_t, [p0], lr=0.1)
    srv_g_snap = srv.g.clone()

    bad_payload_shape = TopKCompressor(k_ratio=0.5).compress(torch.ones(6))
    bad_payload_dict = TopKCompressor(k_ratio=0.5).compress(OrderedDict([("x", torch.ones(4))]))
    for call_kwargs, exc_type in (
        ({"params": torch.zeros(6), "payloads": [p0]}, ValueError),
        ({"params": OrderedDict([("a", torch.zeros(4))]), "payloads": [p0]}, TypeError),
        ({"params": params_t, "payloads": [p0], "lr": float("nan")}, ValueError),
        ({"params": params_t, "payloads": [p0, bad_payload_shape]}, ValueError),
        ({"params": params_t, "payloads": [p0, bad_payload_dict]}, TypeError),
    ):
        with pytest.raises(exc_type):
            srv.step(**call_kwargs)
        assert torch.equal(srv.g, srv_g_snap)

    # Server guards in state-dict mode (missing/extra key or shape mismatch in 2nd payload)
    srv_sd = EF21ServerState(num_clients=2, compressor=TopKCompressor(k_ratio=0.5))
    srv_sd.step(sd0, [p_sd0], lr=0.1)
    srv_sd_snap = _clone_odict(srv_sd.g)

    p_bad_key = TopKCompressor(k_ratio=0.5).compress(bad_key_sd)
    p_bad_shape = TopKCompressor(k_ratio=0.5).compress(bad_shape_sd)
    for bad_p, exc_type in ((p_bad_key, KeyError), (p_bad_shape, ValueError)):
        with pytest.raises(exc_type):
            srv_sd.step(sd0, [p_sd0, bad_p], lr=0.1)
        for k in srv_sd_snap:
            assert torch.equal(srv_sd.g[k], srv_sd_snap[k])

    # EF21-PP partial participation: g_server == (1/N) sum(g_i) and innovation decays geometrically
    n_clients, dim = 4, 32
    topk = TopKCompressor(k_ratio=0.25)
    clients = [EF21ClientState(topk) for _ in range(n_clients)]
    server = EF21ServerState(num_clients=n_clients, compressor=topk)
    gen = torch.Generator(device="cpu").manual_seed(77)
    targets = [torch.randn(dim, generator=gen, dtype=torch.float32) * (i + 1) for i in range(n_clients)]
    target_mean = torch.stack(targets, dim=0).mean(dim=0)
    params = torch.zeros(dim, dtype=torch.float32)

    innovations: list[float] = []
    server_errors: list[float] = []
    subsets = [(0, 1), (2, 3), (0, 2), (1, 3)]
    for rnd in range(28):
        active = subsets[rnd % len(subsets)]
        payloads = [clients[cid].step(targets[cid]) for cid in active]
        params = server.step(params, payloads, lr=0.05)

        client_mean = torch.stack(
            [c.g if c.g is not None else torch.zeros(dim, dtype=torch.float32) for c in clients],
            dim=0,
        ).mean(dim=0)
        assert torch.allclose(server.g, client_mean, atol=1e-5)

        inn_norm = sum(
            float(torch.sum((t - (c.g if c.g is not None else 0.0)) ** 2).item())
            for t, c in zip(targets, clients)
        )
        innovations.append(inn_norm)
        server_errors.append(float(torch.linalg.vector_norm(target_mean - server.g).item()))

    assert innovations[-1] < 1e-4 * innovations[0]
    assert server_errors[-1] < 1e-2 * server_errors[0]

    clients[0].reset()
    server.reset()
    assert clients[0].g is None and clients[0].v is None and server.g is None


def test_m14_powersgd_warm_start_shape_guard_and_reset():
    """PowerSGD caches Q/P warm-starts, converges on low-rank matrices, and guards shape/rank."""
    with pytest.raises(ValueError):
        PowerSGDCompressor(rank=0)
    with pytest.raises(ValueError):
        PowerSGDCompressor(num_iters=0)
    with pytest.raises(ValueError):
        PowerSGDCompressor(min_matrix_dim=-1)

    comp = PowerSGDCompressor(rank=3, num_iters=1, min_matrix_dim=4)
    gen = torch.Generator(device="cpu").manual_seed(21)
    a = torch.randn(16, 3, generator=gen, dtype=torch.float32)
    b = torch.randn(12, 3, generator=gen, dtype=torch.float32)
    low_rank_mat = a @ b.T

    errs: list[float] = []
    for rnd in range(8):
        payload = comp.compress(low_rank_mat, seed=rnd)
        p_hat = payload.tensors["p_0"]
        q_plus = payload.tensors["q_0"]
        assert p_hat.shape == (16, 3)
        assert q_plus.shape == (12, 3)
        assert torch.allclose(p_hat.T @ p_hat, torch.eye(3), atol=1e-4)
        q_buf = comp._q_buffers["__tensor__"]
        assert torch.allclose(q_buf.T @ q_buf, torch.eye(3), atol=1e-4)
        recon = comp.decompress(payload)
        errs.append(float(torch.linalg.vector_norm(recon - low_rank_mat).item()))

    # Warm-start + error feedback recovers an exact rank-3 matrix rapidly.
    assert errs[-1] < 1e-3 * float(torch.linalg.vector_norm(low_rank_mat).item())

    # Shape guard triggers before mutating buffers; reset() clears state for new shape.
    with pytest.raises(ValueError, match="shape mismatch"):
        comp.compress(torch.randn(14, 12, dtype=torch.float32), seed=1)
    with pytest.raises(ValueError, match="shape mismatch"):
        comp.compress(torch.randn(16, 10, dtype=torch.float32), seed=1)

    comp.reset()
    assert not comp._errors and not comp._q_buffers
    new_payload = comp.compress(torch.randn(14, 10, dtype=torch.float32), seed=1)
    assert comp.decompress(new_payload).shape == (14, 10)

    # Zero / rank-deficient matrix safety & small-tensor raw fallback in state dicts.
    comp.reset()
    sd = OrderedDict(
        [
            ("big_zero", torch.zeros(10, 8, dtype=torch.float32)),
            ("small_vec", torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)),
            ("small_mat", torch.ones(4, 8, dtype=torch.float32)),  # min(4, 8) <= 4 -> raw
        ]
    )
    p_sd = comp.compress(sd, seed=5)
    assert "p_0" in p_sd.tensors and "q_0" in p_sd.tensors
    assert "raw_1" in p_sd.tensors and "raw_2" in p_sd.tensors
    recon_sd = comp.decompress(p_sd)
    assert torch.isfinite(recon_sd["big_zero"]).all()
    assert torch.allclose(recon_sd["small_vec"], sd["small_vec"])
    assert torch.allclose(recon_sd["small_mat"], sd["small_mat"])

    # Decompress rank/dimension guard
    bad_payload = CompressedPayload(
        codec="powersgd",
        shapes=OrderedDict([("m", (8, 8))]),
        tensors={"p_0": torch.ones(8, 2), "q_0": torch.ones(8, 3)},
        metadata={"specs": [("m", True)], "single_tensor": True},
    )
    with pytest.raises(ValueError, match="Invalid PowerSGD factors"):
        comp.decompress(bad_payload)

    # num_iters=2 path and rank clamping to min(n, m)
    comp_clamp = PowerSGDCompressor(rank=12, num_iters=2, min_matrix_dim=2)
    p_clamp = comp_clamp.compress(torch.randn(6, 5, dtype=torch.float32), seed=4)
    assert p_clamp.tensors["p_0"].shape == (6, 5)
    assert p_clamp.tensors["q_0"].shape == (5, 5)
    assert torch.allclose(comp_clamp.decompress(p_clamp), comp_clamp.decompress(p_clamp))


def test_m14_dp_compressed_client_modes_and_rdp_parity():
    """DPCompressedClient protects index leakage and matches dp_accountant RDP parity."""
    # Mode 1: public_randk_dp (zero index leakage — indices depend solely on public round_seed)
    dp_randk = DPCompressedClient(
        clip_or_alpha=2.0, noise_std=0.0, mode="public_randk_dp", randk_ratio=0.25
    )
    x_a = torch.tensor([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    x_b = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0], dtype=torch.float32)
    r_a = dp_randk.decompress(dp_randk.compress(x_a, round_seed=19))
    r_b = dp_randk.decompress(dp_randk.compress(x_b, round_seed=19))
    support_a = torch.nonzero(r_a, as_tuple=False).reshape(-1).tolist()
    support_b = torch.nonzero(r_b, as_tuple=False).reshape(-1).tolist()
    # Selected coordinates may include zeros, never reveal data-dependent top-k indices.
    assert set(support_a).issubset(set(support_b) | set(support_a))
    # Verify exact support alignment on all-nonzero vectors with identical round_seed.
    nz_a = torch.arange(1, 9, dtype=torch.float32)
    nz_b = torch.arange(10, 18, dtype=torch.float32)
    sup_nz_a = (dp_randk.decompress(dp_randk.compress(nz_a, round_seed=19)) != 0).tolist()
    sup_nz_b = (dp_randk.decompress(dp_randk.compress(nz_b, round_seed=19)) != 0).tolist()
    assert sup_nz_a == sup_nz_b

    # With inner compressor (QSGD)
    dp_qsgd = DPCompressedClient(
        clip_or_alpha=2.0,
        noise_std=0.1,
        compressor=QSGDCompressor(num_levels=15),
        mode="public_randk_dp",
        randk_ratio=0.5,
    )
    gen = torch.Generator(device="cpu").manual_seed(9)
    rec = dp_qsgd.decompress(dp_qsgd.compress(_sample_state_dict(), round_seed=4, generator=gen))
    assert isinstance(rec, OrderedDict) and set(rec.keys()) == {"w", "b"}

    # Mode 2: norm_ec (smoothed normalization ||w||_2 < 1, sensitivity = 1, error feedback)
    normed = smoothed_normalize(torch.tensor([30.0, 40.0]), alpha=1.0)
    assert float(torch.linalg.vector_norm(normed).item()) == pytest.approx(50.0 / 51.0, rel=1e-6)
    normed_sd = smoothed_normalize(OrderedDict([("a", torch.tensor([3.0, 4.0]))]), alpha=1.0)
    assert float(torch.linalg.vector_norm(normed_sd["a"]).item()) == pytest.approx(5.0 / 6.0, rel=1e-6)
    dp_nec = DPCompressedClient(
        clip_or_alpha=1.0, noise_std=0.0, compressor=Sign1BitCompressor(), mode="norm_ec", beta=0.9
    )
    assert dp_nec.sensitivity == 1.0
    p_nec = dp_nec.compress(torch.ones(16, dtype=torch.float32))
    assert p_nec.codec == "sign1bit"
    assert dp_nec._error is not None
    with pytest.raises(ValueError, match="dimension mismatch"):
        dp_nec.compress(torch.ones(8, dtype=torch.float32))
    dp_nec.reset()
    assert dp_nec._error is None

    # Mode 3: postprocess_dp
    dp_post = DPCompressedClient(clip_or_alpha=1.0, noise_std=0.5, mode="postprocess_dp")
    out_post = dp_post.decompress(dp_post.compress(torch.ones(10), generator=gen))
    assert out_post.shape == (10,)

    # RDP accounting parity with ADJACENCY_SENSITIVITY_FACTOR
    dp_acc = DPCompressedClient(clip_or_alpha=1.5, noise_std=3.0, mode="postprocess_dp")
    assert dp_acc.noise_multiplier == pytest.approx(2.0)
    orders = (2.0, 4.0, 8.0, 16.0)
    for adj in ("add_remove", "replace_one"):
        got = dp_acc.compute_rdp(steps=12, sample_rate=0.25, adjacency=adj, orders=orders)
        expected = compute_rdp(
            0.25,
            dp_acc.noise_multiplier / ADJACENCY_SENSITIVITY_FACTOR[adj],
            12,
            orders=orders,
        )
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)

    rdp_add = dp_acc.compute_rdp(steps=10, sample_rate=1.0, adjacency="add_remove", orders=orders)
    rdp_rep = dp_acc.compute_rdp(steps=10, sample_rate=1.0, adjacency="replace_one", orders=orders)
    assert all(r_rep > r_add for r_rep, r_add in zip(rdp_rep, rdp_add))
    assert rdp_rep == pytest.approx([4.0 * v for v in rdp_add], rel=1e-12)

    # Zero noise -> inf RDP
    dp_zero = DPCompressedClient(clip_or_alpha=1.0, noise_std=0.0, mode="postprocess_dp")
    assert dp_zero.compute_rdp(steps=5, sample_rate=0.5, orders=orders) == [math.inf] * len(orders)

    with pytest.raises(ValueError):
        dp_acc.compute_rdp(adjacency="bad")


# ==============================================================================
# M15: Split Learning (SplitFed, SplitLoRA) & Topology (Edge/Hier, DECOR)
# ==============================================================================


def test_m15_split_and_topology_zero_torch_lazy_imports():
    """Importing fedlearn.split and fedlearn.topology must leave torch, numpy, scipy unloaded."""
    proc = _run_clean_python(
        "import sys; import fedlearn.split, fedlearn.topology; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    assert proc.returncode == 0, proc.stderr


def test_m15_splitfed_cut_tensors_and_sflv1_sflv2_convergence_parity():
    """SplitFed produces detached contiguous cut leaves and matches centralized convergence."""
    torch.manual_seed(0)
    bottom_init = nn.Sequential(nn.Linear(4, 6), nn.ReLU())
    top_init = nn.Linear(6, 1)

    # Detached contiguous cut leaf & cut gradient checks
    probe_client = SplitFedClient(copy.deepcopy(bottom_init), client_id="c0")
    probe_coord = SplitFedCoordinator(
        copy.deepcopy(top_init), nn.BCEWithLogitsLoss(), mode="sflv2"
    )
    x_probe = torch.randn(5, 4)
    y_probe = torch.randint(0, 2, (5, 1), dtype=torch.float32)

    cut = probe_client.forward_cut(x_probe)
    assert cut.is_leaf
    assert cut.requires_grad
    assert cut.grad_fn is None
    assert cut.is_contiguous()
    assert cut.data_ptr() != probe_client._pending_cut.data_ptr()

    cut_grad, _ = probe_coord.forward_backward(cut, y_probe, client_id="c0")
    assert cut_grad.is_leaf
    assert not cut_grad.requires_grad
    assert cut_grad.grad_fn is None
    assert cut_grad.is_contiguous()
    probe_client.backward_cut(cut_grad, step=False)
    with pytest.raises(RuntimeError, match="No pending forward cut"):
        probe_client.backward_cut(cut_grad, step=False)

    # Exact 1-client SGD numerical parity across centralized, SFLV1, and SFLV2.
    x = torch.randn(40, 4)
    w_true = torch.tensor([[1.5], [-2.0], [0.8], [-1.2]])
    y = (x @ w_true > 0.0).float()
    loss_fn = nn.BCEWithLogitsLoss()
    lr = 0.2

    cen_bottom = copy.deepcopy(bottom_init)
    cen_top = copy.deepcopy(top_init)
    cen_opt = torch.optim.SGD(list(cen_bottom.parameters()) + list(cen_top.parameters()), lr=lr)

    v1_bottom = copy.deepcopy(bottom_init)
    v1_client = SplitFedClient(v1_bottom, optimizer=torch.optim.SGD(v1_bottom.parameters(), lr=lr), client_id="c0")
    v1_coord = SplitFedCoordinator(
        copy.deepcopy(top_init),
        loss_fn,
        mode="sflv1",
        optimizer_fn=lambda m: torch.optim.SGD(m.parameters(), lr=lr),
    )

    v2_bottom = copy.deepcopy(bottom_init)
    v2_client = SplitFedClient(v2_bottom, optimizer=torch.optim.SGD(v2_bottom.parameters(), lr=lr), client_id="c0")
    v2_coord = SplitFedCoordinator(
        copy.deepcopy(top_init),
        loss_fn,
        mode="sflv2",
        optimizer_fn=lambda m: torch.optim.SGD(m.parameters(), lr=lr),
    )

    cen_losses, v1_losses, v2_losses = [], [], []
    for _ in range(12):
        cen_opt.zero_grad()
        l_cen = loss_fn(cen_top(cen_bottom(x)), y)
        l_cen.backward()
        cen_opt.step()
        cen_losses.append(float(l_cen.item()))

        v1_losses.append(v1_coord.train_step(v1_client, x, y))
        v1_coord.aggregate_server_branches()
        v2_losses.append(v2_coord.train_step(v2_client, x, y))

    assert v1_losses == pytest.approx(cen_losses, abs=1e-6)
    assert v2_losses == pytest.approx(cen_losses, abs=1e-6)
    for p_c, p_v1, p_v2 in zip(cen_top.parameters(), v1_coord.server_model.parameters(), v2_coord.server_model.parameters()):
        assert torch.allclose(p_v1, p_c, atol=1e-6)
        assert torch.allclose(p_v2, p_c, atol=1e-6)

    # Multi-client SFLV1 vs SFLV2 convergence parity on 3 unequal-size clients.
    splits_x = [x[:8], x[8:24], x[24:40]]
    splits_y = [y[:8], y[8:24], y[24:40]]

    def _run_multi(mode: str) -> tuple[list[float], float]:
        clients = []
        for idx in range(3):
            b = copy.deepcopy(bottom_init)
            clients.append(
                SplitFedClient(b, optimizer=torch.optim.SGD(b.parameters(), lr=0.4), client_id=f"c{idx}")
            )
        coord = SplitFedCoordinator(
            copy.deepcopy(top_init),
            loss_fn,
            mode=mode,
            optimizer_fn=lambda m: torch.optim.SGD(m.parameters(), lr=0.4),
        )
        round_losses: list[float] = []
        for _ in range(50):
            r_loss = 0.0
            updates = []
            for cl, xi, yi in zip(clients, splits_x, splits_y):
                r_loss += coord.train_step(cl, xi, yi) * xi.shape[0]
                updates.append((cl.client_id, cl.state_dict(), xi.shape[0]))
            coord.aggregate_round(updates, sync_clients=clients)
            round_losses.append(r_loss / x.shape[0])
        with torch.no_grad():
            preds = (coord.server_model(clients[0].model(x)) > 0.0).float()
            acc = float((preds == y).float().mean().item())
        return round_losses, acc

    v1_hist, v1_acc = _run_multi("sflv1")
    v2_hist, v2_acc = _run_multi("sflv2")
    assert v1_hist[-1] < 0.25 * v1_hist[0]
    assert v2_hist[-1] < 0.25 * v2_hist[0]
    assert v1_acc >= 0.95 and v2_acc >= 0.95

    with pytest.raises(ValueError):
        SplitFedCoordinator(copy.deepcopy(top_init), loss_fn, mode="invalid")
    with pytest.raises(ValueError):
        SplitFedCoordinator(
            copy.deepcopy(top_init),
            loss_fn,
            mode="sflv1",
            server_optimizer=torch.optim.SGD(top_init.parameters(), lr=0.1),
        )


@pytest.mark.parametrize("mode", ["sflv1", "sflv2"])
def test_m15_split_lora_freeze_a_bit_identical_invariance(mode: str):
    """SplitLoRA with freeze_a=True keeps lora_A and frozen base weights bit-identical."""
    torch.manual_seed(3)
    x = torch.randn(24, 6)
    y = ((x[:, 0] - 0.7 * x[:, 2]) > 0.0).float().unsqueeze(1)
    loss_fn = nn.BCEWithLogitsLoss()

    def _make_bottom() -> nn.Module:
        return nn.Sequential(LoRALinear(nn.Linear(6, 5), r=2, lora_alpha=2.0), nn.ReLU())

    def _make_top() -> nn.Module:
        return LoRALinear(nn.Linear(5, 1), r=2, lora_alpha=2.0)

    c0_model = _make_bottom()
    c1_model = copy.deepcopy(c0_model)
    srv_model = _make_top()

    # Use AdamW with non-zero weight_decay to verify frozen lora_A/base cannot drift.
    c0 = SplitLoRAClient(
        c0_model,
        optimizer=torch.optim.AdamW(c0_model.parameters(), lr=0.05, weight_decay=0.1),
        client_id="c0",
        freeze_a=True,
        freeze_base=True,
    )
    c1 = SplitLoRAClient(
        c1_model,
        optimizer=torch.optim.AdamW(c1_model.parameters(), lr=0.05, weight_decay=0.1),
        client_id="c1",
        freeze_a=True,
        freeze_base=True,
    )
    server = SplitLoRAServer(
        srv_model,
        loss_fn,
        mode=mode,
        freeze_a=True,
        freeze_base=True,
        optimizer_fn=lambda m: torch.optim.AdamW(m.parameters(), lr=0.05, weight_decay=0.1),
    )

    for module in (c0.model, c1.model, server.server_model):
        for name, param in module.named_parameters():
            if "lora_A" in name or "base." in name:
                assert not param.requires_grad
            elif "lora_B" in name:
                assert param.requires_grad

    assert all("lora_A" not in k for k in c0.lora_state_dict())
    assert any("lora_A" in k for k in c0.lora_state_dict(include_frozen_a=True))
    assert all("lora_A" not in k for k in server.lora_state_dict())

    c0_frozen_snap = OrderedDict(
        (k, p.detach().clone())
        for k, p in c0.model.named_parameters()
        if "lora_A" in k or "base." in k
    )
    srv_frozen_snap = OrderedDict(
        (k, p.detach().clone())
        for k, p in server.server_model.named_parameters()
        if "lora_A" in k or "base." in k
    )
    c0_b_init = c0.lora_state_dict()["0.lora_B"].clone()

    losses = []
    for _ in range(10):
        l0 = server.train_step(c0, x[:12], y[:12])
        l1 = server.train_step(c1, x[12:], y[12:])
        losses.append(0.5 * (l0 + l1))
        agg = server.aggregate_client_loras(
            [("c0", c0.lora_state_dict(), 12), ("c1", c1.lora_state_dict(), 12)],
            aggregate_server=True,
        )
        c0.load_lora_state_dict(agg)
        c1.load_lora_state_dict(agg)

    assert losses[-1] < losses[0]
    assert not torch.equal(c0.lora_state_dict()["0.lora_B"], c0_b_init)

    # Bit-identical invariance for lora_A and frozen base weights on both client and server.
    for k, before in c0_frozen_snap.items():
        after = dict(c0.model.named_parameters())[k]
        assert torch.equal(after, before), f"Client frozen tensor {k} mutated"
    for k, before in srv_frozen_snap.items():
        after = dict(server.server_model.named_parameters())[k]
        assert torch.equal(after, before), f"Server frozen tensor {k} mutated"

    # Error guards on SplitLoRA
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), r=0)
    with pytest.raises(KeyError):
        c0.load_lora_state_dict({"unknown.lora_B": torch.zeros(1)})
    with pytest.raises(ValueError, match="no aggregatable keys"):
        server.aggregate_client_loras([("c0", {"0.lora_A": torch.zeros(2, 6)}, 10)])

    # Contrast: freeze_a=False includes and updates lora_A (step 1 wakes zero-init lora_B; step 2 updates lora_A)
    unfrozen_model = _make_bottom()
    unfrozen_client = SplitLoRAClient(
        unfrozen_model,
        optimizer=torch.optim.SGD(unfrozen_model.parameters(), lr=0.1),
        freeze_a=False,
    )
    assert any("lora_A" in k for k in unfrozen_client.lora_state_dict())
    a_before = unfrozen_client.lora_state_dict()["0.lora_A"].clone()
    unfrozen_srv = SplitLoRAServer(
        _make_top(),
        loss_fn,
        mode=mode,
        freeze_a=False,
        optimizer_fn=lambda m: torch.optim.SGD(m.parameters(), lr=0.1),
    )
    for _ in range(2):
        unfrozen_srv.train_step(unfrozen_client, x, y)
    assert not torch.equal(unfrozen_client.lora_state_dict()["0.lora_A"], a_before)


def test_m15_hierarchical_edge_combiner_multi_tier_weighting():
    """EdgeCombiner + HierarchicalReducer preserve exact sample-weighted global averages."""
    c1_updates = [
        ("c1", OrderedDict([("w", torch.tensor([1.0, 2.0]))]), 10),
        ("c2", OrderedDict([("w", torch.tensor([5.0, 6.0]))]), 30),
    ]
    c2_updates = [
        ("c3", OrderedDict([("w", torch.tensor([9.0, 10.0]))]), 60),
        ("c4", OrderedDict([("w", torch.tensor([13.0, 14.0]))]), 100),
    ]

    e1 = EdgeCombiner("edge-a")
    e2 = EdgeCombiner("edge-b")
    pa1 = e1.combine(c1_updates)
    pa2 = e2.combine(c2_updates)

    assert e1.edge_round == 1
    assert e1.latest_aggregate is pa1
    assert pa1.total_examples == 40 and pa1.client_count == 2
    assert pa2.total_examples == 160 and pa2.client_count == 2
    # Caller tensors must not be cleared by FedAvgAggregator.
    assert "w" in c1_updates[0][1]

    reducer = HierarchicalReducer(tau_edge=3)
    assert not reducer.should_global_sync(0)
    assert not reducer.should_global_sync(2)
    assert reducer.should_global_sync(3)
    assert reducer.should_global_sync(6)

    global_sd = reducer.reduce_combiners([pa1, pa2])
    expected_w = (
        10 * torch.tensor([1.0, 2.0])
        + 30 * torch.tensor([5.0, 6.0])
        + 60 * torch.tensor([9.0, 10.0])
        + 100 * torch.tensor([13.0, 14.0])
    ) / 200.0
    assert torch.allclose(global_sd["w"], expected_w, atol=1e-6)

    # Large cluster sums (> FedAvgAggregator.MAX_SAMPLES = 100_000) stay unweighted-truncated.
    pa_big = PartialAggregate("edge-big", OrderedDict([("w", torch.tensor([10.0, 0.0]))]), 300_000, 5)
    pa_small = PartialAggregate("edge-small", OrderedDict([("w", torch.tensor([0.0, 10.0]))]), 100_000, 2)
    big_red = reducer.reduce_combiners([pa_big, pa_small])
    assert torch.allclose(big_red["w"], torch.tensor([7.5, 2.5]), atol=1e-6)

    with pytest.raises(ValueError):
        e1.combine([])
    with pytest.raises(ValueError):
        e1.combine([("c0", OrderedDict([("w", torch.ones(2))]), 0)])
    with pytest.raises(ValueError):
        HierarchicalReducer(tau_edge=0)
    with pytest.raises(ValueError):
        reducer.should_global_sync(-1)
    with pytest.raises(ValueError):
        reducer.reduce_combiners([])
    with pytest.raises(ValueError):
        reducer.reduce_combiners([PartialAggregate("bad", OrderedDict([("w", torch.ones(2))]), 0, 1)])


def test_m15_decor_sporadic_gossip_cancellation_nan_guard_and_rdp_bounds():
    """DecorSporadicGossip enforces v_ij == -v_ji cancellation, NaN rejection, and exact <= spectral RDP."""
    # Cycle graph C_4
    adj = np.array(
        [
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=float,
    )
    gossip = DecorSporadicGossip(
        base_adj=adj, clip_norm=1.0, sigma_ind=0.0, sigma_cor=3.5, seed=11
    )

    # Pairwise anti-symmetry v_ij == -v_ji
    for i in range(4):
        assert torch.equal(gossip.edge_noise(i, i, 8, round_idx=0), torch.zeros(8, dtype=torch.float64))
        for j in range(i + 1, 4):
            v_ij = gossip.edge_noise(i, j, 8, round_idx=3)
            v_ji = gossip.edge_noise(j, i, 8, round_idx=3)
            assert torch.equal(v_ij, -v_ji)

    # Exact network-wide cancellation even under sporadic asymmetric active_adj & partial comp_mask
    models = [torch.tensor([float(i), -float(i), 2.0 * i, 1.0], dtype=torch.float64) for i in range(4)]
    zero_grads = [torch.zeros(4, dtype=torch.float64) for _ in range(4)]
    asym_active = np.array(
        [
            [0, 1, 0, 1],
            [0, 0, 1, 0],  # edge (0, 1) asymmetric -> symmetrized away
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=float,
    )
    next_models = gossip.step(
        models,
        zero_grads,
        lr=0.5,
        round_idx=2,
        comp_mask=[True, False, True, True],
        active_adj=asym_active,
    )
    assert gossip.last_correlated_noise is not None
    assert torch.allclose(gossip.last_correlated_noise.sum(dim=0), torch.zeros(4, dtype=torch.float64), atol=1e-12)
    # Inactive edge (0, 1) has symmetric zero weight; doubly stochastic MH weights.
    assert gossip.last_weights[0, 1] == 0.0 and gossip.last_weights[1, 0] == 0.0
    assert np.allclose(gossip.last_weights, gossip.last_weights.T, atol=1e-12)
    assert np.allclose(gossip.last_weights.sum(axis=1), np.ones(4), atol=1e-12)
    mean_before = torch.stack(models, dim=0).mean(dim=0)
    mean_after = torch.stack(next_models, dim=0).mean(dim=0)
    assert torch.allclose(mean_after, mean_before, atol=1e-12)

    # Also test OrderedDict & NumPy container preservation and comp_mask=False skipping None grad
    dict_models = [OrderedDict([("w", torch.tensor([float(i), 1.0]))]) for i in range(4)]
    dict_grads = [OrderedDict([("w", torch.tensor([1.0, 0.0]))]), None, OrderedDict([("w", torch.tensor([0.5, -0.5]))]), OrderedDict([("w", torch.tensor([-1.0, 1.0]))])]
    out_dicts = gossip.step(dict_models, dict_grads, lr=0.1, round_idx=0, comp_mask=[True, False, True, True])
    assert all(isinstance(d, OrderedDict) for d in out_dicts)

    # NumPy container preservation + independent DP noise (sigma_ind > 0) + gradient clipping
    gossip_ind = DecorSporadicGossip(
        base_adj=adj, clip_norm=1.0, sigma_ind=0.5, sigma_cor=0.5, seed=19
    )
    np_models = [np.array([float(i), -float(i)], dtype=np.float64) for i in range(4)]
    np_grads = [np.array([10.0, 0.0], dtype=np.float64) for _ in range(4)]
    out_np = gossip_ind.step(np_models, np_grads, lr=0.2, round_idx=1)
    assert all(isinstance(arr, np.ndarray) and arr.shape == (2,) and np.all(np.isfinite(arr)) for arr in out_np)

    # NaN / Inf clip-bypass rejection in models and active gradients
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_grads = [torch.zeros(4, dtype=torch.float64) for _ in range(4)]
        bad_grads[2][1] = bad_val
        with pytest.raises(ValueError, match="Non-finite"):
            gossip.step(models, bad_grads, lr=0.1, round_idx=0)

        bad_models = [m.clone() for m in models]
        bad_models[1][0] = bad_val
        with pytest.raises(ValueError, match="Non-finite"):
            gossip.step(bad_models, zero_grads, lr=0.1, round_idx=0)

    with pytest.raises(ValueError, match="Missing gradient"):
        gossip.step(models, [torch.zeros(4), None, torch.zeros(4), torch.zeros(4)], lr=0.1, round_idx=0)

    # decor_rdp_per_round: exact <= spectral bound (zero scipy) across topologies & threat models
    path_5 = np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1)
    star_5 = np.zeros((5, 5), dtype=float)
    star_5[0, 1:] = 1.0
    star_5[1:, 0] = 1.0
    complete_5 = np.ones((5, 5), dtype=float) - np.eye(5)
    orders = (2.0, 4.0, 8.0, 16.0)

    assert algebraic_connectivity(path_5) > 0.0
    assert np.allclose(laplacian(path_5).sum(axis=1), 0.0)
    mh = metropolis_hastings_weights(star_5)
    assert np.allclose(mh.sum(axis=0), 1.0) and np.allclose(mh.sum(axis=1), 1.0)

    for graph_name, graph in (("path5", path_5), ("star5", star_5), ("cycle4", adj), ("complete5", complete_5)):
        for threat in ("eavesdropper", "honest_but_curious"):
            for adjacency in ("replace_one", "add_remove"):
                rdp_exact = decor_rdp_per_round(
                    graph, clip_norm=1.2, sigma_ind=0.8, sigma_cor=1.5,
                    orders=orders, adjacency=adjacency, threat=threat, exact=True,
                )
                rdp_spec = decor_rdp_per_round(
                    graph, clip_norm=1.2, sigma_ind=0.8, sigma_cor=1.5,
                    orders=orders, adjacency=adjacency, threat=threat, exact=False,
                )
                assert all(e <= s + 1e-12 for e, s in zip(rdp_exact, rdp_spec)), (
                    f"Violation on {graph_name}/{threat}/{adjacency}"
                )
                if graph_name == "path5" and threat == "eavesdropper":
                    assert all(e < s for e, s in zip(rdp_exact, rdp_spec))
                if graph_name == "complete5" and threat == "eavesdropper":
                    assert rdp_exact == pytest.approx(rdp_spec, rel=1e-12)

    rdp_eav = decor_rdp_per_round(star_5, 1.0, 0.7, 1.5, orders=orders, threat="eavesdropper")
    rdp_hbc = decor_rdp_per_round(star_5, 1.0, 0.7, 1.5, orders=orders, threat="honest_but_curious")
    assert all(h >= e - 1e-12 for h, e in zip(rdp_hbc, rdp_eav))

    rdp_rep = decor_rdp_per_round(adj, 1.0, 0.7, 1.5, orders=orders, adjacency="replace_one")
    rdp_add = decor_rdp_per_round(adj, 1.0, 0.7, 1.5, orders=orders, adjacency="add_remove")
    assert rdp_rep == pytest.approx([4.0 * v for v in rdp_add], rel=1e-12)
    proc = _run_clean_python(
        "import sys, numpy as np\n"
        "from fedlearn.topology import decor_rdp_per_round\n"
        "adj = np.array([[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,1,0]], dtype=float)\n"
        "vals = decor_rdp_per_round(adj, 1.0, 0.7, 1.5, orders=[2.0, 4.0], exact=True)\n"
        "assert len(vals) == 2 and all(v > 0 for v in vals)\n"
        "assert 'scipy' not in sys.modules and 'torch' not in sys.modules\n"
    )
    assert proc.returncode == 0, proc.stderr


# ==============================================================================
# M16: Vertical FL (Pure-Python ECDH-PSI, Label Defenses, SplitNN)
# ==============================================================================


def test_m16_vfl_zero_crypto_torch_scipy_subprocess():
    """Executing fedlearn.vfl ECDH-PSI, defenses, and SplitNN loads zero Crypto/torch/scipy."""
    script = (
        "import sys, numpy as np\n"
        "import fedlearn.vfl as vfl\n"
        "a, b = vfl.run_ecdh_psi(['u1', 'u2', 'u3'], ['u3', 'u1', 'u4'])\n"
        "assert a.intersection_size == 2 and a.protocol_digest == b.protocol_digest\n"
        "rng = np.random.default_rng(0)\n"
        "g = rng.normal(size=(8, 4))\n"
        "y = np.array([0, 1, 0, 1, 0, 1, 0, 1])\n"
        "_ = vfl.marvell_perturb(g, y, budget=2.0, rng=rng)\n"
        "_ = vfl.maxnorm_perturb(g, rng=rng)\n"
        "_ = vfl.rr_with_prior(y, epsilon=1.0, rng=rng)\n"
        "_ = vfl.calibrate_dp_grad_noise(1.0, 2.0, 1e-5)\n"
        "_ = vfl.dp_grad_epsilon(2.0, 1.0, 1e-5)\n"
        "tr = vfl.VerticalSplitTrainer(\n"
        "    [vfl.LinearSplitBottom(2, 2, seed=0), vfl.LinearSplitBottom(2, 2, seed=1)],\n"
        "    vfl.LogisticSplitTop([2, 2], seed=2),\n"
        ")\n"
        "tr.fit([rng.normal(size=(8, 2)), rng.normal(size=(8, 2))], y, epochs=2)\n"
        "assert 'Crypto' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
    )
    proc = _run_clean_python(script)
    assert proc.returncode == 0, proc.stderr
    assert "Crypto" not in sys.modules


def test_m16_ecdh_psi_p256_montgomery_2party_3party_and_rejections():
    """Verify P-256 Montgomery arithmetic, 2-party & 3-party PSI alignment, and point validation."""
    # Standard NIST P-256 generator G
    gx = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
    gy = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5
    g_pt = P256Point(gx, gy)

    assert (_ORDER * g_pt).is_point_at_infinity()
    assert (0 * g_pt).is_point_at_infinity()
    assert (5 * P256_INFINITY).is_point_at_infinity()
    neg_g = (_ORDER - 1) * g_pt
    assert neg_g == P256Point(gx, _P - gy)
    assert encode_point(g_pt)[0] == 0x03  # gy is odd
    assert decode_point(encode_point(g_pt)) == g_pt

    # Commutativity across diverse scalar Hamming weights (1, sparse, dense, near order)
    pt = hash_to_p256("patient-007")
    for k1, k2 in ((1, 2), ((1 << 255) - 1, _ORDER - 3), (0x80000001, 0x7FFFFFFF)):
        assert k1 * (k2 * pt) == k2 * (k1 * pt)

    # 2-party alignment with shuffled str & bytes IDs
    ids_a = ["id-4", "id-1", "id-7", "id-2", "id-9"]
    ids_b = ["id-9", "id-3", "id-1", "id-5", "id-4"]
    align_a, align_b = run_ecdh_psi(ids_a, ids_b)
    aligned_a = [ids_a[i] for i in align_a.local_indices]
    aligned_b = [ids_b[j] for j in align_b.local_indices]
    assert aligned_a == aligned_b
    assert set(aligned_a) == {"id-1", "id-4", "id-9"}
    assert align_a.intersection_size == align_b.intersection_size == 3
    assert align_a.protocol_digest == align_b.protocol_digest

    b_a, b_b = run_ecdh_psi([b"k2", b"k1", b"k3"], [b"k3", b"k4", b"k1"])
    assert [b"k2", b"k1", b"k3"][b_a.local_indices[0]] == [b"k3", b"k4", b"k1"][b_b.local_indices[0]]
    assert b_a.intersection_size == 2 and b_a.protocol_digest == b_b.protocol_digest

    # Disjoint & empty sets
    d_a, d_b = run_ecdh_psi(["a", "b"], ["c", "d"])
    assert d_a.intersection_size == 0 and d_a.local_indices == [] and d_b.local_indices == []
    e_a, e_b = run_ecdh_psi([], ["x"])
    assert e_a.intersection_size == 0 and e_b.intersection_size == 0

    # 3-party alignment where every 2-way overlap strictly exceeds the 3-way intersection
    ids_0 = ["u-01", "u-12", "u-02", "u-all-a", "u-all-b", "u-03"]
    ids_1 = ["u-all-b", "u-13", "u-12", "u-1only", "u-all-a"]
    ids_2 = ["u-03", "u-all-a", "u-13", "u-2only", "u-all-b"]
    feats = [
        np.arange(len(ids_0) * 2, dtype=np.float64).reshape(len(ids_0), 2),
        np.arange(100, 100 + len(ids_1) * 3, dtype=np.float64).reshape(len(ids_1), 3),
        np.arange(200, 200 + len(ids_2) * 2, dtype=np.float64).reshape(len(ids_2), 2),
    ]
    labels_by_active = {
        0: np.array([10, 11, 12, 13, 14, 15]),
        1: np.array([20, 21, 22, 23, 24]),
        2: np.array([30, 31, 32, 33, 34]),
    }
    trainer = VerticalSplitTrainer(
        [LinearSplitBottom(2, 2, seed=0), LinearSplitBottom(3, 2, seed=1), LinearSplitBottom(2, 2, seed=2)],
        LogisticSplitTop([2, 2, 2], seed=3),
    )
    party_id_lists = [ids_0, ids_1, ids_2]
    for ap in (0, 1, 2):
        ax, ay, aligns = trainer.align_datasets(
            party_id_lists, feats, labels_by_active[ap], active_party=ap
        )
        assert all(al.intersection_size == 2 for al in aligns)
        row_ids = [[party_id_lists[p][i] for i in aligns[p].local_indices] for p in range(3)]
        assert row_ids[0] == row_ids[1] == row_ids[2]
        assert set(row_ids[0]) == {"u-all-a", "u-all-b"}
        for p in range(3):
            assert np.array_equal(ax[p], feats[p][aligns[p].local_indices])
        assert np.array_equal(ay, labels_by_active[ap][aligns[ap].local_indices])

    # Invalid / infinity / duplicate point rejections
    with pytest.raises(ValueError, match="not on NIST P-256"):
        P256Point(0, 0, infinity=False)
    with pytest.raises(ValueError, match="Infinity point must have x=0, y=0"):
        P256Point(1, 0, infinity=True)
    with pytest.raises(ValueError, match="out of field range"):
        P256Point(-1, 1)
    with pytest.raises(ValueError, match="out of field range"):
        P256Point(_P, 1)
    with pytest.raises(ValueError, match="point at infinity"):
        encode_point(P256_INFINITY)
    for bad_sec1 in (b"\x02" * 32, b"\x04" + b"\x00" * 32, b"\x00" * 33, b"\x02" + b"\xff" * 32):
        with pytest.raises(ValueError):
            decode_point(bad_sec1)
    with pytest.raises(ValueError, match="unique"):
        ECDHPSIParty(["dup", "dup"])
    for bad_scalar in (0, _ORDER):
        with pytest.raises(ValueError, match="scalar"):
            ECDHPSIParty(["a"], scalar=bad_scalar)

    p_a = ECDHPSIParty(["a", "b"], seed=1)
    p_b = ECDHPSIParty(["b", "c"], seed=2)
    ba = p_a.blind_local()
    bb = p_b.blind_local()
    with pytest.raises(ValueError, match="Duplicate blinded"):
        p_b.double_blind([ba[0], ba[0]])
    with pytest.raises(ValueError, match="Invalid compressed"):
        p_b.double_blind([b"\x00" * 33, ba[1]])

    da = p_b.double_blind(ba)
    db = p_a.double_blind(bb)
    with pytest.raises(ValueError, match="Duplicate double-blinded points in own"):
        p_a.align_from_double_blinded([da[0], da[0]], db)
    with pytest.raises(ValueError, match="Duplicate double-blinded points received from peer"):
        p_a.align_from_double_blinded(da, [db[0], db[0]])
    with pytest.raises(ValueError, match="length does not match"):
        p_a.align_from_double_blinded([da[0]], db)


def test_m16_label_defenses_gdp_parity_and_nan_inf_rejection():
    """Verify MARVEL, MaxNorm, RR-with-Prior, GDP calibration parity, and SE-3 NaN/Inf rejection."""
    rng = np.random.default_rng(42)

    # MARVEL: zero-mean perturbation, lowers label leakage AUC, preserves shape & zero-budget copy
    y = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    g_sep = np.vstack(
        [
            rng.normal(-1.0, 0.25, size=(40, 4)),
            rng.normal(2.0, 0.25, size=(40, 4)),
        ]
    )
    clean_auc = label_leak_auc(g_sep, y)
    assert clean_auc["direction_auc"] > 0.95

    acc_marvell = np.zeros_like(g_sep)
    trials = 1000
    for s in range(trials):
        acc_marvell += marvell_perturb(g_sep, y, budget=0.5, rng=np.random.default_rng(s))
    assert np.allclose(acc_marvell / trials, g_sep, atol=0.55)

    g_marvell = marvell_perturb(g_sep, y, budget=0.8, rng=rng)
    assert g_marvell.shape == g_sep.shape
    marvell_auc = label_leak_auc(g_marvell, y)
    assert marvell_auc["direction_auc"] < clean_auc["direction_auc"]
    assert np.array_equal(marvell_perturb(g_sep, y, budget=0.0), g_sep)
    assert marvell_perturb(g_sep[:, :1], y, budget=2.0, rng=rng).shape == (80, 1)
    # Single-class & neg-dominant orthogonal variance (b0 > b1) edge cases
    assert np.array_equal(marvell_perturb(g_sep[:40], np.zeros(40, dtype=np.int64), budget=2.0), g_sep[:40])
    g_b0_dom = np.vstack([rng.normal(-1.0, 1.5, size=(40, 4)), rng.normal(2.0, 0.1, size=(40, 4))])
    assert marvell_perturb(g_b0_dom, y, budget=1.0, rng=rng).shape == g_b0_dom.shape

    # MaxNorm: equalizes expected squared L2 norms across samples & mitigates norm leakage
    g_norm_leak = np.vstack(
        [
            np.tile(np.array([0.2, 0.0, 0.0, 0.0]), (40, 1)),
            np.tile(np.array([3.0, 0.0, 0.0, 0.0]), (40, 1)),
        ]
    )
    assert label_leak_auc(g_norm_leak, y)["norm_auc"] == pytest.approx(1.0)
    max_sq = 9.0
    small_sq_sum = 0.0
    for s in range(500):
        g_mn = maxnorm_perturb(g_norm_leak, rng=np.random.default_rng(s))
        assert np.allclose(g_mn[40], g_norm_leak[40])
        small_sq_sum += float(np.sum(g_mn[0] ** 2))
    assert (small_sq_sum / 500.0) == pytest.approx(max_sq, rel=0.08)
    mn_auc = label_leak_auc(maxnorm_perturb(g_norm_leak, rng=rng), y)
    assert mn_auc["norm_auc"] < 0.70

    # RR-with-Prior: exact p_keep formula and prior-weighted flip proportions
    eps_rr = 1.1
    k_cls = 3
    labels_zero = np.zeros(4000, dtype=np.int64)
    prior = np.array([0.1, 0.81, 0.09], dtype=np.float64)
    rr_out, p_keep = rr_with_prior(labels_zero, epsilon=eps_rr, num_classes=k_cls, prior=prior, rng=rng)
    expected_p_keep = math.exp(eps_rr) / (math.exp(eps_rr) + k_cls - 1.0)
    assert p_keep == pytest.approx(expected_p_keep, rel=1e-12)
    assert float(np.mean(rr_out == 0)) == pytest.approx(expected_p_keep, abs=0.03)
    flipped_1 = int(np.sum(rr_out == 1))
    flipped_2 = int(np.sum(rr_out == 2))
    assert flipped_1 / (flipped_1 + flipped_2) == pytest.approx(0.9, abs=0.04)

    # calibrate_dp_grad_noise & dp_grad_epsilon parity with gdp_required_noise_multiplier
    for cn, target_eps, delta, steps, adj in (
        (1.5, 1.0, 1e-5, 10, "replace_one"),
        (0.8, 3.0, 1e-6, 50, "add_remove"),
        (2.0, 0.5, 1e-5, 25, "replace_one"),
    ):
        sens = ADJACENCY_SENSITIVITY_FACTOR[adj] * cn
        std = calibrate_dp_grad_noise(cn, target_eps, delta, steps=steps, adjacency=adj)
        z_gdp = gdp_required_noise_multiplier(target_eps, steps, delta)
        assert std / sens == pytest.approx(z_gdp, rel=1e-9, abs=1e-9)

        eps_rt = dp_grad_epsilon(std, cn, delta, steps=steps, adjacency=adj)
        assert eps_rt == pytest.approx(target_eps, rel=1e-9, abs=1e-9)
        assert eps_rt == pytest.approx(gdp_epsilon(std / sens, steps, delta), rel=1e-9, abs=1e-9)

    std_add = calibrate_dp_grad_noise(1.2, 2.0, 1e-5, steps=8, adjacency="add_remove")
    std_rep = calibrate_dp_grad_noise(1.2, 2.0, 1e-5, steps=8, adjacency="replace_one")
    assert std_rep == pytest.approx(2.0 * std_add, rel=1e-12)
    assert dp_grad_epsilon(1.5, 1.0, 1e-5, steps=4, adjacency="replace_one") > dp_grad_epsilon(
        1.5, 1.0, 1e-5, steps=4, adjacency="add_remove"
    )

    # SE-3 NaN / Inf rejection across VFL defense & model APIs
    for bad in (float("nan"), float("inf"), float("-inf")):
        bad_mat = np.array([[1.0, bad], [0.5, 0.5]], dtype=np.float64)
        with pytest.raises(ValueError):
            VFLDefenseConfig(marvell_budget=bad)
        with pytest.raises(ValueError):
            VFLDefenseConfig(grad_clip_norm=bad)
        with pytest.raises(ValueError):
            VFLDefenseConfig(grad_noise_std=bad)
        with pytest.raises(ValueError):
            VFLDefenseConfig(embed_clip_norm=bad)
        with pytest.raises(ValueError):
            VFLDefenseConfig(embed_noise_std=bad)
        with pytest.raises(ValueError):
            VFLDefenseConfig(label_smoothing=bad)
        with pytest.raises(ValueError):
            marvell_perturb(bad_mat, np.array([0, 1]))
        with pytest.raises(ValueError):
            marvell_perturb(np.ones((2, 2)), np.array([0, 1]), budget=bad)
        with pytest.raises(ValueError):
            maxnorm_perturb(bad_mat)
        with pytest.raises(ValueError):
            clip_and_noise(bad_mat, clip_norm=1.0, noise_std=0.1)
        with pytest.raises(ValueError):
            clip_and_noise(np.ones((2, 2)), clip_norm=bad)
        with pytest.raises(ValueError):
            clip_and_noise(np.ones((2, 2)), noise_std=bad)
        with pytest.raises(ValueError):
            calibrate_dp_grad_noise(bad, 1.0, 1e-5)
        with pytest.raises(ValueError):
            calibrate_dp_grad_noise(1.0, bad, 1e-5)
        with pytest.raises(ValueError):
            calibrate_dp_grad_noise(1.0, 1.0, bad)
        with pytest.raises(ValueError):
            dp_grad_epsilon(bad, 1.0, 1e-5)
        with pytest.raises(ValueError):
            dp_grad_epsilon(1.0, bad, 1e-5)
        with pytest.raises(ValueError):
            dp_grad_epsilon(1.0, 1.0, bad)
        with pytest.raises(ValueError):
            rr_with_prior(np.array([0, 1]), epsilon=bad)
        with pytest.raises(ValueError):
            rr_with_prior(np.array([0, 1]), epsilon=1.0, prior=np.array([0.5, bad]))
        with pytest.raises(ValueError):
            label_leak_auc(bad_mat, np.array([0, 1]))
        with pytest.raises(ValueError):
            FedPassPassport(2, scale=np.array([1.0, bad]))
        with pytest.raises(ValueError):
            FedPassPassport(2, bias=np.array([0.0, bad]))
        pp = FedPassPassport(2, seed=0)
        with pytest.raises(ValueError):
            pp.forward(bad_mat)
        with pytest.raises(ValueError):
            pp.backward(bad_mat)
        b_mod = LinearSplitBottom(2, 2, seed=0)
        with pytest.raises(ValueError):
            b_mod.forward(bad_mat)
        b_mod.forward(np.ones((2, 2)))
        with pytest.raises(ValueError):
            b_mod.backward(bad_mat)
        t_mod = LogisticSplitTop([2, 2], seed=0)
        with pytest.raises(ValueError):
            t_mod.forward([bad_mat, np.ones((2, 2))])


def test_m16_vertical_split_trainer_convergence_and_finite_diff_cut_gradient_parity():
    """Verify 2-party SplitNN convergence (binary & multiclass) and finite-diff cut gradients."""
    rng = np.random.default_rng(1234)
    n = 120
    x0 = rng.normal(size=(n, 3))
    x1 = rng.normal(size=(n, 3))
    score = 1.6 * x0[:, 0] - 1.1 * x0[:, 1] + 1.4 * x1[:, 0] + 0.9 * x1[:, 2]
    y_bin = (score > 0.0).astype(np.int64)

    # Shuffle party 1 and inject unaligned distractors so ECDH-PSI must align rows.
    ids_0 = [f"rec-{i:04d}" for i in range(n)]
    perm_1 = rng.permutation(n)
    ids_1 = [f"rec-{i:04d}" for i in perm_1] + ["extra-a", "extra-b"]
    x1_shuffled = np.vstack([x1[perm_1], rng.normal(size=(2, 3))])

    trainer_bin = VerticalSplitTrainer(
        [
            LinearSplitBottom(3, 4, hidden_dim=8, l2_reg=1e-4, seed=10),
            LinearSplitBottom(3, 4, hidden_dim=8, l2_reg=1e-4, seed=11),
        ],
        LogisticSplitTop([4, 4], num_classes=2, l2_reg=1e-4, seed=12),
        lr=0.15,
        seed=5,
    )
    hist_bin = trainer_bin.fit(
        [x0, x1_shuffled],
        y_bin,
        epochs=35,
        batch_size=30,
        party_ids=[ids_0, ids_1],
        active_party=0,
    )
    assert hist_bin[-1]["loss"] < 0.25 * hist_bin[0]["loss"]
    aligned_x, aligned_y, _ = trainer_bin.align_datasets([ids_0, ids_1], [x0, x1_shuffled], y_bin, active_party=0)
    bin_acc = float(np.mean(trainer_bin.predict(aligned_x) == aligned_y))
    assert bin_acc >= 0.94

    # Multiclass 2-party convergence + defense integration smoke
    logits_mc = np.column_stack(
        [
            1.8 * x0[:, 0] - 1.2 * x1[:, 0],
            -1.4 * x0[:, 1] + 1.6 * x1[:, 1],
            1.3 * x0[:, 2] + 1.3 * x1[:, 2],
        ]
    )
    y_mc = np.argmax(logits_mc, axis=1)
    trainer_mc = VerticalSplitTrainer(
        [LinearSplitBottom(3, 4, seed=20), LinearSplitBottom(3, 4, seed=21)],
        LogisticSplitTop([4, 4], num_classes=3, seed=22),
        defense=VFLDefenseConfig(mode="dp_grad", grad_clip_norm=2.0, grad_noise_std=0.01, use_passport=True),
        lr=0.25,
        seed=6,
        active_party=0,
    )
    hist_mc = trainer_mc.fit([x0, x1], y_mc, epochs=35, batch_size=40)
    assert hist_mc[-1]["loss"] < 0.35 * hist_mc[0]["loss"]
    mc_acc = float(np.mean(trainer_mc.predict([x0, x1]) == y_mc))
    assert mc_acc >= 0.90

    # Central finite-difference cut-gradient parity for LogisticSplitTop (binary & multiclass)
    eps = 1e-6
    for num_classes, labels, smoothing in (
        (2, np.array([0, 1, 1, 0, 1]), 0.05),
        (3, np.array([0, 2, 1, 2, 0]), 0.1),
    ):
        top = LogisticSplitTop([3, 2], num_classes=num_classes, l2_reg=0.02, seed=99)
        h0 = rng.normal(size=(5, 3))
        h1 = rng.normal(size=(5, 2))
        top.forward([h0, h1])
        _, [g_h0, g_h1] = top.backward(labels, label_smoothing=smoothing)

        for party_idx, h_arr, g_ana in ((0, h0, g_h0), (1, h1, g_h1)):
            g_fd = np.zeros_like(h_arr)
            for r in range(h_arr.shape[0]):
                for c in range(h_arr.shape[1]):
                    h_plus = h_arr.copy()
                    h_minus = h_arr.copy()
                    h_plus[r, c] += eps
                    h_minus[r, c] -= eps
                    pair_p = [h_plus, h1] if party_idx == 0 else [h0, h_plus]
                    pair_m = [h_minus, h1] if party_idx == 0 else [h0, h_minus]
                    top.forward(pair_p)
                    lp, _ = top.backward(labels, label_smoothing=smoothing)
                    top.forward(pair_m)
                    lm, _ = top.backward(labels, label_smoothing=smoothing)
                    g_fd[r, c] = (lp - lm) / (2.0 * eps)
            assert np.allclose(g_ana, g_fd, atol=1e-7, rtol=1e-6)

    # End-to-end finite-difference parity through LinearSplitBottom (MLP) + FedPassPassport -> Top
    b0 = LinearSplitBottom(3, 3, hidden_dim=4, l2_reg=0.01, seed=31)
    b1 = LinearSplitBottom(2, 2, l2_reg=0.01, seed=32)
    pp0 = FedPassPassport(3, seed=33)
    top_e2e = LogisticSplitTop([3, 2], num_classes=2, l2_reg=0.01, seed=34)

    x_a = np.array([[0.8, -0.5, 1.2], [-0.9, 0.7, -0.4], [0.4, 1.1, -0.6], [-0.3, -1.2, 0.9]])
    x_b = np.array([[0.5, -0.8], [-1.0, 0.3], [0.7, 0.6], [-0.4, -0.9]])
    y_e2e = np.array([1, 0, 1, 0])

    h_a = pp0.forward(b0.forward(x_a))
    h_b = b1.forward(x_b)
    top_e2e.forward([h_a, h_b])
    _, [g_ha, g_hb] = top_e2e.backward(y_e2e)
    g_xa = b0.backward(pp0.backward(g_ha))
    g_xb = b1.backward(g_hb)

    def _loss_for_inputs(xa: np.ndarray, xb: np.ndarray) -> float:
        top_e2e.forward([pp0.forward(b0.forward(xa)), b1.forward(xb)])
        val, _ = top_e2e.backward(y_e2e)
        return val

    for x_arr, g_ana, is_a in ((x_a, g_xa, True), (x_b, g_xb, False)):
        g_fd = np.zeros_like(x_arr)
        for r in range(x_arr.shape[0]):
            for c in range(x_arr.shape[1]):
                xp = x_arr.copy()
                xm = x_arr.copy()
                xp[r, c] += eps
                xm[r, c] -= eps
                lp = _loss_for_inputs(xp, x_b) if is_a else _loss_for_inputs(x_a, xp)
                lm = _loss_for_inputs(xm, x_b) if is_a else _loss_for_inputs(x_a, xm)
                g_fd[r, c] = (lp - lm) / (2.0 * eps)
        assert np.allclose(g_ana, g_fd, atol=1e-7, rtol=1e-6)
