"""Hardening tests for VFL leakage/PSI, FedRAG two-tier DP, and spectral/gossip topology."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

import fedlearn.vfl.splitnn as splitnn_mod
from fedlearn.fedrag import (
    DocumentChunk,
    FederatedRAGCoordinator,
    IndividualPrivacyLedger,
    LocalVectorSilo,
    RankedHit,
)
from fedlearn.topology import (
    DecorSporadicGossip,
    SpectralTopologyAdvisor,
    algebraic_connectivity,
    decor_rdp_per_round,
)
from fedlearn.vfl import (
    ECDHPSIParty,
    LeakageAuditGate,
    LinearSplitBottom,
    LogisticSplitTop,
    P256Point,
    VFLDefenseConfig,
    VerticalSplitTrainer,
    audit_vfl_leakage,
    label_leak_auc,
    run_ecdh_psi,
)
from fedlearn.vfl.ecdh_psi import P256_INFINITY, _ORDER, _scalar_mul, hash_to_p256


def _run_clean_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


# ==============================================================================
# VFL: Zero Crypto/torch/scipy, ECDH-PSI Blinding, Leakage Audit & RR-with-Prior
# ==============================================================================


def test_vfl_all_exports_zero_crypto_torch_scipy_subprocess():
    """Importing and running ALL public VFL symbols loads zero Crypto/torch/scipy."""
    script = (
        "import sys, numpy as np\n"
        "import fedlearn.vfl as vfl\n"
        "for name in vfl.__all__:\n"
        "    assert hasattr(vfl, name)\n"
        "rng = np.random.default_rng(7)\n"
        "x0 = rng.normal(size=(24, 3))\n"
        "x1 = rng.normal(size=(24, 3))\n"
        "y_mc = np.array([0, 1, 2] * 8, dtype=np.int64)\n"
        "metrics = vfl.audit_vfl_leakage(x0, y_mc)\n"
        "assert 'grad_label_dcor' in metrics\n"
        "gate = vfl.LeakageAuditGate(mode='observe')\n"
        "verdict = gate.evaluate(x0, y_mc)\n"
        "assert set(verdict.keys()) == {'exceeded', 'warnings', 'metrics'}\n"
        "cfg = vfl.VFLDefenseConfig(mode='rr_with_prior', rr_epsilon=1.5)\n"
        "tr = vfl.VerticalSplitTrainer(\n"
        "    [vfl.LinearSplitBottom(3, 2, seed=0), vfl.LinearSplitBottom(3, 2, seed=1)],\n"
        "    vfl.LogisticSplitTop([2, 2], num_classes=3, seed=2),\n"
        "    defense=cfg,\n"
        "    seed=3,\n"
        ")\n"
        "hist = tr.fit([x0, x1], y_mc, epochs=2, batch_size=12, compute_leakage=True)\n"
        "assert len(hist) == 2 and 'leakage' in hist[0]\n"
        "a, b = vfl.run_ecdh_psi(['id1', 'id2'], ['id2', 'id3'])\n"
        "assert a.intersection_size == 1 and a.protocol_digest == b.protocol_digest\n"
        "assert 'Crypto' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
    )
    proc = _run_clean_python(script)
    assert proc.returncode == 0, proc.stderr


def test_ecdh_psi_scalar_blinding_correctness_and_zero_order_invariance():
    """ECDHPSIParty scalar blinding preserves exact P-256 curve arithmetic and unit cases."""
    pt = hash_to_p256("entity-alpha")
    assert _scalar_mul(0, pt).is_point_at_infinity()
    assert _scalar_mul(_ORDER, pt).is_point_at_infinity()
    assert _scalar_mul(7, P256_INFINITY).is_point_at_infinity()

    gx = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
    gy = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5
    g_pt = P256Point(gx, gy)
    assert _scalar_mul(-1, g_pt) == P256Point(gx, 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF - gy)

    scalar_a = 0x123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0
    scalar_b = 0x0FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210FEDCBA987654321
    ids_a = ["u1", "u2", "u3"]
    ids_b = ["u3", "u1", "u4"]

    party_a1 = ECDHPSIParty(ids_a, scalar=scalar_a, seed=9)
    party_a2 = ECDHPSIParty(ids_a, scalar=scalar_a, seed=9)
    # Independent fresh random blinding draws must produce identical SEC1 blinded points.
    blind_a1 = party_a1.blind_local()
    blind_a2 = party_a2.blind_local()
    assert blind_a1 == blind_a2

    party_b = ECDHPSIParty(ids_b, scalar=scalar_b, seed=4)
    double_a_from_b1 = party_b.double_blind(blind_a1)
    double_a_from_b2 = party_b.double_blind(blind_a2)
    assert double_a_from_b1 == double_a_from_b2

    double_b = party_a1.double_blind(party_b.blind_local())
    al_a = party_a1.align_from_double_blinded(double_a_from_b1, double_b)
    al_b = party_b.align_from_double_blinded(double_b, double_a_from_b1)
    assert [ids_a[i] for i in al_a.local_indices] == [ids_b[j] for j in al_b.local_indices]
    assert al_a.intersection_size == 2 and al_a.protocol_digest == al_b.protocol_digest


def test_audit_vfl_leakage_multiclass_cap_dcor_isotropy_and_se3():
    """Verify O(N) cap at N=4096, one-hot U-centered dCor, rank-bounded isotropy, and SE-3 checks."""
    rng = np.random.default_rng(101)

    # Large N=4096 capped at max_audit_samples=512 (no (B, B, d) OOM)
    n_large, dim = 4096, 16
    y_large = rng.integers(0, 4, size=n_large)
    centers = rng.normal(0.0, 3.0, size=(4, dim))
    g_leaky = centers[y_large] + rng.normal(0.0, 0.15, size=(n_large, dim))

    res_leaky = audit_vfl_leakage(g_leaky, y_large, max_audit_samples=512, seed=0)
    assert set(res_leaky.keys()) == {
        "norm_auc",
        "direction_auc",
        "spectral_auc",
        "grad_norm_cov",
        "grad_isotropy_ratio",
        "grad_label_dcor",
    }
    assert res_leaky["direction_auc"] > 0.92
    assert res_leaky["spectral_auc"] > 0.80
    assert res_leaky["grad_label_dcor"] > 0.70

    # Permutation invariance for nominal multiclass Y in U-centered dCor
    perm_map = np.array([2, 3, 0, 1])
    res_permuted = audit_vfl_leakage(g_leaky, perm_map[y_large], max_audit_samples=512, seed=0)
    assert res_permuted["grad_label_dcor"] == pytest.approx(res_leaky["grad_label_dcor"], rel=1e-12)
    assert res_permuted["direction_auc"] == pytest.approx(res_leaky["direction_auc"], rel=1e-12)

    # Independent Gaussian gradients -> low dCor clamped >= 0.0 and high rank-bounded isotropy
    g_indep = rng.normal(0.0, 1.0, size=(256, 8))
    y_indep = rng.integers(0, 3, size=256)
    res_indep = audit_vfl_leakage(g_indep, y_indep, max_audit_samples=256, seed=0)
    assert 0.0 <= res_indep["grad_label_dcor"] < 0.25
    assert res_indep["grad_isotropy_ratio"] > 0.30

    # Rank-bounded isotropy when B < d (e.g., B=16, d=64 => r = min(15, 64) = 15, non-zero!)
    g_high_dim = rng.normal(0.0, 1.0, size=(16, 64))
    y_high_dim = np.array([0, 1, 2, 3] * 4)
    res_hd = audit_vfl_leakage(g_high_dim, y_high_dim)
    assert res_hd["grad_isotropy_ratio"] > 0.05

    # Strictly rank-1 gradients => grad_isotropy_ratio == 0.0
    g_rank1 = np.outer(np.linspace(-2.0, 2.0, 20), np.array([1.0, -0.5, 0.25, 0.0]))
    y_rank1 = (np.arange(20) >= 10).astype(np.int64)
    res_r1 = audit_vfl_leakage(g_rank1, y_rank1)
    assert res_r1["grad_isotropy_ratio"] == pytest.approx(0.0, abs=1e-12)

    # Binary parity with label_leak_auc
    bin_ref = label_leak_auc(g_rank1, y_rank1)
    assert res_r1["norm_auc"] == pytest.approx(bin_ref["norm_auc"])
    assert res_r1["direction_auc"] == pytest.approx(bin_ref["direction_auc"])

    # Exact B=4 U-centered dCor == 1.0 for deterministic nominal pairing & clamping >= 0
    g_b4 = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    y_b4 = np.array([2, 2, 5, 5])
    assert audit_vfl_leakage(g_b4, y_b4)["grad_label_dcor"] == pytest.approx(1.0, abs=1e-12)
    g_b4_indep = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert audit_vfl_leakage(g_b4_indep, y_b4)["grad_label_dcor"] >= 0.0

    # Safe fallbacks for B < 2, B < 4, single class, and zero gradients
    for g_edge, y_edge in (
        (np.zeros((0, 4)), np.zeros(0, dtype=np.int64)),
        (np.ones((1, 4)), np.zeros(1, dtype=np.int64)),
        (np.zeros((8, 4)), np.array([0, 1] * 4)),
        (rng.normal(size=(8, 4)), np.zeros(8, dtype=np.int64)),
        (rng.normal(size=(3, 4)), np.array([0, 1, 2])),
    ):
        m_edge = audit_vfl_leakage(g_edge, y_edge)
        assert all(math.isfinite(v) for v in m_edge.values())
        assert m_edge["grad_label_dcor"] == 0.0 or g_edge.shape[0] >= 4

    # SE-3 NaN/Inf rejection even beyond max_audit_samples cap
    for bad in (float("nan"), float("inf"), float("-inf")):
        g_tail_bad = np.ones((600, 4), dtype=np.float64)
        g_tail_bad[590, 2] = bad
        with pytest.raises(ValueError, match="non-finite"):
            audit_vfl_leakage(g_tail_bad, np.zeros(600, dtype=np.int64), max_audit_samples=16)
        with pytest.raises(ValueError, match="non-finite"):
            audit_vfl_leakage(np.ones((4, 2)), np.array([0.0, 1.0, bad, 0.0]))
    with pytest.raises(ValueError, match="max_audit_samples"):
        audit_vfl_leakage(np.ones((4, 2)), np.array([0, 1, 0, 1]), max_audit_samples=0)


def test_leakage_audit_gate_observe_zero_mutation():
    """LeakageAuditGate operates strictly in passive 'observe' mode with zero input mutation."""
    rng = np.random.default_rng(17)
    g_leaky = np.vstack([rng.normal(-2.0, 0.1, (20, 4)), rng.normal(2.0, 0.1, (20, 4)), rng.normal(0.0, 0.1, (20, 4))])
    y_leaky = np.array([0] * 20 + [1] * 20 + [2] * 20, dtype=np.int64)
    g_snap = g_leaky.copy()
    y_snap = y_leaky.copy()

    gate = LeakageAuditGate(mode="observe", max_auc=0.75, max_dcor=0.35)
    res_high = gate.evaluate(g_leaky, y_leaky)
    assert res_high["exceeded"] is True
    assert len(res_high["warnings"]) >= 1
    assert np.array_equal(g_leaky, g_snap)
    assert np.array_equal(y_leaky, y_snap)

    g_clean = rng.normal(0.0, 1.0, (120, 4))
    y_clean = rng.integers(0, 3, size=120)
    res_low = gate.observe(g_clean, y_clean)
    assert res_low["exceeded"] is False
    assert res_low["warnings"] == []

    with pytest.raises(ValueError, match="observe"):
        LeakageAuditGate(mode="block")  # type: ignore[arg-type]


def test_splitnn_multiclass_compute_leakage_once_per_epoch_and_rr_with_prior(monkeypatch):
    """VerticalSplitTrainer.fit runs audit once per epoch (no remainder-batch bias) and RR once per fit."""
    assert VFLDefenseConfig().mode == "none"

    rng = np.random.default_rng(55)
    n = 66  # batch_size=32 => 2 full batches (32, 32) + 1 tiny remainder batch (2)
    x0 = rng.normal(size=(n, 3))
    x1 = rng.normal(size=(n, 3))
    logits = np.column_stack([1.8 * x0[:, 0], 1.8 * x1[:, 1], -1.5 * (x0[:, 2] + x1[:, 2])])
    y_mc = np.argmax(logits, axis=1)

    audit_calls: list[int] = []
    orig_audit = splitnn_mod.audit_vfl_leakage

    def _spy_audit(grads_or_embeds, labels, **kwargs):
        audit_calls.append(grads_or_embeds.shape[0])
        return orig_audit(grads_or_embeds, labels, **kwargs)

    monkeypatch.setattr(splitnn_mod, "audit_vfl_leakage", _spy_audit)

    trainer_mc = VerticalSplitTrainer(
        [LinearSplitBottom(3, 4, seed=1), LinearSplitBottom(3, 4, seed=2)],
        LogisticSplitTop([4, 4], num_classes=3, seed=3),
        defense=VFLDefenseConfig(mode="dp_grad", grad_clip_norm=2.0, grad_noise_std=0.01, audit_max_samples=512),
        lr=0.2,
        seed=9,
        active_party=0,
    )
    hist = trainer_mc.fit([x0, x1], y_mc, epochs=4, batch_size=32, compute_leakage=True)
    assert len(hist) == 4
    assert len(audit_calls) == 4  # strictly once per epoch (NOT 3*4=12 per batch)
    assert all(sz == 64 for sz in audit_calls)  # full batches 32+32, excludes 2-sample remainder
    for row in hist:
        assert "leakage" in row
        assert set(row["leakage"].keys()) == {
            "norm_auc",
            "direction_auc",
            "spectral_auc",
            "grad_norm_cov",
            "grad_isotropy_ratio",
            "grad_label_dcor",
        }

    # Verify rr_with_prior runs ONLY ONCE before epoch loop, does not mutate y, and warns on direct train_step
    rr_calls: list[dict] = []
    orig_rr = splitnn_mod.rr_with_prior

    def _spy_rr(labels, epsilon, num_classes=2, prior=None, rng=None):
        rr_calls.append({"n": len(labels), "eps": epsilon, "k": num_classes, "prior": prior})
        return orig_rr(labels, epsilon=epsilon, num_classes=num_classes, prior=prior, rng=rng)

    monkeypatch.setattr(splitnn_mod, "rr_with_prior", _spy_rr)

    y_skewed = np.array([0] * 50 + [1] * 8 + [2] * 8, dtype=np.int64)
    y_snap = y_skewed.copy()
    rr_cfg = VFLDefenseConfig(mode="rr_with_prior", rr_epsilon=1.2)
    trainer_rr = VerticalSplitTrainer(
        [LinearSplitBottom(3, 4, seed=4), LinearSplitBottom(3, 4, seed=5)],
        LogisticSplitTop([4, 4], num_classes=3, seed=6),
        defense=rr_cfg,
        lr=0.15,
        seed=10,
        active_party=0,
    )
    hist_rr = trainer_rr.fit([x0, x1], y_skewed, epochs=5, batch_size=22, compute_leakage=True)
    assert len(hist_rr) == 5
    assert len(rr_calls) == 1
    assert rr_calls[0]["prior"] is None  # never inferred from private labels
    assert np.array_equal(y_skewed, y_snap)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer_rr.train_step([x0[:8], x1[:8]], y_skewed[:8])
    assert any(issubclass(w.category, UserWarning) for w in caught)

    # VFLDefenseConfig validation for new fields
    with pytest.raises(ValueError, match="rr_epsilon"):
        VFLDefenseConfig(mode="rr_with_prior")
    with pytest.raises(ValueError, match="rr_epsilon"):
        VFLDefenseConfig(mode="rr_with_prior", rr_epsilon=0.0)
    with pytest.raises(ValueError, match="rr_prior"):
        VFLDefenseConfig(mode="rr_with_prior", rr_epsilon=1.0, rr_prior=(0.5, float("nan")))
    with pytest.raises(ValueError, match="audit_max_samples"):
        VFLDefenseConfig(audit_max_samples=0)


# ==============================================================================
# FedRAG: Two-Tier Privacy Ledger, Locked/Cached Centroid, DistanceDP Query
# ==============================================================================


def test_fedrag_two_tier_ledger_atomic_record_and_locked_cached_centroid():
    """Verify two-tier lifetime/epoch ledger, atomic record(), and locked memoized coarse_centroid."""
    ledger = IndividualPrivacyLedger(max_doc_epsilon=6.0, epoch_doc_epsilon=2.0)
    assert ledger.epoch == 0
    assert ledger.is_eligible("d1", 2.0)
    assert ledger.epoch_remaining("d1") == pytest.approx(2.0)
    assert not ledger.is_epoch_throttled("d1")

    ledger.record(["d1"], 2.0)
    assert ledger.spent("d1") == pytest.approx(2.0)
    assert ledger.remaining("d1") == pytest.approx(4.0)
    assert ledger.epoch_remaining("d1") == 0.0
    assert ledger.is_epoch_throttled("d1")
    assert not ledger.is_retired("d1")
    assert not ledger.is_eligible("d1", 0.5)

    # Atomic record(): failure on d1 must NOT charge d2
    with pytest.raises(ValueError, match="epoch privacy budget"):
        ledger.record(["d2", "d1"], 1.0)
    assert ledger.spent("d2") == 0.0
    assert ledger.epoch_spent("d2") == 0.0

    # advance_epoch() resets ONLY _epoch_spent, preserving lifetime _spent & _retired
    assert ledger.advance_epoch() == 1
    assert not ledger.is_epoch_throttled("d1")
    assert ledger.spent("d1") == pytest.approx(2.0)
    assert ledger.epoch_remaining("d1") == pytest.approx(2.0)
    ledger.record(["d1"], 2.0)
    assert ledger.advance_epoch() == 2
    ledger.record(["d1"], 2.0)
    assert ledger.is_retired("d1")
    assert ledger.remaining("d1") == 0.0
    assert ledger.epoch_remaining("d1") == 0.0
    ledger.advance_epoch()
    assert ledger.is_retired("d1")  # permanent retirement survives epoch advances!

    # Locked memoized coarse_centroid prevents noise averaging within an epoch/version
    silo_ledger = IndividualPrivacyLedger(max_doc_epsilon=10.0, epoch_doc_epsilon=3.0)
    silo = LocalVectorSilo(
        "silo_memo",
        [DocumentChunk("c1", "alpha", [1.0, 0.0, 0.0]), DocumentChunk("c2", "beta", [0.0, 1.0, 0.0])],
        ledger=silo_ledger,
        seed=12,
    )
    c_ep0_a = silo.coarse_centroid(noise_std=0.2)
    c_ep0_b = silo.coarse_centroid(noise_std=0.2)
    assert np.array_equal(c_ep0_a, c_ep0_b)

    # Mutating caller copy cannot corrupt internal memoized centroid
    c_ep0_a[0] = 999.0
    assert np.array_equal(silo.coarse_centroid(noise_std=0.2), c_ep0_b)

    # Advancing epoch refreshes perturbed centroid draw
    silo_ledger.advance_epoch()
    c_ep1 = silo.coarse_centroid(noise_std=0.2)
    assert not np.array_equal(c_ep0_b, c_ep1)

    # Adding chunk bumps index_version and refreshes centroid; concurrency under RLock stays safe
    silo.add_chunk(DocumentChunk("c3", "gamma", [0.0, 0.0, 1.0]))
    c_v2 = silo.coarse_centroid(noise_std=0.2)
    assert not np.array_equal(c_ep1, c_v2)

    with ThreadPoolExecutor(max_workers=8) as pool:
        centroids = list(pool.map(lambda _: silo.coarse_centroid(noise_std=0.2), range(16)))
    assert all(np.array_equal(c, c_v2) for c in centroids)
    assert len(silo) == 3

    with pytest.raises(ValueError, match="epoch_doc_epsilon"):
        IndividualPrivacyLedger(max_doc_epsilon=5.0, epoch_doc_epsilon=0.0)


def test_fedrag_coordinator_distance_dp_single_draw_routing_and_query_parity():
    """FederatedRAGCoordinator draws DistanceDP noise once per retrieve() and shares q_dp."""
    seen_route_vectors: list[np.ndarray] = []
    seen_query_vectors: list[np.ndarray] = []

    class _SpySilo:
        def __init__(self, silo_id: str, centroid: list[float]) -> None:
            self.silo_id = silo_id
            self._centroid = np.asarray(centroid, dtype=np.float64)

        def coarse_centroid(self, noise_std: float = 0.05) -> np.ndarray:
            return self._centroid.copy()

        def query(self, query_vec, k: int = 5, epsilon: float = 1.0):
            arr = np.asarray(query_vec, dtype=np.float64).copy()
            if k == 99:  # unused marker
                seen_route_vectors.append(arr)
            seen_query_vectors.append(arr)
            return [RankedHit(self.silo_id, "h1", "shared evidence", 1)]

    s1 = _SpySilo("s1", [1.0, 0.0, 0.0, 0.0])
    s2 = _SpySilo("s2", [0.8, 0.6, 0.0, 0.0])
    coord = FederatedRAGCoordinator(
        [s1, s2],
        centroid_noise_std=0.0,
        query_noise_std=0.25,
        min_silo_quorum=1,
        seed=42,
    )

    orig_route = coord.route_top_silos

    def _spy_route(query_vec, *, top_silos=None, noise_std=None):
        seen_route_vectors.append(np.asarray(query_vec, dtype=np.float64).copy())
        return orig_route(query_vec, top_silos=top_silos, noise_std=noise_std)

    coord.route_top_silos = _spy_route  # type: ignore[method-assign]

    raw_q = np.array([3.0, 4.0, 0.0, 0.0])  # non-unit input must be normalized first
    coord.retrieve(raw_q, top_n=2, k_per_silo=2, epsilon=1.0, top_silos=2)

    assert len(seen_route_vectors) == 1
    assert len(seen_query_vectors) == 2
    q_dp_route = seen_route_vectors[0]
    assert np.linalg.norm(q_dp_route) == pytest.approx(1.0, abs=1e-12)
    assert not np.allclose(q_dp_route, raw_q / np.linalg.norm(raw_q))
    for q_silo in seen_query_vectors:
        assert np.array_equal(q_silo, q_dp_route)

    # Second retrieve() draws fresh DistanceDP noise
    coord.retrieve(raw_q, top_n=2, k_per_silo=2, epsilon=1.0, top_silos=2)
    assert not np.allclose(seen_route_vectors[1], q_dp_route)

    with pytest.raises(ValueError, match="query_noise_std"):
        FederatedRAGCoordinator([s1], query_noise_std=-0.1)
    with pytest.raises(ValueError, match="query_noise_std"):
        FederatedRAGCoordinator([s1], query_noise_std=float("nan"))


# ==============================================================================
# Topology: Zero-Torch SpectralTopologyAdvisor & Realized-Adj DecorSporadicGossip
# ==============================================================================


def test_topology_spectral_advisor_zero_torch_scipy_subprocess():
    """SpectralTopologyAdvisor runs pure NumPy analysis without importing torch or scipy."""
    script = (
        "import sys, numpy as np\n"
        "from fedlearn.topology import SpectralTopologyAdvisor\n"
        "star_5 = np.zeros((5, 5))\n"
        "star_5[0, 1:] = 1.0; star_5[1:, 0] = 1.0\n"
        "report = SpectralTopologyAdvisor.analyze_topology(\n"
        "    star_5, sigma_ind=0.8, sigma_cor=1.5, threat='honest_but_curious'\n"
        ")\n"
        "assert report['hbc_collapse'] is True\n"
        "assert report['critical_vertices'] == [0]\n"
        "assert report['projected_hbc_collapse'] is False\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'scipy' not in sys.modules\n"
    )
    proc = _run_clean_python(script)
    assert proc.returncode == 0, proc.stderr


def test_spectral_topology_advisor_hbc_collapse_and_chord_recommendations():
    """SpectralTopologyAdvisor detects star_5/path_5 HBC collapse and resolves it via greedy chords."""
    star_5 = np.zeros((5, 5), dtype=float)
    star_5[0, 1:] = 1.0
    star_5[1:, 0] = 1.0

    path_5 = np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1)
    cycle_4 = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
    complete_5 = np.ones((5, 5), dtype=float) - np.eye(5)

    advisor = SpectralTopologyAdvisor(max_chords=3)
    rep_star = advisor.analyze_topology(star_5, sigma_ind=0.7, sigma_cor=1.5, threat="honest_but_curious")
    assert rep_star["advisory"] is True
    assert rep_star["fiedler_value"] == pytest.approx(1.0)
    assert rep_star["mh_spectral_gap"] == pytest.approx(0.2, abs=1e-9)
    assert rep_star["hbc_collapse"] is True
    assert rep_star["critical_vertices"] == [0]
    assert rep_star["min_hbc_fiedler"] == pytest.approx(0.0)
    assert len(rep_star["recommended_chords"]) == 3
    assert rep_star["projected_hbc_collapse"] is False
    assert rep_star["projected_fiedler"] > rep_star["fiedler_value"]

    # Applying recommended chords to star_5 removes HBC collapse in real graph
    aug_star = star_5.copy()
    for u, v in rep_star["recommended_chords"]:
        aug_star[u, v] = 1.0
        aug_star[v, u] = 1.0
    rep_star_after = advisor.analyze_topology(aug_star, sigma_ind=0.7, sigma_cor=1.5, threat="honest_but_curious")
    assert rep_star_after["hbc_collapse"] is False
    assert rep_star_after["rdp_honest_but_curious_alpha2"] < rep_star["rdp_honest_but_curious_alpha2"]

    # path_5 resolves HBC collapse in 1 chord (0, 4) -> cycle_5
    rep_path = SpectralTopologyAdvisor.analyze_topology(path_5, sigma_ind=0.8, sigma_cor=1.5, threat="honest_but_curious")
    assert rep_path["hbc_collapse"] is True
    assert rep_path["critical_vertices"] == [1, 2, 3]
    assert rep_path["recommended_chords"][0] == (0, 4)
    assert rep_path["projected_hbc_collapse"] is False
    assert rep_path["projected_fiedler"] > algebraic_connectivity(path_5)

    # Healthy topologies require no chords and show no HBC collapse
    rep_c4 = advisor.analyze_topology(cycle_4, sigma_ind=0.8, sigma_cor=1.5, threat="honest_but_curious")
    assert rep_c4["hbc_collapse"] is False
    assert rep_c4["recommended_chords"] == []
    rep_k5 = advisor.analyze_topology(complete_5, sigma_ind=0.8, sigma_cor=1.5)
    assert rep_k5["hbc_collapse"] is False
    assert rep_k5["recommended_chords"] == []


def test_decor_sporadic_gossip_odometer_strict_dp_and_csprng_unseeded(monkeypatch):
    """Verify realized-sym_adj RDP odometer, strict_dp guards, and CSPRNG unseeded xi."""
    cycle_4 = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
    orders = (2.0, 4.0, 8.0)

    # 1. Default strict_dp=False preserves sigma_ind=0.0 recording math.inf on active step
    g_zero = DecorSporadicGossip(cycle_4, clip_norm=1.0, sigma_ind=0.0, sigma_cor=1.0, orders=orders, seed=5)
    models = [torch.zeros(4, dtype=torch.float64) for _ in range(4)]
    grads = [torch.ones(4, dtype=torch.float64) for _ in range(4)]
    # Inactive compute step records 0.0 RDP
    g_zero.step(models, grads, lr=0.1, round_idx=0, comp_mask=[False, False, False, False])
    assert g_zero.rdp == [0.0, 0.0, 0.0]
    # Active compute step with sigma_ind=0.0 records math.inf
    g_zero.step(models, grads, lr=0.1, round_idx=1)
    assert g_zero.rdp == [math.inf, math.inf, math.inf]

    # 2. strict_dp=True rejects sigma_ind <= 0.0 and duplicate round_idx nonce reuse
    with pytest.raises(ValueError, match="sigma_ind > 0"):
        DecorSporadicGossip(cycle_4, clip_norm=1.0, sigma_ind=0.0, sigma_cor=1.0, strict_dp=True)

    g_strict = DecorSporadicGossip(
        cycle_4, clip_norm=1.0, sigma_ind=0.8, sigma_cor=1.5, orders=orders, strict_dp=True, seed=7
    )
    g_strict.step(models, grads, lr=0.1, round_idx=0)
    dropped_edge_adj = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=float)
    g_strict.step(models, grads, lr=0.1, round_idx=1, active_adj=dropped_edge_adj)

    expected_full = decor_rdp_per_round(cycle_4, 1.0, 0.8, 1.5, orders=orders)
    expected_dropped = decor_rdp_per_round(dropped_edge_adj, 1.0, 0.8, 1.5, orders=orders)
    # Dropped edge reduces algebraic connectivity => strictly higher per-step RDP than full graph
    assert all(d > f for d, f in zip(expected_dropped, expected_full))
    assert g_strict.cumulative_rdp == pytest.approx([f + d for f, d in zip(expected_full, expected_dropped)])
    eps, best_alpha = g_strict.get_privacy_spent(delta=1e-5)
    assert math.isfinite(eps) and eps > 0.0 and best_alpha in orders

    # Duplicate round_idx rejected under strict_dp=True
    with pytest.raises(ValueError, match="Duplicate round_idx"):
        g_strict.step(models, grads, lr=0.1, round_idx=1)

    # 3. Default seed=None uses secrets.randbits(64) and os.urandom CSPRNG for independent xi noise
    urandom_calls = 0
    orig_urandom = os.urandom

    def _spy_urandom(nbytes: int) -> bytes:
        nonlocal urandom_calls
        urandom_calls += 1
        return orig_urandom(nbytes)

    monkeypatch.setattr(os, "urandom", _spy_urandom)
    g_unseeded_a = DecorSporadicGossip(cycle_4, clip_norm=1.0, sigma_ind=1.0, sigma_cor=1.0)
    g_unseeded_b = DecorSporadicGossip(cycle_4, clip_norm=1.0, sigma_ind=1.0, sigma_cor=1.0)
    assert g_unseeded_a.seed != g_unseeded_b.seed

    zero_grads = [torch.zeros(6, dtype=torch.float64) for _ in range(4)]
    zero_models = [torch.zeros(6, dtype=torch.float64) for _ in range(4)]
    out_a = g_unseeded_a.step(zero_models, zero_grads, lr=0.5, round_idx=0)
    out_b = g_unseeded_b.step(zero_models, zero_grads, lr=0.5, round_idx=0)
    assert urandom_calls >= 8  # 4 active nodes * 2 instances
    assert not torch.allclose(torch.stack(out_a), torch.stack(out_b))
    # Correlated edge noise still cancels strictly across the network
    assert g_unseeded_a.last_correlated_noise is not None
    assert torch.allclose(g_unseeded_a.last_correlated_noise.sum(dim=0), torch.zeros(6, dtype=torch.float64), atol=1e-12)
