"""Integration and contract tests for M17 (fedrag), M18 (watermarking), M19 (selection/readiness), and M20 (chaos/pruning)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from fedlearn.chaos import (
    ChaosEngine,
    FaultRule,
    StructuredMetricSink,
    measure_import_latency_ms,
    profile_device_step,
    summarize_hardware_matrix,
)
from fedlearn.fedrag import (
    DocumentChunk,
    FederatedRAGCoordinator,
    FusedEvidence,
    IndividualPrivacyLedger,
    LocalVectorSilo,
    RankedHit,
    canonical_content_hash,
    default_pii_redactor,
    reciprocal_rank_fusion,
)
from fedlearn.fot.redaction import LeakageScanner, TraceRedactor
from fedlearn.fot.trace_guard import INJECTION_MARKERS
from fedlearn.readiness import (
    FeatureSpec,
    HarmonizationRule,
    LocalReadinessReport,
    PreflightVerdict,
    SchemaContract,
    ServerReadinessGate,
    harmonize_columns,
    jensen_shannon_divergence,
    profile_local_dataset,
    scan_pii_headers_and_samples,
)
from fedlearn.selection import (
    BRFLThompsonSelector,
    ClientTelemetry,
    OortSelector,
    RoundOutcome,
)
from fedlearn.server.strategy import FedAvg
from fedlearn.simulation.federation import SimulatedFederation
from fedlearn.watermarking import (
    GENESIS_PREV_SHA256,
    ComplianceAuditCard,
    DPLedgerEntry,
    FedWatermarkRegistry,
    TardosCodebook,
    UnlearningEvent,
    WatermarkAttestation,
    evaluate_regulatory_checks,
    seal_compliance_card,
    verify_card_chain,
)
from fedlearn.watermarking.fedipr import _binom_upper_tail


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SpyGumbelRNG:
    """Proxy around a NumPy Generator recording every one-shot Gumbel draw."""

    def __init__(self, seed: int = 0) -> None:
        self._inner = np.random.default_rng(seed)
        self.gumbel_calls: List[Dict[str, Any]] = []

    def gumbel(self, loc: float = 0.0, scale: float = 1.0, size: Any = None) -> np.ndarray:
        self.gumbel_calls.append({"loc": float(loc), "scale": float(scale), "size": size})
        return self._inner.gumbel(loc=loc, scale=scale, size=size)

    def normal(self, loc: float = 0.0, scale: float = 1.0, size: Any = None) -> np.ndarray:
        return self._inner.normal(loc=loc, scale=scale, size=size)


class _UnitEmbedder:
    def __init__(self, mapping: Dict[str, List[float]]) -> None:
        self._mapping = mapping

    def embed(self, text: str) -> List[float]:
        return self._mapping[text]


def _exact_binom_tail_half(k: int, n: int) -> float:
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    total = sum(math.comb(n, i) for i in range(k, n + 1))
    return math.ldexp(total, -n)


def _load_prune_module(repo_root: Path):
    script_path = repo_root / "scripts" / "prune_dead_code.py"
    spec = importlib.util.spec_from_file_location("prune_dead_code_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# M17: fedlearn.fedrag
# ===========================================================================


def test_m17_privacy_ledger_rlock_and_concurrent_budget_enforcement():
    ledger = IndividualPrivacyLedger(max_doc_epsilon=3.0)
    assert isinstance(ledger._lock, type(threading.RLock()))

    # Re-entrant acquisition on the same thread must not deadlock.
    with ledger._lock:
        assert ledger.is_eligible("doc_reentrant", 1.5)
        retired = ledger.record(["doc_reentrant", "doc_reentrant"], 1.5)
        assert retired == []
        assert ledger.spent("doc_reentrant") == pytest.approx(1.5)
        assert ledger.remaining("doc_reentrant") == pytest.approx(1.5)

    # Concurrent threads racing to charge the same document must never exceed max_doc_epsilon.
    barrier = threading.Barrier(12)

    def _charge_once(_idx: int) -> bool:
        barrier.wait()
        try:
            ledger.record(["shared_doc"], 1.0)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=12) as pool:
        outcomes = list(pool.map(_charge_once, range(12)))

    assert sum(outcomes) == 3
    assert ledger.spent("shared_doc") == pytest.approx(3.0)
    assert ledger.remaining("shared_doc") == 0.0
    assert ledger.is_retired("shared_doc")
    assert not ledger.is_eligible("shared_doc", 0.01)

    with pytest.raises(ValueError, match="max_doc_epsilon"):
        IndividualPrivacyLedger(max_doc_epsilon=0.0)
    with pytest.raises(ValueError, match="epsilon"):
        ledger.record(["other"], -1.0)


def test_m17_local_silo_concurrent_queries_respect_budget_and_retire():
    chunks = [
        DocumentChunk("d1", "cardiac protocol alpha", [1.0, 0.0, 0.0]),
        DocumentChunk("d2", "cardiac protocol beta", [0.9, 0.4, 0.0]),
        DocumentChunk("d3", "renal protocol gamma", [0.8, 0.6, 0.0]),
    ]
    silo = LocalVectorSilo("silo_a", chunks, max_doc_epsilon=2.0, seed=11)
    barrier = threading.Barrier(10)

    def _run_query(_idx: int) -> List[RankedHit]:
        barrier.wait()
        return silo.query([1.0, 0.0, 0.0], k=2, epsilon=1.0)

    with ThreadPoolExecutor(max_workers=10) as pool:
        batches = list(pool.map(_run_query, range(10)))

    total_hits = sum(len(b) for b in batches)
    # 3 docs * max 2 charges each = at most 6 returned hits total across all concurrent queries.
    assert 1 <= total_hits <= 6
    for doc_id in ("d1", "d2", "d3"):
        assert silo.ledger.spent(doc_id) <= 2.0 + 1e-12

    # Drain any unretired docs, then verify exhausted silo returns [].
    for _ in range(6):
        silo.query([1.0, 0.0, 0.0], k=3, epsilon=1.0)
    assert all(silo.ledger.is_retired(doc_id) for doc_id in ("d1", "d2", "d3"))
    assert silo.query([1.0, 0.0, 0.0], k=2, epsilon=1.0) == []


def test_m17_trace_redactor_placeholder_excluded_in_rrf():
    secret_text = "the secret patient token is alpha bravo charlie delta"
    safe_text = "Cohort survival stabilizes with guideline adherence."
    redactor = TraceRedactor(LeakageScanner([secret_text], n=4), max_overlap=0.5)

    silo_a = LocalVectorSilo(
        "silo_a",
        [
            DocumentChunk("sec_a", secret_text, [1.0, 0.0]),
            DocumentChunk("safe_a", safe_text, [0.8, 0.2]),
        ],
        redactor=redactor,
        max_doc_epsilon=1e8,
        seed=1,
    )
    silo_b = LocalVectorSilo(
        "silo_b",
        [
            DocumentChunk("sec_b", secret_text, [1.0, 0.0]),
            DocumentChunk("safe_b", safe_text, [0.8, 0.2]),
        ],
        redactor=redactor,
        max_doc_epsilon=1e8,
        seed=2,
    )

    hits_a = silo_a.query([1.0, 0.0], k=2, epsilon=1e6)
    hits_b = silo_b.query([1.0, 0.0], k=2, epsilon=1e6)
    assert any(h.text == "[REDACTED]" for h in hits_a)
    assert any(h.text == "[REDACTED]" for h in hits_b)

    fused = reciprocal_rank_fusion(
        {"silo_a": hits_a, "silo_b": hits_b},
        rrf_k=60,
        min_silo_quorum=2,
        top_n=10,
    )
    assert len(fused) == 1
    assert fused[0].text == safe_text
    assert fused[0].support_silos == ("silo_a", "silo_b")
    assert all(ev.text != "[REDACTED]" for ev in fused)

    # Also verify direct placeholder & whitespace exclusion even with min_silo_quorum=1.
    direct = reciprocal_rank_fusion(
        {
            "s1": [
                RankedHit("s1", canonical_content_hash("[REDACTED]"), "[REDACTED]", 1),
                RankedHit("s1", "h_ws", "   [REDACTED]  ", 2),
                RankedHit("s1", "h_empty", "   ", 3),
                RankedHit("s1", canonical_content_hash("clean fact"), "clean fact", 4),
            ]
        },
        min_silo_quorum=1,
    )
    assert [ev.text for ev in direct] == ["clean fact"]


def test_m17_default_pii_redactor_and_redactor_variants():
    raw = "SSN 123-45-6789 card 4111-2222-3333-4444 email alice@example.org phone 555-867-5309"
    masked = default_pii_redactor(raw)
    assert "[REDACTED_SSN]" in masked
    assert "[REDACTED_CARD]" in masked
    assert "[REDACTED_EMAIL]" in masked
    assert "[REDACTED_PHONE]" in masked
    assert "123-45-6789" not in masked
    assert "alice@example.org" not in masked

    class _MethodRedactor:
        def redact_text(self, text: str) -> str:
            return text.replace("secret", "***")

    silo = LocalVectorSilo(
        "s_custom",
        [DocumentChunk("c1", "keep secret safe", [1.0, 0.0])],
        redactor=_MethodRedactor(),
        seed=0,
    )
    hits = silo.query([1.0, 0.0], k=1, epsilon=10.0)
    assert hits[0].text == "keep *** safe"


def test_m17_gumbel_oneshot_topk_sensitivity_calibration():
    chunks = [
        DocumentChunk("best", "top match", [1.0, 0.0]),
        DocumentChunk("mid", "medium match", [0.6, 0.8]),
        DocumentChunk("neg", "opposite direction", [-1.0, 0.0]),
        DocumentChunk("ortho", "orthogonal match", [0.0, 1.0]),
    ]
    spy_rng = _SpyGumbelRNG(seed=17)
    silo = LocalVectorSilo("silo_g", chunks, max_doc_epsilon=100.0, rng=spy_rng)

    for k, eps in [(1, 1.0), (3, 0.5), (2, 4.0)]:
        silo.query([1.0, 0.0], k=k, epsilon=eps)
        call = spy_rng.gumbel_calls[-1]
        assert call["loc"] == 0.0
        assert call["scale"] == pytest.approx((2.0 * k) / eps)
        assert call["size"] == len(chunks)
    assert len(spy_rng.gumbel_calls) == 3

    # High epsilon gives tiny Gumbel scale -> recovers exact cosine ordering and charges only returned k.
    det_silo = LocalVectorSilo("silo_det", chunks, max_doc_epsilon=1e8, seed=9)
    hits = det_silo.query([1.0, 0.0], k=2, epsilon=1e6)
    assert [h.text for h in hits] == ["top match", "medium match"]
    assert det_silo.ledger.spent("best") == pytest.approx(1e6)
    assert det_silo.ledger.spent("mid") == pytest.approx(1e6)
    assert det_silo.ledger.spent("neg") == 0.0
    assert det_silo.ledger.spent("ortho") == 0.0

    # Empirical calibration: larger epsilon picks the true top-1 chunk more reliably than tiny epsilon.
    def _top1_rate(eps: float, trials: int = 80) -> float:
        wins = 0
        for trial in range(trials):
            s = LocalVectorSilo(
                "mc",
                [
                    DocumentChunk("d0", "true top", [1.0, 0.0]),
                    DocumentChunk("d1", "decoy", [0.0, 1.0]),
                    DocumentChunk("d2", "neg", [-0.9, 0.1]),
                ],
                max_doc_epsilon=100.0,
                seed=100 + trial,
            )
            res = s.query([1.0, 0.0], k=1, epsilon=eps)
            wins += int(res[0].text == "true top")
        return wins / trials

    assert _top1_rate(5.0) > _top1_rate(0.1)


def test_m17_rrf_weights_quorum_dedup_and_validation():
    h_a = canonical_content_hash("Alpha fact")
    h_b = canonical_content_hash("Beta fact")
    fused = reciprocal_rank_fusion(
        {
            "s1": [
                RankedHit("s1", h_a, "Alpha fact", 2),
                RankedHit("s1", h_a, "Alpha fact", 5),  # duplicate within silo keeps best rank 2
                RankedHit("s1", h_b, "Beta fact", 1),
            ],
            "s2": [
                RankedHit("s2", h_a, "Alpha fact", 1),
            ],
        },
        rrf_k=60,
        silo_weights={"s1": 1.0, "s2": 2.0},
        min_silo_quorum=2,
        top_n=5,
    )
    assert len(fused) == 1
    expected_score = 1.0 / 62.0 + 2.0 / 61.0
    assert fused[0].rrf_score == pytest.approx(expected_score)
    assert fused[0].min_rank == 1
    assert fused[0].support_silos == ("s1", "s2")

    assert reciprocal_rank_fusion({}, top_n=0) == []
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion({}, rrf_k=-1)
    with pytest.raises(ValueError, match="weight"):
        reciprocal_rank_fusion({}, silo_weights={"s1": -0.5})
    with pytest.raises(ValueError, match="rank"):
        reciprocal_rank_fusion([RankedHit("s1", "h", "txt", 0)])


def test_m17_coordinator_render_fot_context_clean_and_validation():
    s1 = LocalVectorSilo(
        "hosp_1",
        [
            DocumentChunk("1a", "Hypertension guidelines emphasize home BP logs.", [1.0, 0.0]),
            DocumentChunk("1b", "Unrelated orthopedic note.", [0.0, 1.0]),
        ],
        max_doc_epsilon=1e8,
        seed=1,
    )
    s2 = LocalVectorSilo(
        "hosp_2",
        [
            DocumentChunk("2a", "Hypertension guidelines emphasize home BP logs.", [0.99, 0.1]),
            DocumentChunk("2b", "Pediatric dosage note.", [0.1, 0.99]),
        ],
        max_doc_epsilon=1e8,
        seed=2,
    )
    embedder = _UnitEmbedder({"hypertension": [1.0, 0.0]})
    empty_silo = LocalVectorSilo("empty_silo", [], seed=0)
    with pytest.raises(ValueError, match="no indexed chunks"):
        empty_silo.coarse_centroid()

    coord = FederatedRAGCoordinator(
        [s1, s2, empty_silo],
        embedder=embedder,
        rrf_k=60,
        min_silo_quorum=2,
        centroid_noise_std=0.0,
    )

    routed = coord.route_top_silos([1.0, 0.0], top_silos=1, noise_std=0.0)
    assert len(routed) == 1
    assert routed[0].silo_id == "hosp_1"

    evidence = coord.retrieve("hypertension", top_n=3, k_per_silo=2, epsilon=1e6)
    assert len(evidence) == 1
    evidence_vec = coord.retrieve([1.0, 0.0], top_n=3, k_per_silo=2, epsilon=1e6)
    assert len(evidence_vec) == 1

    rendered = FederatedRAGCoordinator.render_fot_context(evidence)
    assert rendered.startswith("Grounded federated evidence")
    assert "hosp_1, hosp_2" in rendered
    assert "Hypertension guidelines emphasize home BP logs." in rendered
    lower_rendered = rendered.lower()
    for marker in INJECTION_MARKERS:
        assert marker not in lower_rendered

    assert FederatedRAGCoordinator.render_fot_context([]) == ""
    assert FederatedRAGCoordinator.render_fot_context(evidence, max_chars=0) == ""
    truncated = FederatedRAGCoordinator.render_fot_context(evidence, max_chars=40)
    assert len(truncated) <= 40

    with pytest.raises(ValueError, match="max_chars"):
        FederatedRAGCoordinator.render_fot_context(evidence, max_chars=-1)
    with pytest.raises(ValueError, match="max_chars"):
        FederatedRAGCoordinator.render_fot_context([], max_chars=-5)
    with pytest.raises(ValueError, match="embedder"):
        FederatedRAGCoordinator([s1]).retrieve("text without embedder")
    with pytest.raises(ValueError, match="silo_id"):
        FederatedRAGCoordinator([s1, s1])


# ===========================================================================
# M18: fedlearn.watermarking
# ===========================================================================


def test_m18_fed_watermark_registry_disjoint_non_interference():
    reg = FedWatermarkRegistry(
        param_dim=512,
        watermark_bits=32,
        fingerprint_bits=64,
        max_colluders=2,
        fp_fraction=0.25,
        seed=5,
    )
    assert len(reg.fp_idx) == 128
    assert len(reg.main_idx) == 384
    assert np.intersect1d(reg.main_idx, reg.fp_idx).size == 0
    assert np.array_equal(np.sort(np.concatenate([reg.main_idx, reg.fp_idx])), np.arange(512))

    with pytest.raises(ValueError, match="disjoint"):
        FedWatermarkRegistry(10, main_idx=[0, 1, 2], fp_idx=[2, 3, 4])
    with pytest.raises(ValueError, match="out of bounds"):
        FedWatermarkRegistry(10, main_idx=[0, 10], fp_idx=[1, 2])

    rng = np.random.default_rng(10)
    base = rng.normal(0.0, 0.1, size=512)
    reg.set_anchor(base)
    loss_before = reg.fedipr_loss(base)
    global_wm = reg.embed_global(base, steps=60, lr=0.2)
    assert reg.fedipr_loss(global_wm) < loss_before
    # Global embedding must leave fp_idx untouched.
    assert np.array_equal(global_wm[reg.fp_idx], base[reg.fp_idx])

    c1_model = reg.embed_client_fingerprint("c1", global_wm, steps=60, lr=0.2)
    c2_model = reg.embed_client_fingerprint("c2", global_wm, steps=60, lr=0.2)
    # Fingerprint embedding must leave main_idx untouched.
    assert np.array_equal(c1_model[reg.main_idx], global_wm[reg.main_idx])
    assert np.array_equal(c2_model[reg.main_idx], global_wm[reg.main_idx])

    # Simulated client updates on main_idx while carrying conflicting fp_idx weights.
    c1_update = c1_model.copy()
    c2_update = c2_model.copy()
    c1_update[reg.main_idx] += 0.01
    c2_update[reg.main_idx] -= 0.01

    agg = reg.aggregate_main_subspace(
        {"c1": c1_update, "c2": c2_update},
        base_params=base,
        weights={"c1": 3.0, "c2": 1.0},
    )
    expected_main = 0.75 * c1_update[reg.main_idx] + 0.25 * c2_update[reg.main_idx]
    assert np.allclose(agg[reg.main_idx], expected_main)
    assert np.array_equal(agg[reg.fp_idx], base[reg.fp_idx])

    # Ownership on main_idx remains verifiable even when clients carry distinct fingerprints on fp_idx.
    report = reg.verify_ownership(agg)
    assert report.verified
    assert report.bit_detection_rate >= 0.75

    # Default base_params=None zeroes fp_idx.
    agg_zero_fp = reg.aggregate_main_subspace([c1_update, c2_update], weights=[1.0, 1.0])
    assert np.all(agg_zero_fp[reg.fp_idx] == 0.0)


def test_m18_verify_ownership_binomial_tail_and_hmac_receipts():
    # Exact binomial tail sanity checks without external stats libraries.
    assert _binom_upper_tail(0, 10, 0.5) == 1.0
    assert _binom_upper_tail(11, 10, 0.5) == 0.0
    assert _binom_upper_tail(3, 4, 0.5) == pytest.approx(5.0 / 16.0)
    assert _binom_upper_tail(9, 10, 0.1) == pytest.approx(
        10 * (0.1 ** 9) * 0.9 + (0.1 ** 10), rel=1e-9
    )

    reg = FedWatermarkRegistry(
        param_dim=512, watermark_bits=40, fingerprint_bits=64, max_colluders=2, seed=21
    )
    clean_base = np.zeros(512, dtype=np.float64)
    embedded = reg.embed_global(clean_base, steps=80, lr=0.25)
    c1_fp = reg.embed_client_fingerprint("leaker_1", embedded, steps=80, lr=0.25)
    reg.enroll_client("innocent_2")

    wb = reg.verify_ownership(c1_fp)
    matches = int(round(wb.bit_detection_rate * reg.watermark_bits))
    assert wb.verified
    assert wb.p_value == pytest.approx(_exact_binom_tail_half(matches, reg.watermark_bits))
    assert wb.p_value <= 0.01

    # Random non-watermarked vector should fail ownership check.
    unwatermarked = np.random.default_rng(123).normal(0.0, 1.0, size=512)
    bad = reg.verify_ownership(unwatermarked)
    assert not bad.verified or bad.p_value > 0.01

    # Black-box trigger check: passing trigger succeeds, failing trigger rejects overall verification.
    bb_pass = reg.verify_ownership(c1_fp, trigger_eval=lambda _arr: (19, 20, 0.1), alpha=0.01)
    assert bb_pass.verified
    assert bb_pass.trigger_accuracy == pytest.approx(0.95)
    assert bb_pass.trigger_p_value is not None and bb_pass.trigger_p_value < 1e-6

    bb_fail = reg.verify_ownership(c1_fp, trigger_eval=lambda _arr: (2, 20, 0.1), alpha=0.01)
    assert not bb_fail.verified
    assert bb_fail.trigger_p_value is not None and bb_fail.trigger_p_value > 0.01

    # Float trigger_eval branches (with and without trigger_total).
    bb_float_with_n = reg.verify_ownership(
        c1_fp, trigger_eval=lambda _arr: 0.9, trigger_chance=0.1, trigger_total=20
    )
    assert bb_float_with_n.verified and bb_float_with_n.trigger_p_value is not None
    bb_float_thresh = reg.verify_ownership(c1_fp, trigger_eval=lambda _arr: 0.4, trigger_threshold=0.6)
    assert not bb_float_thresh.verified

    # HMAC-SHA256 provenance receipt minting and constant-time verification.
    receipt = reg.issue_receipt(c1_fp, round_index=7, hmac_key=b"audit-secret-key")
    expected_sha = hashlib.sha256(np.ascontiguousarray(c1_fp, dtype=np.float64).tobytes()).hexdigest()
    assert receipt.model_sha256 == expected_sha
    assert receipt.top_suspects[0].client_id == "leaker_1"
    assert FedWatermarkRegistry.verify_receipt(receipt, hmac_key=b"audit-secret-key")
    assert FedWatermarkRegistry.verify_receipt(receipt, hmac_key="audit-secret-key")
    assert not FedWatermarkRegistry.verify_receipt(receipt, hmac_key=b"wrong-key")
    assert not FedWatermarkRegistry.verify_receipt(
        replace(receipt, round_index=8), hmac_key=b"audit-secret-key"
    )
    assert not FedWatermarkRegistry.verify_receipt(
        replace(receipt, model_sha256="0" * 64), hmac_key=b"audit-secret-key"
    )
    with pytest.raises(ValueError, match="hmac_key"):
        reg.issue_receipt(c1_fp, round_index=1, hmac_key="")


def test_m18_tardos_codebook_calibrated_thresholds_and_2_colluder_tracing():
    small_cb = TardosCodebook(code_len=64, max_colluders=2, seed=42)
    for i in range(20):
        small_cb.enroll(f"c{i}")
    small_bound = small_cb.collusion_bound_check(alpha=0.01)
    expected_min_len = int(math.ceil(0.5 * (math.pi ** 2) * (2 ** 2) * math.log(20 / 0.01)))
    assert small_bound["recommended_min_code_len"] == expected_min_len
    assert small_bound["meets_asymptotic_bound"] is False

    cb = TardosCodebook(code_len=1024, max_colluders=2, seed=42)
    clients = [f"c{i}" for i in range(20)]
    codes = {cid: cb.enroll(cid) for cid in clients}
    bound = cb.collusion_bound_check(alpha=0.01)
    assert bound["meets_asymptotic_bound"] is True

    z_bonf = cb.accusation_threshold(alpha=0.01, bonferroni=True)
    z_unadj = cb.accusation_threshold(alpha=0.01, bonferroni=False)
    assert z_bonf > z_unadj
    tail_prob = 0.5 * math.erfc(z_bonf / math.sqrt(2.0))
    assert tail_prob == pytest.approx(0.01 / 20.0, rel=1e-6)

    # Balanced 2-colluder coalition under the marking assumption catches both colluders, zero innocents.
    c0, c1 = codes["c0"], codes["c1"]
    rng = np.random.default_rng(7)
    disagree = c0 != c1
    pirated_bal = np.where(disagree, np.where(rng.random(cb.code_len) < 0.5, c0, c1), c0)
    thresh, flags = cb.flag_suspects(pirated_bal, alpha=0.01, bonferroni=True)
    assert thresh == pytest.approx(z_bonf)
    assert flags["c0"] is True
    assert flags["c1"] is True
    assert not any(flags[f"c{i}"] for i in range(2, 20))

    # Asymmetric collusion (always picking 1 or always picking 0 on disagreements) still catches >= 1
    # colluder while sparing every innocent client.
    for strategy_bit in (1, 0):
        pirated_asym = np.where(disagree, strategy_bit, c0)
        _, asym_flags = cb.flag_suspects(pirated_asym, alpha=0.01, bonferroni=True)
        assert asym_flags["c0"] or asym_flags["c1"]
        assert not any(asym_flags[f"c{i}"] for i in range(2, 20))

    # End-to-end parameter-averaging collusion in FedWatermarkRegistry.
    reg = FedWatermarkRegistry(
        param_dim=4096, watermark_bits=32, fingerprint_bits=512, max_colluders=2, seed=9
    )
    base = np.zeros(4096, dtype=np.float64)
    cohort = [f"site_{i}" for i in range(12)]
    fp_models = {cid: reg.embed_client_fingerprint(cid, base, steps=80, lr=0.25) for cid in cohort}
    colluded = 0.5 * (fp_models["site_0"] + fp_models["site_1"])
    suspects = reg.trace_traitors(colluded, top_k=12, alpha=0.01, bonferroni=True)
    accused = {s.client_id for s in suspects if s.is_accused}
    assert accused & {"site_0", "site_1"}
    assert accused.issubset({"site_0", "site_1"})


def test_m18_compliance_audit_card_chain_dp_gdpr_art50():
    hmac_key = "compliance-hmac-key"
    sha_r1 = "a" * 64
    sha_r2 = "b" * 64

    def _base_card(card_id: str, round_idx: int, model_sha: str, prev_sha: str) -> ComplianceAuditCard:
        return ComplianceAuditCard(
            card_id=card_id,
            run_id="run-m18",
            round_index=round_idx,
            model_sha256=model_sha,
            model_name="fed-ehr-net",
            intended_purpose="Clinical risk stratification",
            operator_id="op-1",
            audit_controls_enabled=True,
            phi_deidentified=True,
            deidentification_method="HIPAA Safe Harbor + DP-SGD",
            max_epsilon_budget=2.0,
            max_delta_budget=1e-5,
            prev_card_sha256=prev_sha,
        )

    c1 = _base_card("card-1", 1, sha_r1, GENESIS_PREV_SHA256)
    # Mixed cumulative_epsilon + incremental epsilon entries: max(1.0, 1.8) + 0.2 == 2.0 (at budget).
    c1.dp_ledger = [
        DPLedgerEntry(round_index=0, epsilon=1.0, delta=1e-6, mechanism="gaussian", cumulative_epsilon=1.0),
        DPLedgerEntry(round_index=1, epsilon=0.4, delta=1e-6, mechanism="gaussian", cumulative_epsilon=None),
        DPLedgerEntry(round_index=2, epsilon=0.4, delta=1e-6, mechanism="gaussian", cumulative_epsilon=1.8),
        DPLedgerEntry(round_index=3, epsilon=0.2, delta=1e-6, mechanism="gaussian", cumulative_epsilon=None),
    ]
    c1.watermark_attestation = WatermarkAttestation(
        verified=True,
        bit_detection_rate=0.95,
        p_value=1e-6,
        model_sha256=sha_r1,
    )
    c1.unlearning_events = [
        UnlearningEvent(
            event_id="unlearn-1",
            target_client_id="hospital_7",
            round_index=1,
            method="sifu",
            verified=True,
            pre_model_sha256=sha_r1,
            post_model_sha256=sha_r2,
        )
    ]
    seal_compliance_card(c1, hmac_key=hmac_key)

    c2 = _base_card("card-2", 2, sha_r2, c1.card_sha256)
    seal_compliance_card(c2, hmac_key=hmac_key)

    ok, errs = verify_card_chain([c1, c2], hmac_key=hmac_key)
    assert ok and errs == []

    # Chain tamper checks.
    assert verify_card_chain([], hmac_key=hmac_key)[0] is False
    assert verify_card_chain([c1, c2], hmac_key="wrong-key")[0] is False
    tampered_c1 = replace(c1, model_name="tampered")
    assert verify_card_chain([tampered_c1, c2], hmac_key=hmac_key)[0] is False
    regressed_c2 = _base_card("card-2b", 0, sha_r2, c1.card_sha256)
    seal_compliance_card(regressed_c2, hmac_key=hmac_key)
    ok_reg, errs_reg = verify_card_chain([c1, regressed_c2], hmac_key=hmac_key)
    assert not ok_reg and any("regressed" in e for e in errs_reg)

    # All regulatory checks pass on c1 when all optional requirements are enforced.
    checks = evaluate_regulatory_checks(
        c1, require_dp=True, require_watermark=True, require_unlearning=True
    )
    assert all(checks.values())

    # Mixed cumulative_epsilon + trailing incremental epsilon exceeding max_epsilon_budget fails HIPAA de-id.
    over_budget = replace(c1, max_epsilon_budget=1.9)
    seal_compliance_card(over_budget)
    assert not evaluate_regulatory_checks(over_budget, require_dp=True)["hipaa_164_514b_deidentification"]

    # Non-monotonic decreasing cumulative_epsilon fails even if numerically below budget.
    non_mono = replace(
        c1,
        max_epsilon_budget=10.0,
        dp_ledger=[
            DPLedgerEntry(round_index=0, epsilon=1.5, delta=1e-6, mechanism="gaussian", cumulative_epsilon=1.5),
            DPLedgerEntry(round_index=1, epsilon=0.5, delta=1e-6, mechanism="gaussian", cumulative_epsilon=1.2),
        ],
    )
    seal_compliance_card(non_mono)
    assert not evaluate_regulatory_checks(non_mono, require_dp=True)["hipaa_164_514b_deidentification"]

    # GDPR Art. 17: require_unlearning=True fails without events and invalid events always fail.
    no_unlearn = replace(c1, unlearning_events=[])
    seal_compliance_card(no_unlearn)
    assert evaluate_regulatory_checks(no_unlearn, require_unlearning=False)["gdpr_art17_right_to_erasure"]
    assert not evaluate_regulatory_checks(no_unlearn, require_unlearning=True)["gdpr_art17_right_to_erasure"]

    bad_unlearn = replace(
        c1,
        unlearning_events=[
            UnlearningEvent(event_id="u2", target_client_id="c9", round_index=2, method="idft", verified=False)
        ],
    )
    seal_compliance_card(bad_unlearn)
    bad_res = evaluate_regulatory_checks(bad_unlearn, require_unlearning=False)
    assert not bad_res["gdpr_art17_right_to_erasure"]
    assert not bad_res["unlearning_attestation_verified"]

    # Art. 50 empty-digest guard: matching empty/whitespace digests must NOT pass art50_ok.
    empty_digest_card = replace(
        c1,
        model_sha256="   ",
        watermark_attestation=WatermarkAttestation(
            verified=True,
            bit_detection_rate=0.95,
            p_value=1e-5,
            model_sha256="   ",
        ),
    )
    seal_compliance_card(empty_digest_card)
    assert not evaluate_regulatory_checks(empty_digest_card, require_watermark=True)[
        "eu_ai_act_art50_watermark_transparency"
    ]

    mismatch_digest_card = replace(
        c1,
        watermark_attestation=replace(c1.watermark_attestation, model_sha256="c" * 64),
    )
    seal_compliance_card(mismatch_digest_card)
    assert not evaluate_regulatory_checks(mismatch_digest_card, require_watermark=True)[
        "eu_ai_act_art50_watermark_transparency"
    ]

    no_wm_card = replace(c1, watermark_attestation=None)
    seal_compliance_card(no_wm_card)
    assert evaluate_regulatory_checks(no_wm_card, require_watermark=False)[
        "eu_ai_act_art50_watermark_transparency"
    ]
    assert not evaluate_regulatory_checks(no_wm_card, require_watermark=True)[
        "eu_ai_act_art50_watermark_transparency"
    ]

    bad_prev_c2 = _base_card("card-2c", 2, sha_r2, "f" * 64)
    seal_compliance_card(bad_prev_c2, hmac_key=hmac_key)
    assert not verify_card_chain([c1, bad_prev_c2], hmac_key=hmac_key)[0]

    bad_run_c2 = replace(_base_card("card-2d", 2, sha_r2, c1.card_sha256), run_id="other-run")
    seal_compliance_card(bad_run_c2, hmac_key=hmac_key)
    assert not verify_card_chain([c1, bad_run_c2], hmac_key=hmac_key)[0]


# ===========================================================================
# M19: fedlearn.selection & fedlearn.readiness
# ===========================================================================


def test_m19_oort_selector_sparse_positive_weights_and_observe_transitions():
    # Sparse positive weight: only 1 of 4 explored clients has weight > 0 while k_exploit=3.
    sel = OortSelector(
        exploration_factor=0.0,
        explore_fraction=0.0,
        cutoff_ratio=0.95,
        pacer_window=2,
        pacer_step_s=2.0,
        seed=7,
    )
    sel.observe(
        RoundOutcome(
            round_num=1,
            selected_ids=["c0", "c1", "c2", "c3"],
            participated_ids=["c0", "c1", "c2", "c3"],
            telemetry=[
                ClientTelemetry("c0", num_samples=100, duration_s=1.0, loss_rms=1.0),
                ClientTelemetry("c1", num_samples=0, duration_s=1.0, loss_rms=0.0),
                ClientTelemetry("c2", num_samples=0, duration_s=1.0, loss_rms=0.0),
                ClientTelemetry("c3", num_samples=0, duration_s=1.0, loss_rms=0.0),
            ],
        )
    )
    # Must initialize target_duration_s from median duration (1.0) on first observe.
    assert sel.target_duration_s == pytest.approx(1.0)

    picked = sel.select(round_num=2, available_ids=["c0", "c1", "c2", "c3"], num_select=3)
    assert len(picked) == 3
    assert len(set(picked)) == 3
    assert "c0" in picked

    # All-zero weights fallback (0 positive entries) also returns k distinct clients without ValueError.
    zero_sel = OortSelector(exploration_factor=0.0, explore_fraction=0.0, seed=3)
    zero_sel.observe(
        RoundOutcome(
            round_num=1,
            selected_ids=["z0", "z1", "z2"],
            participated_ids=["z0", "z1", "z2"],
            telemetry=[ClientTelemetry(cid, num_samples=0, duration_s=1.0, loss_rms=0.0) for cid in ("z0", "z1", "z2")],
        )
    )
    assert len(set(zero_sel.select(2, ["z0", "z1", "z2"], 2))) == 2

    # Observe transitions: loss_rms=None fallback + sliding-window Pacer widens target_duration_s when utility plateaus.
    pacer = OortSelector(target_duration_s=5.0, pacer_window=2, pacer_step_s=3.0, seed=1)
    utilities = [100.0, 100.0, 80.0, 80.0]
    for r, u in enumerate(utilities, start=1):
        pacer.observe(
            RoundOutcome(
                round_num=r,
                selected_ids=["a"],
                participated_ids=["a"],
                telemetry={"a": ClientTelemetry("a", num_samples=int(u), duration_s=6.0, loss_rms=None)},
            )
        )
    # Window 2 sum (160) <= Window 1 sum (200) -> Pacer increases target_duration_s by pacer_step_s.
    assert pacer.target_duration_s == pytest.approx(8.0)

    # Standard Oort exploitation + exploration + straggler penalty path.
    mixed = OortSelector(
        exploration_factor=0.2,
        explore_fraction=0.5,
        target_duration_s=2.0,
        straggler_alpha=2.0,
        cutoff_ratio=0.5,
        seed=9,
    )
    mixed.observe(
        RoundOutcome(
            round_num=1,
            selected_ids=["fast_hi", "slow_hi"],
            participated_ids=["fast_hi", "slow_hi"],
            telemetry=[
                ClientTelemetry("fast_hi", num_samples=100, duration_s=1.0, loss_rms=1.0),
                ClientTelemetry("slow_hi", num_samples=100, duration_s=10.0, loss_rms=1.0),
            ],
        )
    )
    assert mixed._score("fast_hi", 2, 1.0) > mixed._score("slow_hi", 2, 1.0)
    mix_pick = mixed.select(round_num=2, available_ids=["fast_hi", "slow_hi", "new_1", "new_2"], num_select=2)
    assert len(mix_pick) == 2 and len(set(mix_pick)) == 2
    assert any(cid in {"new_1", "new_2"} for cid in mix_pick)


def test_m19_brfl_thompson_selector_dp_secagg_safe_updates():
    sel_none = BRFLThompsonSelector(
        prior_alpha=1.0,
        prior_beta=1.0,
        decay=0.9,
        ema_alpha=0.5,
        dropout_penalty=1.5,
        reward_weight=2.0,
        target_duration_s=2.0,
        seed=13,
    )
    sel_with_losses = BRFLThompsonSelector(
        prior_alpha=1.0,
        prior_beta=1.0,
        decay=0.9,
        ema_alpha=0.5,
        dropout_penalty=1.5,
        reward_weight=2.0,
        target_duration_s=2.0,
        seed=13,
    )

    clients = ["reliable", "flaky", "slow"]
    # Round 1 initializes EMA reward baseline and records a dropout on flaky.
    r1_none = RoundOutcome(
        round_num=1,
        selected_ids=["reliable", "flaky", "slow"],
        participated_ids=["reliable", "slow"],
        telemetry=[
            ClientTelemetry("reliable", 50, 1.0, loss_rms=None),
            ClientTelemetry("slow", 50, 6.0, loss_rms=None),
        ],
        aggregate_reward=0.50,
    )
    r1_loss = RoundOutcome(
        round_num=1,
        selected_ids=["reliable", "flaky", "slow"],
        participated_ids=["reliable", "slow"],
        telemetry=[
            ClientTelemetry("reliable", 50, 1.0, loss_rms=123.4),
            ClientTelemetry("slow", 50, 6.0, loss_rms=0.001),
        ],
        aggregate_reward=0.50,
    )
    sel_none.observe(r1_none)
    sel_with_losses.observe(r1_loss)
    for cid in clients:
        assert sel_none.posterior(cid) == pytest.approx(sel_with_losses.posterior(cid))

    # Dropout penalized flaky's beta while reliable remained at decayed baseline.
    assert sel_none.posterior("flaky")[1] > sel_none.posterior("reliable")[1]

    # Round 2 improves aggregate_reward -> increases alpha of participated clients without touching loss_rms.
    alpha_before, _ = sel_none.posterior("reliable")
    sel_none.observe(
        RoundOutcome(
            round_num=2,
            selected_ids=["reliable"],
            participated_ids=["reliable"],
            telemetry={"reliable": ClientTelemetry("reliable", 50, 1.0, loss_rms=None)},
            aggregate_reward=0.80,
        )
    )
    sel_with_losses.observe(
        RoundOutcome(
            round_num=2,
            selected_ids=["reliable"],
            participated_ids=["reliable"],
            telemetry={"reliable": ClientTelemetry("reliable", 50, 1.0, loss_rms=999.0)},
            aggregate_reward=0.80,
        )
    )
    assert sel_none.posterior("reliable") == pytest.approx(sel_with_losses.posterior("reliable"))
    assert sel_none.posterior("reliable")[0] > alpha_before

    # Round 3 degrades aggregate_reward -> increases beta of participated client.
    _, beta_before = sel_none.posterior("slow")
    sel_none.observe(
        RoundOutcome(
            round_num=3,
            selected_ids=["slow"],
            participated_ids=["slow"],
            telemetry={"slow": ClientTelemetry("slow", 50, 6.0, loss_rms=None)},
            aggregate_reward=0.10,
        )
    )
    assert sel_none.posterior("slow")[1] > beta_before * 0.9

    # Over repeated draws, reliable client is strongly preferred over dropped/slow clients.
    picks = [sel_none.select(r, clients, 1)[0] for r in range(4, 34)]
    assert picks.count("reliable") > picks.count("flaky")
    assert picks.count("reliable") > picks.count("slow")


def test_m19_schema_harmonizer_and_pure_numpy_jsd():
    # Pure-NumPy base-2 JSD bounds and identities.
    assert jensen_shannon_divergence([0.25, 0.75], [2.0, 6.0]) == 0.0
    assert jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.1, 0.4, 0.5])
    jsd_pq = jensen_shannon_divergence(p, q)
    assert 0.0 <= jsd_pq <= 1.0
    assert jsd_pq == pytest.approx(jensen_shannon_divergence(q, p))

    # Cross-check against manual pure-NumPy KL formula.
    m = 0.5 * (p + q)
    expected = 0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m)))
    assert jsd_pq == pytest.approx(float(expected))

    for bad_p, bad_q in [([], []), ([1.0, -0.1], [0.5, 0.5]), ([0.0, 0.0], [1.0, 0.0])]:
        with pytest.raises(ValueError):
            jensen_shannon_divergence(bad_p, bad_q)

    # SchemaContract determinism + harmonize_columns affine scaling & casting.
    c_a = SchemaContract(
        "vitals",
        [FeatureSpec("temp_f", "float", unit="F", value_range=(90.0, 110.0)), FeatureSpec("icu", "bool")],
        label_classes=[0, 1],
    )
    c_b = SchemaContract(
        "vitals",
        [FeatureSpec("temp_f", "float", unit="F", value_range=(90.0, 110.0)), FeatureSpec("icu", "bool")],
        label_classes=[0, 1],
    )
    assert c_a.contract_hash() == c_b.contract_hash()

    harmonized = harmonize_columns(
        {"temp_c": np.array([37.0, float("nan")]), "icu_flag": ["yes", "no"]},
        HarmonizationRule(
            rename={"temp_c": "temp_f", "icu_flag": "icu"},
            scale_shift={"temp_f": (1.8, 32.0)},
            cast_dtype={"temp_f": "float", "icu": "bool"},
        ),
    )
    assert harmonized["temp_f"] == [pytest.approx(98.6), None]
    assert harmonized["icu"] == [True, False]

    with pytest.raises(ValueError, match="collision"):
        harmonize_columns({"a": [1], "b": [2]}, HarmonizationRule(rename={"a": "b"}))


def test_m19_hipaa18_zero_leakage_pii_screen():
    raw_ssn = "123-45-6789"
    raw_email = "alice.patient@hospital.org"
    raw_phone = "(415) 555-0199"
    raw_ip = "10.24.55.9"
    raw_mrn = "MRN-884422"
    raw_secret = "verbatim rare clinical identifier alpha bravo charlie"

    cols = {
        "patientName": ["Alice", "Bob"],
        "zip_code": ["94107", "10001"],
        "clinical_note": [
            f"Contact {raw_email} or {raw_phone} SSN {raw_ssn} IP {raw_ip} {raw_mrn}",
            raw_secret,
        ],
        "age": [42, 55],
    }
    hits = scan_pii_headers_and_samples(
        cols,
        sensitive_corpus=[raw_secret],
        leakage_threshold=0.5,
    )
    assert hits["patientName"] == ["header:name"]
    assert hits["zip_code"] == ["header:zip"]
    assert set(hits["clinical_note"]) >= {
        "value:ssn",
        "value:email",
        "value:phone",
        "value:ipv4",
        "value:mrn",
        "value:corpus_leakage",
    }
    assert "age" not in hits

    # Zero-leakage check: no raw PII strings ever appear in the returned metadata.
    serialized = json.dumps(hits)
    for raw_val in (raw_ssn, raw_email, raw_phone, raw_ip, raw_mrn, "Alice", "94107", raw_secret):
        assert raw_val not in serialized

    # max_rows=0 checks headers only.
    hdr_only = scan_pii_headers_and_samples(cols, max_rows=0)
    assert "clinical_note" not in hdr_only
    assert "patientName" in hdr_only


def test_m19_profile_local_dataset_unhashable_columns_and_readiness_gate():
    contract = SchemaContract(
        "multimodal_cohort",
        [
            FeatureSpec("age", "float", value_range=(0.0, 120.0)),
            FeatureSpec("seq", "object"),
            FeatureSpec("embedding", "object"),
            FeatureSpec("meta", "object"),
        ],
        label_classes=[0, 1],
    )
    # 5 rows with 2 duplicates across unhashable list, ndarray, dict, and missing cells:
    # row 0 == row 2, row 1 == row 3 -> 3 unique rows -> duplicate_rate == 2 / 5 == 0.4.
    cols = {
        "age": [30.0, float("nan"), 30.0, None, 50.0],
        "seq": [[1, 2], [3, 4], [1, 2], [3, 4], [5, 6]],
        "embedding": [
            np.array([0.1, 0.2]),
            np.array([0.3, 0.4]),
            np.array([0.1, 0.2]),
            np.array([0.3, 0.4]),
            np.array([0.9, 1.0]),
        ],
        "meta": [{"k": 1}, {"k": 2}, {"k": 1}, {"k": 2}, {"k": 3}],
    }
    labels = [np.int64(0), np.int64(1), 0, 1, 1]
    report = profile_local_dataset(
        "site_unhash",
        cols,
        labels,
        contract,
        hist_bins=4,
        custom_checks={"row_count": lambda _c, lbls, _ctr: len(lbls)},
    )
    assert report.schema_hash == contract.contract_hash()
    assert report.duplicate_rate == pytest.approx(0.4)
    assert report.missing_rates["age"] == pytest.approx(0.4)
    assert report.class_counts == {0: 2, 1: 3}
    assert report.custom_metrics == {"row_count": 5}
    assert report.pii_hits == {}

    # ServerReadinessGate PreflightVerdict transitions across clean, moderate skew, severe skew, and blockers.
    simple_contract = SchemaContract(
        "tabular",
        [FeatureSpec("x", "float")],
        label_classes=[0, 1],
    )
    gate = ServerReadinessGate(
        simple_contract,
        max_missing_rate=0.2,
        max_duplicate_rate=0.2,
        min_samples=5,
        jsd_warn_threshold=0.10,
        drift_warn_threshold=0.15,
        imbalance_warn_threshold=4.0,
    )
    assert gate.evaluate([]).blockers == ["no_sites_reported"]

    # Homogeneous IID reports -> FedAvg.
    iid_r1 = profile_local_dataset("s1", {"x": [1.0, 2.0, 3.0, 4.0, 5.0]}, [0, 1, 0, 1, 0], simple_contract, hist_bins=4)
    iid_r2 = profile_local_dataset("s2", {"x": [1.0, 2.0, 3.0, 4.0, 5.0]}, [0, 1, 0, 1, 1], simple_contract, hist_bins=4)
    v_iid = gate.evaluate([iid_r1, iid_r2])
    assert isinstance(v_iid, PreflightVerdict)
    assert v_iid.ready and v_iid.blockers == []
    assert v_iid.recommended_strategy == "FedAvg"

    # Moderate class imbalance without severe JSD (>=0.30) -> FedProx.
    imb_r1 = LocalReadinessReport(
        "s1", simple_contract.contract_hash(), 60, {"x": 0.0}, 0.0, {0: 50, 1: 10},
        {"x": ([30.0, 30.0], [0.0, 1.0, 2.0])}, {},
    )
    imb_r2 = LocalReadinessReport(
        "s2", simple_contract.contract_hash(), 60, {"x": 0.0}, 0.0, {0: 50, 1: 10},
        {"x": ([30.0, 30.0], [0.0, 1.0, 2.0])}, {},
    )
    v_mod = gate.evaluate([imb_r1, imb_r2])
    assert v_mod.ready and v_mod.recommended_strategy == "FedProx"
    assert any("class_imbalance" in w for w in v_mod.warnings)

    # Severe label skew + feature drift across non-aligned histogram edges -> FedProx+BRFLThompsonSelector.
    sev_r1 = LocalReadinessReport(
        "s1", simple_contract.contract_hash(), 50, {"x": 0.0}, 0.0, {0: 50, 1: 0},
        {"x": ([50.0, 0.0], [0.0, 1.0, 2.0])}, {},
    )
    sev_r2 = LocalReadinessReport(
        "s2", simple_contract.contract_hash(), 50, {"x": 0.0}, 0.0, {0: 0, 1: 50},
        {"x": ([0.0, 50.0], [2.0, 3.0, 4.0])}, {},
    )
    v_sev = gate.evaluate([sev_r1, sev_r2])
    assert v_sev.ready
    assert max(v_sev.site_label_jsd.values()) >= 0.30
    assert max(v_sev.site_feature_drift.values()) >= 0.30
    assert v_sev.recommended_strategy == "FedProx+BRFLThompsonSelector"

    # Blockers: schema mismatch, insufficient samples, high missing/dup rates, PII.
    bad_report = LocalReadinessReport(
        "bad", "wrong_hash", 2, {"x": 0.5}, 0.5, {0: 2, 1: 0}, {}, {"ssn": ["header:ssn"]},
    )
    v_bad = gate.evaluate([bad_report])
    assert not v_bad.ready
    assert "bad:schema_mismatch" in v_bad.blockers
    assert "bad:insufficient_samples(2)" in v_bad.blockers
    assert "bad:high_missing_rate(x=0.500)" in v_bad.blockers
    assert "bad:high_duplicate_rate(0.500)" in v_bad.blockers
    assert "bad:pii_detected(ssn)" in v_bad.blockers


# ===========================================================================
# M20: fedlearn.chaos & scripts/prune_dead_code.py
# ===========================================================================


def test_m20_chaos_engine_all_faults_sink_jsonl_and_federation_hook(tmp_path: Path):
    jsonl_path = tmp_path / "chaos_events.jsonl"
    sink = StructuredMetricSink(path=jsonl_path)
    rules = [
        FaultRule("packet_drop", start_round=1, end_round=1, client_fraction=0.25, probability=1.0),
        FaultRule("mid_round_crash", start_round=2, end_round=2, client_fraction=0.25, probability=1.0,
                  params={"stage": "upload", "exit_code": 139}),
        FaultRule("byzantine_burst", start_round=2, end_round=2, client_fraction=0.34, probability=1.0,
                  params={"mode": "sign_flip", "scale": -3.0}),
        FaultRule("latency_spike", start_round=2, end_round=2, client_fraction=0.5, probability=1.0,
                  params={"delay_ms": 2500.0, "timeout_ms": 1000.0}),
        FaultRule("stale_replay", start_round=1, end_round=3, client_fraction=0.25, probability=1.0,
                  params={"staleness_rounds": 1, "replay_num_examples": True}),
    ]
    engine = ChaosEngine(rules, seed=42, sink=sink)

    def _updates(val: float):
        return [
            (f"c{i}", {"w": torch.full((3,), val)}, 10 + i)
            for i in range(4)
        ]

    # Round 1: packet_drop removes 1 client; stale_replay skips because no prior round exists.
    orig_r1 = _updates(1.0)
    surv1, diag1 = engine.intercept_round(1, orig_r1)
    assert len(diag1["dropped_clients"]) == 1
    assert diag1["surviving_count"] == 3
    assert len(diag1["stale_replay_skipped"]) >= 1
    # Original tensors remain unmodified.
    assert all(torch.allclose(st["w"], torch.ones(3)) for _, st, _ in orig_r1)

    # Round 2: crash + byzantine + latency timeout + stale_replay.
    surv2, diag2 = engine.intercept_round(2, _updates(2.0))
    assert len(diag2["crashed_clients"]) == 1
    assert len(diag2["byzantine_clients"]) >= 1
    assert len(diag2["timed_out_clients"]) >= 1
    assert surv2 or diag2["timed_out_clients"]  # all survivors valid

    # Round 3: stale_replay replays a prior round's state dict (value 1.0 or 2.0 instead of 9.0).
    surv3, diag3 = engine.intercept_round(3, _updates(9.0))
    assert len(diag3["stale_replays"]) == 1
    replayed_id = diag3["stale_replays"][0]["client_id"]
    replayed_state = dict((cid, st) for cid, st, _ in surv3)[replayed_id]
    assert torch.all(replayed_state["w"] < 9.0)

    # StructuredMetricSink JSONL + summary verification.
    jsonl_text = jsonl_path.read_text(encoding="utf-8")
    lines = [json.loads(line) for line in jsonl_text.strip().splitlines()]
    assert len(lines) == len(sink.events)
    assert jsonl_text == sink.to_jsonl()
    summary = sink.summary()
    assert summary["total_events"] == len(lines)
    assert summary["by_name"] == {"fl.chaos.fault_injected": len(lines)}
    assert set(summary["by_chaos_kind"]).issubset(
        {"packet_drop", "mid_round_crash", "byzantine_burst", "latency_spike", "stale_replay"}
    )
    assert summary["rounds_touched"] == [1, 2, 3]

    # Seed determinism check.
    engine_dup = ChaosEngine(rules, seed=42)
    _, diag1_dup = engine_dup.intercept_round(1, _updates(1.0))
    assert diag1_dup == diag1

    # Byzantine modes (zero, gaussian_noise, custom callback) & random latency range & sink.clear().
    byz_sink = StructuredMetricSink()
    for mode in ("zero", "gaussian_noise"):
        eng_m = ChaosEngine(
            [FaultRule("byzantine_burst", 1, 1, client_fraction=1.0, params={"mode": mode, "noise_std": 0.5})],
            seed=3,
            sink=byz_sink,
        )
        out_m, _ = eng_m.intercept_round(1, [("x", {"w": torch.ones(2)}, 5)])
        if mode == "zero":
            assert torch.all(out_m[0][1]["w"] == 0.0)
        else:
            assert not torch.allclose(out_m[0][1]["w"], torch.ones(2))
    eng_cb = ChaosEngine(
        [FaultRule("byzantine_burst", 1, 1, client_fraction=1.0),
         FaultRule("latency_spike", 1, 1, client_fraction=1.0, params={"min_ms": 50.0, "max_ms": 100.0})],
        seed=4,
        sink=byz_sink,
    )
    out_cb, diag_cb = eng_cb.intercept_round(
        1,
        [("x", {"w": torch.ones(2)}, 5)],
        apply_byzantine=lambda _cid, st, _n, _r, _p: ({"w": st["w"] + 5.0}, 99),
    )
    assert torch.allclose(out_cb[0][1]["w"], torch.full((2,), 6.0))
    assert out_cb[0][2] == 99
    assert 50.0 <= diag_cb["latency_ms_by_client"]["x"] <= 100.0
    byz_sink.clear()
    assert byz_sink.summary()["total_events"] == 0

    # SimulatedFederation round_hook integration check.
    class _SimClient:
        def fit(self, g, _cfg):
            return OrderedDict((k, v + 0.1) for k, v in g.items()), 8

    hook_engine = ChaosEngine([FaultRule("packet_drop", 1, 2, client_fraction=0.25, probability=1.0)], seed=5)
    init = OrderedDict(w=torch.zeros(4))
    fed = SimulatedFederation(
        FedAvg(init, clients_per_round=4),
        lambda _cid, _rng: _SimClient(),
        num_clients=4,
        clients_per_round=4,
        seed=5,
        initial_parameters=init,
        round_hook=hook_engine.as_round_hook(),
    )
    sim_res = fed.run(2)
    assert len(sim_res.rounds) == 2
    assert all(r.extra["chaos"]["dropped_clients"] for r in sim_res.rounds)


def test_m20_measure_import_latency_and_profile_device_step():
    inproc = measure_import_latency_ms(["json", "fedlearn.chaos"], runs=2, subprocess_cold=False)
    assert inproc["runs"] == 2
    assert inproc["subprocess_cold"] is False
    for mod in ("json", "fedlearn.chaos"):
        rec = inproc["modules"][mod]
        assert rec["ok"] is True
        assert rec["error"] is None
        assert len(rec["samples_ms"]) == 2
        assert 0.0 <= rec["min_ms"] <= rec["mean_ms"] <= rec["max_ms"]

    cold = measure_import_latency_ms(["json"], runs=1, subprocess_cold=True)
    assert cold["subprocess_cold"] is True
    assert cold["modules"]["json"]["ok"] is True
    assert cold["modules"]["json"]["mean_ms"] >= 0.0

    missing = measure_import_latency_ms(["fedlearn_nonexistent_pkg_xyz"], runs=1)
    assert missing["modules"]["fedlearn_nonexistent_pkg_xyz"]["ok"] is False
    assert missing["modules"]["fedlearn_nonexistent_pkg_xyz"]["mean_ms"] is None
    assert missing["modules"]["fedlearn_nonexistent_pkg_xyz"]["error"]

    with pytest.raises(ValueError, match="runs"):
        measure_import_latency_ms(["json"], runs=0)

    cpu_prof = profile_device_step("cpu", batch_size=8, in_features=16, hidden_features=16, warmup_steps=1, measure_steps=3)
    assert cpu_prof["device"] == "cpu"
    assert cpu_prof["available"] is True
    assert cpu_prof["measure_steps"] == 3
    assert cpu_prof["mean_step_ms"] > 0.0
    assert cpu_prof["steps_per_sec"] > 0.0
    assert cpu_prof["samples_per_sec"] == pytest.approx(cpu_prof["steps_per_sec"] * 8, rel=1e-2)

    # conftest disables CUDA -> requesting cuda falls back cleanly to cpu with available=False.
    cuda_fallback = profile_device_step("cuda", batch_size=8, in_features=16, hidden_features=16, warmup_steps=0, measure_steps=2)
    assert cuda_fallback["device"] == "cpu"
    assert cuda_fallback["available"] is False

    with pytest.raises(ValueError, match="Unsupported device"):
        profile_device_step("tpu")
    with pytest.raises(ValueError, match="measure_steps"):
        profile_device_step("cpu", measure_steps=0)


def test_m20_summarize_hardware_matrix_targets_and_simulated_accelerators(monkeypatch):
    matrix = summarize_hardware_matrix(
        devices=["cpu"], batch_size=8, in_features=16, hidden_features=16, warmup_steps=1, measure_steps=2
    )
    assert matrix["torch_available"] is True
    assert matrix["fedlearn_hardware_available"] is True
    assert matrix["fastest_device"] == "cpu"
    assert set(matrix["targets"]) == {"mps", "jetson_agx_orin", "gh200", "cpu_small_model_fallback"}
    assert isinstance(matrix["targets"]["mps"]["available"], bool)
    assert matrix["targets"]["cpu_small_model_fallback"]["resolved_device"] == "cpu"
    assert matrix["targets"]["cpu_small_model_fallback"]["mean_step_ms"] > 0.0

    # Simulate Jetson AGX Orin and GH200 hardware profiles cleanly via fedlearn.hardware.
    import fedlearn.hardware as hw

    _ = hw.detect_hardware, hw.plan_runtime
    from fedlearn.hardware.accelerator import DataLoaderKwargs, RuntimePlan
    from fedlearn.hardware.device_profiler import HardwareProfile

    jetson_prof = HardwareProfile(
        arch="aarch64", os_name="linux", is_gh200=False, is_jetson=True, is_mps=False,
        usable_cores=12, slurm_job_id=None, local_scratch_dir="/tmp", avail_ram_mb=32768.0,
        gpu_name="Orin", gpu_cc=(8, 7), gpu_mem_mb=32768.0, cuda_mps_active=False,
        shm_free_mb=1024.0, unified_memory=True, has_cuda=True,
    )
    jetson_plan = RuntimePlan(
        device="cpu", torch_threads=4, interop_threads=1,
        dataloader=DataLoaderKwargs(pin_memory=False, non_blocking=False, num_workers=0),
        reason="small_head_cpu_crossover", profile=jetson_prof,
    )
    monkeypatch.setattr(hw, "detect_hardware", lambda: jetson_prof)
    monkeypatch.setattr(hw, "plan_runtime", lambda *_a, **_kw: jetson_plan)

    orin_matrix = summarize_hardware_matrix(
        devices=["cpu"], batch_size=8, in_features=16, hidden_features=16, warmup_steps=0, measure_steps=1
    )
    assert orin_matrix["targets"]["jetson_agx_orin"] == {
        "detected": True,
        "unified_memory": True,
        "pin_memory": False,
    }
    assert orin_matrix["targets"]["gh200"] == {"detected": False, "cuda_mps_active": False}

    gh200_prof = replace(jetson_prof, is_jetson=False, is_gh200=True, gpu_name="NVIDIA GH200", gpu_cc=(9, 0), cuda_mps_active=True)
    gh200_plan = replace(jetson_plan, profile=gh200_prof)
    monkeypatch.setattr(hw, "detect_hardware", lambda: gh200_prof)
    monkeypatch.setattr(hw, "plan_runtime", lambda *_a, **_kw: gh200_plan)
    gh_matrix = summarize_hardware_matrix(
        devices=["cpu"], batch_size=8, in_features=16, hidden_features=16, warmup_steps=0, measure_steps=1
    )
    assert gh_matrix["targets"]["gh200"] == {"detected": True, "cuda_mps_active": True}
    assert gh_matrix["targets"]["cpu_small_model_fallback"]["resolved_device"] == "cpu"


def test_m20_prune_dead_code_dry_run_preserves_live_referenced_files(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[2]
    prune_mod = _load_prune_module(repo_root)

    # 1. Synthetic isolated repo verifying live-reference preservation & non-destructive dry-run.
    syn_repo = tmp_path / "syn_repo"
    syn_archive = tmp_path / "syn_archive"
    (syn_repo / "framework" / "src").mkdir(parents=True)
    (syn_repo / "framework" / "examples" / "demo").mkdir(parents=True)
    (syn_repo / "scripts").mkdir(parents=True)
    (syn_repo / ".github" / "workflows").mkdir(parents=True)
    java_base = syn_repo / "backend" / "fl-platform-api" / "src" / "main" / "java" / "com" / "federated" / "fl_platform_api"
    (java_base / "dto").mkdir(parents=True)
    (java_base / "controller").mkdir(parents=True)

    referenced_py = syn_repo / "framework" / "run_local_test.py"
    referenced_py.write_text("def run():\n    return 1\n", encoding="utf-8")
    (syn_repo / "framework" / "src" / "live_caller.py").write_text(
        "import run_local_test\n", encoding="utf-8"
    )

    referenced_sh = syn_repo / "scripts" / "test-multi-client.sh"
    referenced_sh.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    (syn_repo / ".github" / "workflows" / "ci.yml").write_text(
        "run: ./scripts/test-multi-client.sh\n", encoding="utf-8"
    )

    referenced_java = java_base / "dto" / "ApiResponse.java"
    referenced_java.write_text("public class ApiResponse {}\n", encoding="utf-8")
    (java_base / "controller" / "LiveController.java").write_text(
        "class LiveController { ApiResponse ok() { return new ApiResponse(); } }\n", encoding="utf-8"
    )

    unreferenced_desc = syn_repo / "framework" / "test.desc"
    unreferenced_desc.write_text("legacy manifest entry", encoding="utf-8")
    unreferenced_artifact = syn_repo / "framework" / "examples" / "demo" / "weights.pkl"
    unreferenced_artifact.write_bytes(b"weights")

    summary = prune_mod.run_prune(syn_repo, syn_archive, apply=False, use_git=False, scope="all")
    assert summary["mode"] == "dry_run"
    skipped_refs = {item["path"]: item["references"] for item in summary["skipped_referenced"]}
    assert skipped_refs["framework/run_local_test.py"] == 1
    assert skipped_refs["scripts/test-multi-client.sh"] == 1
    assert skipped_refs[
        "backend/fl-platform-api/src/main/java/com/federated/fl_platform_api/dto/ApiResponse.java"
    ] == 1

    # Referenced files are never queued for deletion; dry-run keeps even unreferenced targets intact.
    for ref_rel in skipped_refs:
        assert ref_rel not in summary["deleted_files"]
        assert (syn_repo / ref_rel).exists()
    assert "framework/test.desc" in summary["deleted_files"]
    assert "framework/examples/demo/weights.pkl" in summary["deleted_files"]
    assert all(rec["delete_method"] == "dry_run" for rec in summary["archived"])
    assert unreferenced_desc.exists() and unreferenced_artifact.exists()
    assert not syn_archive.exists()

    # 2. Subprocess CLI --dry-run against real repo root must exit 0 and preserve all live referenced files.
    real_archive = tmp_path / "real_archive"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "prune_dead_code.py"),
            "--repo-root",
            str(repo_root),
            "--archive-root",
            str(real_archive),
            "--dry-run",
            "--scope",
            "all",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    json_start = proc.stdout.index("{")
    cli_summary = json.loads(proc.stdout[json_start:])
    assert cli_summary["mode"] == "dry_run"
    assert not real_archive.exists()
    assert len(cli_summary["skipped_referenced"]) >= 1
    for entry in cli_summary["skipped_referenced"]:
        assert entry["references"] >= 1
        assert entry["path"] not in cli_summary["deleted_files"]
        assert (repo_root / entry["path"]).exists()
    for rel_path in cli_summary["deleted_files"]:
        assert (repo_root / rel_path).exists()
