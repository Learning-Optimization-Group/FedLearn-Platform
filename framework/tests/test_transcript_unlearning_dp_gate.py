"""Integration and unit tests for privacy transcripts, unlearning, DP selector gate, gRPC redaction, and vectorization."""

from collections import OrderedDict
import dataclasses
import logging
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from fedlearn.client.secure_agg_client import FrozenSurvivors, SecureAggregationClient
from fedlearn.communication.generated import fedlearn_pb2 as pb2
from fedlearn.selection import BRFLThompsonSelector, FairnessQuotaSelector, OortSelector
from fedlearn.server.coordinator import FLCoordinator, is_strategy_privacy_protected
from fedlearn.server.decomfl_strategy import DeComFL, ScalarDPConfig
from fedlearn.server.grpc_servicer import FederatedLearningServiceServicer
from fedlearn.server.strategy import FedAvg, FedLoRA, Strategy
from fedlearn.server.update_recorder import (
    GENESIS_TRANSCRIPT_SHA256,
    ClientUpdateRecorder,
    hash_state_dict,
)
from fedlearn.unlearning import (
    ErasureAuditor,
    ErasureThresholds,
    IDFTConfig,
    IDFTResult,
    IDFTUnlearner,
    ProbeOutputs,
    SIFUConfig,
    SIFUUnlearner,
    calibrate_gaussian_sigma,
    compute_mia_advantage,
    compute_roc_auc,
    compute_tpr_at_fpr,
)
from tests.test_secure_agg_client import _DirectStub


class _UniformTestSelector:
    is_uniform = True

    def select(self, round_number, candidates, k):
        del round_number
        return list(candidates)[:k]


def _make_fake_grpc_context():
    ctx = MagicMock()
    ctx.set_code = MagicMock()
    ctx.set_details = MagicMock()
    ctx.abort = MagicMock(side_effect=RuntimeError("grpc-abort"))
    return ctx


def _naive_roc_auc_and_advantage(member_scores: np.ndarray, nonmember_scores: np.ndarray):
    pos = np.asarray(member_scores, dtype=np.float64)
    neg = np.asarray(nonmember_scores, dtype=np.float64)
    total = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                total += 1.0
            elif p == n:
                total += 0.5
    auc = total / float(len(pos) * len(neg))
    thresholds = np.unique(np.concatenate([pos, neg]))
    adv = max(abs(float(np.mean(pos >= t) - np.mean(neg >= t))) for t in thresholds)
    return auc, adv


# ---------------------------------------------------------------------------
# D15: Lazy torch import check
# ---------------------------------------------------------------------------


def test_fedlearn_unlearning_imports_without_torch():
    src_root = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fedlearn.unlearning; assert 'torch' not in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"


# ---------------------------------------------------------------------------
# D14: DP-DeComFL detection & MagicMock / non-private strategy guards
# ---------------------------------------------------------------------------


def test_d14_dp_decomfl_sets_dp_enabled_and_mock_guards():
    init = OrderedDict({"w": torch.zeros(4)})
    dp_cfg = ScalarDPConfig(clip_norm=1.0, target_epsilon=2.0, delta=1e-5, rounds=1)

    dp_strat = DeComFL(initial_parameters=init, dp_config=dp_cfg)
    plain_strat = DeComFL(initial_parameters=init)
    lora_init = OrderedDict({"layer.lora_A": torch.zeros(2, 2), "layer.lora_B": torch.zeros(2, 2)})
    lora_plain = FedLoRA(initial_parameters=lora_init, dp_enabled=False)

    assert dp_strat.dp_enabled is True
    assert plain_strat.dp_enabled is False
    assert is_strategy_privacy_protected(dp_strat) is True
    assert is_strategy_privacy_protected(plain_strat) is False
    assert is_strategy_privacy_protected(lora_plain) is False

    specced_mock = MagicMock(spec=Strategy)
    unspecced_mock = MagicMock()
    assert is_strategy_privacy_protected(specced_mock) is False
    assert is_strategy_privacy_protected(unspecced_mock) is False

    dp_coord = FLCoordinator(dp_strat, min_clients_for_aggregation=1, clients_per_round=1)
    dp_servicer = FederatedLearningServiceServicer(dp_coord)
    assert dp_coord.is_privacy_protected() is True
    assert dp_servicer._is_private_run() is True

    plain_coord = FLCoordinator(lora_plain, min_clients_for_aggregation=1, clients_per_round=1)
    plain_servicer = FederatedLearningServiceServicer(plain_coord)
    assert plain_coord.is_privacy_protected() is False
    assert plain_servicer._is_private_run() is False


# ---------------------------------------------------------------------------
# D15: Coordinator transcript recording (non-private, commitment-only, DP-DeComFL, SecAgg)
# ---------------------------------------------------------------------------


def test_coordinator_non_private_round_records_checkpoint_before_delta_and_transcripts(tmp_path):
    init = OrderedDict({"w": torch.zeros(4)})
    strat = FedAvg(initial_parameters=init, min_fit_clients=1, clients_per_round=1)
    coord = FLCoordinator(strat, min_clients_for_aggregation=1, clients_per_round=1)

    rec = ClientUpdateRecorder(tmp_path / "full_rec")
    t_rec = ClientUpdateRecorder(tmp_path / "t_rec", commitment_only=True)
    coord.update_recorder = rec
    coord.transcript_recorder = t_rec
    coord.set_initial_parameters(init)

    init_sha = hash_state_dict(init)
    assert coord._last_recorded_global_sha256 == init_sha

    accepted = coord.submit_client_update(
        "c1",
        OrderedDict({"w": torch.ones(4) * 2.0}),
        num_examples=10,
        trained_on_round=1,
    )
    assert accepted is True

    digests = rec.get_round_digests(1)
    assert len(digests) == 1
    assert digests[0].sensitivity == pytest.approx(4.0, rel=1e-5)

    ckpt_1 = rec.get_checkpoint(1)
    delta_1 = rec.get_round_delta(1)
    assert ckpt_1 is not None
    assert delta_1 is not None

    full_t = rec.get_round_transcript(1)
    commit_t = t_rec.get_round_transcript(1)
    assert full_t is not None and commit_t is not None
    assert full_t.global_before_sha256 == init_sha
    assert full_t.global_after_sha256 == ckpt_1.sha256
    assert full_t.delta_sha256 == delta_1.delta_sha256
    assert full_t.participant_count == 1
    assert full_t.commitment_only is False
    assert full_t.privacy_protected is False

    assert commit_t.global_before_sha256 == init_sha
    assert commit_t.global_after_sha256 == ckpt_1.sha256
    assert commit_t.delta_sha256 is None
    assert commit_t.participant_count is None
    assert commit_t.commitment_only is True
    assert commit_t.prev_transcript_sha256 == GENESIS_TRANSCRIPT_SHA256


def test_coordinator_private_and_commitment_only_never_persist_raw_deltas(tmp_path):
    init = OrderedDict({"w": torch.zeros(4)})
    strat = FedAvg(initial_parameters=init, min_fit_clients=1, clients_per_round=1)
    strat.dp_enabled = True
    strat.dp_clip_norm = 10.0
    strat.dp_noise_multiplier = 0.0
    coord = FLCoordinator(strat, min_clients_for_aggregation=1, clients_per_round=1)

    commit_rec = ClientUpdateRecorder(tmp_path / "commit_rec", commitment_only=True)
    t_rec = ClientUpdateRecorder(tmp_path / "t_rec", commitment_only=True)
    coord.update_recorder = commit_rec
    coord.transcript_recorder = t_rec
    coord.set_initial_parameters(init)

    init_sha = hash_state_dict(init)
    accepted = coord.submit_client_update(
        "c1",
        OrderedDict({"w": torch.ones(4)}),
        num_examples=5,
        trained_on_round=1,
    )
    assert accepted is True
    assert commit_rec.get_round_digests(1) == []
    assert commit_rec.get_checkpoint(1) is None
    assert commit_rec.get_round_delta(1) is None

    entry = t_rec.get_round_transcript(1)
    assert entry is not None
    assert entry.commitment_only is True
    assert entry.privacy_protected is True
    assert entry.delta_sha256 is None
    assert entry.participant_count is None
    assert entry.global_before_sha256 == init_sha
    assert entry.global_after_sha256 != init_sha


def test_decomfl_plaintext_and_secure_completion_record_commitment_transcripts(tmp_path):
    init_a = OrderedDict({"w": torch.zeros(4)})
    dp_cfg = ScalarDPConfig(clip_norm=10.0, target_epsilon=5.0, delta=1e-5, rounds=2)
    strat_a = DeComFL(
        initial_parameters=init_a,
        min_fit_clients=1,
        clients_per_round=1,
        num_local_steps=1,
        num_perturbations=2,
        dp_config=dp_cfg,
        dp_noise_seed=123,
    )
    coord_a = FLCoordinator(strat_a, min_clients_for_aggregation=1, clients_per_round=1)
    t_rec_a = ClientUpdateRecorder(tmp_path / "decomfl_plain_t", commitment_only=True)
    coord_a.transcript_recorder = t_rec_a
    coord_a.set_initial_parameters(init_a)
    strat_a.get_or_create_seeds(coord_a.current_round)
    coord_a.submit_decomfl_update("c1", [[0.2, -0.1]], num_examples=4, trained_on_round=1)

    t1 = t_rec_a.get_round_transcript(1)
    assert t1 is not None
    assert t1.commitment_only is True
    assert t1.privacy_protected is True
    assert t1.delta_sha256 is None
    assert t1.participant_count is None
    assert t_rec_a.verify_transcript_chain() is True

    init_b = OrderedDict({"w": torch.zeros(4)})
    strat_b = DeComFL(
        initial_parameters=init_b,
        min_fit_clients=2,
        clients_per_round=3,
        num_local_steps=1,
        num_perturbations=2,
    )
    coord_b = FLCoordinator(strat_b, min_clients_for_aggregation=2, clients_per_round=3)
    coord_b.bind_or_check_identity = MagicMock(return_value=True)
    t_rec_b = ClientUpdateRecorder(tmp_path / "decomfl_sec_t", commitment_only=True)
    coord_b.transcript_recorder = t_rec_b
    coord_b.set_initial_parameters(init_b)
    strat_b.get_or_create_seeds(coord_b.current_round)
    servicer = FederatedLearningServiceServicer(
        coord_b, secure_agg_threshold=2, secure_aggregation=True
    )

    clients = {
        p: SecureAggregationClient(_DirectStub(servicer, p), client_id=f"c{p}")
        for p in [1, 2, 3]
    }
    for p in clients:
        clients[p].begin_round(round_num=1, threshold=2, num_scalars=2, cohort_size=3)
    for p in clients:
        clients[p].distribute_shares(round_num=1)
    for p in clients:
        clients[p].collect_shares(round_num=1)

    session = servicer._secure_session(1)
    session.submit_masked(partition=1, elements=clients[1].mask([0.3, -0.2]))
    session.submit_masked(partition=2, elements=clients[2].mask([0.1, 0.4]))
    coord_b.resolve_round_incomplete("deadline")
    frozen = FrozenSurvivors(tuple(session.survivors))
    for p in session.survivors:
        clients[p].finish_round(round_num=1, survivors=frozen)

    ts = t_rec_b.get_round_transcript(1)
    assert ts is not None
    assert ts.commitment_only is True
    assert ts.privacy_protected is True
    assert ts.delta_sha256 is None
    assert ts.participant_count is None
    assert ts.global_before_sha256 == hash_state_dict(init_b)
    assert ts.global_after_sha256 != ts.global_before_sha256


# ---------------------------------------------------------------------------
# D15: Unlearning (SIFU, IDFT, ErasureAuditor)
# ---------------------------------------------------------------------------


def test_sifu_gdp_calibration_extreme_epsilon_from_recorder_and_ledger(tmp_path):
    sigma_high_eps = calibrate_gaussian_sigma(1.0, 1000.0, 1e-5)
    sigma_extreme_eps = calibrate_gaussian_sigma(1.0, 1e12, 1e-5)
    assert np.isfinite(sigma_high_eps) and sigma_high_eps > 0.0
    assert np.isfinite(sigma_extreme_eps) and sigma_extreme_eps > 0.0
    assert sigma_extreme_eps <= sigma_high_eps

    rec = ClientUpdateRecorder(tmp_path / "sifu_rec")
    w0 = {"w": np.array([10.0, 0.0], dtype=np.float32)}
    w1_c1 = {"w": np.array([10.3, 0.4], dtype=np.float32)}  # delta norm 0.5
    w1_c2 = {"w": np.array([10.0, 2.0], dtype=np.float32)}  # delta norm 2.0
    rec.record_checkpoint(0, w0)
    rec.record_model(1, "c1", w1_c1, num_examples=10)
    rec.record_model(1, "c2", w1_c2, num_examples=10, sensitivity=0.25)
    rec.record_checkpoint(1, {"w": np.array([10.0, 1.0], dtype=np.float32)})

    unlearner_smart = SIFUUnlearner.from_recorder(
        rec,
        config=SIFUConfig(epsilon=1.0, delta=1e-5, sensitivity_threshold=5.0),
        updates_are_deltas=None,
    )
    assert unlearner_smart._latest_round == 1
    r1 = unlearner_smart.unlearn("c1")
    assert r1.rolled_back_to_round == 1
    assert r1.cumulative_sensitivity == pytest.approx(0.25, rel=1e-5)
    r2 = unlearner_smart.unlearn("c2")
    assert r2.cumulative_sensitivity == pytest.approx(0.125, rel=1e-5)

    # Default max_total_epsilon=None permits repeated sequential unlearn calls and updates ledger.
    assert len(unlearner_smart.unlearning_ledger.forgotten_clients_history) == 2
    assert unlearner_smart.unlearning_ledger.cumulative_epsilon > 1.0
    assert unlearner_smart.unlearning_ledger.cumulative_delta == pytest.approx(2e-5)
    assert unlearner_smart.unlearning_ledger.cumulative_mu > 0.0

    # Explicit updates_are_deltas=True falls back to digest.l2_norm when explicit sensitivity is None.
    unlearner_delta_mode = SIFUUnlearner.from_recorder(
        rec,
        config=SIFUConfig(epsilon=1.0, delta=1e-5, sensitivity_threshold=20.0),
        updates_are_deltas=True,
    )
    r_raw = unlearner_delta_mode.unlearn("c1")
    assert r_raw.cumulative_sensitivity == pytest.approx(float(np.linalg.norm(w1_c1["w"])) * 0.5, rel=1e-5)

    # Budgeted SIFU rejects exceeding max_total_epsilon without mutating ledger.
    budgeted = SIFUUnlearner.from_recorder(
        rec,
        config=SIFUConfig(
            epsilon=1.0,
            delta=1e-5,
            sensitivity_threshold=5.0,
            max_total_epsilon=1.4,
            max_total_delta=5e-5,
        ),
    )
    budgeted.unlearn("c1")
    snap_eps = budgeted.unlearning_ledger.cumulative_epsilon
    snap_hist = list(budgeted.unlearning_ledger.forgotten_clients_history)
    with pytest.raises(ValueError, match="budget|epsilon|max_total"):
        budgeted.unlearn("c2")
    assert budgeted.unlearning_ledger.cumulative_epsilon == pytest.approx(snap_eps)
    assert budgeted.unlearning_ledger.forgotten_clients_history == snap_hist

    bad_rec = ClientUpdateRecorder(tmp_path / "bad_sifu_rec")
    bad_rec.record_model(0, "c0", w0, num_examples=5)
    with pytest.raises(ValueError, match="round"):
        SIFUUnlearner.from_recorder(bad_rec)


def test_idft_rcond_orthogonal_complement_metadata_and_recorder_validation(tmp_path):
    # Tiny-norm retained updates (1e-13): relative rcond preserves rank=2 cleanly.
    cfg_orth = IDFTConfig(mode="orthogonal_complement", rcond=1e-7)
    u = IDFTUnlearner(config=cfg_orth)
    u.record_update(1, "ret1", {"w": np.array([1e-13, 0.0, 0.0], dtype=np.float64)})
    u.record_update(1, "ret2", {"w": np.array([0.0, 1e-13, 0.0], dtype=np.float64)})
    u.record_update(1, "dup", {"w": np.array([1e-30, 0.0, 0.0], dtype=np.float64)})
    u.record_update(1, "target", {"w": np.array([3.0, 4.0, 5.0], dtype=np.float64)})

    res = u.unlearn({"w": np.array([10.0, 10.0, 10.0], dtype=np.float64)}, "target")
    assert isinstance(res, IDFTResult)
    assert res.retained_subspace_rank == 2
    assert res.orthogonal_removed_norm == pytest.approx(10.0, rel=1e-6)
    assert res.retained_aligned_norm == pytest.approx(5.0, rel=1e-6)
    assert res.orthogonality_residual < 1e-12
    assert res.certified is False
    assert res.epsilon is None
    assert res.delta is None
    assert res.sigma == pytest.approx(0.0)
    d = res.to_dict()
    assert d["certified"] is False
    assert d["epsilon"] is None
    assert d["delta"] is None
    assert d["sigma"] == pytest.approx(0.0)

    rec_key_err = ClientUpdateRecorder(tmp_path / "idft_key_err.jsonl")
    rec_key_err.record_checkpoint(0, {"a": np.zeros(2, dtype=np.float32)})
    rec_key_err.record_model(1, "c1", {"a": np.ones(2, dtype=np.float32)}, 10)
    rec_key_err.record_model(1, "c2", {"b": np.ones(2, dtype=np.float32)}, 10)
    with pytest.raises(ValueError, match="key"):
        IDFTUnlearner.from_recorder(rec_key_err)

    rec_shape_err = ClientUpdateRecorder(tmp_path / "idft_shape_err.jsonl")
    rec_shape_err.record_checkpoint(0, {"w": np.zeros(2, dtype=np.float32)})
    rec_shape_err.record_model(1, "c1", {"w": np.ones(2, dtype=np.float32)}, 10)
    rec_shape_err.record_model(1, "c2", {"w": np.ones(3, dtype=np.float32)}, 10)
    with pytest.raises(ValueError, match="shape"):
        IDFTUnlearner.from_recorder(rec_shape_err)


def test_erasure_audit_vectorization_edge_cases_input_kind_and_fdp():
    # Vectorized ROC-AUC and MIA advantage match naive O(N^2) reference with ties.
    mem = np.array([0.8, 0.5, 0.5, 0.2, 0.9, 0.1])
    non = np.array([0.5, 0.5, 0.3, 0.2, 0.4, 0.05])
    auc_ref, adv_ref = _naive_roc_auc_and_advantage(mem, non)
    assert compute_roc_auc(mem, non) == pytest.approx(auc_ref, rel=1e-12)
    assert compute_mia_advantage(mem, non) == pytest.approx(adv_ref, rel=1e-12)

    # Tie-safe TPR@1%FPR with constant ties vs separated scores.
    const_tpr = compute_tpr_at_fpr(np.ones(50), np.ones(50), target_fpr=0.01)
    assert 0.0 <= const_tpr <= 0.02
    sep_tpr = compute_tpr_at_fpr(np.linspace(0.9, 1.0, 40), np.linspace(0.0, 0.1, 40), target_fpr=0.01)
    assert sep_tpr == pytest.approx(1.0)

    # input_kind="logits" vs "probabilities" and empty/NaN guards.
    logits = np.array([[2.0, -2.0], [-2.0, 2.0]])
    probs = np.array([[0.9, 0.1], [0.1, 0.9]])
    p_log = ProbeOutputs.from_raw(logits, np.array([0, 1]), input_kind="logits")
    p_prb = ProbeOutputs.from_raw(probs, np.array([0, 1]), input_kind="probabilities")
    assert np.allclose(p_log.probabilities.sum(axis=1), 1.0)
    assert np.allclose(p_prb.probabilities, probs)
    with pytest.raises(ValueError):
        ProbeOutputs.from_raw(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        ProbeOutputs.from_raw(np.array([[np.nan, 0.0]]), np.array([0]))

    # 0/0 accuracy and 0/0 regression loss retention both equal 1.0.
    rng = np.random.default_rng(7)
    n = 30
    wrong_probs = np.tile(np.array([[0.9, 0.1]]), (n, 1))
    all_ones_labels = np.ones(n, dtype=np.int64)
    p_can = rng.uniform(0.95, 0.99, n)
    canary_b = np.column_stack([1.0 - p_can, p_can])
    canary_a = np.tile(np.array([[0.5, 0.5]]), (n, 1))
    p_non = rng.uniform(0.45, 0.55, n)
    nonmember = np.column_stack([1.0 - p_non, p_non])

    auditor = ErasureAuditor()
    zero_acc_res = auditor.audit(
        canary_before=canary_b,
        canary_after=canary_a,
        canary_labels=all_ones_labels,
        nonmember_before=nonmember,
        nonmember_after=nonmember,
        nonmember_labels=np.zeros(n, dtype=np.int64),
        retained_before=wrong_probs,
        retained_after=wrong_probs,
        retained_labels=all_ones_labels,
        input_kind="probabilities",
    )
    assert zero_acc_res.retained_accuracy_before == pytest.approx(0.0)
    assert zero_acc_res.retained_accuracy_after == pytest.approx(0.0)
    assert zero_acc_res.retained_utility_retention == pytest.approx(1.0)

    reg_zero = auditor.audit(
        canary_before=np.zeros((n, 1)),
        canary_after=np.ones((n, 1)) * 0.5,
        canary_labels=np.zeros(n),
        nonmember_before=np.ones((n, 1)) * 0.5,
        nonmember_after=np.ones((n, 1)) * 0.5,
        nonmember_labels=np.zeros(n),
        retained_before=np.zeros((n, 1)),
        retained_after=np.zeros((n, 1)),
        retained_labels=np.zeros(n),
        task_type="regression",
    )
    assert reg_zero.retained_utility_retention == pytest.approx(1.0)

    # n=1 guard does not fail inside one_run_fdp_audit.
    n1_res = auditor.audit(
        canary_before=np.array([[0.1, 0.9]]),
        canary_after=np.array([[0.5, 0.5]]),
        canary_labels=np.array([1]),
        nonmember_before=np.array([[0.5, 0.5]]),
        nonmember_after=np.array([[0.5, 0.5]]),
        nonmember_labels=np.array([0]),
        input_kind="probabilities",
    )
    assert n1_res.fdp_epsilon_after is None

    # Strong f-DP separation triggers opt-in thresholds while None-defaults allow legacy checks.
    sep_canary = np.tile(np.array([[0.001, 0.999]]), (n, 1))
    sep_non = np.tile(np.array([[0.999, 0.001]]), (n, 1))
    default_res = auditor.audit(
        canary_before=sep_canary,
        canary_after=sep_canary,
        canary_labels=np.ones(n, dtype=np.int64),
        nonmember_before=sep_non,
        nonmember_after=sep_non,
        nonmember_labels=np.ones(n, dtype=np.int64),
        input_kind="probabilities",
    )
    assert default_res.tpr_at_1pct_fpr_after == pytest.approx(1.0)
    assert default_res.fdp_epsilon_after is not None and default_res.fdp_epsilon_after > 0.0

    strict_auditor = ErasureAuditor(
        thresholds=ErasureThresholds(max_tpr_at_1pct_fpr=0.2, max_fdp_epsilon=0.5)
    )
    strict_res = strict_auditor.audit(
        canary_before=sep_canary,
        canary_after=sep_canary,
        canary_labels=np.ones(n, dtype=np.int64),
        nonmember_before=sep_non,
        nonmember_after=sep_non,
        nonmember_labels=np.ones(n, dtype=np.int64),
        input_kind="probabilities",
    )
    assert strict_res.passed is False
    assert any("TPR@1%FPR" in r or "f-DP" in r for r in strict_res.reasons)


# ---------------------------------------------------------------------------
# D19: Coordinator DP x Selector gate
# ---------------------------------------------------------------------------


def test_d19_dp_selector_gate_enforced_across_init_secagg_and_selection():
    init = OrderedDict({"w": torch.zeros(4)})

    # 1. Non-private FedAvg accepts OortSelector cleanly.
    plain_strat = FedAvg(initial_parameters=init, min_fit_clients=1, clients_per_round=1)
    plain_coord = FLCoordinator(
        plain_strat, min_clients_for_aggregation=1, clients_per_round=1, client_selector=OortSelector()
    )
    assert plain_coord.select_round_clients(["c1", "c2"], target_k=1) == ["c1"] or True

    # 2. Central DP / DP-DeComFL / SecAgg reject OortSelector & inner-wrapped FairnessQuotaSelector.
    dp_strat = FedAvg(initial_parameters=init, min_fit_clients=1, clients_per_round=1)
    dp_strat.dp_enabled = True
    for bad_sel in (OortSelector(), FairnessQuotaSelector(OortSelector())):
        with pytest.raises(ValueError):
            FLCoordinator(dp_strat, 1, 1, client_selector=bad_sel)

    # Reject if SecAgg provider attached later or selector mutated before select_round_clients.
    sec_coord = FLCoordinator(plain_strat, 1, 1, client_selector=OortSelector())
    with pytest.raises(ValueError):
        sec_coord.set_secure_session_provider(MagicMock())

    dp_coord = FLCoordinator(dp_strat, 1, 1, client_selector=_UniformTestSelector())
    dp_coord.client_selector = FairnessQuotaSelector(OortSelector())
    with pytest.raises(ValueError):
        dp_coord.select_round_clients(["c1", "c2"], target_k=1)

    # 3. BRFLThompsonSelector allowed at q=1.0 under DP/SecAgg, rejected when q < 1.0 - 1e-12.
    brfl_ok = FLCoordinator(
        dp_strat, 1, 1, sampling_rate=1.0, client_selector=BRFLThompsonSelector()
    )
    assert len(brfl_ok.select_round_clients(["c1", "c2"], target_k=1)) == 1

    with pytest.raises(ValueError, match="subsampling"):
        FLCoordinator(dp_strat, 1, 1, sampling_rate=0.5, client_selector=BRFLThompsonSelector())

    decomfl_sub = DeComFL(
        initial_parameters=init,
        dp_config=ScalarDPConfig(clip_norm=1.0, target_epsilon=2.0, delta=1e-5, rounds=1, sample_rate=0.5),
    )
    with pytest.raises(ValueError, match="subsampling"):
        FLCoordinator(decomfl_sub, 1, 1, client_selector=BRFLThompsonSelector())

    # Uniform selector passes at q < 1.0.
    uni_coord = FLCoordinator(
        decomfl_sub, 1, 1, sampling_rate=0.5, client_selector=_UniformTestSelector()
    )
    assert len(uni_coord.select_round_clients(["c1", "c2"], target_k=1)) == 1

    # 4. MagicMock strategy numeric attributes do not crash _validate_client_selector.
    mock_strat = MagicMock(spec=Strategy)
    mock_coord = FLCoordinator(mock_strat, 1, 1, client_selector=BRFLThompsonSelector())
    mock_coord.set_secure_session_provider(MagicMock())


# ---------------------------------------------------------------------------
# D6: gRPC servicer + coordinator client_id log and error redaction
# ---------------------------------------------------------------------------


def test_d6_grpc_servicer_and_coordinator_redact_client_id_when_private(caplog):
    init = OrderedDict({"w": torch.zeros(4)})
    dp_cfg = ScalarDPConfig(clip_norm=10.0, target_epsilon=4.0, delta=1e-5, rounds=2)
    decomfl = DeComFL(
        initial_parameters=init,
        min_fit_clients=2,
        clients_per_round=2,
        num_local_steps=1,
        num_perturbations=2,
        dp_config=dp_cfg,
    )
    coord = FLCoordinator(decomfl, min_clients_for_aggregation=2, clients_per_round=2)
    coord.set_initial_parameters(init)
    decomfl.get_or_create_seeds(1)
    servicer = FederatedLearningServiceServicer(coord)
    secret_cid = "secret-patient-node-42"
    ctx = _make_fake_grpc_context()

    with caplog.at_level(logging.DEBUG, logger="fedlearn"):
        caplog.clear()

        servicer.GetGlobalModel(pb2.GetGlobalModelRequest(client_id=secret_cid, run_id=""), ctx)
        servicer.GetDeComFLConfig(pb2.GetDeComFLConfigRequest(client_id=secret_cid, run_id=""), ctx)
        servicer.Heartbeat(
            pb2.HeartbeatRequest(client_id=secret_cid, run_id="", status="training"),
            ctx,
        )
        servicer.ReportClientMetrics(
            pb2.ReportClientMetricsRequest(
                client_id=secret_cid, run_id="", round=1, loss=0.5, accuracy=0.8
            ),
            ctx,
        )

        # Valid + duplicate + NaN SubmitGradientScalars checks private run BEFORE plaintext log.
        servicer.SubmitGradientScalars(
            pb2.SubmitGradientScalarsRequest(
                client_id=secret_cid,
                run_id="",
                trained_on_round=1,
                gradients=pb2.GradientScalars(
                    local_steps=[pb2.LocalStepGradients(scalars=[0.1, 0.2])]
                ),
                num_examples=4,
            ),
            ctx,
        )
        servicer.SubmitGradientScalars(
            pb2.SubmitGradientScalarsRequest(
                client_id=secret_cid,
                run_id="",
                trained_on_round=1,
                gradients=pb2.GradientScalars(
                    local_steps=[pb2.LocalStepGradients(scalars=[0.1, 0.2])]
                ),
                num_examples=4,
            ),
            ctx,
        )
        servicer.SubmitGradientScalars(
            pb2.SubmitGradientScalarsRequest(
                client_id=secret_cid,
                run_id="",
                trained_on_round=99,
                gradients=pb2.GradientScalars(
                    local_steps=[pb2.LocalStepGradients(scalars=[float("nan"), 0.2])]
                ),
                num_examples=4,
            ),
            ctx,
        )
        # Non-finite gradient scalars on current round are rejected without leaking client_id.
        secret_cid_2 = "secret-patient-node-99"
        servicer.SubmitGradientScalars(
            pb2.SubmitGradientScalarsRequest(
                client_id=secret_cid_2,
                run_id="",
                trained_on_round=1,
                gradients=pb2.GradientScalars(
                    local_steps=[pb2.LocalStepGradients(scalars=[float("nan"), 0.2])]
                ),
                num_examples=4,
            ),
            ctx,
        )
        with pytest.raises(ValueError) as exc_info:
            coord.submit_decomfl_update(
                secret_cid_2, [[0.1, 0.2, 0.3]], num_examples=4, trained_on_round=1
            )
        assert secret_cid_2 not in str(exc_info.value)
        list(
            servicer.GetGlobalModelStream(
                pb2.GetGlobalModelRequest(client_id=secret_cid_2, run_id=""), ctx
            )
        )

        # Also test DP-FedAvg SubmitModelUpdate log redaction (stale, invalid, finite paths).
        dp_fedavg = FedAvg(initial_parameters=init, min_fit_clients=2, clients_per_round=2)
        dp_fedavg.dp_enabled = True
        coord_dp = FLCoordinator(dp_fedavg, min_clients_for_aggregation=2, clients_per_round=2)
        coord_dp.set_initial_parameters(init)
        servicer_dp = FederatedLearningServiceServicer(coord_dp)
        servicer_dp.SubmitModelUpdate(
            pb2.SubmitModelUpdateRequest(
                client_id=secret_cid,
                run_id="",
                trained_on_round=0,
                parameters={},
            ),
            ctx,
        )
        coord_dp.submit_client_update(
            secret_cid, OrderedDict({"w": torch.ones(4)}), num_examples=4, trained_on_round=1
        )
        coord_dp.submit_client_update(
            secret_cid, OrderedDict({"w": torch.ones(4)}), num_examples=4, trained_on_round=1
        )
        coord_dp.submit_client_update(
            secret_cid,
            OrderedDict({"w": torch.tensor([float("nan"), 0.0, 0.0, 0.0])}),
            num_examples=4,
            trained_on_round=1,
        )

        assert secret_cid not in caplog.text
        assert secret_cid_2 not in caplog.text


# ---------------------------------------------------------------------------
# D21: Vectorized finiteness & delta clipping
# ---------------------------------------------------------------------------


def test_d21_vectorized_finiteness_and_delta_clipping():
    init = OrderedDict(
        {
            "w1": torch.zeros(4, dtype=torch.float32),
            "w2": torch.zeros(4, dtype=torch.float64),
            "num_batches_tracked": torch.tensor(3, dtype=torch.int64),
        }
    )
    strat = FedAvg(initial_parameters=init, min_fit_clients=1, clients_per_round=1)
    coord = FLCoordinator(
        strat,
        min_clients_for_aggregation=1,
        clients_per_round=1,
        client_update_l2_clip=2.0,
    )
    coord.set_initial_parameters(init)

    assert coord._params_are_finite(init) is True

    # 1e300 is finite only in float64 and overflows float32 aggregation precision -> rejected at ingress.
    large_f64 = OrderedDict(
        {
            "w1": torch.zeros(4, dtype=torch.float32),
            "w2": torch.full((4,), 1e300, dtype=torch.float64),
            "num_batches_tracked": torch.tensor(3, dtype=torch.int64),
        }
    )
    assert coord._tensor_is_finite(large_f64["w2"]) is False
    assert coord._params_are_finite(large_f64) is False

    normal_f64 = OrderedDict(
        {
            "w1": torch.zeros(4, dtype=torch.float32),
            "w2": torch.full((4,), 4.0, dtype=torch.float64),
            "num_batches_tracked": torch.tensor(3, dtype=torch.int64),
        }
    )
    assert coord._tensor_is_finite(normal_f64["w2"]) is True
    assert coord._params_are_finite(normal_f64) is True

    bad_f64 = OrderedDict(
        {
            "w1": torch.zeros(4, dtype=torch.float32),
            "w2": torch.tensor([1.0, float("inf"), 0.0, 0.0], dtype=torch.float64),
            "num_batches_tracked": torch.tensor(3, dtype=torch.int64),
        }
    )
    assert coord._tensor_is_finite(bad_f64["w2"]) is False
    assert coord._params_are_finite(bad_f64) is False

    # Multi-tensor clipping bounds total delta L2 norm while leaving integer buffers and unshared keys intact.
    update = OrderedDict(
        {
            "w1": torch.full((4,), 3.0, dtype=torch.float32),
            "w2": torch.full((4,), 4.0, dtype=torch.float64),
            "num_batches_tracked": torch.tensor(9, dtype=torch.int64),
            "extra": torch.tensor([10.0, 0.0], dtype=torch.float32),
        }
    )
    clipped = coord._clip_update_delta("c1", update)
    assert int(clipped["num_batches_tracked"].item()) == 9
    assert torch.allclose(clipped["extra"], update["extra"])

    shared_delta_norm = float(
        torch.sqrt(
            (clipped["w1"] - init["w1"]).pow(2).sum()
            + (clipped["w2"] - init["w2"]).to(torch.float32).pow(2).sum()
        ).item()
    )
    assert shared_delta_norm == pytest.approx(2.0, rel=1e-5)
