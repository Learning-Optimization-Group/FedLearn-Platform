"""Comprehensive tests for M4 async/heterogeneous protocols, CPU-staged recovery, wire hardening, and servicer/coordinator security invariants."""
from __future__ import annotations

import hashlib
import json
import struct
import threading
from collections import OrderedDict
from unittest.mock import MagicMock

import grpc
import numpy as np
import pytest
import torch

from fedlearn.client.grpc_client import GrpcClient
from fedlearn.communication import serializer
from fedlearn.communication.generated import fedlearn_pb2 as pb
from fedlearn.communication.serializer import (
    _SAFE_DTYPES,
    chunks_to_parameters,
    parameters_to_chunks,
    parameters_to_proto,
    proto_to_parameters,
    state_dict_to_safetensors,
)
from fedlearn.server.composed_strategy import ComposedStrategy
from fedlearn.server.coordinator import FLCoordinator
from fedlearn.server.fedbuff import FedBuff, FedBuffStrategy
from fedlearn.server.fednova import FedNova, FedNovaStrategy
from fedlearn.server.grpc_servicer import (
    SERVER_PROTOCOL_VERSION,
    FederatedLearningServiceServicer,
)
from fedlearn.server.recovery import (
    RoundSnapshot,
    capture_round,
    restore_strategy,
    validate_checkpoint_strategy,
    validate_snapshot,
)
from fedlearn.server.robust_aggregation import RobustAggregator
from fedlearn.server.scaffold import SCAFFOLD, SCAFFOLDStrategy
from fedlearn.server.strategy import DPFedAvg, FedAvg, FedLoRA, FedOpt, FedProx
from fedlearn.server.strategy_factory import create_strategy


# ---------------------------------------------------------------------------
# Shared test fixtures & helpers
# ---------------------------------------------------------------------------


def _params(w_val: float = 0.0, b_val: float = 0.0, device: str = "cpu") -> OrderedDict[str, torch.Tensor]:
    return OrderedDict([
        ("w", torch.full((4,), float(w_val), dtype=torch.float32, device=device)),
        ("b", torch.full((2,), float(b_val), dtype=torch.float32, device=device)),
    ])


def _lora_params(a_val: float = 1.0, b_val: float = 0.0, device: str = "cpu") -> OrderedDict[str, torch.Tensor]:
    return OrderedDict([
        ("layer.lora_A.weight", torch.full((2, 2), float(a_val), dtype=torch.float32, device=device)),
        ("layer.lora_B.weight", torch.full((2, 2), float(b_val), dtype=torch.float32, device=device)),
        ("head.weight", torch.full((2, 2), 0.5, dtype=torch.float32, device=device)),
    ])


def _lora_dp_params(a_val: float = 1.0, b_val: float = 0.0, device: str = "cpu") -> OrderedDict[str, torch.Tensor]:
    # Aggregatable keys sorted alphabetically before trailing lora_A so _aggregate_fit_dp preserves key order.
    return OrderedDict([
        ("adapter.lora_B.weight", torch.full((2, 2), float(b_val), dtype=torch.float32, device=device)),
        ("head.weight", torch.full((2, 2), 0.5, dtype=torch.float32, device=device)),
        ("layer.lora_A.weight", torch.full((2, 2), float(a_val), dtype=torch.float32, device=device)),
    ])


class _Aborted(Exception):
    pass


class _TestContext:
    """Fake gRPC ServicerContext recording status codes and simulating real abort() raises."""

    def __init__(self, metadata=(), active: bool = True, remaining: float = 60.0, peer_id: str = ""):
        self._metadata = list(metadata)
        self._active = active
        self._remaining = remaining
        self._peer = peer_id
        self.code = None
        self.details = None
        self.aborted = None

    def invocation_metadata(self):
        return tuple(self._metadata)

    def is_active(self):
        return self._active

    def time_remaining(self):
        return self._remaining

    def peer(self):
        return self._peer

    def set_code(self, code):
        self.code = code

    def set_details(self, details):
        self.details = details

    def abort(self, code, details):
        self.code = code
        self.details = details
        self.aborted = (code, details)
        raise _Aborted(details)


class _CanaryIterator:
    """Iterator whose __next__ fails the test if consumed before pre-stream checks reject."""

    def __iter__(self):
        return self

    def __next__(self):
        raise AssertionError("Iterator __next__ was called before pre-stream checks aborted")


# ===========================================================================
# 1. FedBuff / FedBuffStrategy & FLCoordinator(async_buffer_mode=True)
# ===========================================================================


class TestFedBuffAndAsyncCoordinator:
    def test_factory_and_alias_resolve_fedbuff(self):
        assert FedBuffStrategy is FedBuff
        strat = create_strategy("fedbuff", initial_parameters=_params(0.0), buffer_size=2)
        assert isinstance(strat, FedBuff)
        strat_alias = create_strategy("FedBuffStrategy", initial_parameters=_params(0.0), buffer_size=2)
        assert isinstance(strat_alias, FedBuff)

    def test_staleness_weight_polynomial_decay_and_clamping(self):
        fb = FedBuff(_params(0.0), buffer_size=2, staleness_alpha=0.5)
        assert fb.staleness_weight(0) == pytest.approx(1.0)
        assert fb.staleness_weight(3) == pytest.approx(0.5)
        assert fb.staleness_weight(-4) == pytest.approx(1.0)

        fb_unweighted = FedBuff(_params(0.0), buffer_size=2, staleness_alpha=0.0)
        assert fb_unweighted.staleness_weight(10) == pytest.approx(1.0)

    def test_buffer_update_accumulates_and_weights_by_round_snapshot(self):
        fb = FedBuff(
            _params(0.0, 0.0),
            buffer_size=2,
            staleness_alpha=0.5,
            server_learning_rate=1.0,
        )
        # Round 1: both updates trained on round 1 (staleness = 0)
        assert fb.buffer_update("c1", _params(2.0, 0.0), num_examples=5, trained_on_round=1) is None
        assert fb.pending_count == 1
        assert fb.current_round == 1

        out_r1 = fb.buffer_update("c2", _params(2.0, 4.0), num_examples=5, trained_on_round=1)
        assert out_r1 is not None
        assert fb.pending_count == 0
        assert fb.current_round == 2
        # w_2 = 0 + 1.0/2 * (2 + 2) = 2.0; b_2 = 0 + 1.0/2 * (0 + 4) = 2.0
        assert torch.allclose(out_r1["w"], torch.full((4,), 2.0))
        assert torch.allclose(out_r1["b"], torch.full((2,), 2.0))

        # Round 2: c3 submits stale update trained on round 1 (w=6.0 -> delta from w_1=0.0 is 6.0, tau=1)
        #          c1 submits fresh update trained on round 2 (w=4.0 -> delta from w_2=2.0 is 2.0, tau=0)
        assert fb.buffer_update("c3", _params(6.0, 2.0), num_examples=10, trained_on_round=1) is None
        out_r2 = fb.buffer_update("c1", _params(4.0, 2.0), num_examples=10, trained_on_round=2)
        assert out_r2 is not None
        assert fb.current_round == 3

        w_stale = 1.0 / ((1.0 + 1.0) ** 0.5)
        expected_w = 2.0 + 0.5 * (w_stale * 6.0 + 1.0 * 2.0)
        assert torch.allclose(out_r2["w"], torch.full((4,), expected_w), atol=1e-6)
        assert fb.last_round_stats["round"] == 2
        assert fb.last_round_stats["buffer_count"] == 2
        assert fb.last_round_stats["mean_staleness"] == pytest.approx(0.5)

    def test_buffer_update_drops_beyond_max_staleness_and_flush_buffer(self):
        fb = FedBuff(_params(0.0), buffer_size=3, staleness_alpha=0.5, max_staleness=1)
        fb.current_round = 4
        fb._record_round_snapshot(4, _params(1.0))
        fb._global = _params(1.0)

        # Staleness = 4 - 1 = 3 > max_staleness(1) -> dropped
        assert fb.buffer_update("stale-c", _params(10.0), num_examples=5, trained_on_round=1) is None
        assert fb.pending_count == 0

        # Empty flush returns None
        assert fb.flush_buffer() is None
        assert fb.current_round == 4

        # Partial buffer flush aggregates below threshold K=3
        assert fb.buffer_update("c1", _params(3.0), num_examples=5, trained_on_round=4) is None
        assert fb.pending_count == 1
        flushed = fb.flush_buffer()
        assert flushed is not None
        assert fb.pending_count == 0
        assert fb.current_round == 5
        # Delta = 3 - 1 = 2; scale = 1.0 / 1 = 1 -> new = 1 + 2 = 3
        assert torch.allclose(flushed["w"], torch.full((4,), 3.0))

    def test_fedbuff_validation_guards(self):
        with pytest.raises(ValueError, match="non-empty"):
            FedBuff(OrderedDict())
        with pytest.raises(ValueError, match="staleness_alpha"):
            FedBuff(_params(), staleness_alpha=-0.1)
        with pytest.raises(ValueError, match="max_staleness"):
            FedBuff(_params(), max_staleness=-1)

        fb = FedBuff(_params(), buffer_size=2)
        with pytest.raises(ValueError, match="num_examples"):
            fb.buffer_update("c1", _params(), num_examples=0)
        with pytest.raises(ValueError, match="mismatch"):
            fb.buffer_update("c1", OrderedDict([("other", torch.zeros(4))]), num_examples=5)
        with pytest.raises(ValueError, match="shape mismatch"):
            fb.buffer_update("c1", OrderedDict([("w", torch.zeros(5)), ("b", torch.zeros(2))]), num_examples=5)
        with pytest.raises(ValueError, match="non-finite"):
            fb.buffer_update("c1", _params(float("nan")), num_examples=5)

    def test_coordinator_async_buffer_staggered_and_duplicate_rejection(self):
        fb = FedBuff(_params(0.0), buffer_size=2, min_fit_clients=1, clients_per_round=2, staleness_alpha=0.5)
        coord = FLCoordinator(fb, min_clients_for_aggregation=1, clients_per_round=2, async_buffer_mode=True)
        coord.set_initial_parameters(_params(0.0))
        assert coord.async_buffer_mode is True

        # Round 1: duplicate (c1, 1) rejected while in buffer; distinct c2 completes round 1
        assert coord.submit_client_update("c1", _params(2.0), 10, trained_on_round=1) is True
        assert coord.submit_client_update("c1", _params(9.0), 10, trained_on_round=1) is False
        assert coord.submit_client_update("c2", _params(2.0), 10, trained_on_round=1) is True
        assert coord.current_round == 2
        assert torch.allclose(coord.get_global_model_params()["w"], torch.full((4,), 2.0))

        # Round 2: stale round-1 arrival from c3 accepted + fresh round-2 arrival from c1 completes round 2
        assert coord.submit_client_update("c3", _params(6.0), 10, trained_on_round=1) is True
        # Duplicate (c3, 1) rejected, whereas same client c3 with different trained_on_round=2 would be distinct
        assert coord.submit_client_update("c3", _params(7.0), 10, trained_on_round=1) is False
        # Future round > current_round rejected
        assert coord.submit_client_update("c4", _params(3.0), 10, trained_on_round=9) is False
        assert coord.submit_client_update("c1", _params(4.0), 10, trained_on_round=2) is True

        assert coord.current_round == 3
        assert fb.last_round_stats["mean_staleness"] == pytest.approx(0.5)

    def test_coordinator_async_buffer_allows_same_client_distinct_rounds_and_enforces_max_staleness(self):
        fb = FedBuff(_params(0.0), buffer_size=3, min_fit_clients=1, clients_per_round=3, max_staleness=1)
        coord = FLCoordinator(fb, min_clients_for_aggregation=1, clients_per_round=3, async_buffer_mode=True)
        coord.set_initial_parameters(_params(0.0))

        # Force round 3 to check max_staleness=1 and multi-round per-client entries
        coord.current_round = 3
        # Staleness 3 - 1 = 2 > max_staleness(1) -> rejected
        assert coord.submit_client_update("c1", _params(1.0), 5, trained_on_round=1) is False
        # Staleness 3 - 2 = 1 <= 1 -> accepted; same client on round 3 -> also accepted (distinct pair)
        assert coord.submit_client_update("c1", _params(1.0), 5, trained_on_round=2) is True
        assert coord.submit_client_update("c1", _params(2.0), 5, trained_on_round=3) is True
        assert coord.submit_client_update("c1", _params(9.0), 5, trained_on_round=2) is False
        assert coord.current_round == 3
        assert coord.submit_client_update("c2", _params(3.0), 5, trained_on_round=3) is True
        assert coord.current_round == 4

    def test_coordinator_async_buffer_concurrent_staggered_submissions(self):
        fb = FedBuff(_params(0.0), buffer_size=2, min_fit_clients=1, clients_per_round=2, staleness_alpha=0.5)
        coord = FLCoordinator(fb, min_clients_for_aggregation=1, clients_per_round=2, async_buffer_mode=True)
        coord.set_initial_parameters(_params(0.0))

        barrier = threading.Barrier(6)
        accepted_counts = []
        lock = threading.Lock()

        def worker(cid: str, val: float):
            barrier.wait(timeout=5)
            # Every thread submits for round 1; only 2 per round will fit before round advances
            ok = coord.submit_client_update(cid, _params(val), 10, trained_on_round=1)
            with lock:
                accepted_counts.append(ok)

        threads = [threading.Thread(target=worker, args=(f"c{i}", float(i + 1))) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
            assert not t.is_alive()

        assert all(accepted_counts)
        # 6 updates with buffer_size=2 -> exactly 3 aggregations (rounds 1->2->3->4)
        assert coord.current_round == 4
        assert torch.isfinite(coord.get_global_model_params()["w"]).all()


# ===========================================================================
# 2. SCAFFOLD / SCAFFOLDStrategy
# ===========================================================================


class TestSCAFFOLDStrategy:
    def test_factory_and_alias_resolve_scaffold(self):
        assert SCAFFOLDStrategy is SCAFFOLD
        strat = create_strategy("scaffold", initial_parameters=_params(0.0))
        assert isinstance(strat, SCAFFOLD)
        strat_alias = create_strategy("SCAFFOLDStrategy", initial_parameters=_params(0.0))
        assert isinstance(strat_alias, SCAFFOLD)

    def test_option_ii_updates_full_and_partial_participation(self):
        init = OrderedDict([
            ("w", torch.tensor([1.0, -1.0], dtype=torch.float32)),
            ("bn.running_mean", torch.tensor([0.0], dtype=torch.float32)),
            ("bn.running_var", torch.tensor([1.0], dtype=torch.float32)),
            ("bn.num_batches_tracked", torch.tensor([0], dtype=torch.int64)),
        ])
        # K * eta_l = 2 * 0.1 = 0.2, N = 4 total clients, 2 participating
        sc = SCAFFOLD(
            init,
            server_learning_rate=1.0,
            learning_rate=0.1,
            local_epochs=2,
            num_clients=4,
        )
        assert "bn.running_mean" not in sc.server_control
        assert "bn.running_var" not in sc.server_control
        assert "bn.num_batches_tracked" not in sc.server_control
        assert torch.equal(sc.get_server_control()["w"], torch.zeros(2))
        assert sc.get_client_config() == {"learning_rate": "0.1", "local_epochs": "2", "proximal_mu": "0.0"}

        y1 = OrderedDict([
            ("w", torch.tensor([1.4, -0.6], dtype=torch.float32)),  # delta_y = [+0.4, +0.4]
            ("bn.running_mean", torch.tensor([0.2], dtype=torch.float32)),
            ("bn.running_var", torch.tensor([0.0], dtype=torch.float32)),  # clamped >= 1e-6
            ("bn.num_batches_tracked", torch.tensor([3], dtype=torch.int64)),
        ])
        y2 = OrderedDict([
            ("w", torch.tensor([0.8, -1.2], dtype=torch.float32)),  # delta_y = [-0.2, -0.2]
            ("bn.running_mean", torch.tensor([0.6], dtype=torch.float32)),
            ("bn.running_var", torch.tensor([0.0], dtype=torch.float32)),
            ("bn.num_batches_tracked", torch.tensor([5], dtype=torch.int64)),
        ])
        out = sc.aggregate_fit(1, [("c1", y1, 10), ("c2", y2, 10)])
        assert out is not None

        # x_new = [1.0, -1.0] + 0.5 * ([0.4, 0.4] + [-0.2, -0.2]) = [1.1, -0.9]
        assert torch.allclose(out["w"], torch.tensor([1.1, -0.9]), atol=1e-6)
        assert torch.allclose(out["bn.running_mean"], torch.tensor([0.4]), atol=1e-6)
        assert out["bn.running_var"].item() == pytest.approx(1e-6, abs=1e-9)
        assert out["bn.num_batches_tracked"].item() == 5

        # Option II: dc_i = -c - delta_y / (K * eta_l), initially c=0, tau_eff=0.2
        # dc_1 = -[0.4, 0.4] / 0.2 = [-2.0, -2.0]; dc_2 = -[-0.2, -0.2] / 0.2 = [+1.0, +1.0]
        # c_new = 0 + (1 / 4) * ([-2.0, -2.0] + [1.0, 1.0]) = [-0.25, -0.25]
        assert torch.allclose(sc.get_client_control("c1")["w"], torch.tensor([-2.0, -2.0]), atol=1e-5)
        assert torch.allclose(sc.get_client_control("c2")["w"], torch.tensor([1.0, 1.0]), atol=1e-5)
        assert torch.allclose(sc.get_server_control()["w"], torch.tensor([-0.25, -0.25]), atol=1e-5)

        # Drift correction c - c_i
        assert torch.allclose(sc.compute_control_correction("c1")["w"], torch.tensor([1.75, 1.75]), atol=1e-5)
        assert torch.allclose(sc.compute_control_correction("c2")["w"], torch.tensor([-1.25, -1.25]), atol=1e-5)

    def test_explicit_control_delta_and_validation(self):
        init = OrderedDict([("w", torch.zeros(2, dtype=torch.float32))])
        sc = SCAFFOLD(init, learning_rate=0.1, local_epochs=2)
        y1 = OrderedDict([("w", torch.tensor([1.0, 2.0]))])
        dc1 = OrderedDict([("w", torch.tensor([0.3, -0.5]))])
        sc.aggregate_fit(1, [("c1", y1, 5, dc1)])
        assert torch.allclose(sc.get_client_control("c1")["w"], torch.tensor([0.3, -0.5]))
        assert torch.allclose(sc.get_server_control()["w"], torch.tensor([0.3, -0.5]))

        # Non-finite explicit delta_c rejected
        bad_dc = OrderedDict([("w", torch.tensor([float("inf"), 0.0]))])
        with pytest.raises(ValueError, match="non-finite"):
            sc.aggregate_fit(2, [("c1", y1, 5, bad_dc)])

        with pytest.raises(ValueError, match="buffer_names"):
            SCAFFOLD(init, buffer_names=["missing"])

    def test_scaffold_option_ii_reduces_non_iid_client_drift(self):
        # F_1(w) = 0.5*(w - 2)^2 + 10*w, F_2(w) = 0.5*(w - 2)^2 - 10*w => global F(w) = 0.5*(w - 2)^2, opt w* = 2.0
        init = OrderedDict([("w", torch.tensor([0.0], dtype=torch.float32))])
        lr, k_steps = 0.05, 5
        sc = SCAFFOLD(init, server_learning_rate=1.0, learning_rate=lr, local_epochs=k_steps)
        x = init["w"].clone()

        for r in range(1, 25):
            results = []
            for cid, bias in (("c1", 10.0), ("c2", -10.0)):
                corr = sc.compute_control_correction(cid)["w"]
                w_local = x.clone()
                for _ in range(k_steps):
                    grad = (w_local - 2.0) + bias
                    w_local = w_local - lr * (grad + corr)
                results.append((cid, OrderedDict([("w", w_local)]), 10))
            x = sc.aggregate_fit(r, results)["w"]

        assert abs(float(x.item()) - 2.0) < 0.05
        # Client controls track opposing heterogeneity biases (+10 vs -10)
        c1 = float(sc.get_client_control("c1")["w"].item())
        c2 = float(sc.get_client_control("c2")["w"].item())
        assert c1 == pytest.approx(-c2, abs=0.2)


# ===========================================================================
# 3. FedNova / FedNovaStrategy
# ===========================================================================


class TestFedNovaStrategy:
    def test_factory_and_alias_resolve_fednova(self):
        assert FedNovaStrategy is FedNova
        strat = create_strategy("fednova", initial_parameters=_params(0.0))
        assert isinstance(strat, FedNova)
        strat_alias = create_strategy("FedNovaStrategy", initial_parameters=_params(0.0))
        assert isinstance(strat_alias, FedNova)

    def test_normalization_factor_and_record_client_steps(self):
        fn_sgd = FedNova(_params(0.0), default_tau=3.0, momentum=0.0)
        assert fn_sgd.normalization_factor(5.0) == pytest.approx(5.0)
        fn_sgd.record_client_steps("c1", 2)
        fn_sgd.record_client_steps("c2", 10)
        with pytest.raises(ValueError, match="tau_i"):
            fn_sgd.record_client_steps("c3", 0)
        with pytest.raises(ValueError, match="tau_i"):
            fn_sgd.normalization_factor(float("nan"))

        rho = 0.9
        fn_mom = FedNova(_params(0.0), momentum=rho)
        tau = 4.0
        expected_a = (tau - rho * (1.0 - (rho ** tau)) / (1.0 - rho)) / (1.0 - rho)
        assert fn_mom.normalization_factor(tau) == pytest.approx(expected_a, rel=1e-6)

    def test_tau_eff_normalization_eliminates_objective_inconsistency(self):
        # F_1(w) = 0.5 * (w - 1)^2, F_2(w) = 0.5 * (w + 1)^2; equal dataset size n_1=n_2=100 -> global opt w* = 0.0
        # Client 1 runs tau_1 = 2 steps, Client 2 runs tau_2 = 10 steps with small lr.
        init = OrderedDict([("w", torch.tensor([0.0], dtype=torch.float32))])
        lr = 0.01
        fn = FedNova(init, server_learning_rate=1.0, learning_rate=lr)
        fn.record_client_steps("c1", 2)
        fn.record_client_steps("c2", 10)

        w_fn = init["w"].clone()
        w_avg = init["w"].clone()
        avg = FedAvg(init)

        for r in range(1, 30):
            # FedNova trajectory
            c1_fn = w_fn.clone()
            for _ in range(2):
                c1_fn = c1_fn - lr * (c1_fn - 1.0)
            c2_fn = w_fn.clone()
            for _ in range(10):
                c2_fn = c2_fn - lr * (c2_fn + 1.0)
            w_fn = fn.aggregate_fit(
                r,
                [
                    ("c1", OrderedDict([("w", c1_fn)]), 100),
                    ("c2", OrderedDict([("w", c2_fn)]), 100),
                ],
            )["w"]

            # Naive FedAvg trajectory on identical heterogeneous step budgets
            c1_avg = w_avg.clone()
            for _ in range(2):
                c1_avg = c1_avg - lr * (c1_avg - 1.0)
            c2_avg = w_avg.clone()
            for _ in range(10):
                c2_avg = c2_avg - lr * (c2_avg + 1.0)
            w_avg = avg.aggregate_fit(
                r,
                [
                    ("c1", OrderedDict([("w", c1_avg)]), 100),
                    ("c2", OrderedDict([("w", c2_avg)]), 100),
                ],
            )["w"]

        # Exact tau_eff = 0.5 * 2 + 0.5 * 10 = 6.0
        assert fn.last_tau_eff == pytest.approx(6.0)
        assert fn.last_round_stats["client_a"] == {"c1": pytest.approx(2.0), "c2": pytest.approx(10.0)}
        # FedNova stays centered near true global optimum w*=0, whereas naive FedAvg drifts toward client 2 (-2/3)
        assert abs(float(w_fn.item())) < 0.05
        assert float(w_avg.item()) < -0.5

    def test_fednova_unweighted_dict_and_4tuple_inputs(self):
        init = OrderedDict([
            ("w", torch.tensor([0.0], dtype=torch.float32)),
            ("bn.running_var", torch.tensor([1.0], dtype=torch.float32)),
            ("bn.num_batches_tracked", torch.tensor([0], dtype=torch.int64)),
        ])
        fn = FedNova(init, weighted=False, server_learning_rate=0.5, default_tau=4.0)
        out = fn.aggregate_fit(
            1,
            [
                ("c1", OrderedDict([("w", torch.tensor([4.0])), ("bn.running_var", torch.tensor([0.0])), ("bn.num_batches_tracked", torch.tensor([2]))]), 10, 2),
                {"client_id": "c2", "parameters": OrderedDict([("w", torch.tensor([8.0])), ("bn.running_var", torch.tensor([0.0])), ("bn.num_batches_tracked", torch.tensor([4]))]), "num_examples": 900, "tau_i": 4},
            ],
        )
        assert out is not None
        # weighted=False => p_1 = p_2 = 0.5, tau_eff = 0.5*(2 + 4) = 3.0
        # norm_delta = 0.5/2 * 4 + 0.5/4 * 8 = 1 + 1 = 2.0
        # new = 0 + 0.5 * 3.0 * 2.0 = 3.0
        assert fn.last_tau_eff == pytest.approx(3.0)
        assert torch.allclose(out["w"], torch.tensor([3.0]), atol=1e-6)
        assert out["bn.running_var"].item() >= 1e-6
        assert out["bn.num_batches_tracked"].item() == 4


# ===========================================================================
# 4. recovery.py across all 6 strategies + CPU staging + validate_snapshot
# ===========================================================================


def _make_recovery_strategy(kind: str, device: str = "cpu"):
    if kind == "FedAvg":
        return FedAvg(_params(0.0, 0.0, device=device), min_fit_clients=2, clients_per_round=2)
    if kind == "FedProx":
        return FedProx(
            _params(0.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            proximal_mu=0.1,
            learning_rate=0.05,
            local_epochs=2,
        )
    if kind == "FedOpt_adam":
        return FedOpt(
            _params(0.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            variant="adam",
            server_learning_rate=0.2,
            bias_correction=True,
        )
    if kind == "FedOpt_yogi":
        return FedOpt(
            _params(0.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            variant="yogi",
            server_learning_rate=0.2,
            buffer_names=("b",),
        )
    if kind == "RobustAggregator":
        return RobustAggregator(
            _params(0.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            method="trimmed_mean",
            trim_ratio=0.1,
            clip_norm=5.0,
        )
    if kind == "ComposedStrategy_none":
        return ComposedStrategy(
            _params(0.0, 0.0, device=device),
            rule="mean",
            clip_norm=2.0,
            central_noise_multiplier=0.5,
            noise_seed=1234,
            optimizer="none",
            min_fit_clients=2,
            clients_per_round=2,
        )
    if kind == "ComposedStrategy_adam":
        return ComposedStrategy(
            _params(0.0, 0.0, device=device),
            rule="centered_clip",
            rule_params={"tau": 2.0, "iterations": 1},
            clip_norm=2.0,
            central_noise_multiplier=0.4,
            noise_seed=4321,
            optimizer="adam",
            optimizer_lr=0.15,
            min_fit_clients=2,
            clients_per_round=2,
        )
    if kind == "FedLoRA_ffa":
        return FedLoRA(
            _lora_params(1.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            aggregation="FFA_LORA",
            dp_enabled=False,
        )
    if kind == "FedLoRA_ffa_dp":
        return FedLoRA(
            _lora_dp_params(1.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            aggregation="FFA_LORA",
            dp_enabled=True,
            dp_clip_norm=2.0,
            dp_noise_multiplier=0.3,
            dp_seed=999,
        )
    if kind == "FedLoRA_fedit":
        return FedLoRA(
            _lora_params(1.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            aggregation="FedIT",
            dp_enabled=False,
        )
    if kind == "RobustAggregator_mps":
        return RobustAggregator(
            _params(0.0, 0.0, device=device),
            min_fit_clients=2,
            clients_per_round=2,
            method="trimmed_mean",
            trim_ratio=0.1,
            clip_norm=None,
        )
    raise ValueError(f"Unknown test strategy kind {kind}")


def _round_updates(kind: str, step: float, device: str = "cpu"):
    if kind == "FedLoRA_ffa_dp":
        return [
            ("c1", _lora_dp_params(1.0 + step, step, device=device), 10),
            ("c2", _lora_dp_params(1.0 - 0.5 * step, 2.0 * step, device=device), 15),
        ]
    if kind.startswith("FedLoRA"):
        return [
            ("c1", _lora_params(1.0 + step, step, device=device), 10),
            ("c2", _lora_params(1.0 - 0.5 * step, 2.0 * step, device=device), 15),
        ]
    return [
        ("c1", _params(step, -step, device=device), 10),
        ("c2", _params(2.0 * step, 0.5 * step, device=device), 15),
    ]


class TestRecoveryAllStrategies:
    @pytest.mark.parametrize(
        "kind",
        [
            "FedAvg",
            "FedProx",
            "FedOpt_adam",
            "FedOpt_yogi",
            "RobustAggregator",
            "ComposedStrategy_none",
            "ComposedStrategy_adam",
            "FedLoRA_ffa",
            "FedLoRA_ffa_dp",
            "FedLoRA_fedit",
        ],
    )
    def test_capture_validate_and_restore_parity_across_all_strategies(self, kind):
        uninterrupted = _make_recovery_strategy(kind)
        validate_checkpoint_strategy(uninterrupted)

        model_r1 = uninterrupted.aggregate_fit(1, _round_updates(kind, 1.0))
        assert model_r1 is not None
        snap = capture_round(
            uninterrupted,
            completed_round=1,
            total_rounds=3,
            parameters=model_r1,
            history=[(1, {"loss": 0.42})],
            partition_to_client={1: "c1", 2: "c2"},
        )
        validate_snapshot(snap)

        # Every tensor in the snapshot is staged on CPU and contiguous
        for t in snap.parameters.values():
            assert t.device.type == "cpu"
            assert t.is_contiguous()
        for group_name, group in snap.strategy_tensors.items():
            if group_name == "_rng":
                continue
            for t in group.values():
                assert t.device.type == "cpu"
                assert t.is_contiguous()

        # Mutate original model_r1 in-place after capture -> snapshot stays isolated
        first_key = next(iter(model_r1))
        orig_snap_val = snap.parameters[first_key].clone()
        model_r1[first_key].add_(999.0)
        assert torch.equal(snap.parameters[first_key], orig_snap_val)

        # Uninterrupted round 2 vs restored fresh strategy round 2 must match bit-for-bit
        expected_r2 = uninterrupted.aggregate_fit(2, _round_updates(kind, 2.0))
        restored = _make_recovery_strategy(kind)
        if isinstance(restored, RobustAggregator):
            restored.last_round_failed = True
            restored.last_round_message = "stale failure"
        restore_strategy(restored, snap)
        if isinstance(restored, RobustAggregator):
            assert restored.last_round_failed is False
            assert restored.last_round_message is None
        actual_r2 = restored.aggregate_fit(2, _round_updates(kind, 2.0))

        assert list(actual_r2.keys()) == list(expected_r2.keys())
        for key in expected_r2:
            assert torch.equal(actual_r2[key], expected_r2[key])

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device unavailable")
    @pytest.mark.parametrize(
        "kind",
        ["FedAvg", "FedProx", "FedOpt_adam", "RobustAggregator_mps", "FedLoRA_ffa", "FedLoRA_ffa_dp"],
    )
    def test_mps_capture_stages_to_cpu_and_restores_back_to_mps(self, kind):
        uninterrupted = _make_recovery_strategy(kind, device="mps")
        model_r1 = uninterrupted.aggregate_fit(1, _round_updates(kind, 1.0, device="mps"))
        snap = capture_round(
            uninterrupted,
            completed_round=1,
            total_rounds=2,
            parameters=model_r1,
            history=[(1, None)],
        )
        validate_snapshot(snap)
        for t in snap.parameters.values():
            assert t.device.type == "cpu"
        for group_name, group in snap.strategy_tensors.items():
            if group_name != "_rng":
                for t in group.values():
                    assert t.device.type == "cpu"

        expected_r2 = uninterrupted.aggregate_fit(2, _round_updates(kind, 2.0, device="mps"))
        restored = _make_recovery_strategy(kind, device="mps")
        restore_strategy(restored, snap)
        if isinstance(restored, FedLoRA) and restored._frozen_a:
            for t in restored._frozen_a.values():
                assert t.device.type == "mps"
        actual_r2 = restored.aggregate_fit(2, _round_updates(kind, 2.0, device="mps"))
        expected_out_dev = "cpu" if kind == "FedLoRA_ffa_dp" else "mps"
        for key in expected_r2:
            assert actual_r2[key].device.type == expected_out_dev
            assert torch.allclose(actual_r2[key].cpu(), expected_r2[key].cpu(), atol=1e-6)

    def test_validate_snapshot_and_unsupported_strategies_rejections(self):
        # Unsupported strategies fail loudly
        for bad_strat in (
            FedBuff(_params()),
            SCAFFOLD(_params()),
            FedNova(_params()),
            DPFedAvg(_params(), dp_clip_norm=1.0, dp_noise_multiplier=1.0, dp_seed=1),
        ):
            with pytest.raises(ValueError, match="unsupported checkpoint strategy"):
                validate_checkpoint_strategy(bad_strat)

        # Build a valid FedOpt snapshot and test validate_snapshot corruption branches
        opt = _make_recovery_strategy("FedOpt_adam")
        m1 = opt.aggregate_fit(1, _round_updates("FedOpt_adam", 1.0))
        valid_snap = capture_round(
            opt,
            completed_round=1,
            total_rounds=3,
            parameters=m1,
            history=[(1, {"loss": 0.1})],
            partition_to_client={1: "c1"},
        )

        def _clone_snap(**overrides):
            data = dict(
                completed_round=valid_snap.completed_round,
                total_rounds=valid_snap.total_rounds,
                parameters=OrderedDict((k, v.clone()) for k, v in valid_snap.parameters.items()),
                strategy_type=valid_snap.strategy_type,
                strategy_config=json.loads(json.dumps(valid_snap.strategy_config)),
                strategy_tensors={
                    g: OrderedDict((k, v.clone()) for k, v in vals.items())
                    for g, vals in valid_snap.strategy_tensors.items()
                },
                history=list(valid_snap.history),
                partition_to_client=dict(valid_snap.partition_to_client),
                torch_rng_state=valid_snap.torch_rng_state.clone(),
                python_rng_state=valid_snap.python_rng_state,
                numpy_rng_state=valid_snap.numpy_rng_state,
            )
            data.update(overrides)
            return RoundSnapshot(**data)

        # Invalid round bounds
        with pytest.raises(ValueError, match="round bounds"):
            validate_snapshot(_clone_snap(completed_round=0))
        with pytest.raises(ValueError, match="round bounds"):
            validate_snapshot(_clone_snap(completed_round=4, total_rounds=3))

        # Incomplete strategy_tensors group
        incomplete = _clone_snap()
        del incomplete.strategy_tensors["_v"]
        with pytest.raises(ValueError, match="incomplete"):
            validate_snapshot(incomplete)

        # FedOpt _global divergence from completed model
        diverged = _clone_snap()
        diverged.strategy_tensors["_global"]["w"].add_(1.0)
        with pytest.raises(ValueError, match="global state differs"):
            validate_snapshot(diverged)

        # Duplicate client identity across partitions
        with pytest.raises(ValueError, match="identity bindings"):
            validate_snapshot(_clone_snap(partition_to_client={1: "dup", 2: "dup"}))
        with pytest.raises(ValueError, match="identity bindings"):
            validate_snapshot(_clone_snap(partition_to_client={-1: "c1"}))

        # History mismatch
        with pytest.raises(ValueError, match="history"):
            validate_snapshot(_clone_snap(history=[]))

        # Non-float32 / non-finite parameters
        bad_dtype = _clone_snap()
        bad_dtype.parameters["w"] = bad_dtype.parameters["w"].to(torch.float64)
        with pytest.raises(ValueError, match="float32"):
            validate_snapshot(bad_dtype)

        # Restore strategy mismatch leaves target untouched
        target = _make_recovery_strategy("FedOpt_adam")
        target._m = OrderedDict([("w", torch.ones(4)), ("b", torch.ones(2))])
        rng_before = torch.get_rng_state().clone()
        with pytest.raises(ValueError, match="configuration"):
            restore_strategy(
                FedOpt(_params(0.0, 0.0), variant="adam", server_learning_rate=0.9, min_fit_clients=2, clients_per_round=2),
                valid_snap,
            )
        assert torch.equal(torch.get_rng_state(), rng_before)
        assert torch.equal(target._m["w"], torch.ones(4))


# ===========================================================================
# 5. communication/serializer.py hardening
# ===========================================================================


class TestSerializerHardening:
    def test_bfloat16_rejected_from_safe_dtypes_and_proto_deserialization(self):
        assert "bfloat16" not in _SAFE_DTYPES

        proto = pb.ModelParameters()
        t = proto.tensors["w"]
        t.data = np.zeros(4, dtype=np.uint16).tobytes()
        t.dims.extend([4])
        t.dtype = "bfloat16"
        proto.num_examples_trained = 10

        with pytest.raises(ValueError, match="Unsafe dtype 'bfloat16'"):
            proto_to_parameters(proto)

        with pytest.raises(ValueError, match="only float32"):
            state_dict_to_safetensors(OrderedDict([("w", torch.zeros(4, dtype=torch.bfloat16))]))

    def test_wire_dtype_fp16_roundtrip_and_guards(self, monkeypatch):
        params = OrderedDict([
            ("weight", torch.linspace(-2.0, 2.0, 64, dtype=torch.float32).reshape(8, 8)),
            ("bias", torch.tensor([0.125, -0.375, 0.5, -1.25], dtype=torch.float32)),
        ])
        monkeypatch.setenv("FEDLEARN_WIRE_DTYPE", "float32")
        blob_f32 = state_dict_to_safetensors(params, num_examples=12)

        monkeypatch.setenv("FEDLEARN_WIRE_DTYPE", "fp16")
        chunks = list(parameters_to_chunks(params, num_examples=12, chunk_size=1024 * 1024, compress=False))
        assert len(chunks) == 1
        blob_f16 = chunks[0]["chunk_data"]
        assert len(blob_f16) < len(blob_f32)

        (hlen,) = struct.unpack("<Q", blob_f16[:8])
        header = json.loads(blob_f16[8:8 + hlen].decode("utf-8"))
        assert header["weight"]["dtype"] == "F16"
        assert header["weight"]["data_offsets"] == [0, 128]
        assert header["__metadata__"]["wire_dtype"] == "fp16"

        recovered, num_ex = chunks_to_parameters(blob_f16, compressed=False)
        assert num_ex == 12
        for k in params:
            assert recovered[k].dtype == torch.float32
            assert torch.allclose(recovered[k], params[k], atol=1e-3)

        # Overflowing float16 fails loudly
        overflow = OrderedDict([("w", torch.tensor([1e5, 0.0], dtype=torch.float32))])
        with pytest.raises(ValueError, match="overflows float16"):
            state_dict_to_safetensors(overflow, num_examples=1)

        # Unsupported wire dtype fails loudly
        monkeypatch.setenv("FEDLEARN_WIRE_DTYPE", "int8")
        with pytest.raises(ValueError, match="Unsupported FEDLEARN_WIRE_DTYPE"):
            state_dict_to_safetensors(params, num_examples=1)

    def test_missing_lz4_fails_loud_under_fedlearn_wire_compress_lz4(self, monkeypatch):
        params = _params(1.0, 2.0)
        valid_blob = state_dict_to_safetensors(params, num_examples=5, wire_dtype="float32")

        monkeypatch.setattr(serializer, "LZ4_AVAILABLE", False)
        monkeypatch.setenv("FEDLEARN_WIRE_COMPRESS", "lz4")

        with pytest.raises(RuntimeError, match="lz4"):
            list(parameters_to_chunks(params, num_examples=5))
        with pytest.raises(RuntimeError, match="lz4"):
            chunks_to_parameters(valid_blob)
        with pytest.raises(RuntimeError, match="lz4"):
            list(parameters_to_chunks(params, num_examples=5, compress=True))

        monkeypatch.setenv("FEDLEARN_WIRE_COMPRESS", "zstd")
        with pytest.raises(ValueError, match="Unsupported FEDLEARN_WIRE_COMPRESS"):
            list(parameters_to_chunks(params, num_examples=5))

    def test_sha256_tamper_rejection_on_chunked_upload_download_and_direct_corrupt_blob(self, monkeypatch):
        params = OrderedDict([
            ("w", torch.linspace(-1.0, 1.0, 32, dtype=torch.float32)),
        ])
        chunks = list(parameters_to_chunks(params, num_examples=8, chunk_size=64, compress=False))
        assert len(chunks) > 1
        reassembled = b"".join(c["chunk_data"] for c in chunks)
        expected_digest = hashlib.sha256(reassembled).hexdigest()
        assert all(c["sha256"] == expected_digest for c in chunks)

        # Flip the final byte inside the tensor payload (keeping valid safetensors header & length)
        tampered_chunks = [dict(c) for c in chunks]
        last_bytes = bytearray(tampered_chunks[-1]["chunk_data"])
        last_bytes[-1] ^= 0x01
        tampered_chunks[-1]["chunk_data"] = bytes(last_bytes)

        # 1) Server upload stream rejects tampered chunk via sha256 BEFORE chunks_to_parameters
        coord = MagicMock()
        servicer = FederatedLearningServiceServicer(coord, partition_extractor=None)
        decode_spy = MagicMock(side_effect=AssertionError("chunks_to_parameters should not run after sha256 failure"))
        monkeypatch.setattr("fedlearn.server.grpc_servicer.chunks_to_parameters", decode_spy)

        upload_msgs = [
            pb.ModelUpdateChunk(
                client_id="c1",
                trained_on_round=1,
                chunk_index=c["chunk_index"],
                total_chunks=c["total_chunks"],
                chunk_data=c["chunk_data"],
                is_final_chunk=c["is_final_chunk"],
                num_examples=c["num_examples"],
                codec=c["codec"],
                compressed=c["compressed"],
                total_bytes=c["total_bytes"],
                sha256=c["sha256"],
            )
            for c in tampered_chunks
        ]
        ctx = _TestContext()
        with pytest.raises(_Aborted):
            servicer.SubmitModelUpdateStream(iter(upload_msgs), ctx)
        assert ctx.code == grpc.StatusCode.INVALID_ARGUMENT
        assert "sha256" in (ctx.details or "").lower()
        decode_spy.assert_not_called()
        coord.submit_client_update.assert_not_called()

        # 2) Client download stream rejects tampered ModelChunk via sha256 BEFORE chunks_to_parameters
        monkeypatch.setattr("fedlearn.client.grpc_client._build_channel", lambda *_: MagicMock())
        client = GrpcClient("c1", "in-process")
        download_msgs = [
            pb.ModelChunk(
                chunk_index=c["chunk_index"],
                total_chunks=c["total_chunks"],
                chunk_data=c["chunk_data"],
                is_final_chunk=c["is_final_chunk"],
                current_round=1,
                config={},
                codec=c["codec"],
                compressed=c["compressed"],
                total_bytes=c["total_bytes"],
                sha256=c["sha256"],
            )
            for c in tampered_chunks
        ]
        client.stub = MagicMock()
        client.stub.GetGlobalModelStream.return_value = iter(download_msgs)
        client_decode_spy = MagicMock(side_effect=AssertionError("chunks_to_parameters should not run"))
        monkeypatch.setattr("fedlearn.client.grpc_client.chunks_to_parameters", client_decode_spy)
        with pytest.raises(ValueError, match="sha256 integrity check"):
            client.get_global_model()
        client_decode_spy.assert_not_called()

        # 3) Direct malformed/truncated payload tampering fails loudly in chunks_to_parameters
        with pytest.raises(ValueError):
            chunks_to_parameters(reassembled[:-5], compressed=False)
        corrupt_hdr = b"\xff" * 8 + reassembled[8:]
        with pytest.raises(ValueError):
            chunks_to_parameters(corrupt_hdr, compressed=False)


# ===========================================================================
# 6. grpc_servicer.py & coordinator.py hardening
# ===========================================================================


class TestServicerAndCoordinatorSecurity:
    def test_dp_status_sentinel_none_and_minus_one_on_add_remove(self):
        # strict_dp_ledger=True + add_remove + z > 0 => received_updates_this_round=None -> proto -1
        dp_strat = ComposedStrategy(
            _params(0.0),
            rule="mean",
            clip_norm=1.0,
            central_noise_multiplier=1.0,
            noise_seed=11,
            adjacency="add_remove",
            fixed_denominator=2.0,
            strict_dp_ledger=True,
            min_fit_clients=2,
            clients_per_round=2,
        )
        dp_coord = FLCoordinator(dp_strat, min_clients_for_aggregation=2, clients_per_round=2)
        dp_coord.set_initial_parameters(_params(0.0))
        assert dp_coord.submit_client_update("c1", _params(0.5), 10, trained_on_round=1) is True

        status = dp_coord.get_server_status()
        assert status["received_updates_this_round"] is None

        dp_servicer = FederatedLearningServiceServicer(dp_coord)
        resp = dp_servicer.GetServerStatus(pb.GetServerStatusRequest(), _TestContext())
        assert resp.received_updates_this_round == -1

        # replace_one DP and non-private FedAvg expose exact update count
        r1_strat = ComposedStrategy(
            _params(0.0),
            rule="mean",
            clip_norm=1.0,
            central_noise_multiplier=1.0,
            noise_seed=11,
            adjacency="replace_one",
            strict_dp_ledger=True,
            min_fit_clients=2,
            clients_per_round=2,
        )
        r1_coord = FLCoordinator(r1_strat, min_clients_for_aggregation=2, clients_per_round=2)
        r1_coord.set_initial_parameters(_params(0.0))
        r1_coord.submit_client_update("c1", _params(0.5), 10, trained_on_round=1)
        assert r1_coord.get_server_status()["received_updates_this_round"] == 1
        assert FederatedLearningServiceServicer(r1_coord).GetServerStatus(
            pb.GetServerStatusRequest(), _TestContext()
        ).received_updates_this_round == 1

    def test_privacy_redaction_under_dp_and_secagg(self, caplog):
        dp_strat = DPFedAvg(
            _params(0.0),
            min_fit_clients=2,
            clients_per_round=2,
            dp_clip_norm=1.0,
            dp_noise_multiplier=1.0,
            dp_seed=7,
            dp_adjacency="add_remove",
        )
        recorder = MagicMock()
        coord = FLCoordinator(
            dp_strat,
            min_clients_for_aggregation=2,
            clients_per_round=2,
            client_update_l2_clip=0.5,
        )
        coord.update_recorder = recorder
        coord.set_initial_parameters(_params(0.0))
        assert coord.is_privacy_protected() is True

        servicer = FederatedLearningServiceServicer(coord)
        assert servicer._is_private_run() is True

        # 1) Direct & RPC client metrics are suppressed
        coord.record_client_metrics({"client_id": "secret-alice", "loss": 0.1})
        assert coord.client_metrics_log == []
        assert coord.latest_metrics is None

        m_resp = servicer.ReportClientMetrics(
            pb.ReportClientMetricsRequest(client_id="secret-alice", run_id="r", round=1, loss=0.2, accuracy=0.8),
            _TestContext(),
        )
        assert m_resp.acknowledged is False
        assert coord.client_metrics_log == []

        # 2) SubmitModelUpdate redacts client timings, wire decode times, update_recorder, and clip log identity
        with caplog.at_level("WARNING"):
            up1 = pb.SubmitModelUpdateRequest(
                client_id="secret-alice",
                trained_on_round=1,
                parameters=parameters_to_proto(_params(5.0), 10),
                client_metrics={"time_data_loading_s": 0.4, "time_forward_backward_s": 0.9},
            )
            up2 = pb.SubmitModelUpdateRequest(
                client_id="secret-bob",
                trained_on_round=1,
                parameters=parameters_to_proto(_params(0.2), 10),
                client_metrics={"time_data_loading_s": 0.3, "time_forward_backward_s": 0.7},
            )
            assert servicer.SubmitModelUpdate(up1, _TestContext()).received is True
            assert coord._round_client_timings == {}
            assert coord._round_wire_decode_times == {}
            assert servicer.SubmitModelUpdate(up2, _TestContext()).received is True

        assert "secret-alice" not in caplog.text
        assert "secret-bob" not in caplog.text
        recorder.record_model.assert_not_called()
        recorder.record_round_delta.assert_not_called()
        recorder.record_checkpoint.assert_not_called()

        timings = coord.get_latest_timings(1)
        assert set(timings.keys()) == {"time_aggregation_s", "time_eval_s"}

        # 3) SecAgg flag alone makes a non-DP coordinator privacy-protected
        plain_coord = FLCoordinator(FedAvg(_params(0.0)), min_clients_for_aggregation=1, clients_per_round=1)
        assert plain_coord.is_privacy_protected() is False
        FederatedLearningServiceServicer(plain_coord, secure_aggregation=True)
        assert plain_coord.is_privacy_protected() is True

    def test_se15_one_to_one_token_to_client_binding_conflict_rejection(self):
        strat = FedAvg(_params(0.0), min_fit_clients=2, clients_per_round=2)
        coord = FLCoordinator(strat, min_clients_for_aggregation=2, clients_per_round=2)
        coord.set_initial_parameters(_params(0.0))

        # Direct coordinator bijection enforcement
        assert coord.bind_or_check_identity(1, "alice") is True
        assert coord.bind_or_check_identity(1, "alice") is True
        assert coord.bind_or_check_identity(1, "sybil") is False
        assert coord.bind_or_check_identity(2, "alice") is False

        # End-to-end servicer RPC enforcement via partition_extractor
        coord2 = FLCoordinator(FedAvg(_params(0.0)), min_clients_for_aggregation=2, clients_per_round=2)
        coord2.set_initial_parameters(_params(0.0))
        active_partition = {"val": 1}
        servicer = FederatedLearningServiceServicer(coord2, partition_extractor=lambda ctx: active_partition["val"])

        reg_ok = servicer.RegisterClient(
            pb.RegisterClientRequest(client_id="alice", run_id="r", protocol_version=SERVER_PROTOCOL_VERSION),
            _TestContext(),
        )
        assert reg_ok.status == pb.RegisterClientResponse.Status.ACCEPTED

        # Same token partition claiming a different client_id -> PERMISSION_DENIED across unary & stream RPCs
        ctx_sybil = _TestContext()
        with pytest.raises(_Aborted):
            servicer.RegisterClient(
                pb.RegisterClientRequest(client_id="bob", run_id="r", protocol_version=SERVER_PROTOCOL_VERSION),
                ctx_sybil,
            )
        assert ctx_sybil.code == grpc.StatusCode.PERMISSION_DENIED

        ctx_update = _TestContext()
        with pytest.raises(_Aborted):
            servicer.SubmitModelUpdate(
                pb.SubmitModelUpdateRequest(
                    client_id="bob",
                    trained_on_round=1,
                    parameters=parameters_to_proto(_params(1.0), 5),
                ),
                ctx_update,
            )
        assert ctx_update.code == grpc.StatusCode.PERMISSION_DENIED

        # Different partition claiming already-bound "alice" -> PERMISSION_DENIED
        active_partition["val"] = 2
        ctx_steal = _TestContext()
        with pytest.raises(_Aborted):
            servicer.Heartbeat(
                pb.HeartbeatRequest(client_id="alice", run_id="r", status="TRAINING"),
                ctx_steal,
            )
        assert ctx_steal.code == grpc.StatusCode.PERMISSION_DENIED

        # ReportClientMetrics also rejects mismatched client_id for bound partition
        active_partition["val"] = 1
        m_resp = servicer.ReportClientMetrics(
            pb.ReportClientMetricsRequest(client_id="bob", run_id="r", round=1, loss=0.5, accuracy=0.5),
            _TestContext(),
        )
        assert m_resp.acknowledged is False
        assert coord2.client_metrics_log == []

    def test_slowloris_pre_next_stream_auth_liveness_and_deadline_rejections(self):
        coord = FLCoordinator(FedAvg(_params(0.0)), min_clients_for_aggregation=1, clients_per_round=1)
        coord.set_initial_parameters(_params(0.0))

        # 1) Auth enabled, no verified partition & no token metadata -> UNAUTHENTICATED before next()
        s_unauth = FederatedLearningServiceServicer(coord, partition_extractor=lambda ctx: None)
        ctx1 = _TestContext(metadata=())
        with pytest.raises(_Aborted):
            s_unauth.SubmitModelUpdateStream(_CanaryIterator(), ctx1)
        assert ctx1.code == grpc.StatusCode.UNAUTHENTICATED

        # 2) Auth enabled, no verified partition & invalid token metadata -> PERMISSION_DENIED before next()
        ctx2 = _TestContext(metadata=[("x-client-token", "invalid-token")])
        with pytest.raises(_Aborted):
            s_unauth.SubmitModelUpdateStream(_CanaryIterator(), ctx2)
        assert ctx2.code == grpc.StatusCode.PERMISSION_DENIED

        # 3) Inactive / cancelled client context -> CANCELLED before next()
        s_auth = FederatedLearningServiceServicer(coord, partition_extractor=lambda ctx: 1)
        ctx3 = _TestContext(active=False)
        with pytest.raises(_Aborted):
            s_auth.SubmitModelUpdateStream(_CanaryIterator(), ctx3)
        assert ctx3.code == grpc.StatusCode.CANCELLED

        # 4) Expired RPC deadline -> DEADLINE_EXCEEDED before next()
        ctx4 = _TestContext(active=True, remaining=0.0)
        with pytest.raises(_Aborted):
            s_auth.SubmitModelUpdateStream(_CanaryIterator(), ctx4)
        assert ctx4.code == grpc.StatusCode.DEADLINE_EXCEEDED

    def test_slowloris_per_partition_active_stream_lock_and_release(self):
        coord = FLCoordinator(FedAvg(_params(0.0)), min_clients_for_aggregation=3, clients_per_round=3)
        coord.set_initial_parameters(_params(0.0))
        servicer = FederatedLearningServiceServicer(
            coord,
            partition_extractor=lambda ctx: getattr(ctx, "partition"),
        )

        class _PartCtx(_TestContext):
            def __init__(self, partition: int):
                super().__init__()
                self.partition = partition

        entered = threading.Event()
        release = threading.Event()
        holder_result = {}

        chunks_p1 = [
            pb.ModelUpdateChunk(
                client_id="c1",
                trained_on_round=1,
                chunk_index=c["chunk_index"],
                total_chunks=c["total_chunks"],
                chunk_data=c["chunk_data"],
                is_final_chunk=c["is_final_chunk"],
                num_examples=c["num_examples"],
                codec=c["codec"],
                compressed=c["compressed"],
                total_bytes=c["total_bytes"],
                sha256=c["sha256"],
            )
            for c in parameters_to_chunks(_params(1.0), num_examples=10, compress=False)
        ]

        def slow_stream():
            entered.set()
            assert release.wait(timeout=5), "test did not release stream holder"
            for msg in chunks_p1:
                yield msg

        def run_holder():
            holder_result["resp"] = servicer.SubmitModelUpdateStream(slow_stream(), _PartCtx(1))

        t1 = threading.Thread(target=run_holder)
        t1.start()
        try:
            assert entered.wait(timeout=5)
            assert ("partition", 1) in servicer._active_upload_streams

            # Concurrent second stream on SAME partition 1 aborts RESOURCE_EXHAUSTED before calling next()
            ctx_dup = _PartCtx(1)
            with pytest.raises(_Aborted):
                servicer.SubmitModelUpdateStream(_CanaryIterator(), ctx_dup)
            assert ctx_dup.code == grpc.StatusCode.RESOURCE_EXHAUSTED

            # Different partition 2 is NOT blocked by partition 1's lock
            chunks_p2 = [
                pb.ModelUpdateChunk(
                    client_id="c2",
                    trained_on_round=1,
                    chunk_index=c["chunk_index"],
                    total_chunks=c["total_chunks"],
                    chunk_data=c["chunk_data"],
                    is_final_chunk=c["is_final_chunk"],
                    num_examples=c["num_examples"],
                    codec=c["codec"],
                    compressed=c["compressed"],
                    total_bytes=c["total_bytes"],
                    sha256=c["sha256"],
                )
                for c in parameters_to_chunks(_params(2.0), num_examples=10, compress=False)
            ]
            resp_p2 = servicer.SubmitModelUpdateStream(iter(chunks_p2), _PartCtx(2))
            assert resp_p2.received is True
        finally:
            release.set()
            t1.join(timeout=5)
            assert not t1.is_alive()

        assert holder_result["resp"].received is True
        assert ("partition", 1) not in servicer._active_upload_streams

        # After completion (and even after an empty-stream INVALID_ARGUMENT abort), slot is released
        ctx_empty = _PartCtx(1)
        with pytest.raises(_Aborted):
            servicer.SubmitModelUpdateStream(iter([]), ctx_empty)
        assert ctx_empty.code == grpc.StatusCode.INVALID_ARGUMENT
        assert ("partition", 1) not in servicer._active_upload_streams

        # Peer-key fallback lock when partition_extractor is None
        servicer_no_auth = FederatedLearningServiceServicer(coord, partition_extractor=None)
        entered_peer = threading.Event()
        release_peer = threading.Event()
        peer_aborts = []

        class _PeerIter:
            def __iter__(self):
                return self

            def __next__(self):
                entered_peer.set()
                assert release_peer.wait(timeout=5)
                raise StopIteration

        peer_ctx = _TestContext(peer_id="ipv4:127.0.0.1:5000")

        def run_peer_holder():
            try:
                servicer_no_auth.SubmitModelUpdateStream(_PeerIter(), peer_ctx)
            except _Aborted as exc:
                peer_aborts.append(exc)

        t_peer = threading.Thread(target=run_peer_holder)
        t_peer.start()
        try:
            assert entered_peer.wait(timeout=5)
            assert ("peer", "ipv4:127.0.0.1:5000") in servicer_no_auth._active_upload_streams
            ctx_peer_dup = _TestContext(peer_id="ipv4:127.0.0.1:5000")
            with pytest.raises(_Aborted):
                servicer_no_auth.SubmitModelUpdateStream(_CanaryIterator(), ctx_peer_dup)
            assert ctx_peer_dup.code == grpc.StatusCode.RESOURCE_EXHAUSTED
        finally:
            release_peer.set()
            t_peer.join(timeout=5)
            assert not t_peer.is_alive()
        assert len(peer_aborts) == 1
        assert peer_ctx.code == grpc.StatusCode.INVALID_ARGUMENT
        assert ("peer", "ipv4:127.0.0.1:5000") not in servicer_no_auth._active_upload_streams
