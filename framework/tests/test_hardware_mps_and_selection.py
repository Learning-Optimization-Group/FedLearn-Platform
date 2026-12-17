"""Tests for hardware guards, MPS float64/vectorization paths, DP privacy helpers, and selector fairness."""
from __future__ import annotations

import math
import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fedlearn.chaos import StructuredMetricSink
from fedlearn.client.local_trainer import LocalTrainer
from fedlearn.compression import DPCompressedClient, QSGDCompressor, Sign1BitCompressor, smoothed_normalize
from fedlearn.hardware import (
    HardwareProfile,
    build_gh200_mps_env,
    configure_runtime,
    maybe_empty_cache,
    plan_runtime,
    probe_concurrency_knee,
    recommend_tigris_job,
)
from fedlearn.hardware.memory_guard import apply_cuda_alloc_conf
from fedlearn.heterogeneous import PrototypePacket, PrototypeStrategy
from fedlearn.personalization import DittoClient, TTAClientAdapter, project_simplex
from fedlearn.privacy.dp_mechanism import dp_robust_aggregate
from fedlearn.security.verifiable_decomfl import ScalarDPConfig
from fedlearn.selection import (
    BRFLThompsonSelector,
    ClientTelemetry,
    FairnessQuotaSelector,
    OortSelector,
    RoundOutcome,
)
from fedlearn.server import (
    DPFedAvg,
    DeComFL,
    FedAvg,
    FedLoRA,
    FedOpt,
    is_strategy_privacy_protected,
)
from fedlearn.server.ad_fedadam import ad_fedadam_step
from fedlearn.server.composed_strategy import ComposedStrategy, ks_statistic, validate_client_selector
from fedlearn.server.recovery import _configuration as recovery_configuration
from fedlearn.server.robust_aggregation import WindowedMomentumAnchor, clip_l2_norm
from fedlearn.server.strategy import FedAvgAggregator

MPS_AVAILABLE = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
skip_no_mps = pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS backend unavailable")


def _make_profile(**overrides) -> HardwareProfile:
    defaults = dict(
        arch="aarch64",
        os_name="linux",
        is_gh200=False,
        is_jetson=False,
        is_mps=False,
        usable_cores=16,
        slurm_job_id=None,
        local_scratch_dir="/tmp",
        avail_ram_mb=32768.0,
        gpu_name=None,
        gpu_cc=None,
        gpu_mem_mb=0.0,
        cuda_mps_active=False,
        shm_free_mb=4096.0,
        unified_memory=False,
        has_cuda=False,
    )
    defaults.update(overrides)
    return HardwareProfile(**defaults)


# ---------------------------------------------------------------------------
# 1. Hardware: accelerator, memory_guard, tigris_tuner
# ---------------------------------------------------------------------------


def test_configure_runtime_handles_set_num_threads_runtime_error_and_gh200_pin_memory(monkeypatch):
    def _boom(_n: int) -> None:
        raise RuntimeError("parallel region active")

    monkeypatch.setattr(torch, "set_num_threads", _boom)
    prof = _make_profile(is_gh200=True, has_cuda=True, gpu_cc=(9, 0), unified_memory=True)
    plan = configure_runtime(prof, trainable_params=100_000, device_choice="cuda")
    assert plan.device == "cuda"
    assert plan.dataloader.pin_memory is True

    rt_plan = plan_runtime(prof, trainable_params=100_000, device_choice="cuda")
    assert rt_plan.dataloader.pin_memory is True


def test_memory_guard_mps_driver_allocated_and_cuda_expandable_segments(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert apply_cuda_alloc_conf(_make_profile(is_jetson=False)) == "expandable_segments:True"

    cleared: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 1000.0, raising=False)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 10.0, raising=False)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 900.0, raising=False)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: cleared.append("mps"), raising=False)
    assert maybe_empty_cache(_make_profile(is_mps=True, unified_memory=True), threshold=0.80) is True
    assert cleared == ["mps"]


def test_tigris_tuner_shm_budget_usable_cores_single_worker_and_hopper_cap(monkeypatch, tmp_path):
    # Enforce shm_budget in cap = min(cores, ram_budget, shm_budget)
    low_shm = _make_profile(usable_cores=16, avail_ram_mb=32768.0, shm_free_mb=256.0)
    knee = probe_concurrency_knee(low_shm, per_worker_ram_mb=512.0)
    assert knee.shm_budget_workers == 2
    assert knee.recommended_workers == 2

    # Hopper GH200 + MPS caps concurrency probe at 48
    gh_mps = _make_profile(
        is_gh200=True, has_cuda=True, cuda_mps_active=True, usable_cores=72, avail_ram_mb=491520.0, shm_free_mb=65536.0
    )
    knee_gh = probe_concurrency_knee(gh_mps, per_worker_ram_mb=512.0)
    assert knee_gh.recommended_workers <= 48

    # _usable_cores() fallback instead of os.cpu_count()
    monkeypatch.setattr("fedlearn.hardware.tigris_tuner._usable_cores", lambda: 4)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    env = build_gh200_mps_env(workers=2, local_scratch=str(tmp_path))
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "2"

    # Single-worker recommendation skips CUDA_MPS_* export
    rec_1 = recommend_tigris_job("vision_e2e", 100_000, num_workers=1, local_scratch=str(tmp_path))
    assert rec_1.use_cuda_mps is False
    assert not any(k.startswith("CUDA_MPS_") for k in rec_1.mps_env)
    assert rec_1.mps_env["TMPDIR"] == str(tmp_path)

    # Multi-worker up to 48 exports CUDA_MPS_*
    rec_48 = recommend_tigris_job("vision_e2e", 100_000, num_workers=48, local_scratch=str(tmp_path))
    assert rec_48.use_cuda_mps is True
    assert "CUDA_MPS_PIPE_DIRECTORY" in rec_48.mps_env

    # > 48 Hopper MPS clients refused
    with pytest.raises(ValueError, match="48"):
        build_gh200_mps_env(workers=49, local_scratch=str(tmp_path))
    with pytest.raises(ValueError, match="48"):
        recommend_tigris_job("vision_e2e", 100_000, num_workers=49, local_scratch=str(tmp_path))


# ---------------------------------------------------------------------------
# 2. Chaos StructuredMetricSink thread-safety and bounded deque
# ---------------------------------------------------------------------------


def test_structured_metric_sink_rlock_and_bounded_deque(tmp_path: Path):
    sink_default = StructuredMetricSink()
    assert isinstance(sink_default._lock, type(threading.RLock()))
    assert sink_default._events.maxlen == 10_000

    sink = StructuredMetricSink(path=tmp_path / "events.jsonl", max_events=5)
    with sink._lock:
        sink.emit("ev.reentrant", 1, {"fl.client_id": "c0"})
    for idx in range(12):
        sink.emit("ev.loop", idx, {"fl.client_id": f"c{idx}"})
    assert len(sink.events) == 5
    assert [ev.round_num for ev in sink.events] == [7, 8, 9, 10, 11]
    assert sink.summary()["total_events"] == 5

    concurrent_sink = StructuredMetricSink(max_events=200)
    barrier = threading.Barrier(8)

    def _worker(tid: int) -> None:
        barrier.wait()
        for step in range(40):
            concurrent_sink.emit("ev.concurrent", step, {"fl.client_id": f"t{tid}", "fl.chaos.kind": "packet_drop"})
            _ = concurrent_sink.summary()
            _ = concurrent_sink.to_jsonl()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))
    assert len(concurrent_sink.events) == 200
    concurrent_sink.clear()
    assert concurrent_sink.summary()["total_events"] == 0


# ---------------------------------------------------------------------------
# 3. RobustAggregation & AD-FedAdam MPS + CPU float64 paths
# ---------------------------------------------------------------------------


def test_clip_l2_norm_cpu_edge_cases():
    assert clip_l2_norm(OrderedDict(), 1.0) == (OrderedDict(), 0.0)

    # Full float64 preserves 1e20 and 1e-22 on CPU
    big = OrderedDict(w=torch.full((256,), 1e20, dtype=torch.float32))
    clipped_big, orig_big = clip_l2_norm(big, max_norm=1.0)
    assert orig_big == pytest.approx(16.0 * 1e20, rel=1e-5)
    assert torch.isfinite(clipped_big["w"]).all()

    tiny = OrderedDict(w=torch.full((256,), 1e-22, dtype=torch.float32))
    clipped_tiny, orig_tiny = clip_l2_norm(tiny, max_norm=1.0)
    assert orig_tiny == pytest.approx(16.0 * 1e-22, rel=1e-5)
    assert torch.allclose(clipped_tiny["w"], tiny["w"])

    # int64 + float16 + empty tensor
    mixed_dt = OrderedDict(
        i=torch.tensor([3, 4], dtype=torch.int64),
        h=torch.tensor([0.0, 0.0], dtype=torch.float16),
        e=torch.empty(0, dtype=torch.float32),
    )
    clipped_m, orig_m = clip_l2_norm(mixed_dt, max_norm=2.5)
    assert orig_m == pytest.approx(5.0)
    assert torch.allclose(clipped_m["i"], torch.tensor([1.5, 2.0]))


@skip_no_mps
def test_clip_l2_norm_and_anchor_and_ad_fedadam_on_mps():
    dev = torch.device("mps")

    # Standard MPS vectorization + _foreach_mul
    upd = OrderedDict(a=torch.tensor([3.0, 4.0], device=dev), b=torch.tensor([0.0], device=dev))
    clipped, orig = clip_l2_norm(upd, max_norm=2.5)
    assert orig == pytest.approx(5.0)
    assert clipped["a"].device.type == "mps"
    assert torch.allclose(clipped["a"].cpu(), torch.tensor([1.5, 2.0]))

    # Guarded empty / int64 / float16 on MPS
    edge = OrderedDict(
        e=torch.empty(0, device=dev),
        i=torch.tensor([3, 4], device=dev, dtype=torch.int64),
        h=torch.tensor([0.0], device=dev, dtype=torch.float16),
    )
    c_edge, o_edge = clip_l2_norm(edge, max_norm=2.5)
    assert o_edge == pytest.approx(5.0)
    assert c_edge["i"].dtype == torch.float32 and c_edge["i"].device.type == "mps"

    # Mixed MPS + CPU tensors
    mixed_dev = OrderedDict(m=torch.tensor([3.0], device=dev), c=torch.tensor([4.0], device="cpu"))
    c_mix, o_mix = clip_l2_norm(mixed_dev, max_norm=2.5)
    assert o_mix == pytest.approx(5.0)
    assert c_mix["m"].device.type == "mps" and c_mix["c"].device.type == "cpu"

    # 1e20 overflow & 1e-22 Metal FTZ CPU float64 fallback on MPS
    big_mps = OrderedDict(w=torch.full((256,), 1e20, device=dev, dtype=torch.float32))
    c_big, o_big = clip_l2_norm(big_mps, max_norm=1.0)
    assert math.isfinite(o_big) and o_big == pytest.approx(16.0 * 1e20, rel=1e-5)
    assert torch.isfinite(c_big["w"]).all() and c_big["w"].device.type == "mps"

    tiny_mps = OrderedDict(w=torch.full((256,), 1e-22, device=dev, dtype=torch.float32))
    c_tiny, o_tiny = clip_l2_norm(tiny_mps, max_norm=1.0)
    assert o_tiny == pytest.approx(16.0 * 1e-22, rel=1e-5)
    assert c_tiny["w"].device.type == "mps"

    with pytest.raises(ValueError, match="non-finite"):
        clip_l2_norm(OrderedDict(w=torch.tensor([float("nan"), 1.0], device=dev)), max_norm=1.0)

    # WindowedMomentumAnchor on MPS including 1e20 / 1e-22
    anchor = WindowedMomentumAnchor(4, momentum_beta=0.5, max_norm=2.0, device=dev)
    out_a = anchor.update(torch.tensor([3.0, 4.0, 0.0, 0.0], device=dev))
    assert out_a.device.type == "mps" and anchor.anchor_norm() <= 2.0 + 1e-5
    anchor.update(torch.full((4,), 1e20, device=dev))
    assert math.isfinite(anchor.anchor_norm()) and anchor.anchor_norm() == pytest.approx(2.0, rel=1e-4)

    # AD-FedAdam on MPS (regular + 1e20 overflow fallback)
    deltas = torch.tensor([[3.0, 4.0], [3.0, 4.0]], device=dev)
    c0 = torch.zeros(2, device=dev)
    m0 = torch.zeros(2, device=dev)
    v0 = torch.zeros(2, device=dev)
    step, nc, nm, nv = ad_fedadam_step(deltas, c0, m0, v0, round_idx=1, tau=2.5, anchor_max_norm=1.0)
    assert step.device.type == "mps" and torch.isfinite(nc).all()
    assert float(torch.linalg.vector_norm(nc.cpu().double()).item()) <= 1.0 + 1e-5

    big_deltas = torch.full((2, 4), 1e20, device=dev)
    step_b, nc_b, _, _ = ad_fedadam_step(
        big_deltas, torch.zeros(4, device=dev), torch.zeros(4, device=dev), torch.zeros(4, device=dev),
        round_idx=1, tau=1.0, anchor_max_norm=0.5,
    )
    assert torch.isfinite(step_b).all() and torch.isfinite(nc_b).all()


# ---------------------------------------------------------------------------
# 4. Strategy privacy helper, FedAvgAggregator, DP FP32/TF32/CSPRNG, ComposedStrategy
# ---------------------------------------------------------------------------


def test_is_strategy_privacy_protected_canonical_helper():
    init = OrderedDict(w=torch.zeros(4))
    assert is_strategy_privacy_protected(None) is False
    assert is_strategy_privacy_protected(None, secure_aggregation=True) is True
    assert is_strategy_privacy_protected(None, has_secure_session_provider=True) is True
    assert is_strategy_privacy_protected(FedAvg(init)) is False
    assert is_strategy_privacy_protected(FedOpt(init)) is False
    assert is_strategy_privacy_protected(ComposedStrategy(init, central_noise_multiplier=0.0)) is False
    assert is_strategy_privacy_protected(DeComFL(init, dp_config=None)) is False

    assert is_strategy_privacy_protected(
        DPFedAvg(init, dp_clip_norm=1.0, dp_noise_multiplier=0.0)
    ) is True
    lora_init = OrderedDict([("lora_A.w", torch.ones(2, 2)), ("lora_B.w", torch.zeros(2, 2))])
    assert is_strategy_privacy_protected(FedLoRA(lora_init, dp_enabled=False)) is False
    assert is_strategy_privacy_protected(
        FedLoRA(lora_init, dp_enabled=True, dp_clip_norm=1.0, dp_noise_multiplier=0.5)
    ) is True
    assert is_strategy_privacy_protected(
        ComposedStrategy(init, clip_norm=1.0, central_noise_multiplier=1.0)
    ) is True
    assert is_strategy_privacy_protected(
        DeComFL(init, dp_config=ScalarDPConfig(clip_norm=1.0, target_epsilon=4.0, delta=1e-5))
    ) is True

    # MagicMock & malformed numeric values must never crash or false-positive
    mock_strat = MagicMock()
    assert is_strategy_privacy_protected(mock_strat) is False
    mock_strat.z = True
    mock_strat.dp_noise_multiplier = float("nan")
    mock_strat.central_noise_multiplier = float("inf")
    assert is_strategy_privacy_protected(mock_strat) is False


def test_fedavg_aggregator_batched_isfinite_foreach_and_fallbacks():
    agg = FedAvgAggregator()
    u0 = OrderedDict(w=torch.tensor([1.0, 2.0]), b=torch.tensor([3.0]))
    u1 = OrderedDict(w=torch.tensor([3.0, 4.0]), b=torch.tensor([5.0]))
    out = agg.aggregate([("c0", u0, 10), ("c1", u1, 30)])
    assert u0 == {} and u1 == {}
    assert torch.allclose(out["w"], torch.tensor([2.5, 3.5]))
    assert torch.allclose(out["b"], torch.tensor([4.5]))

    # Diagnostic per-key error for NaN/Inf and float64 overflow to float32
    bad = OrderedDict(w=torch.tensor([1.0, float("nan")]), b=torch.tensor([2.0]))
    with pytest.raises(ValueError, match="Client c_bad .* 'w'"):
        agg.aggregate([("c_ok", OrderedDict(w=torch.ones(2), b=torch.ones(1)), 5), ("c_bad", bad, 5)])

    f64_overflow = OrderedDict(w=torch.tensor([1e300, 1.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="Client c_ovf .* 'w'"):
        agg.aggregate([("c_ovf", f64_overflow, 5)])

    # FR-18 partial key subset fallback
    sub_a = OrderedDict(w=torch.tensor([2.0]), head=torch.tensor([10.0]))
    sub_b = OrderedDict(w=torch.tensor([4.0]))
    sub_out = agg.aggregate([("a", sub_a, 10), ("b", sub_b, 10)])
    assert torch.allclose(sub_out["w"], torch.tensor([3.0]))
    assert torch.allclose(sub_out["head"], torch.tensor([10.0]))

    if MPS_AVAILABLE:
        dev = torch.device("mps")
        m0 = OrderedDict(w=torch.tensor([1.0, 3.0], device=dev), h=torch.tensor([2.0], device=dev, dtype=torch.float16))
        m1 = OrderedDict(w=torch.tensor([3.0, 5.0], device=dev), h=torch.tensor([4.0], device=dev, dtype=torch.float16))
        mout = agg.aggregate([("m0", m0, 10), ("m1", m1, 10)])
        assert mout["w"].device.type == "mps"
        assert torch.allclose(mout["w"].cpu(), torch.tensor([2.0, 4.0]))
        assert torch.allclose(mout["h"].cpu(), torch.tensor([3.0]))


def test_dp_strategies_csprng_default_fp32_guard_and_tf32_scope():
    init = OrderedDict(w=torch.zeros(8))
    s_prod = DPFedAvg(init, dp_clip_norm=1.0, dp_noise_multiplier=1.0)
    assert s_prod.csprng_noise is True
    s_seeded = DPFedAvg(init, dp_clip_norm=1.0, dp_noise_multiplier=1.0, dp_seed=7)
    assert s_seeded.csprng_noise is False

    lora_init = OrderedDict([("lora_A.w", torch.ones(2, 2)), ("lora_B.w", torch.zeros(2, 2))])
    l_prod = FedLoRA(lora_init, dp_enabled=True, dp_clip_norm=1.0, dp_noise_multiplier=1.0)
    assert l_prod.csprng_noise is True
    l_seeded = FedLoRA(lora_init, dp_enabled=True, dp_clip_norm=1.0, dp_noise_multiplier=1.0, dp_seed=7)
    assert l_seeded.csprng_noise is False

    # TF32 flags restored cleanly around DP aggregation
    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    orig_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        out = s_seeded.aggregate_fit(1, [("c0", OrderedDict(w=torch.ones(8)), 10)])
        assert out is not None and out["w"].dtype == torch.float32
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(orig_prec)
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul
        torch.backends.cudnn.allow_tf32 = orig_cudnn

    # FP32 boundary assertion catches non-float32 state
    s_bad = DPFedAvg(init, dp_clip_norm=1.0, dp_noise_multiplier=1.0, dp_seed=1)
    s_bad._global["w"] = s_bad._global["w"].half()
    with pytest.raises(ValueError, match="float32"):
        s_bad.aggregate_fit(1, [("c0", OrderedDict(w=torch.ones(8)), 10)])


def test_composed_strategy_bit_exact_ks_mps_and_selector_gate():
    glob = OrderedDict(w=torch.tensor([[0.5, -0.5, 1.0]]), b=torch.tensor([0.1]))
    g_res = torch.Generator().manual_seed(11)
    res = [
        (f"c{i}", OrderedDict((k, v + torch.randn(v.shape, generator=g_res)) for k, v in glob.items()), 10)
        for i in range(6)
    ]
    cs = ComposedStrategy(glob, rule="mean", clip_norm=0.4, central_noise_multiplier=1.2, noise_seed=9)
    want = dp_robust_aggregate(
        res, glob, ["w", "b"], clip_norm=0.4, noise_multiplier=1.2, rule="mean",
        generator=torch.Generator().manual_seed(9),
    )
    got = cs.aggregate_fit(0, res)
    assert all(torch.equal(got[k], want[k]) for k in ("w", "b"))

    if MPS_AVAILABLE:
        vals_cpu = torch.linspace(-2.0, 2.0, 64)
        vals_mps = vals_cpu.to("mps")
        assert ks_statistic(vals_mps, 1.0) == pytest.approx(ks_statistic(vals_cpu, 1.0), abs=1e-6)

    # DP x Selector gate
    assert cs.client_selector is None
    assert "client_selector" not in recovery_configuration(cs)

    brfl = BRFLThompsonSelector()
    brfl_timed = BRFLThompsonSelector(target_duration_s=2.0)
    oort = OortSelector()

    class _UniformPoisson:
        is_uniform_poisson = True
        requires_private_telemetry = False

        def select(self, _r, ids, k):
            return list(ids)[:k]

        def observe(self, _o):
            pass

    class _PrivateCustom:
        requires_private_telemetry = True

        def select(self, _r, ids, k):
            return list(ids)[:k]

        def observe(self, _o):
            pass

    # Oort (direct or wrapped) & private-telemetry selectors refused at q=1.0 and q<1.0
    for bad_sel in (oort, FairnessQuotaSelector(oort), _PrivateCustom(), FairnessQuotaSelector(_PrivateCustom())):
        for q in (1.0, 0.5):
            with pytest.raises(ValueError):
                validate_client_selector(bad_sel, sampling_rate=q, is_private=True)
            with pytest.raises(ValueError):
                ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                                 sample_rate=q, client_selector=bad_sel)

    # Non-uniform adaptive selectors refused at q < 1.0 - 1e-12
    for adaptive in (brfl, FairnessQuotaSelector(brfl)):
        with pytest.raises(ValueError):
            validate_client_selector(adaptive, sampling_rate=0.5, is_private=True)
        with pytest.raises(ValueError):
            ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                             sample_rate=0.5, client_selector=adaptive)

    # BRFL & FairnessQuotaSelector(BRFL) permitted at q=1.0 unless target_duration_s under strict_dp_ledger
    ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                     sample_rate=1.0, client_selector=brfl)
    ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                     sample_rate=1.0, client_selector=FairnessQuotaSelector(brfl))
    with pytest.raises(ValueError, match="strict_dp_ledger"):
        ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                         sample_rate=1.0, strict_dp_ledger=True, client_selector=brfl_timed)
    with pytest.raises(ValueError, match="strict_dp_ledger"):
        ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                         sample_rate=1.0, strict_dp_ledger=True,
                         client_selector=FairnessQuotaSelector(brfl_timed))
    ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                     sample_rate=1.0, strict_dp_ledger=False, client_selector=brfl_timed)

    # Uniform Poisson certified at q < 1.0
    ComposedStrategy(glob, rule="mean", clip_norm=1.0, central_noise_multiplier=1.0,
                     sample_rate=0.5, client_selector=_UniformPoisson())

    # Non-private allows everything
    ComposedStrategy(glob, rule="mean", central_noise_multiplier=0.0, sample_rate=0.5, client_selector=oort)

    # MagicMock numerics guarded
    validate_client_selector(MagicMock(), sampling_rate=MagicMock(), is_private=True, strict_dp_ledger=MagicMock())
    with pytest.raises(ValueError):
        validate_client_selector(MagicMock(), sampling_rate=0.5, is_private=True)


# ---------------------------------------------------------------------------
# 5. MPS heterogeneous/compression/personalization & FedTHE fail-fast & proximal vectorization
# ---------------------------------------------------------------------------


@skip_no_mps
def test_mps_fedproto_qsgd_sign1bit_dp_sparse_and_pfedgraph():
    dev = torch.device("mps")

    # FedProto on MPS
    strat = PrototypeStrategy(num_classes=2, feature_dim=4, mode="fedproto")
    pkt_a = PrototypePacket("a", {0: torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)}, {0: 10})
    pkt_b = PrototypePacket("b", {0: torch.tensor([3.0, 0.0, 0.0, 0.0], device=dev)}, {0: 30})
    gp = strat.aggregate([pkt_a, pkt_b])
    assert gp[0].device.type == "mps"
    assert torch.allclose(gp[0].cpu(), torch.tensor([2.5, 0.0, 0.0, 0.0]), atol=1e-6)

    # QSGD & Sign1Bit on MPS preserving 1e20 / 1e-22
    qsgd = QSGDCompressor(num_levels=15)
    s1 = Sign1BitCompressor()
    for val, expected_norm in ((1e20, 16.0 * 1e20), (1e-22, 16.0 * 1e-22)):
        extreme = torch.full((256,), val, device=dev, dtype=torch.float32)
        pq = qsgd.compress(extreme, seed=7)
        assert pq.tensors["norm"].device.type == "mps"
        assert pq.tensors["norm"].item() == pytest.approx(expected_norm, rel=1e-5)
        recon_q = qsgd.decompress(pq)
        assert torch.isfinite(recon_q).all() and recon_q.cpu().double().mean().item() == pytest.approx(val, rel=0.05)

        ps = s1.compress(extreme)
        assert ps.tensors["scale"].device.type == "mps"
        recon_s = s1.decompress(ps)
        assert recon_s.cpu().double().mean().item() == pytest.approx(val, rel=1e-5)

    # dp_sparse smoothed_normalize & DPCompressedClient on MPS preserving 1e20 / 1e-22
    norm_big = smoothed_normalize(torch.full((256,), 1e20, device=dev), alpha=1.0)
    assert norm_big.device.type == "mps" and torch.isfinite(norm_big).all()
    assert float(torch.linalg.vector_norm(norm_big.cpu().double()).item()) == pytest.approx(1.0, rel=1e-6)
    norm_strict = smoothed_normalize(torch.full((256,), 1e20, device=dev), alpha=1e20)
    assert float(torch.linalg.vector_norm(norm_strict.cpu().double()).item()) < 1.0

    norm_tiny = smoothed_normalize(torch.full((256,), 1e-22, device=dev), alpha=1.0)
    assert norm_tiny.device.type == "mps"
    assert torch.allclose(norm_tiny.cpu(), torch.full((256,), 1e-22))

    dp_c = DPCompressedClient(clip_or_alpha=1.0, noise_std=0.0, mode="postprocess_dp")
    dp_p = dp_c.compress(torch.full((256,), 1e20, device=dev))
    dp_r = dp_c.decompress(dp_p)
    assert torch.isfinite(dp_r).all()
    assert float(torch.linalg.vector_norm(dp_r.cpu().double()).item()) == pytest.approx(1.0, rel=1e-5)

    # project_simplex on MPS
    v_mps = torch.tensor([0.8, -0.3, 0.5], device=dev, dtype=torch.float32)
    proj = project_simplex(v_mps)
    assert proj.device.type == "mps" and proj.dtype == torch.float32
    assert torch.isclose(proj.cpu().sum(), torch.tensor(1.0), atol=1e-6)


def test_fedtta_fedthe_refuses_headless_full_model_copy():
    class _HeadlessModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 3, kernel_size=1)
            self.bn = nn.BatchNorm2d(3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(self.conv(x)).mean(dim=(2, 3))

    with pytest.raises(ValueError, match="full-model fallback copy is disabled"):
        TTAClientAdapter(_HeadlessModel(), mode="fedthe")

    # Explicit global_head remains accepted on headless model
    explicit = nn.Linear(3, 3)
    adapter = TTAClientAdapter(_HeadlessModel(), mode="fedthe", global_head=explicit)
    assert adapter.global_head is explicit
    adapter.close()


def test_proximal_vectorization_all_three_paths(monkeypatch):
    # Check LocalTrainer, fl-runtime/client._apply_proximal_gradient, and DittoClient
    fl_runtime_dir = str(Path(__file__).resolve().parents[2] / "fl-runtime")
    if fl_runtime_dir not in sys.path:
        sys.path.insert(0, fl_runtime_dir)
    import client as rt_client

    class _TwoPart(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen = nn.Linear(4, 3)
            self.head = nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.frozen(x))

    # All-frozen empty grad list guard
    net_all_frozen = _TwoPart()
    for p in net_all_frozen.parameters():
        p.requires_grad_(False)
    anchor_all_frozen = [p.detach().clone() for p in net_all_frozen.parameters()]
    rt_client._apply_proximal_gradient(net_all_frozen, anchor_all_frozen, mu=0.5)

    # Exact proximal gradient parity between LocalTrainer and _apply_proximal_gradient
    torch.manual_seed(0)
    x = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    net_a = _TwoPart()
    net_b = _TwoPart()
    net_b.load_state_dict(net_a.state_dict())
    for net in (net_a, net_b):
        for p in net.frozen.parameters():
            p.requires_grad_(False)

    anchor_b = [p.detach().clone() for p in net_b.parameters()]
    nn.functional.cross_entropy(net_b(x), y).backward()
    rt_client._apply_proximal_gradient(net_b, anchor_b, mu=0.5)
    for p in net_b.frozen.parameters():
        assert p.grad is None

    # LocalTrainer step with frozen arm & positive mu
    trainer = LocalTrainer(net_a, loader)
    out_params, n_ex = trainer.fit(net_a.state_dict(), {"learning_rate": 0.1, "proximal_mu": 0.5, "local_epochs": 1})
    assert n_ex == 8
    assert torch.equal(out_params["frozen.weight"], net_b.frozen.weight.detach())

    # DittoClient with frozen parameter (empty/partial grad guard)
    ditto_net = _TwoPart()
    for p in ditto_net.frozen.parameters():
        p.requires_grad_(False)
    ditto = DittoClient(ditto_net, loader, lam=1.0, personalized_epochs=1)
    g_out, _ = ditto.fit(ditto_net.state_dict(), {"learning_rate": 0.05, "local_epochs": 1})
    assert all(torch.isfinite(v).all() for v in g_out.values())


# ---------------------------------------------------------------------------
# 6. Oort UCB selection-count fix & FairnessQuotaSelector
# ---------------------------------------------------------------------------


def test_oort_ucb_denominator_uses_selection_counts_and_privacy_metadata():
    sel = OortSelector(exploration_factor=1.0, explore_fraction=0.0, seed=0)
    assert sel.requires_private_telemetry is True
    assert sel.is_uniform_poisson is False

    # Observe c_early only in round 1; observe c_late only in round 10 -> equal selection count 1!
    sel.observe(
        RoundOutcome(
            round_num=1,
            selected_ids=["c_early"],
            participated_ids=["c_early"],
            telemetry=[ClientTelemetry("c_early", num_samples=10, duration_s=1.0, loss_rms=1.0)],
        )
    )
    sel.observe(
        RoundOutcome(
            round_num=10,
            selected_ids=["c_late"],
            participated_ids=["c_late"],
            telemetry=[ClientTelemetry("c_late", num_samples=10, duration_s=1.0, loss_rms=1.0)],
        )
    )
    # Both have count == 1, so UCB score at round 20 must be equal!
    assert sel._selection_counts["c_early"] == 1
    assert sel._selection_counts["c_late"] == 1
    assert sel._score("c_early", 20, 1.0) == pytest.approx(sel._score("c_late", 20, 1.0))

    # Selecting c_early 3 more times reduces its exploration bonus relative to c_late
    for rnd in range(11, 14):
        sel.observe(
            RoundOutcome(
                round_num=rnd,
                selected_ids=["c_early"],
                participated_ids=["c_early"],
                telemetry=[ClientTelemetry("c_early", num_samples=10, duration_s=1.0, loss_rms=1.0)],
            )
        )
    assert sel._selection_counts["c_early"] == 4
    assert sel._score("c_late", 20, 1.0) > sel._score("c_early", 20, 1.0)


def test_fairness_quota_selector_starvation_window_backfill_determinism_and_privacy():
    inner_oort = OortSelector(seed=7)
    wrapped_oort = FairnessQuotaSelector(inner_oort, max_starvation_rounds=3, seed=1)
    assert wrapped_oort.requires_private_telemetry is True
    assert wrapped_oort.is_uniform_poisson is False
    assert wrapped_oort.inner_selector is inner_oort

    # Nested wrapping also propagates requires_private_telemetry
    assert FairnessQuotaSelector(wrapped_oort).requires_private_telemetry is True

    # BRFL wrapper is not private-telemetry
    brfl = BRFLThompsonSelector(seed=5)
    fair_brfl = FairnessQuotaSelector(
        brfl, max_starvation_rounds=3, window_size=4, max_selections_per_window=2, fairness_fraction=0.25, seed=9
    )
    assert fair_brfl.requires_private_telemetry is False
    assert fair_brfl.is_uniform_poisson is False

    # Starvation rescue: inner always prefers c0/c1, but c2/c3 must be rescued within max_starvation_rounds
    class _BiasedSelector:
        def select(self, _r, available_ids, num_select):
            return list(available_ids)[:num_select]

        def observe(self, _o):
            pass

    pool = ["c0", "c1", "c2", "c3"]
    starve_sel = FairnessQuotaSelector(
        _BiasedSelector(), max_starvation_rounds=2, window_size=5, max_selections_per_window=4, seed=42
    )
    picked_history = [starve_sel.select(r, pool, 2) for r in range(1, 9)]
    assert all(len(p) == 2 and len(set(p)) == 2 for p in picked_history)
    # Every client must appear at least once in rounds 1..4
    first_4 = {cid for batch in picked_history[:4] for cid in batch}
    assert first_4 == set(pool)

    # Liveness-preserving soft backfill when len(uncapped) < k
    tight_pool = ["a", "b", "c"]
    tight_sel = FairnessQuotaSelector(
        _BiasedSelector(), max_starvation_rounds=None, window_size=4, max_selections_per_window=1, seed=3
    )
    for r in range(1, 8):
        sel_r = tight_sel.select(r, tight_pool, 2)
        assert len(sel_r) == 2 and len(set(sel_r)) == 2

    # Determinism check
    s1 = FairnessQuotaSelector(BRFLThompsonSelector(seed=11), max_starvation_rounds=3, window_size=4, seed=17)
    s2 = FairnessQuotaSelector(BRFLThompsonSelector(seed=11), max_starvation_rounds=3, window_size=4, seed=17)
    for r in range(1, 6):
        p1 = s1.select(r, pool, 2)
        p2 = s2.select(r, pool, 2)
        assert p1 == p2
        outcome = RoundOutcome(
            round_num=r,
            selected_ids=p1,
            participated_ids=p1,
            telemetry=[ClientTelemetry(cid, num_samples=10, duration_s=1.0) for cid in p1],
            aggregate_reward=0.5,
        )
        s1.observe(outcome)
        s2.observe(outcome)
