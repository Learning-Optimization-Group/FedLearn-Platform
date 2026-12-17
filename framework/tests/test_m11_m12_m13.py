"""Comprehensive tests for M11 (hardware), M12 (personalization), and M13 (heterogeneous FL)."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from fedlearn.hardware import (
    ConcurrencyKnee,
    DataLoaderKwargs,
    HardwareProfile,
    MemoryGuard,
    MemorySnapshot,
    PrecisionPolicy,
    RuntimePlan,
    SyncStageTimer,
    TelemetrySampler,
    TigrisJobRecommendation,
    autocast_context,
    assert_dp_fp32,
    build_gh200_mps_env,
    build_precision_policy,
    configure_runtime,
    dataloader_kwargs,
    detect_hardware,
    make_grad_scaler,
    maybe_compile,
    maybe_empty_cache,
    memory_guard,
    memory_snapshot,
    plan_runtime,
    probe_concurrency_knee,
    recommend_tigris_job,
)
from fedlearn.hardware.accelerator import SMALL_HEAD_CPU_THRESHOLD, _resolve_device_choice
from fedlearn.hardware.device_profiler import is_jetson_host
from fedlearn.hardware.memory_guard import apply_cuda_alloc_conf, memory_guard as memory_guard_fn
from fedlearn.hardware.precision import AMP_PARAM_THRESHOLD
from fedlearn.heterogeneous import (
    FedDFStrategy,
    PrototypeClient,
    PrototypePacket,
    PrototypeStrategy,
)
from fedlearn.heterogeneous.feddf import _default_extract_features
from fedlearn.personalization import (
    DittoClient,
    DittoStrategy,
    FedCTTAStrategy,
    FedDriftStrategy,
    FedRepClient,
    FedRepStrategy,
    PFedGraphClient,
    PFedGraphStrategy,
    TTAClientAdapter,
    default_head_key_predicate,
    project_simplex,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK_SRC = str(REPO_ROOT / "framework" / "src")


def _make_profile(**overrides) -> HardwareProfile:
    defaults = dict(
        arch="x86_64",
        os_name="linux",
        is_gh200=False,
        is_jetson=False,
        is_mps=False,
        usable_cores=8,
        slurm_job_id=None,
        local_scratch_dir="/tmp",
        avail_ram_mb=16384.0,
        gpu_name=None,
        gpu_cc=None,
        gpu_mem_mb=0.0,
        cuda_mps_active=False,
        shm_free_mb=2048.0,
        unified_memory=False,
        has_cuda=False,
    )
    defaults.update(overrides)
    return HardwareProfile(**defaults)


def _run_clean_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{FRAMEWORK_SRC}{os.pathsep}{existing}" if existing else FRAMEWORK_SRC
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def _load_runtime_device_module():
    device_path = REPO_ROOT / "fl-runtime" / "device.py"
    spec = importlib.util.spec_from_file_location("fl_runtime_device_test", device_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# M11: Lazy imports & fedlearn.hardware
# ---------------------------------------------------------------------------


def test_lazy_imports_zero_torch_zero_scipy_subprocess():
    code = (
        "import sys\n"
        "import fedlearn\n"
        "import fedlearn.privacy\n"
        "import fedlearn.contract\n"
        "import fedlearn.simulation\n"
        "import fedlearn.hardware\n"
        "import fedlearn.personalization\n"
        "import fedlearn.heterogeneous\n"
        "assert 'torch' not in sys.modules, 'torch eagerly loaded'\n"
        "assert 'scipy' not in sys.modules, 'scipy eagerly loaded'\n"
        "print('OK')\n"
    )
    proc = _run_clean_python(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert proc.stdout.strip().endswith("OK")


def test_hardware_apis_run_without_torch_or_scipy_subprocess():
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['scipy'] = None\n"
        "import fedlearn.hardware as hw\n"
        "prof = hw.detect_hardware()\n"
        "plan = hw.plan_runtime(prof, trainable_params=4096, device_choice='auto')\n"
        "assert plan.device == 'cpu'\n"
        "dl = hw.dataloader_kwargs(prof)\n"
        "assert isinstance(dl, dict) and 'num_workers' in dl\n"
        "pol = hw.build_precision_policy(prof, trainable_params=100_000)\n"
        "assert pol.dp_boundary_dtype == 'float32'\n"
        "guard = hw.MemoryGuard(prof, configure_allocator=False, raise_on_oom=False)\n"
        "ok, snap = guard.check_headroom(1.0)\n"
        "assert ok and snap.process_rss_mb >= 0.0\n"
        "knee = hw.probe_concurrency_knee(prof)\n"
        "assert knee.recommended_workers >= 1\n"
        "rec = hw.recommend_tigris_job('full_finetune', 100_000, num_workers=2)\n"
        "assert rec.node_type == 'gh200' and rec.use_cuda_mps is True\n"
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n"
        "assert 'scipy' not in sys.modules or sys.modules['scipy'] is None\n"
        "print('NO_TORCH_OK')\n"
    )
    proc = _run_clean_python(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert proc.stdout.strip().endswith("NO_TORCH_OK")


def test_lazy_package_dir_and_missing_attr():
    import fedlearn
    import fedlearn.hardware as hw
    import fedlearn.heterogeneous as het
    import fedlearn.personalization as pers

    assert "HardwareProfile" in dir(hw)
    assert "DittoStrategy" in pers.__all__
    assert "PrototypeStrategy" in het.__all__
    for pkg in (fedlearn, hw, pers, het):
        with pytest.raises(AttributeError):
            getattr(pkg, "__nonexistent_symbol_xyz__")


def test_detect_hardware_gh200_and_orin_profiles(monkeypatch, tmp_path):
    mps_dir = tmp_path / "mps"
    mps_dir.mkdir()
    monkeypatch.setenv("SLURM_JOB_ID", "98765")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(mps_dir))
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr("platform.system", lambda: "Linux")

    class _Props:
        total_memory = 96 * 1024 * 1024 * 1024

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "NVIDIA GH200 480GB")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: _Props())
    monkeypatch.setattr("fedlearn.hardware.device_profiler.is_jetson_host", lambda _n=None: False)

    gh_prof = detect_hardware()
    assert gh_prof.is_gh200 is True
    assert gh_prof.is_jetson is False
    assert gh_prof.unified_memory is True
    assert gh_prof.usable_cores <= 4
    assert gh_prof.local_scratch_dir == str(tmp_path)
    assert gh_prof.cuda_mps_active is True
    assert gh_prof.gpu_cc == (9, 0)

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "Orin (nvgpu)")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 7))
    monkeypatch.setattr("fedlearn.hardware.device_profiler.is_jetson_host", is_jetson_host)
    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr("fedlearn.hardware.device_profiler._read_text", lambda _p: "")

    orin_prof = detect_hardware()
    assert orin_prof.is_jetson is True
    assert orin_prof.is_gh200 is False
    assert orin_prof.unified_memory is True


def test_telemetry_sampler_lifecycle_and_tegrastats_parsing():
    with pytest.raises(ValueError):
        TelemetrySampler(interval_ms=0)

    cpu_prof = _make_profile(has_cuda=False, is_jetson=False)
    with TelemetrySampler(profile=cpu_prof, interval_ms=50) as sampler:
        _ = sum(range(1000))
    summary = sampler.summary()
    assert summary["wall_s"] >= 0.0
    assert summary["cpu_s"] >= 0.0
    assert summary["peak_rss_mb"] >= 0.0
    assert summary["thermal_throttled"] is False

    sampler._parse_tegrastats(
        "RAM 8192/32768MB GR3D_FREQ 75% GPU@61.5C VDD_GPU_SOC 12000mW"
    )
    sampler._parse_tegrastats(
        "RAM 10240/32768MB GR3D_FREQ 95% CPU@96.0C VDD_GPU_SOC 20000mW"
    )
    parsed = sampler.summary()
    assert parsed["gpu_util_p50"] == 85.0
    assert parsed["gpu_util_p95"] == 94.0
    assert parsed["gpu_mem_peak_mb"] == 10240.0
    assert parsed["power_mean_w"] == 16.0
    assert parsed["energy_j"] is not None
    assert parsed["thermal_throttled"] is True


def test_resolve_device_small_model_cpu_routing_vs_explicit_gpu(monkeypatch):
    cuda_prof = _make_profile(
        arch="aarch64",
        is_gh200=True,
        has_cuda=True,
        gpu_cc=(9, 0),
        unified_memory=True,
    )
    mps_prof = _make_profile(arch="arm64", os_name="darwin", is_mps=True, unified_memory=True)
    cpu_prof = _make_profile()

    assert SMALL_HEAD_CPU_THRESHOLD == 16_384

    dev, reason = _resolve_device_choice(cuda_prof, "auto", 16_383)
    assert (dev, reason) == ("cpu", "small_head_cpu_crossover")

    plan_small = plan_runtime(cuda_prof, trainable_params=4_096, device_choice="auto")
    assert plan_small.device == "cpu"
    assert plan_small.fused_optimizer is False

    plan_large = plan_runtime(cuda_prof, trainable_params=16_384, device_choice="auto")
    assert plan_large.device == "cuda"
    assert plan_large.reason == "auto_cuda"
    assert plan_large.fused_optimizer is True
    assert plan_large.frozen_base_dtype == "bfloat16"

    plan_explicit_cuda = plan_runtime(cuda_prof, trainable_params=512, device_choice="cuda")
    assert plan_explicit_cuda.device == "cuda"
    assert plan_explicit_cuda.reason == "explicit_cuda"

    plan_mps_small = plan_runtime(mps_prof, trainable_params=2_048, device_choice="auto")
    assert plan_mps_small.device == "cpu"

    plan_mps_large = plan_runtime(mps_prof, trainable_params=32_768, device_choice="auto")
    assert plan_mps_large.device == "mps"
    assert plan_mps_large.frozen_base_dtype == "float16"

    plan_mps_explicit = plan_runtime(mps_prof, trainable_params=512, device_choice="mps")
    assert plan_mps_explicit.device == "mps"

    fallback_cuda, fallback_reason = _resolve_device_choice(cpu_prof, "cuda", 100_000)
    assert (fallback_cuda, fallback_reason) == ("cpu", "explicit_cuda_fallback_cpu")
    fallback_mps, mps_reason = _resolve_device_choice(cpu_prof, "mps", 100_000)
    assert (fallback_mps, mps_reason) == ("cpu", "explicit_mps_fallback_cpu")

    with pytest.raises(ValueError):
        _resolve_device_choice(cpu_prof, "tpu", 1000)

    # Verify fl-runtime/device.py resolve_device mirrors small-model CPU routing vs explicit GPU.
    rt_device = _load_runtime_device_module()
    monkeypatch.setattr("fedlearn.hardware.accelerator.detect_hardware", lambda: cuda_prof)
    assert rt_device.resolve_device("auto", trainable_params=4_096) == "cpu"
    assert rt_device.resolve_device("auto", trainable_params=32_768) == "cuda"
    assert rt_device.resolve_device("cuda", trainable_params=4_096) == "cuda"


def test_dataloader_kwargs_jetson_shm_and_provenance():
    orin_prof = _make_profile(
        arch="aarch64",
        is_jetson=True,
        has_cuda=True,
        gpu_name="Orin",
        gpu_cc=(8, 7),
        unified_memory=True,
        usable_cores=12,
        shm_free_mb=1024.0,
    )
    orin_plan = plan_runtime(
        orin_prof, trainable_params=100_000, device_choice="auto", is_vision=True
    )
    assert isinstance(orin_plan, RuntimePlan)
    assert orin_plan.device == "cuda"
    assert orin_plan.dataloader.pin_memory is False
    assert orin_plan.dataloader.non_blocking is True
    assert orin_plan.dataloader.num_workers > 0
    assert orin_plan.channels_last is True

    server_prof = _make_profile(has_cuda=True, is_jetson=False, usable_cores=16, shm_free_mb=2048.0)
    server_dl = dataloader_kwargs(server_prof, device="cuda")
    assert server_dl["pin_memory"] is True
    assert server_dl["num_workers"] == 4
    assert server_dl["persistent_workers"] is True
    assert server_dl["prefetch_factor"] == 2

    low_shm_prof = _make_profile(has_cuda=True, usable_cores=16, shm_free_mb=128.0)
    low_shm_plan = plan_runtime(low_shm_prof, trainable_params=100_000)
    assert low_shm_plan.shm_capped_workers is True
    assert low_shm_plan.dataloader.num_workers == 0
    assert low_shm_plan.dataloader.to_dict() == {"pin_memory": True, "num_workers": 0}

    prov = orin_plan.provenance()
    encoded = json.dumps(prov)
    assert "is_jetson" in encoded and prov["is_jetson"] is True


def test_configure_runtime_and_sync_stage_timer():
    orig_threads = torch.get_num_threads()
    try:
        cpu_prof = _make_profile(usable_cores=2)
        plan = configure_runtime(cpu_prof, trainable_params=1024, parallel_workers=1)
        assert plan.device == "cpu"
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(orig_threads)

    timer = SyncStageTimer(device="cpu")
    with timer.stage("forward"):
        _ = torch.ones(4) + 1.0
    timer.start("backward")
    timer.stop("backward")
    resolved = timer.resolve()
    assert set(resolved) == {"forward", "backward"}
    assert all(val >= 0.0 for val in resolved.values())
    with pytest.raises(KeyError):
        timer.stop("never_started")


def test_precision_bf16_fp16_selection_and_dp_fp32_guard(monkeypatch, tmp_path):
    assert AMP_PARAM_THRESHOLD == 50_000

    gh_prof = _make_profile(has_cuda=True, gpu_cc=(9, 0), is_gh200=True)
    pol_bf16 = build_precision_policy(gh_prof, trainable_params=50_000, static_shapes=True)
    assert isinstance(pol_bf16, PrecisionPolicy)
    assert pol_bf16.amp_enabled is True
    assert pol_bf16.amp_dtype == "bfloat16"
    assert pol_bf16.use_grad_scaler is False
    assert pol_bf16.matmul_precision == "high"
    assert pol_bf16.dp_boundary_dtype == "float32"
    assert pol_bf16.compile_allowed is True

    turing_prof = _make_profile(has_cuda=True, gpu_cc=(7, 5))
    pol_fp16 = build_precision_policy(turing_prof, trainable_params=50_000)
    assert pol_fp16.amp_enabled is True
    assert pol_fp16.amp_dtype == "float16"
    assert pol_fp16.use_grad_scaler is True

    pol_small = build_precision_policy(gh_prof, trainable_params=49_999)
    assert pol_small.amp_enabled is False
    assert pol_small.amp_dtype == "float32"
    assert pol_small.use_grad_scaler is False

    pol_det = build_precision_policy(
        gh_prof, trainable_params=100_000, strict_determinism=True, static_shapes=True
    )
    assert pol_det.amp_enabled is False
    assert pol_det.matmul_precision == "highest"
    assert pol_det.compile_allowed is False

    pol_cpu = build_precision_policy("cpu", trainable_params=100_000)
    assert isinstance(pol_cpu.autocast(), type(nullcontext()))
    assert pol_cpu.grad_scaler().is_enabled() is False

    ctx_bf16 = autocast_context(pol_bf16)
    ctx_fp16 = autocast_context(pol_fp16)
    assert getattr(ctx_bf16, "fast_dtype", None) == torch.bfloat16
    assert getattr(ctx_fp16, "fast_dtype", None) == torch.float16
    scaler_calls = []
    orig_scaler = torch.amp.GradScaler
    monkeypatch.setattr(
        torch.amp,
        "GradScaler",
        lambda *args, **kwargs: (
            scaler_calls.append((args, kwargs)) or orig_scaler("cpu", enabled=False)
        ),
    )
    make_grad_scaler(pol_bf16)
    make_grad_scaler(pol_fp16)
    assert scaler_calls[0][1]["enabled"] is False
    assert scaler_calls[1][1]["enabled"] is True

    # DP FP32 boundary guard
    assert_dp_fp32(torch.zeros(4, dtype=torch.float32))
    assert_dp_fp32({"w": torch.ones(2, dtype=torch.float32), "b": [torch.zeros(2)]})
    for bad_dtype in (torch.float16, torch.bfloat16, torch.float64, torch.int64):
        with pytest.raises(ValueError, match="float32"):
            assert_dp_fp32(torch.zeros(2, dtype=bad_dtype))
    with pytest.raises(ValueError, match="float32"):
        assert_dp_fp32({"ok": torch.zeros(2), "bad": torch.zeros(2, dtype=torch.float16)})
    with pytest.raises(TypeError):
        assert_dp_fp32("not_a_tensor")

    # maybe_compile gating and cache isolation
    mod = nn.Linear(4, 2)
    assert maybe_compile(mod, pol_det) is mod
    compile_calls = []
    monkeypatch.setattr(
        torch, "compile", lambda m, dynamic=False: compile_calls.append(dynamic) or m
    )
    for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_COMBO_KERNELS"):
        monkeypatch.delenv(k, raising=False)
    out = maybe_compile(mod, pol_bf16, local_scratch=str(tmp_path))
    assert out is mod
    assert compile_calls == [False]
    assert os.environ["TORCHINDUCTOR_COMBO_KERNELS"] == "0"
    assert str(tmp_path) in os.environ["TORCHINDUCTOR_CACHE_DIR"]


def test_memory_guard_headroom_and_dynamic_batch_backoff(monkeypatch):
    with pytest.raises(ValueError):
        MemoryGuard.estimate_required_mb(-1, batch_size=1)
    with pytest.raises(ValueError):
        MemoryGuard.estimate_required_mb(10, batch_size=0)

    small_req = MemoryGuard.estimate_required_mb(2_000_000, batch_size=4)
    large_req = MemoryGuard.estimate_required_mb(2_000_000, batch_size=256)
    assert large_req > small_req > 0.0

    # Constrain RAM so batch_size=512 overflows headroom while backoff finds fitting batch.
    monkeypatch.setattr("fedlearn.hardware.memory_guard.avail_ram_mb", lambda: 512.0)
    guard = MemoryGuard(
        _make_profile(),
        safety_margin=0.85,
        min_headroom_mb=256.0,
        configure_allocator=False,
        raise_on_oom=False,
    )
    num_params = 10_000_000  # ~152 MiB model + grads + optimizer states
    batch = 512
    ok_init, snap = guard.check_headroom(MemoryGuard.estimate_required_mb(num_params, batch))
    assert isinstance(snap, MemorySnapshot)
    assert ok_init is False

    while batch > 1:
        req = MemoryGuard.estimate_required_mb(num_params, batch)
        ok, _ = guard.check_headroom(req)
        if ok:
            break
        batch //= 2
    assert batch < 512
    assert guard.check_headroom(MemoryGuard.estimate_required_mb(num_params, batch))[0] is True

    oom_guard = MemoryGuard(
        _make_profile(),
        estimated_mb=400.0,
        min_headroom_mb=256.0,
        configure_allocator=False,
        raise_on_oom=True,
    )
    with pytest.raises(MemoryError):
        with oom_guard:
            pass

    ok_helper, _ = memory_guard_fn(
        _make_profile(), estimated_mb=400.0, min_headroom_mb=256.0, raise_on_oom=False
    )
    assert ok_helper is False

    # Unknown RAM probe (<= 0.0) should not false-fail.
    monkeypatch.setattr("fedlearn.hardware.memory_guard.avail_ram_mb", lambda: 0.0)
    assert oom_guard.check_headroom()[0] is True


def test_memory_guard_allocator_conf_and_empty_cache(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    orin_prof = _make_profile(is_jetson=True, unified_memory=True)
    conf_orin = apply_cuda_alloc_conf(orin_prof)
    assert "garbage_collection_threshold:0.8" in conf_orin

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    conf_std = apply_cuda_alloc_conf(_make_profile(is_jetson=False))
    assert conf_std == "expandable_segments:True"

    with pytest.raises(ValueError):
        maybe_empty_cache(threshold=0.0)

    cleared_calls = []

    class _CudaProps:
        total_memory = 1000.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: _CudaProps())
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _idx: 850.0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared_calls.append("cuda"))
    assert maybe_empty_cache(_make_profile(has_cuda=True), threshold=0.80) is True
    assert cleared_calls == ["cuda"]

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _idx: 100.0)
    monkeypatch.setattr("fedlearn.hardware.memory_guard.avail_ram_mb", lambda: 256.0)
    assert maybe_empty_cache(orin_prof, threshold=0.80) is True
    assert cleared_calls == ["cuda", "cuda"]


def test_tigris_tuner_gh200_and_orin_tuning(tmp_path):
    orin_prof = _make_profile(
        arch="aarch64",
        os_name="linux",
        is_jetson=True,
        has_cuda=True,
        usable_cores=12,
        avail_ram_mb=4096.0,
        shm_free_mb=256.0,
    )
    knee = probe_concurrency_knee(orin_prof, per_worker_ram_mb=512.0, max_workers=8)
    assert isinstance(knee, ConcurrencyKnee)
    assert knee.ram_budget_workers == 6
    assert knee.shm_budget_workers == 2
    assert knee.recommended_workers <= 8

    # Empirical knee stops scaling when work_fn shows no >10% throughput improvement.
    knee_emp = probe_concurrency_knee(
        orin_prof,
        max_workers=4,
        work_fn=lambda: sum(range(200)),
        candidates=(1, 2, 4),
    )
    assert "empirical" in knee_emp.method
    assert 1 <= knee_emp.recommended_workers <= 4

    mps_env = build_gh200_mps_env(
        workers=4, local_scratch=str(tmp_path), usable_cores=64
    )
    assert mps_env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "25"
    assert mps_env["OMP_NUM_THREADS"] == "16"
    assert mps_env["TORCHINDUCTOR_COMBO_KERNELS"] == "0"
    assert mps_env["CUDA_MPS_PIPE_DIRECTORY"] == str(tmp_path / "nvidia-mps")

    rec_small = recommend_tigris_job("full_finetune", 4096, num_workers=4)
    assert isinstance(rec_small, TigrisJobRecommendation)
    assert rec_small.node_type == "grace_cpu"
    assert rec_small.device == "cpu"
    assert rec_small.use_cuda_mps is False
    assert rec_small.mps_env == {}

    rec_tree = recommend_tigris_job("xgboost", 0)
    assert rec_tree.node_type == "grace_cpu" and rec_tree.device == "cpu"

    rec_single = recommend_tigris_job(
        "llm_lora", 100_000, num_workers=1, local_scratch=str(tmp_path)
    )
    assert rec_single.node_type == "gh200"
    assert rec_single.device == "cuda"
    assert rec_single.use_cuda_mps is False
    assert rec_single.mps_env["TMPDIR"] == str(tmp_path)

    rec_multi = recommend_tigris_job(
        "vision_e2e", 100_000, num_workers=4, local_scratch=str(tmp_path)
    )
    assert rec_multi.node_type == "gh200"
    assert rec_multi.use_cuda_mps is True
    assert rec_multi.mps_env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "25"

    with pytest.raises(ValueError):
        recommend_tigris_job("full_finetune", -5)


# ---------------------------------------------------------------------------
# M12: fedlearn.personalization
# ---------------------------------------------------------------------------


def _make_classification_loader(seed: int = 0, n: int = 24, in_dim: int = 4, classes: int = 3):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=gen)
    y = torch.arange(n) % classes
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def _tiny_mlp(in_dim: int = 4, hidden: int = 8, out_dim: int = 3) -> nn.Module:
    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
            self.head = nn.Linear(hidden, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.backbone(x))

    return _Net()


def test_ditto_proximal_anchor_isolation_and_strategy_plumbing():
    with pytest.raises(ValueError):
        DittoStrategy(OrderedDict(), lam=-0.1)
    loader = _make_classification_loader(seed=1)
    with pytest.raises(ValueError):
        DittoClient(_tiny_mlp(), loader, lam=-0.5)

    base_model = _tiny_mlp()
    init_state = OrderedDict((k, v.clone()) for k, v in base_model.state_dict().items())
    strategy = DittoStrategy(init_state, lam=0.5, learning_rate=0.05, local_epochs=1)
    assert strategy.get_client_config() == {
        "ditto_lambda": "0.5",
        "learning_rate": "0.05",
        "local_epochs": "1",
    }
    assert strategy.evaluate(1, init_state) is None

    # Compare DittoClient vs a standalone plain LocalTrainer on the global update path.
    from fedlearn.client.local_trainer import LocalTrainer

    ditto_client = DittoClient(_tiny_mlp(), loader, lam=2.0, personalized_epochs=2)
    plain_client = LocalTrainer(_tiny_mlp(), loader)

    cfg = {"learning_rate": 0.05, "local_epochs": 1, "ditto_lambda": 2.0}
    g_ditto_1, n1 = ditto_client.fit(init_state, cfg)
    g_plain_1, n1_p = plain_client.fit(init_state, cfg)
    assert n1 == n1_p == len(loader.dataset)
    for k in init_state:
        assert torch.allclose(g_ditto_1[k], g_plain_1[k], atol=1e-6)

    # Corrupt personalized_state dramatically; round 2 global update must remain isolated from it.
    for k, v in ditto_client.personalized_state.items():
        ditto_client.personalized_state[k] = v + 50.0
    shifted_global = OrderedDict((k, v * 0.5) for k, v in g_ditto_1.items())
    g_ditto_2, _ = ditto_client.fit(shifted_global, cfg)
    g_plain_2, _ = plain_client.fit(shifted_global, cfg)
    for k in init_state:
        assert torch.allclose(g_ditto_2[k], g_plain_2[k], atol=1e-6)

    # Verify proximal penalty pulls personalized_state closer to w_anchor than lam=0.
    anchor_state = OrderedDict((k, torch.zeros_like(v) + 2.0) for k, v in init_state.items())
    c_zero = DittoClient(_tiny_mlp(), loader, lam=0.0, personalized_epochs=2)
    c_prox = DittoClient(_tiny_mlp(), loader, lam=5.0, personalized_epochs=2)
    c_zero.personalized_state = OrderedDict((k, torch.zeros_like(v)) for k, v in init_state.items())
    c_prox.personalized_state = OrderedDict((k, torch.zeros_like(v)) for k, v in init_state.items())
    c_zero.fit(anchor_state, {"learning_rate": 0.05, "local_epochs": 1, "ditto_lambda": 0.0})
    c_prox.fit(anchor_state, {"learning_rate": 0.05, "local_epochs": 1, "ditto_lambda": 5.0})

    def _dist_to_anchor(state):
        return sum((state[k] - anchor_state[k]).pow(2).sum().item() for k in anchor_state)

    assert _dist_to_anchor(c_prox.personalized_state) < _dist_to_anchor(c_zero.personalized_state)

    agg = strategy.aggregate_fit(1, [("c0", g_ditto_1, n1), ("c1", g_ditto_2, n1)])
    assert agg is not None
    assert strategy.get_client_parameters("c0") is not None


def test_ditto_cross_device_and_dtype_alignment():
    x = torch.randn(12, 4)
    y = torch.arange(12) % 3
    loader = DataLoader(TensorDataset(x, y), batch_size=6)

    class _DtypeAwareNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(4, 8), nn.ReLU())
            self.head = nn.Linear(8, 3)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.head(self.backbone(inp.to(self.head.weight.dtype)))

    # Force w_anchor (float64) vs personalized model (float32) dtype mismatch during fit().
    model = _DtypeAwareNet().double()
    client = DittoClient(model, loader, lam=1.0, personalized_epochs=1)
    init_f64 = OrderedDict((k, v.clone()) for k, v in model.state_dict().items())
    client.personalized_state = OrderedDict((k, v.float().clone()) for k, v in init_f64.items())

    orig_load = model.load_state_dict

    def _cast_to_f32_on_personalized_load(state_dict, strict=True):
        model.float()
        return orig_load(OrderedDict((k, v.float()) for k, v in state_dict.items()), strict=strict)

    model.load_state_dict = _cast_to_f32_on_personalized_load  # type: ignore[method-assign]
    g_out, _ = client.fit(None, {"learning_rate": 0.02, "local_epochs": 1, "ditto_lambda": 1.0})
    assert all(torch.isfinite(v).all() for v in g_out.values())
    assert all(torch.isfinite(v).all() for v in client.personalized_state.values())

    # If MPS is available on the host, also exercise real CPU <-> MPS alignment.
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        mps_client = DittoClient(_tiny_mlp(), loader, device="mps", lam=0.5, personalized_epochs=1)
        mps_out, _ = mps_client.fit(
            OrderedDict((k, v.float()) for k, v in init_f64.items()),
            {"learning_rate": 0.02, "local_epochs": 1},
        )
        assert all(v.device.type == "cpu" and torch.isfinite(v).all() for v in mps_out.values())
        assert all(
            v.device.type == "cpu" and torch.isfinite(v).all()
            for v in mps_client.personalized_state.values()
        )


def test_fedrep_head_backbone_separation_and_grad_restoration():
    assert default_head_key_predicate("head.weight") is True
    assert default_head_key_predicate("classifier.bias") is True
    assert default_head_key_predicate("my_head.weight") is True
    assert default_head_key_predicate("backbone.0.weight") is False

    loader = _make_classification_loader(seed=3)
    model = _tiny_mlp()
    init_backbone = OrderedDict(
        (k, v.clone())
        for k, v in model.state_dict().items()
        if not default_head_key_predicate(k)
    )

    # Phase 1 only (head_epochs=2, rep_epochs=0): backbone stays unchanged, head updates.
    head_before = model.head.weight.detach().clone()
    client = FedRepClient(model, loader, head_epochs=2, rep_epochs=0)
    poisoned_in = OrderedDict(init_backbone)
    poisoned_in["head.weight"] = torch.full_like(head_before, 999.0)
    out_bb, _ = client.fit(poisoned_in, {"learning_rate": 0.1, "head_epochs": 2, "rep_epochs": 0})
    assert not any(default_head_key_predicate(k) for k in out_bb)
    assert not torch.allclose(model.head.weight, torch.full_like(head_before, 999.0))
    assert not torch.allclose(model.head.weight, head_before)
    for k in init_backbone:
        assert torch.allclose(out_bb[k], init_backbone[k], atol=1e-7)

    # Phase 2 only (head_epochs=0, rep_epochs=2): head stays unchanged, backbone updates.
    head_mid = model.head.weight.detach().clone()
    out_bb2, _ = client.fit(out_bb, {"learning_rate": 0.1, "head_epochs": 0, "rep_epochs": 2})
    assert torch.allclose(model.head.weight, head_mid, atol=1e-7)
    assert any(not torch.allclose(out_bb2[k], init_backbone[k]) for k in init_backbone)

    # Preserve pre-existing requires_grad flags even when training raises an error.
    model.backbone[0].weight.requires_grad_(False)
    bad_client = FedRepClient(
        model, loader, criterion=lambda _logits, _y: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        bad_client.fit(out_bb2, {"learning_rate": 0.05, "head_epochs": 1, "rep_epochs": 1})
    assert model.backbone[0].weight.requires_grad is False
    assert model.backbone[0].bias.requires_grad is True
    assert model.head.weight.requires_grad is True

    # Strategy filters out head keys and rejects head-only uploads.
    strat = FedRepStrategy(init_backbone, head_epochs=3, rep_epochs=1, learning_rate=0.02)
    assert strat.get_client_config() == {
        "head_epochs": "3",
        "rep_epochs": "1",
        "learning_rate": "0.02",
    }
    agg = strat.aggregate_fit(
        1, [("c0", OrderedDict([*out_bb2.items(), ("head.weight", head_mid)]), 10)]
    )
    assert agg is not None and not any(default_head_key_predicate(k) for k in agg)
    with pytest.raises(ValueError, match="no backbone parameters"):
        strat.aggregate_fit(2, [("c0", OrderedDict([("head.weight", head_mid)]), 10)])


def test_pfedgraph_simplex_collaboration_and_client_alignment():
    v = torch.tensor([0.8, -0.3, 0.5])
    proj = project_simplex(v)
    assert proj.min().item() >= 0.0
    assert torch.isclose(proj.sum(), torch.tensor(1.0), atol=1e-6)

    for bad_v in (torch.zeros(2, 2), torch.zeros(0), torch.tensor([1.0, float("nan")])):
        with pytest.raises(ValueError):
            project_simplex(bad_v)

    # Model with BatchNorm buffers so buffer exclusion in _vector_keys is also exercised.
    bn_model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 3))
    init = OrderedDict((k, v.clone()) for k, v in bn_model.state_dict().items())
    strat = PFedGraphStrategy(init, alpha=0.5)

    def _shifted(delta_val: float) -> OrderedDict[str, torch.Tensor]:
        out = OrderedDict()
        for k, t in init.items():
            if t.is_floating_point() and not k.endswith((".running_mean", ".running_var")):
                out[k] = t + delta_val
            else:
                out[k] = t.clone()
        return out

    u_c0 = _shifted(1.0)
    u_c1 = _shifted(2.0)
    u_c2 = _shifted(-1.5)

    glob = strat.aggregate_fit(1, [("c0", u_c0, 10), ("c1", u_c1, 10), ("c2", u_c2, 10)])
    assert glob is not None

    w0 = strat._collaboration_weights["c0"]
    assert w0.min().item() >= 0.0
    assert torch.isclose(w0.sum(), torch.tensor(1.0), atol=1e-5)
    # c0 aligns with c1 (+cos) and opposes c2 (-cos) -> higher weight on c1 than c2.
    assert w0[1] > w0[2]
    assert not torch.allclose(
        strat.get_client_parameters("c0")["0.weight"],
        strat.get_client_parameters("c2")["0.weight"],
    )
    cluster_vec = strat.get_cluster_vector("c0")
    assert cluster_vec is not None
    assert torch.isclose(cluster_vec.norm(), torch.tensor(1.0), atol=1e-5)

    # PFedGraphClient cosine alignment increases similarity toward cluster_vector.
    loader = _make_classification_loader(seed=5)
    ref_model = _tiny_mlp()
    ref_init = OrderedDict((k, v.clone()) for k, v in ref_model.state_dict().items())
    target_dir = torch.cat([torch.ones_like(p).reshape(-1) for p in ref_model.parameters()])
    target_dir = target_dir / target_dir.norm()

    c_plain = PFedGraphClient(_tiny_mlp(), loader, lam=0.0)
    c_align = PFedGraphClient(_tiny_mlp(), loader, lam=2.0, cluster_vector=target_dir)
    out_plain, _ = c_plain.fit(ref_init, {"learning_rate": 0.05, "local_epochs": 1})
    out_align, _ = c_align.fit(ref_init, {"learning_rate": 0.05, "local_epochs": 1})

    def _cos_to_target(sd):
        flat = torch.cat([sd[n].reshape(-1) for n, _ in ref_model.named_parameters()])
        return F.cosine_similarity(flat.unsqueeze(0), target_dir.unsqueeze(0)).item()

    assert _cos_to_target(out_align) > _cos_to_target(out_plain)


def test_pfedgraph_nan_ingress_rejection_and_zero_norm_safety():
    init = OrderedDict([("w", torch.zeros(4)), ("b", torch.zeros(2))])
    with pytest.raises(ValueError):
        PFedGraphStrategy(init, alpha=0.0)

    strat = PFedGraphStrategy(init, alpha=0.8)
    # Zero-norm deltas (clients return identical zero parameters) must stay finite.
    out_zero = strat.aggregate_fit(
        1, [("c0", OrderedDict(init), 10), ("c1", OrderedDict(init), 10)]
    )
    assert out_zero is not None and torch.isfinite(out_zero["w"]).all()
    cv = strat.get_cluster_vector("c0")
    assert cv is not None and torch.all(cv == 0.0)

    # NaN / Inf ingress must raise ValueError without mutating server state.
    nan_update = OrderedDict(
        [("w", torch.tensor([1.0, float("nan"), 0.0, 0.0])), ("b", torch.zeros(2))]
    )
    with pytest.raises(ValueError, match="non-finite"):
        strat.aggregate_fit(2, [("c0", nan_update, 10), ("c1", OrderedDict(init), 10)])
    assert torch.all(strat.get_client_parameters("c0")["w"] == 0.0)

    inf_update = OrderedDict(
        [("w", torch.tensor([float("inf"), 0.0, 0.0, 0.0])), ("b", torch.zeros(2))]
    )
    with pytest.raises(ValueError, match="non-finite"):
        strat.aggregate_fit(2, [("c0", inf_update, 10)])

    # Zero-norm model weights & zero-norm reference vector on PFedGraphClient.
    loader = _make_classification_loader(seed=7)
    zero_net = _tiny_mlp()
    with torch.no_grad():
        for p in zero_net.parameters():
            p.zero_()
    zero_state = OrderedDict((k, v.clone()) for k, v in zero_net.state_dict().items())
    flat_dim = sum(p.numel() for p in zero_net.parameters())

    c_zero = PFedGraphClient(zero_net, loader, lam=1.0, cluster_vector=torch.ones(flat_dim))
    out1, _ = c_zero.fit(zero_state, {"learning_rate": 0.01, "local_epochs": 1})
    assert all(torch.isfinite(v).all() for v in out1.values())

    c_zero.set_cluster_vector(torch.zeros(flat_dim))
    out2, _ = c_zero.fit(zero_state, {"learning_rate": 0.01, "local_epochs": 1})
    assert all(torch.isfinite(v).all() for v in out2.values())


def test_feddrift_concept_drift_split_merge_and_client_lookup():
    with pytest.raises(ValueError):
        FedDriftStrategy(OrderedDict(), drift_delta=-0.1)

    init = OrderedDict([("w", torch.tensor([0.0, 0.0]))])
    strat = FedDriftStrategy(init, drift_delta=0.5)

    p0 = OrderedDict([("w", torch.tensor([1.0, 0.0]))])
    p1 = OrderedDict([("w", torch.tensor([5.0, 5.0]))])
    p2 = OrderedDict([("w", torch.tensor([5.2, 4.8]))])

    # Round 1: initial assignment to cluster 0.
    models_r1 = strat.step_drift(
        client_losses={"c0": {0: 0.2}, "c1": {0: 0.2}, "c2": {0: 0.2}},
        cross_losses={(0, 0): 0.2},
        cluster_updates={0: [("c0", p0, 10), ("c1", p0, 10), ("c2", p0, 10)]},
    )
    assert list(models_r1) == [0]
    assert strat.assignments == {"c0": 0, "c1": 0, "c2": 0}

    # Round 2: c1 and c2 experience concept drift (> 0.2 + 0.5) -> eager split.
    models_r2 = strat.step_drift(
        client_losses={"c0": {0: 0.2}, "c1": {0: 1.5}, "c2": {0: 1.6}},
        cross_losses={(0, 0): 0.2},
        cluster_updates={0: [("c0", p0, 10), ("c1", p1, 10), ("c2", p2, 10)]},
    )
    assert set(models_r2) == {0, 1, 2}
    assert strat.assignments["c0"] == 0
    assert strat.assignments["c1"] != strat.assignments["c0"]
    assert strat.assignments["c2"] != strat.assignments["c1"]
    assert torch.allclose(strat.get_client_parameters("c0")["w"], p0["w"])
    assert torch.allclose(strat.get_client_parameters("c1")["w"], p1["w"])
    assert torch.allclose(strat.get_client_parameters("c2")["w"], p2["w"])

    # Round 3: clusters 1 & 2 are close (dist = 0.1 < 0.5) and far from 0 (dist = 1.2 >= 0.5).
    c1_id, c2_id = strat.assignments["c1"], strat.assignments["c2"]
    cross_r3 = {
        0: {0: 0.2, c1_id: 1.4, c2_id: 1.5},
        c1_id: {0: 1.3, c1_id: 0.2, c2_id: 0.25},
        c2_id: {0: 1.3, c1_id: 0.3, c2_id: 0.2},
    }
    models_r3 = strat.step_drift(
        client_losses={"c0": 0.2, "c1": 0.2, "c2": 0.2},
        cross_losses=cross_r3,
    )
    assert len(models_r3) == 2
    assert strat.assignments["c1"] == strat.assignments["c2"]
    assert strat.assignments["c0"] != strat.assignments["c1"]
    merged_w = strat.get_client_parameters("c1")["w"]
    assert torch.allclose(merged_w, strat.get_client_parameters("c2")["w"])
    assert torch.allclose(merged_w, torch.tensor([5.1, 4.9]), atol=1e-5)

    # Boundary: distance == drift_delta (0.75 - 0.25 == 0.5) must NOT merge (>= drift_delta breaks).
    keep_c = strat.assignments["c1"]
    models_r4 = strat.step_drift(
        client_losses={"c0": 0.25, "c1": 0.25, "c2": 0.25},
        cross_losses={(0, 0): 0.25, (keep_c, keep_c): 0.25, (0, keep_c): 0.75, (keep_c, 0): 0.75},
    )
    assert len(models_r4) == 2

    # aggregate_fit routes updates to each client's assigned cluster.
    strat.aggregate_fit(5, [("c0", p0, 10), ("c1", p1, 10)])
    assert torch.allclose(strat.get_client_parameters("c1")["w"], p1["w"])

    # Flat-list and string-keyed cluster_updates shapes also route properly.
    models_r5 = strat.step_drift(
        client_losses={"c0": 0.25, "c1": 0.25, "c2": 0.25},
        cross_losses={(0, 0): 0.25, (keep_c, keep_c): 0.25, (0, keep_c): 0.75, (keep_c, 0): 0.75},
        cluster_updates={"c0": (p0, 5), "c1": (p1, 5)},
    )
    assert len(models_r5) == 2
    models_r6 = strat.step_drift(
        client_losses={"c0": 0.25, "c1": 1.25},
        cross_losses={(0, 0): 0.25, (keep_c, keep_c): 0.25, (0, keep_c): 0.75, (keep_c, 0): 0.75},
        cluster_updates=[("c0", p0, 5), ("c1", p2, 5)],
    )
    assert len(models_r6) == 3
    assert torch.allclose(strat.get_client_parameters("c1")["w"], p2["w"])


def test_tta_batchnorm_layernorm_groupnorm_fedthe_and_t3a():
    class _HybridNormNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.bn = nn.BatchNorm2d(4)
            self.gn = nn.GroupNorm(2, 4)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.ln = nn.LayerNorm(4)
            self.head = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.bn(self.conv(x))
            h = F.relu(self.gn(h))
            h = self.pool(h).flatten(1)
            h = self.ln(h)
            return self.head(h)

    x_shift = torch.randn(8, 3, 8, 8) + 2.5

    # BN mode: updates BN running stats without touching affine/backbone params.
    bn_net = _HybridNormNet()
    bn_mean_before = bn_net.bn.running_mean.clone()
    conv_w_before = bn_net.conv.weight.detach().clone()
    bn_adapter = TTAClientAdapter(bn_net, mode="bn", bn_momentum=0.5)
    logits_bn = bn_adapter.adapt_step(x_shift)
    assert logits_bn.shape == (8, 3)
    assert not torch.allclose(bn_net.bn.running_mean, bn_mean_before)
    assert torch.allclose(bn_net.conv.weight, conv_w_before)
    bn_adapter.close()

    # TENT mode: updates BN + GroupNorm + LayerNorm affine params while keeping Conv/Head frozen.
    tent_net = _HybridNormNet()
    conv_before = tent_net.conv.weight.detach().clone()
    head_before = tent_net.head.weight.detach().clone()
    bn_w_before = tent_net.bn.weight.detach().clone()
    gn_w_before = tent_net.gn.weight.detach().clone()
    ln_w_before = tent_net.ln.weight.detach().clone()

    tent_adapter = TTAClientAdapter(tent_net, mode="tent", lr=0.1, bn_momentum=0.5)
    assert tent_net.conv.weight.requires_grad is False
    assert tent_net.head.weight.requires_grad is False
    assert tent_net.bn.weight.requires_grad is True
    assert tent_net.gn.weight.requires_grad is True
    assert tent_net.ln.weight.requires_grad is True

    for _ in range(3):
        out_tent = tent_adapter.adapt_step(x_shift)
        assert torch.isfinite(out_tent).all()

    assert torch.allclose(tent_net.conv.weight, conv_before)
    assert torch.allclose(tent_net.head.weight, head_before)
    assert not torch.allclose(tent_net.bn.weight, bn_w_before)
    assert not torch.allclose(tent_net.gn.weight, gn_w_before)
    assert not torch.allclose(tent_net.ln.weight, ln_w_before)

    # noise_probe_logits must preserve BN running stats and restore training state.
    probe = torch.randn(4, 3, 8, 8)
    rm_before = tent_net.bn.running_mean.clone()
    bn_train_before = tent_net.bn.training
    probe_out = tent_adapter.noise_probe_logits(probe)
    assert probe_out.shape == (4, 3) and torch.isfinite(probe_out).all()
    assert torch.allclose(tent_net.bn.running_mean, rm_before)
    assert tent_net.bn.training == bn_train_before

    # NaN input triggers non-finite adaptation loss rejection.
    with pytest.raises(ValueError, match="non-finite"):
        tent_adapter.adapt_step(torch.full_like(x_shift, float("nan")))
    tent_adapter.close()

    # FedTHE + T3A mode: frozen global_head, adaptive e_logit, EMA feature alignment, T3A cap k=2.
    fedthe_net = _HybridNormNet()
    server_head = nn.Linear(4, 3)
    with torch.no_grad():
        server_head.weight.copy_(fedthe_net.head.weight + 1.5)
        server_head.bias.copy_(fedthe_net.head.bias - 0.5)
    fedthe_adapter = TTAClientAdapter(
        fedthe_net,
        mode="fedthe",
        lr=0.1,
        fa_weight=0.5,
        t3a_filter_k=2,
        global_head=server_head,
    )
    assert fedthe_adapter.global_head is server_head
    gh_before = fedthe_adapter.global_head.weight.detach().clone()
    e_before = fedthe_adapter.e
    out1 = fedthe_adapter.adapt_step(x_shift)
    assert fedthe_adapter._ema_feature is not None
    out2 = fedthe_adapter.adapt_step(x_shift * 0.9)
    assert out1.shape == out2.shape == (8, 3)
    assert torch.allclose(fedthe_adapter.global_head.weight, gh_before)
    assert fedthe_adapter.e != e_before
    assert all(len(bucket) <= 2 for bucket in fedthe_adapter._t3a_supports.values())
    fedthe_adapter.close()

    # Default global_head=None deep-copies head safely and stays finite.
    fedthe_default = TTAClientAdapter(_HybridNormNet(), mode="fedthe", lr=0.05)
    assert torch.isfinite(fedthe_default.adapt_step(x_shift)).all()
    fedthe_default.close()


def test_tta_hook_close_cleanup_and_fedctta_nan_probe_rejection():
    net = _tiny_mlp()
    adapter = TTAClientAdapter(net, mode="tent")
    assert len(net.head._forward_pre_hooks) == 1
    adapter.close()
    assert len(net.head._forward_pre_hooks) == 0
    adapter.close()  # idempotent
    assert len(net.head._forward_pre_hooks) == 0

    with pytest.raises(ValueError):
        TTAClientAdapter(net, mode="invalid_mode")
    with pytest.raises(ValueError):
        FedCTTAStrategy(OrderedDict(), temperature=0.0)

    init = OrderedDict((k, v.clone()) for k, v in net.state_dict().items())
    strat1 = FedCTTAStrategy(init, noise_shape=(6, 4), noise_seed=42, temperature=0.2)
    strat2 = FedCTTAStrategy(init, noise_shape=(6, 4), noise_seed=42, temperature=0.2)
    assert torch.equal(strat1.D_noise, strat2.D_noise)

    p0 = OrderedDict((k, torch.zeros_like(v)) for k, v in init.items())
    p1 = OrderedDict((k, torch.ones_like(v)) for k, v in init.items())
    p2 = OrderedDict((k, torch.full_like(v, 10.0)) for k, v in init.items())

    strat1.record_client_probe("c0", torch.zeros(6, 3))
    strat1.record_client_probe("c1", torch.full((6, 3), 0.05))
    strat1.record_client_probe("c2", torch.full((6, 3), 8.0))
    glob = strat1.aggregate_fit(1, [("c0", p0, 10), ("c1", p1, 10), ("c2", p2, 10)])
    assert glob is not None

    c0_model = strat1.get_client_parameters("c0")
    c2_model = strat1.get_client_parameters("c2")
    assert c0_model is not None and c2_model is not None
    # c0 matches c1's probe closely and is far from c2 -> c0 stays near [0, 1], far from 10.
    assert c0_model["head.weight"].abs().max().item() < 1.0
    assert c2_model["head.weight"].min().item() > 8.0

    # NaN probe rejection via aggregate_with_probes must raise ValueError and preserve state.
    c0_before = strat1.get_client_parameters("c0")["head.weight"].clone()
    with pytest.raises(ValueError, match="Non-finite probe logits"):
        strat1.aggregate_with_probes(
            2,
            [("c0", p0, 10), ("c1", p1, 10)],
            {"c0": torch.tensor([[float("nan"), 0.0, 0.0]]), "c1": torch.zeros(1, 3)},
        )
    assert torch.allclose(strat1.get_client_parameters("c0")["head.weight"], c0_before)

    # Sequence-style probes + 2-tuple updates, empty round, and zero-count rejection.
    assert strat1.aggregate_fit(3, []) is None
    with pytest.raises(ValueError, match="positive sample counts"):
        strat1.aggregate_fit(3, [("c0", p0, 0)])
    seq_out = strat1.aggregate_with_probes(
        3, [(p0, 5), (p1, 5)], [torch.zeros(4, 3), torch.ones(4, 3)]
    )
    assert seq_out is not None


def test_personalization_strategies_registered_in_factory():
    from fedlearn.server.strategy_factory import create_strategy

    init = OrderedDict(
        [("backbone.0.weight", torch.zeros(2, 2)), ("head.weight", torch.zeros(2, 2))]
    )
    for name in ("ditto", "fedrep", "pfedgraph", "feddrift", "fedctta"):
        strat = create_strategy(name, initial_parameters=init)
        assert strat.initialize_parameters() is init


# ---------------------------------------------------------------------------
# M13: fedlearn.heterogeneous
# ---------------------------------------------------------------------------


def test_prototype_strategy_modes_and_shared_header():
    # fedproto weighted mean + count=0 ignore + (1, D) squeeze + error validation
    proto_strat = PrototypeStrategy(num_classes=3, feature_dim=4, mode="fedproto")
    pkt_a = PrototypePacket(
        client_id="a",
        prototypes={0: torch.tensor([[1.0, 0.0, 0.0, 0.0]]), 1: torch.tensor([0.0, 3.0, 0.0, 0.0])},
        class_counts={0: 10, 1: 0},
    )
    pkt_b = PrototypePacket(
        client_id="b",
        prototypes={0: torch.tensor([3.0, 0.0, 0.0, 0.0]), 2: torch.tensor([0.0, 0.0, 2.0, 0.0])},
        class_counts={0: 30, 2: 5},
    )
    gp = proto_strat.aggregate([pkt_a, pkt_b])
    assert set(gp) == {0, 2}
    assert torch.allclose(gp[0], torch.tensor([2.5, 0.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(gp[2], torch.tensor([0.0, 0.0, 2.0, 0.0]), atol=1e-6)

    for bad_pkt in (
        PrototypePacket("x", {3: torch.zeros(4)}, {3: 1}),
        PrototypePacket("x", {0: torch.zeros(5)}, {0: 1}),
        PrototypePacket("x", {0: torch.zeros(2, 4)}, {0: 1}),
        PrototypePacket("x", {0: torch.tensor([float("nan"), 0.0, 0.0, 0.0])}, {0: 1}),
    ):
        with pytest.raises(ValueError):
            proto_strat.aggregate([bad_pkt])
    with pytest.raises(ValueError):
        proto_strat.aggregate([])

    # fedtgp trainable global prototypes
    tgp_strat = PrototypeStrategy(
        num_classes=3, feature_dim=4, mode="fedtgp", align_steps=15, align_lr=0.1
    )
    tgp_out = tgp_strat.aggregate([
        PrototypePacket(
            "a",
            {0: torch.tensor([1.0, 0.0, 0.0, 0.0]), 1: torch.tensor([0.0, 1.0, 0.0, 0.0])},
            {0: 8, 1: 8},
        ),
    ])
    assert set(tgp_out) == {0, 1}
    assert all(torch.isfinite(v).all() for v in tgp_out.values())

    # protonorm unit-norm hypersphere repulsion + cross-round retention of missing class
    pn_strat = PrototypeStrategy(
        num_classes=3, feature_dim=4, mode="protonorm", align_steps=20, align_lr=0.1
    )
    collapsed = torch.tensor([1.0, 0.0, 0.0, 0.0])
    pn1 = pn_strat.aggregate([
        PrototypePacket(
            "a",
            {0: collapsed, 1: collapsed.clone(), 2: collapsed.clone()},
            {0: 5, 1: 5, 2: 5},
        ),
    ])
    assert set(pn1) == {0, 1, 2}
    for v in pn1.values():
        assert torch.isclose(v.norm(), torch.tensor(1.0), atol=1e-5)
    assert torch.dist(pn1[0], pn1[1]).item() > 1e-2

    # Round 2 omits class 2 -> protonorm retains class 2 in global_protos.
    pn2 = pn_strat.aggregate(
        [PrototypePacket("b", {0: torch.tensor([0.0, 1.0, 0.0, 0.0])}, {0: 5})]
    )
    assert set(pn2) == {0, 1, 2}

    # Exact cancellation of opposite unit vectors falls back to basis unit vector safely.
    opp_strat = PrototypeStrategy(num_classes=2, feature_dim=4, mode="protonorm", align_steps=0)
    opp_out = opp_strat.aggregate([
        PrototypePacket("a", {1: torch.tensor([1.0, 0.0, 0.0, 0.0])}, {1: 5}),
        PrototypePacket("b", {1: torch.tensor([-1.0, 0.0, 0.0, 0.0])}, {1: 5}),
    ])
    assert torch.isclose(opp_out[1].norm(), torch.tensor(1.0), atol=1e-6)

    # shared_header (FedGH) trains server classifier head and returns (protos, header_state_dict).
    frozen_hdr = nn.Linear(4, 3)
    for p in frozen_hdr.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable parameters"):
        PrototypeStrategy(num_classes=3, feature_dim=4, shared_header=frozen_hdr).aggregate([
            PrototypePacket("a", {0: torch.ones(4)}, {0: 1})
        ])

    header = nn.Linear(4, 3)
    gh_strat = PrototypeStrategy(
        num_classes=3,
        feature_dim=4,
        mode="fedproto",
        align_steps=20,
        shared_header=header,
        header_lr=0.2,
    )
    w_before = header.weight.detach().clone()
    gh_protos, header_sd = gh_strat.aggregate([
        PrototypePacket(
            "a",
            {
                0: torch.tensor([2.0, 0.0, 0.0, 0.0]),
                1: torch.tensor([0.0, 2.0, 0.0, 0.0]),
                2: torch.tensor([0.0, 0.0, 2.0, 0.0]),
            },
            {0: 4, 1: 4, 2: 4},
        )
    ])
    assert set(gh_protos) == {0, 1, 2}
    assert not torch.allclose(header_sd["weight"], w_before)


def test_prototype_client_heterogeneous_missing_classes_and_hook_cleanup():
    class _MLPClientNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(6, 12)
            self.feat = nn.Linear(12, 8)
            self.cls = nn.Linear(8, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.enc(x))
            z = F.relu(self.feat(h))
            return self.cls(z)

    class _CNNClientNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(1, 4, kernel_size=3, padding=1)
            self.proj = nn.Linear(24, 8)
            self.cls = nn.Linear(8, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.conv(x.unsqueeze(1))).flatten(1)
            z = F.relu(self.proj(h))
            return self.cls(z)

    # Client A sees only classes {0, 1}; Client B sees only classes {1, 2}.
    gen = torch.Generator().manual_seed(11)
    xa = torch.randn(16, 6, generator=gen)
    ya = torch.tensor([0, 1] * 8, dtype=torch.long)
    xb = torch.randn(12, 6, generator=gen)
    yb = torch.tensor([1, 2] * 6, dtype=torch.long)

    mlp = _MLPClientNet()
    cnn = _CNNClientNet()
    c_mlp = PrototypeClient(
        mlp, feature_layer="feat", train_loader=DataLoader(TensorDataset(xa, ya), batch_size=8)
    )
    c_cnn = PrototypeClient(
        cnn, feature_layer=cnn.proj, train_loader=DataLoader(TensorDataset(xb, yb), batch_size=6)
    )

    assert len(mlp.feat._forward_hooks) == 0
    assert len(cnn.proj._forward_hooks) == 0

    pkt_a = c_mlp.fit(global_protos=None, epochs=1, lr=0.05)
    pkt_b = c_cnn.fit(global_protos=None, epochs=1, lr=0.05)
    assert set(pkt_a.prototypes) == {0, 1} and set(pkt_a.class_counts) == {0, 1}
    assert set(pkt_b.prototypes) == {1, 2} and set(pkt_b.class_counts) == {1, 2}
    assert pkt_a.prototypes[0].shape == (8,)
    assert pkt_b.prototypes[2].shape == (8,)
    assert len(mlp.feat._forward_hooks) == 0
    assert len(cnn.proj._forward_hooks) == 0

    # Partial and zero overlap with global_protos must run cleanly without KeyError.
    strat = PrototypeStrategy(num_classes=3, feature_dim=8, mode="protonorm", align_steps=10)
    gp = strat.aggregate([pkt_a, pkt_b])
    partial_gp = {0: gp[0]}  # class 1 & 2 missing
    pkt_a2 = c_mlp.fit(global_protos=partial_gp, epochs=1, lr=0.05)
    pkt_b2 = c_cnn.fit(global_protos=partial_gp, epochs=1, lr=0.05)  # zero overlap with {1, 2}
    assert set(pkt_a2.prototypes) == {0, 1}
    assert set(pkt_b2.prototypes) == {1, 2}

    # External shared header (FedGH) round-trip.
    class _BackboneOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.feat = nn.Linear(6, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.feat(x))

    ext_head = nn.Linear(8, 3)
    bb_net = _BackboneOnly()
    gh_client = PrototypeClient(
        bb_net,
        feature_layer="feat",
        train_loader=DataLoader(TensorDataset(xa, ya), batch_size=8),
        head_module=ext_head,
    )
    gh_strat = PrototypeStrategy(
        num_classes=3, feature_dim=8, mode="fedproto", shared_header=nn.Linear(8, 3), align_steps=5
    )
    _, hdr_sd = gh_strat.aggregate([pkt_a, pkt_b])
    gh_pkt = gh_client.fit(header_state_dict=hdr_sd, epochs=1, lr=0.05)
    assert set(gh_pkt.prototypes) == {0, 1}
    assert len(bb_net.feat._forward_hooks) == 0

    # Passing header_state_dict without head_module raises; empty loader raises.
    with pytest.raises(ValueError, match="head_module is None"):
        PrototypeClient(mlp, "feat", DataLoader(TensorDataset(xa, ya), batch_size=8)).fit(
            header_state_dict=hdr_sd
        )
    empty_loader = DataLoader(
        TensorDataset(torch.zeros(0, 6), torch.zeros(0, dtype=torch.long)), batch_size=2
    )
    with pytest.raises(ValueError, match="no samples"):
        PrototypeClient(mlp, "feat", empty_loader).fit(epochs=0)

    # try/finally removes forward hook even if model.forward raises, restoring train state.
    mlp.eval()

    def _boom_forward(_x):
        raise RuntimeError("simulated forward crash")

    mlp.forward = _boom_forward  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated forward crash"):
        c_mlp.fit(epochs=1)
    assert len(mlp.feat._forward_hooks) == 0
    assert mlp.training is False


def test_feddf_logit_kl_distillation_and_mixed_dtypes():
    class _WideTeacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(6, 20), nn.ReLU(), nn.Linear(20, 3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x.to(self.net[0].weight.dtype))

    class _CNNTeacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(1, 4, kernel_size=3, padding=1)
            self.fc = nn.Linear(24, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(F.relu(self.conv(x.unsqueeze(1))).flatten(1))

    class _Student(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.frozen_stem = nn.Linear(6, 10)
            for p in self.frozen_stem.parameters():
                p.requires_grad_(False)
            self.head = nn.Linear(10, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(F.relu(self.frozen_stem(x)))

    proxy_x = torch.randn(24, 6)
    proxy_loader = DataLoader(TensorDataset(proxy_x), batch_size=8, shuffle=False)

    t1 = _WideTeacher().double()  # mixed float64 teacher vs float32 student
    t2 = _CNNTeacher()
    t1.train()
    t2.eval()
    t1_w = t1.net[0].weight.detach().clone()

    student = _Student()
    stem_before = student.frozen_stem.weight.detach().clone()
    head_before = student.head.weight.detach().clone()

    def _kl_to_ensemble(s_mod: nn.Module) -> float:
        with torch.no_grad():
            t_logits = 0.5 * (t1(proxy_x).float() + t2(proxy_x).float())
            t_probs = F.softmax(t_logits / 2.0, dim=-1)
            s_lp = F.log_softmax(s_mod(proxy_x) / 2.0, dim=-1)
            return float(F.kl_div(s_lp, t_probs, reduction="batchmean").item())

    kl_before = _kl_to_ensemble(student)
    feddf = FedDFStrategy(
        student, proxy_loader, mode="logit", distill_steps=25, lr=0.05, temperature=2.0
    )
    sd_out = feddf.distill([t1, t2])
    assert isinstance(sd_out, OrderedDict)
    assert _kl_to_ensemble(student) < kl_before
    assert torch.equal(student.frozen_stem.weight, stem_before)
    assert not torch.allclose(student.head.weight, head_before)
    assert torch.equal(t1.net[0].weight, t1_w)
    assert t1.training is True and t2.training is False

    # Mapping of students returns dict of state dicts.
    s_dict = {"s0": _Student(), "s1": _Student()}
    dict_out = FedDFStrategy(
        s_dict, proxy_loader, mode="logit", distill_steps=2
    ).aggregate([t1, t2])
    assert isinstance(dict_out, dict) and set(dict_out) == {"s0", "s1"}


def test_feddf_feature_ortho_mismatched_dims_and_frozen_backbone():
    # Matrix-exponential of a skew-symmetric matrix is strictly orthogonal.
    gen = torch.Generator().manual_seed(9)
    raw = torch.randn(10, 10, generator=gen)
    q = torch.linalg.matrix_exp(raw - raw.T)
    assert torch.allclose(q.T @ q, torch.eye(10), atol=1e-5)

    class _TeacherWide(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.feat = nn.Linear(6, 12)  # d_t1 = 12 > d_s = 8
            self.head = nn.Linear(12, 3)

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.feat(x))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.forward_features(x))

    class _TeacherNarrowHook(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(6, 4)  # d_t2 = 4 < d_s = 8 (hook-extracted before head)
            self.head = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(F.relu(self.enc(x)))

    class _FrozenBackboneStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(6, 10), nn.ReLU())
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.proj = nn.Linear(10, 8)  # d_s = 8
            self.head = nn.Linear(8, 3)

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(self.backbone(x))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.forward_features(x))

    proxy_x = torch.randn(16, 6, generator=gen)
    proxy_loader = DataLoader(TensorDataset(proxy_x), batch_size=8, shuffle=False)

    t_wide = _TeacherWide()
    t_narrow = _TeacherNarrowHook()
    student = _FrozenBackboneStudent()

    bb_before = [p.detach().clone() for p in student.backbone.parameters()]
    proj_before = student.proj.weight.detach().clone()
    head_before = student.head.weight.detach().clone()

    strat = FedDFStrategy(
        [student],
        proxy_loader,
        mode="feature_ortho",
        distill_steps=15,
        lr=0.05,
    )
    out_list = strat.distill([t_wide, t_narrow])
    assert isinstance(out_list, list) and len(out_list) == 1

    # Frozen backbone must stay bit-for-bit identical while trainable proj adapts.
    for p, before in zip(student.backbone.parameters(), bb_before):
        assert torch.equal(p, before)
    assert not torch.allclose(student.proj.weight, proj_before)
    assert torch.equal(student.head.weight, head_before)

    # Zero lingering forward hooks across all teachers and students.
    for mod in (*t_wide.modules(), *t_narrow.modules(), *student.modules()):
        assert len(mod._forward_hooks) == 0

    # Hook cleanup on error inside _default_extract_features.
    def _raise_head(_x):
        raise RuntimeError("hook cleanup test")

    t_narrow.head.forward = _raise_head  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="hook cleanup test"):
        _default_extract_features(t_narrow, proxy_x)
    for mod in t_narrow.modules():
        assert len(mod._forward_hooks) == 0

    # Custom feature_extractor_fn + dict proxy batches work cleanly in feature_ortho mode.
    dict_loader = [({"x": proxy_x[:8]}, torch.zeros(8, dtype=torch.long))]
    custom_strat = FedDFStrategy(
        student,
        dict_loader,
        mode="feature_ortho",
        distill_steps=3,
        lr=0.02,
        feature_extractor_fn=lambda m, b: m.forward_features(b["x"]),
    )
    class _DictTeacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Linear(6, 5)

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            return self.p(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.p(x)

    custom_sd = custom_strat.distill([_DictTeacher()])
    assert isinstance(custom_sd, OrderedDict)

    # Validation guards.
    with pytest.raises(ValueError):
        FedDFStrategy(student, proxy_loader, mode="bad_mode")
    with pytest.raises(ValueError):
        FedDFStrategy(student, proxy_loader, distill_steps=0)
    with pytest.raises(ValueError):
        FedDFStrategy(student, proxy_loader, distill_steps=True)
    with pytest.raises(ValueError):
        FedDFStrategy(student, proxy_loader, lr=0.0)
    with pytest.raises(ValueError):
        FedDFStrategy(student, proxy_loader, temperature=-1.0)
    with pytest.raises(ValueError):
        FedDFStrategy([], proxy_loader)
    with pytest.raises(ValueError):
        FedDFStrategy(student, []).distill([t_wide])
