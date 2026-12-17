"""Cross-platform concurrency probing and cluster/GH200 MPS job tuning."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Optional, Sequence

from fedlearn.hardware.accelerator import SMALL_HEAD_CPU_THRESHOLD
from fedlearn.hardware.device_profiler import HardwareProfile, _usable_cores, avail_ram_mb, detect_hardware

HOPPER_MPS_MAX_CLIENTS = 48

_CPU_ONLY_TASKS = frozenset({"frozen_head", "linear_head", "small_head", "tree", "xgboost", "decomfl_head"})
_GPU_E2E_TASKS = frozenset({"full_finetune", "e2e", "end_to_end", "llm_lora", "causal_lm", "vision_e2e"})


@dataclass(frozen=True)
class ConcurrencyKnee:
    """Recommended worker concurrency and per-worker thread allocation."""

    usable_cores: int
    recommended_workers: int
    threads_per_worker: int
    ram_budget_workers: int
    shm_budget_workers: Optional[int]
    platform: str
    method: str


@dataclass(frozen=True)
class TigrisJobRecommendation:
    """Cluster job placement, device, scratch, and optional MPS environment plan."""

    task_kind: str
    trainable_params: int
    node_type: str
    partition: str
    device: str
    use_cuda_mps: bool
    scratch_var: str
    mps_env: Dict[str, str] = field(default_factory=dict)
    reason: str = ""


def _probe_physical_cores(profile: HardwareProfile) -> tuple[int, str]:
    if sys.platform == "darwin":
        for sysctl_key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                out = subprocess.check_output(["sysctl", "-n", sysctl_key], text=True, timeout=1.0).strip()
                val = int(out)
                if val > 0:
                    return min(val, profile.usable_cores), f"sysctl:{sysctl_key}"
            except Exception:
                continue
    if hasattr(os, "sched_getaffinity"):
        try:
            return profile.usable_cores, "sched_getaffinity"
        except Exception:
            pass
    return profile.usable_cores, "cpu_count"


def probe_concurrency_knee(
    profile: Optional[HardwareProfile] = None,
    *,
    per_worker_ram_mb: float = 512.0,
    max_workers: Optional[int] = None,
    work_fn: Optional[Callable[[], Any]] = None,
    candidates: Optional[Sequence[int]] = None,
) -> ConcurrencyKnee:
    """Probe safe concurrent worker count across Linux/ARM64/macOS without macOS-only assumptions."""
    prof = profile or detect_hardware()
    cores, method = _probe_physical_cores(prof)
    ram_mb = prof.avail_ram_mb if prof.avail_ram_mb > 0 else avail_ram_mb()
    ram_budget = max(1, int((ram_mb * 0.80) // max(1.0, per_worker_ram_mb))) if ram_mb > 0 else cores
    shm_budget: Optional[int] = None
    if prof.shm_free_mb is not None:
        shm_budget = max(1, int(prof.shm_free_mb // 128.0))

    cap = min(cores, ram_budget) if shm_budget is None else min(cores, ram_budget, shm_budget)
    # GPU jobs on GH200 run under CUDA MPS, which allows at most 48 clients per GPU, so cap the
    # recommendation even when the MPS daemon is not running yet at probe time.
    if prof.is_gh200:
        cap = min(cap, HOPPER_MPS_MAX_CLIENTS)
    if max_workers is not None:
        cap = min(cap, max(1, int(max_workers)))
    cap = max(1, cap)

    recommended = cap
    if work_fn is not None:
        grid = sorted({w for w in (candidates or (1, 2, 4, 8, 16)) if 1 <= w <= cap}) or [1]
        best_tps = -1.0
        for w in grid:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=w) as pool:
                list(pool.map(lambda _: work_fn(), range(w)))
            elapsed = max(1e-6, time.perf_counter() - t0)
            tps = w / elapsed
            if tps > best_tps * 1.10:
                best_tps = tps
                recommended = w
            else:
                break
        method = f"{method}+empirical"

    threads_per_worker = max(1, prof.usable_cores // max(1, recommended))
    return ConcurrencyKnee(
        usable_cores=prof.usable_cores,
        recommended_workers=recommended,
        threads_per_worker=threads_per_worker,
        ram_budget_workers=ram_budget,
        shm_budget_workers=shm_budget,
        platform=prof.os_name,
        method=method,
    )


def build_gh200_mps_env(
    workers: int,
    local_scratch: Optional[str] = None,
    *,
    active_thread_pct: Optional[int] = None,
    usable_cores: Optional[int] = None,
    enable_mps: bool = True,
) -> Dict[str, str]:
    """Build per-job CUDA MPS, thread, and isolated Inductor/Triton scratch environment vars."""
    worker_count = max(1, int(workers))
    if enable_mps and worker_count > HOPPER_MPS_MAX_CLIENTS:
        raise ValueError(
            f"Hopper CUDA MPS supports at most {HOPPER_MPS_MAX_CLIENTS} concurrent clients per GPU, "
            f"got {worker_count}"
        )
    if local_scratch:
        scratch = local_scratch
    elif os.environ.get("SLURM_TMPDIR"):
        scratch = os.environ["SLURM_TMPDIR"]
    elif os.environ.get("SLURM_JOB_ID") and os.path.isdir("/tmp"):
        scratch = os.path.join("/tmp", f"fl_{os.environ['SLURM_JOB_ID']}")
    else:
        scratch = tempfile.gettempdir()

    core_budget = usable_cores if (usable_cores is not None and usable_cores > 0) else _usable_cores()
    omp_threads = max(1, core_budget // worker_count)
    env: Dict[str, str] = {
        "TMPDIR": scratch,
        "OMP_NUM_THREADS": str(omp_threads),
        "MKL_NUM_THREADS": str(omp_threads),
        "OPENBLAS_NUM_THREADS": str(omp_threads),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(scratch, "torchinductor"),
        "TRITON_CACHE_DIR": os.path.join(scratch, "triton"),
        "TORCHINDUCTOR_COMBO_KERNELS": "0",
    }
    if enable_mps:
        pct = active_thread_pct if active_thread_pct is not None else max(1, min(100, 100 // worker_count))
        env["CUDA_MPS_PIPE_DIRECTORY"] = os.path.join(scratch, "nvidia-mps")
        env["CUDA_MPS_LOG_DIRECTORY"] = os.path.join(scratch, "nvidia-mps-log")
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(pct))
    return env


def recommend_tigris_job(
    task_kind: str,
    trainable_params: int,
    *,
    num_workers: int = 1,
    local_scratch: Optional[str] = None,
) -> TigrisJobRecommendation:
    """Route small-parameter/tree workloads to Grace CPU nodes and E2E training to GH200 + MPS."""
    if trainable_params < 0:
        raise ValueError(f"trainable_params must be >= 0, got {trainable_params}")
    kind_norm = task_kind.strip().lower()
    is_small = 0 < trainable_params < SMALL_HEAD_CPU_THRESHOLD
    use_cpu = kind_norm in _CPU_ONLY_TASKS or (kind_norm not in _GPU_E2E_TASKS and is_small)
    if trainable_params > 0 and trainable_params < SMALL_HEAD_CPU_THRESHOLD:
        use_cpu = True

    if use_cpu:
        return TigrisJobRecommendation(
            task_kind=task_kind,
            trainable_params=trainable_params,
            node_type="grace_cpu",
            partition="grace",
            device="cpu",
            use_cuda_mps=False,
            scratch_var="$SLURM_TMPDIR",
            mps_env={},
            reason="small_head_or_cpu_task_grace_route",
        )

    use_mps = num_workers > 1
    if use_mps and num_workers > HOPPER_MPS_MAX_CLIENTS:
        raise ValueError(
            f"Hopper CUDA MPS supports at most {HOPPER_MPS_MAX_CLIENTS} concurrent clients per GPU, "
            f"got {num_workers}"
        )
    mps_env = build_gh200_mps_env(
        num_workers, local_scratch=local_scratch, enable_mps=use_mps
    )
    return TigrisJobRecommendation(
        task_kind=task_kind,
        trainable_params=trainable_params,
        node_type="gh200",
        partition="gh200",
        device="cuda",
        use_cuda_mps=use_mps,
        scratch_var="$SLURM_TMPDIR",
        mps_env=mps_env,
        reason="end_to_end_gh200_mps_route" if use_mps else "end_to_end_gh200_single_worker",
    )
