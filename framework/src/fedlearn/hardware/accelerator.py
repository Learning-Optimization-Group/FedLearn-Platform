"""Runtime planning, accelerator routing, DataLoader settings, and stage timing."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fedlearn.hardware.device_profiler import HardwareProfile, detect_hardware

SMALL_HEAD_CPU_THRESHOLD = 16_384
SHM_SAFE_FLOOR_MB = 256.0
_VALID_DEVICE_CHOICES = frozenset({"auto", "cpu", "cuda", "mps"})


@dataclass(frozen=True)
class DataLoaderKwargs:
    """Safe DataLoader concurrency and host-to-device transfer flags."""

    pin_memory: bool
    non_blocking: bool
    num_workers: int
    persistent_workers: bool = False
    prefetch_factor: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return keyword arguments accepted directly by torch.utils.data.DataLoader."""
        kwargs: Dict[str, Any] = {
            "pin_memory": self.pin_memory,
            "num_workers": self.num_workers,
        }
        if self.num_workers > 0:
            kwargs["persistent_workers"] = self.persistent_workers
            if self.prefetch_factor is not None:
                kwargs["prefetch_factor"] = self.prefetch_factor
        return kwargs


@dataclass(frozen=True)
class RuntimePlan:
    """Resolved device, threading, memory layout, and DataLoader policy."""

    device: str
    torch_threads: int
    interop_threads: int
    dataloader: DataLoaderKwargs
    channels_last: bool = False
    fused_optimizer: bool = False
    frozen_base_dtype: str = "float32"
    shm_capped_workers: bool = False
    reason: str = ""
    profile: Optional[HardwareProfile] = None

    def provenance(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary for experiment metadata and logs."""
        prof = self.profile
        return {
            "device": self.device,
            "torch_threads": self.torch_threads,
            "interop_threads": self.interop_threads,
            "dataloader": asdict(self.dataloader),
            "channels_last": self.channels_last,
            "fused_optimizer": self.fused_optimizer,
            "frozen_base_dtype": self.frozen_base_dtype,
            "shm_capped_workers": self.shm_capped_workers,
            "reason": self.reason,
            "arch": prof.arch if prof else None,
            "os_name": prof.os_name if prof else None,
            "is_gh200": prof.is_gh200 if prof else False,
            "is_jetson": prof.is_jetson if prof else False,
            "is_mps": prof.is_mps if prof else False,
            "unified_memory": prof.unified_memory if prof else False,
            "usable_cores": prof.usable_cores if prof else self.torch_threads,
            "shm_free_mb": prof.shm_free_mb if prof else None,
            "slurm_job_id": prof.slurm_job_id if prof else None,
        }


def _resolve_device_choice(
    profile: HardwareProfile,
    device_choice: str,
    trainable_params: int,
) -> Tuple[str, str]:
    if device_choice not in _VALID_DEVICE_CHOICES:
        raise ValueError(f"--device must be one of {sorted(_VALID_DEVICE_CHOICES)}, got {device_choice!r}")

    if device_choice == "auto":
        if 0 < trainable_params < SMALL_HEAD_CPU_THRESHOLD:
            return "cpu", "small_head_cpu_crossover"
        if profile.has_cuda:
            return "cuda", "auto_cuda"
        if profile.is_mps:
            return "mps", "auto_mps"
        return "cpu", "auto_cpu"

    if device_choice == "cuda" and not profile.has_cuda:
        print("[device] cuda requested but unavailable; falling back to cpu")
        return "cpu", "explicit_cuda_fallback_cpu"

    if device_choice == "mps" and not profile.is_mps:
        print("[device] mps requested but unavailable; falling back to cpu")
        return "cpu", "explicit_mps_fallback_cpu"

    return device_choice, f"explicit_{device_choice}"


def _build_dataloader_kwargs(
    profile: HardwareProfile,
    device: str,
    *,
    parallel_workers: int = 1,
    torch_threads: int = 1,
    requested_num_workers: Optional[int] = None,
) -> Tuple[DataLoaderKwargs, bool]:
    # Never enable pin_memory on Jetson unified LPDDR5 (wastes memory with redundant copies).
    pin_memory = bool(device == "cuda" and not profile.is_jetson)
    non_blocking = bool(device == "cuda")

    if requested_num_workers is not None:
        num_workers = max(0, int(requested_num_workers))
    elif device in ("cpu", "mps") or parallel_workers > 1:
        num_workers = 0
    else:
        num_workers = min(4, max(1, torch_threads // 2))

    shm_capped = False
    if num_workers > 0 and profile.shm_free_mb is not None and profile.shm_free_mb < SHM_SAFE_FLOOR_MB:
        num_workers = 0
        shm_capped = True

    dl = DataLoaderKwargs(
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return dl, shm_capped


def dataloader_kwargs(
    profile: Optional[HardwareProfile] = None,
    *,
    device: Optional[str] = None,
    parallel_workers: int = 1,
    requested_num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Build DataLoader kwargs respecting Jetson unified memory and container /dev/shm limits."""
    prof = profile or detect_hardware()
    dev = device or ("cuda" if prof.has_cuda else "mps" if prof.is_mps else "cpu")
    threads = max(1, prof.usable_cores // max(1, parallel_workers))
    dl, _ = _build_dataloader_kwargs(
        prof, dev, parallel_workers=parallel_workers, torch_threads=threads,
        requested_num_workers=requested_num_workers,
    )
    return dl.to_dict()


def plan_runtime(
    profile: Optional[HardwareProfile] = None,
    *,
    trainable_params: int = 0,
    device_choice: str = "auto",
    parallel_workers: int = 1,
    strict_determinism: bool = False,
    static_shapes: bool = False,
    requested_num_workers: Optional[int] = None,
    is_vision: bool = False,
) -> RuntimePlan:
    """Compute a side-effect-free runtime plan for the given workload and hardware profile."""
    del static_shapes  # consumed by precision policy; kept for uniform call signatures
    prof = profile or detect_hardware()
    dev, reason = _resolve_device_choice(prof, device_choice, int(trainable_params or 0))
    torch_threads = max(1, prof.usable_cores // max(1, parallel_workers))
    dl, shm_capped = _build_dataloader_kwargs(
        prof, dev, parallel_workers=parallel_workers, torch_threads=torch_threads,
        requested_num_workers=requested_num_workers,
    )
    if dev == "cuda" and prof.gpu_cc is not None and prof.gpu_cc >= (8, 0):
        frozen_base_dtype = "bfloat16"
    elif dev in ("cuda", "mps"):
        frozen_base_dtype = "float16"
    else:
        frozen_base_dtype = "float32"

    channels_last = bool(is_vision and dev in ("cuda", "mps"))
    fused_optimizer = bool(
        dev == "cuda"
        and not strict_determinism
        and (trainable_params == 0 or trainable_params >= SMALL_HEAD_CPU_THRESHOLD)
    )
    return RuntimePlan(
        device=dev,
        torch_threads=torch_threads,
        interop_threads=1,
        dataloader=dl,
        channels_last=channels_last,
        fused_optimizer=fused_optimizer,
        frozen_base_dtype=frozen_base_dtype,
        shm_capped_workers=shm_capped,
        reason=reason,
        profile=prof,
    )


def configure_runtime(
    profile: Optional[HardwareProfile] = None,
    *,
    trainable_params: int = 0,
    device_choice: str = "auto",
    parallel_workers: int = 1,
    strict_determinism: bool = False,
    static_shapes: bool = False,
    requested_num_workers: Optional[int] = None,
    is_vision: bool = False,
) -> RuntimePlan:
    """Plan and apply PyTorch thread and determinism settings for the current process."""
    plan = plan_runtime(
        profile,
        trainable_params=trainable_params,
        device_choice=device_choice,
        parallel_workers=parallel_workers,
        strict_determinism=strict_determinism,
        static_shapes=static_shapes,
        requested_num_workers=requested_num_workers,
        is_vision=is_vision,
    )
    try:
        import torch

        try:
            torch.set_num_threads(plan.torch_threads)
        except RuntimeError:
            pass
        try:
            torch.set_num_interop_threads(plan.interop_threads)
        except RuntimeError:
            pass
        if strict_determinism:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass
    return plan


class SyncStageTimer:
    """Low-overhead stage timer using CUDA Event pairs resolved once at round boundaries."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device.split(":", 1)[0]
        self._use_cuda_events = False
        self._torch: Any = None
        if self.device == "cuda":
            try:
                import torch
                if torch.cuda.is_available():
                    self._torch = torch
                    self._use_cuda_events = True
            except ImportError:
                pass
        self._pending_cuda: List[Tuple[str, Any, Any]] = []
        self._active_cuda: Dict[str, Any] = {}
        self._active_wall: Dict[str, float] = {}
        self._totals: Dict[str, float] = defaultdict(float)

    def start(self, name: str) -> None:
        if self._use_cuda_events:
            ev = self._torch.cuda.Event(enable_timing=True)
            ev.record()
            self._active_cuda[name] = ev
        else:
            self._active_wall[name] = time.perf_counter()

    def stop(self, name: str) -> None:
        if self._use_cuda_events:
            start_ev = self._active_cuda.pop(name, None)
            if start_ev is None:
                raise KeyError(f"Stage {name!r} was not started")
            end_ev = self._torch.cuda.Event(enable_timing=True)
            end_ev.record()
            self._pending_cuda.append((name, start_ev, end_ev))
        else:
            t0 = self._active_wall.pop(name, None)
            if t0 is None:
                raise KeyError(f"Stage {name!r} was not started")
            self._totals[name] += time.perf_counter() - t0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)

    def resolve(self) -> Dict[str, float]:
        """Synchronize pending device events once and return accumulated stage durations in seconds."""
        if self._use_cuda_events and self._pending_cuda:
            self._torch.cuda.synchronize()
            for name, start_ev, end_ev in self._pending_cuda:
                self._totals[name] += start_ev.elapsed_time(end_ev) / 1000.0
            self._pending_cuda.clear()
        elif self.device == "mps":
            try:
                import torch
                if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
            except Exception:
                pass
        return {k: round(v, 6) for k, v in self._totals.items()}
