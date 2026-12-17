"""Pre-run RAM/VRAM headroom guards, allocator hints, and bounded cache reclamation."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Optional, Tuple

from fedlearn.hardware.device_profiler import (
    HardwareProfile,
    avail_ram_mb,
    process_rss_mb,
    shm_free_mb,
)


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time host and CUDA memory availability snapshot in MiB."""

    avail_ram_mb: float
    process_rss_mb: float
    shm_free_mb: Optional[float]
    cuda_allocated_mb: Optional[float] = None
    cuda_reserved_mb: Optional[float] = None
    cuda_total_mb: Optional[float] = None
    cuda_utilization_ratio: Optional[float] = None


def memory_snapshot(profile: Optional[HardwareProfile] = None) -> MemorySnapshot:
    """Capture current host MemAvailable, RSS, /dev/shm, and CUDA allocator metrics."""
    ram_mb = avail_ram_mb()
    rss_mb = process_rss_mb()
    shm_mb = shm_free_mb()
    cuda_alloc: Optional[float] = None
    cuda_res: Optional[float] = None
    cuda_tot: Optional[float] = profile.gpu_mem_mb if (profile and profile.has_cuda and profile.gpu_mem_mb > 0) else None
    cuda_ratio: Optional[float] = None

    try:
        import torch

        if torch.cuda.is_available():
            cuda_alloc = round(torch.cuda.memory_allocated(0) / (1024.0 * 1024.0), 2)
            cuda_res = round(torch.cuda.memory_reserved(0) / (1024.0 * 1024.0), 2)
            if cuda_tot is None or cuda_tot <= 0:
                props = torch.cuda.get_device_properties(0)
                cuda_tot = round(float(props.total_memory) / (1024.0 * 1024.0), 2)
            if cuda_tot and cuda_tot > 0:
                cuda_ratio = round(cuda_res / cuda_tot, 4)
    except Exception:
        pass

    return MemorySnapshot(
        avail_ram_mb=ram_mb,
        process_rss_mb=rss_mb,
        shm_free_mb=shm_mb,
        cuda_allocated_mb=cuda_alloc,
        cuda_reserved_mb=cuda_res,
        cuda_total_mb=cuda_tot,
        cuda_utilization_ratio=cuda_ratio,
    )


def apply_cuda_alloc_conf(profile: Optional[HardwareProfile] = None) -> str:
    """Set conservative PYTORCH_CUDA_ALLOC_CONF hints without overriding user settings."""
    hint = (
        "expandable_segments:True,garbage_collection_threshold:0.8"
        if (profile and profile.is_jetson)
        else "expandable_segments:True"
    )
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", hint)
    return os.environ["PYTORCH_CUDA_ALLOC_CONF"]


def maybe_empty_cache(profile: Optional[HardwareProfile] = None, threshold: float = 0.80) -> bool:
    """Release cached allocator blocks only when memory pressure exceeds threshold."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    cleared = False
    unified_low = bool(profile and profile.unified_memory and 0.0 < avail_ram_mb() < 512.0)
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total = float(props.total_memory)
            if unified_low or (total > 0 and (torch.cuda.memory_reserved(0) / total) >= threshold):
                torch.cuda.empty_cache()
                cleared = True
        elif hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            rec = float(torch.mps.recommended_max_memory()) if hasattr(torch.mps, "recommended_max_memory") else 0.0
            cur_alloc = (
                float(torch.mps.current_allocated_memory())
                if hasattr(torch.mps, "current_allocated_memory")
                else 0.0
            )
            drv_alloc = (
                float(torch.mps.driver_allocated_memory())
                if hasattr(torch.mps, "driver_allocated_memory")
                else 0.0
            )
            cur = max(cur_alloc, drv_alloc)
            if unified_low or (rec > 0 and (cur / rec) >= threshold):
                torch.mps.empty_cache()
                cleared = True
    except Exception:
        pass
    return cleared


class MemoryGuard:
    """Pre-flight headroom check and bounded cache guard against host/Orin OOM kills."""

    def __init__(
        self,
        profile: Optional[HardwareProfile] = None,
        *,
        safety_margin: float = 0.85,
        min_headroom_mb: float = 256.0,
        estimated_mb: float = 0.0,
        configure_allocator: bool = True,
        raise_on_oom: bool = True,
    ) -> None:
        if not 0.0 < safety_margin <= 1.0:
            raise ValueError(f"safety_margin must be in (0, 1], got {safety_margin}")
        self.profile = profile
        self.safety_margin = safety_margin
        self.min_headroom_mb = max(0.0, float(min_headroom_mb))
        self.estimated_mb = max(0.0, float(estimated_mb))
        self.raise_on_oom = raise_on_oom
        if configure_allocator:
            apply_cuda_alloc_conf(profile)

    @staticmethod
    def estimate_required_mb(
        num_params: int,
        batch_size: int = 1,
        activation_factor: float = 4.0,
        optimizer_states: int = 2,
    ) -> float:
        """Estimate model + gradient + optimizer + activation memory footprint in MiB."""
        if num_params < 0 or batch_size < 1:
            raise ValueError("num_params must be >= 0 and batch_size >= 1")
        bytes_per_param = 4.0 * (2 + max(0, optimizer_states))  # weights + grads + optimizer states
        model_mb = (num_params * bytes_per_param) / (1024.0 * 1024.0)
        act_mb = model_mb * 0.1 * max(1, batch_size) * max(0.0, activation_factor) / 32.0
        return round(model_mb + act_mb, 2)

    def check_headroom(
        self,
        estimated_mb: Optional[float] = None,
        *,
        raise_on_oom: Optional[bool] = None,
    ) -> Tuple[bool, MemorySnapshot]:
        req = self.estimated_mb if estimated_mb is None else max(0.0, float(estimated_mb))
        should_raise = self.raise_on_oom if raise_on_oom is None else raise_on_oom
        snap = memory_snapshot(self.profile)
        ok = (
            snap.avail_ram_mb <= 0.0  # unknown RAM probe should not false-fail
            or (
                (snap.avail_ram_mb - req) >= self.min_headroom_mb
                and req <= snap.avail_ram_mb * self.safety_margin
            )
        )
        if not ok and should_raise:
            raise MemoryError(
                f"Insufficient MemAvailable: need {req:.1f} MiB + {self.min_headroom_mb:.1f} MiB headroom, "
                f"available {snap.avail_ram_mb:.1f} MiB"
            )
        return ok, snap

    def maybe_empty_cache(self, threshold: float = 0.80) -> bool:
        return maybe_empty_cache(self.profile, threshold=threshold)

    def __enter__(self) -> "MemoryGuard":
        self.check_headroom()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.maybe_empty_cache()


def memory_guard(
    profile: Optional[HardwareProfile] = None,
    *,
    estimated_mb: float = 0.0,
    safety_margin: float = 0.85,
    min_headroom_mb: float = 256.0,
    raise_on_oom: bool = False,
) -> Tuple[bool, MemorySnapshot]:
    """Configure allocator hints and verify available RAM/VRAM headroom before execution."""
    guard = MemoryGuard(
        profile,
        safety_margin=safety_margin,
        min_headroom_mb=min_headroom_mb,
        estimated_mb=estimated_mb,
        raise_on_oom=raise_on_oom,
    )
    return guard.check_headroom()
