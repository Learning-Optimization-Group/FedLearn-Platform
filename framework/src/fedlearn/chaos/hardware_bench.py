"""Standalone micro-benchmark for import latency and device step throughput."""
from __future__ import annotations

import importlib
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _sync_device(torch_mod: Any, device_name: str) -> None:
    if device_name == "cuda" and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
    elif (
        device_name == "mps"
        and hasattr(torch_mod, "mps")
        and hasattr(torch_mod.mps, "synchronize")
    ):
        torch_mod.mps.synchronize()


def _available_devices(torch_mod: Any) -> List[str]:
    devices = ["cpu"]
    if torch_mod.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        devices.append("mps")
    return devices


def _resolve_device_lazy(requested: Optional[str], torch_mod: Any) -> tuple[str, bool]:
    """Resolve device via fedlearn.hardware when available, falling back to torch probes."""
    try:
        hw = importlib.import_module("fedlearn.hardware")
        resolver = getattr(hw, "resolve_device", None)
        if callable(resolver):
            resolved = str(resolver(requested or "auto"))
            return resolved, resolved in _available_devices(torch_mod)
    except ImportError:
        pass
    avail = _available_devices(torch_mod)
    choice = (requested or "auto").lower()
    if choice == "auto":
        return next((c for c in ("cuda", "mps", "cpu") if c in avail), "cpu"), True
    if choice in avail:
        return choice, True
    if choice in {"cuda", "mps"}:
        return "cpu", False
    raise ValueError(f"Unsupported device {requested!r}; expected auto, cpu, cuda, or mps")


def measure_import_latency_ms(
    modules: Sequence[str], *, runs: int = 1, subprocess_cold: bool = False
) -> Dict[str, Any]:
    """Measure Python module import latency in milliseconds."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")
    results: Dict[str, Dict[str, Any]] = {}
    total_mean = 0.0
    for mod in modules:
        samples: List[float] = []
        error: Optional[str] = None
        already_loaded = mod in sys.modules
        for _ in range(runs):
            if subprocess_cold:
                code = (
                    f"import importlib, time; t0=time.perf_counter_ns(); "
                    f"importlib.import_module({mod!r}); print((time.perf_counter_ns()-t0)/1e6)"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", code], capture_output=True, text=True, check=False
                )
                if proc.returncode != 0:
                    error = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
                    break
                samples.append(round(float(proc.stdout.strip().splitlines()[-1]), 4))
            else:
                t0 = time.perf_counter_ns()
                try:
                    importlib.import_module(mod)
                except Exception as exc:  # noqa: BLE001
                    error = str(exc)
                    break
                samples.append(round((time.perf_counter_ns() - t0) / 1e6, 4))
        ok = error is None and len(samples) == runs
        mean_ms = round(statistics.mean(samples), 4) if ok else None
        if mean_ms is not None:
            total_mean += mean_ms
        results[mod] = {
            "ok": ok, "mean_ms": mean_ms,
            "min_ms": round(min(samples), 4) if ok else None,
            "max_ms": round(max(samples), 4) if ok else None,
            "samples_ms": samples, "already_loaded": already_loaded, "error": error,
        }
    return {"subprocess_cold": bool(subprocess_cold), "runs": int(runs),
            "modules": results, "total_mean_ms": round(total_mean, 4)}


def profile_device_step(
    device: Optional[str] = None,
    *,
    batch_size: int = 32,
    in_features: int = 128,
    hidden_features: int = 256,
    num_classes: int = 10,
    warmup_steps: int = 2,
    measure_steps: int = 10,
) -> Dict[str, Any]:
    """Profile synthetic 2-layer MLP forward/backward/SGD step latency and throughput."""
    if measure_steps < 1 or warmup_steps < 0 or batch_size < 1:
        raise ValueError("batch_size >= 1, warmup_steps >= 0, and measure_steps >= 1 are required")
    torch = importlib.import_module("torch")
    resolved, requested_available = _resolve_device_lazy(device, torch)
    model = torch.nn.Sequential(
        torch.nn.Linear(in_features, hidden_features), torch.nn.ReLU(),
        torch.nn.Linear(hidden_features, num_classes),
    ).to(resolved)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    x = torch.randn(batch_size, in_features, device=resolved)
    y = torch.randint(0, num_classes, (batch_size,), device=resolved)
    timings_ms: List[float] = []
    for step in range(warmup_steps + measure_steps):
        _sync_device(torch, resolved)
        t0 = time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
        _sync_device(torch, resolved)
        if step >= warmup_steps:
            timings_ms.append((time.perf_counter_ns() - t0) / 1e6)
    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    steps_per_sec = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "requested_device": device or "auto", "device": resolved, "available": requested_available,
        "torch_version": torch.__version__, "batch_size": int(batch_size),
        "measure_steps": int(measure_steps), "mean_step_ms": round(mean_ms, 4),
        "p50_step_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_step_ms": round(float(np.percentile(arr, 95)), 4),
        "steps_per_sec": round(steps_per_sec, 2),
        "samples_per_sec": round(steps_per_sec * batch_size, 2),
    }


def summarize_hardware_matrix(
    devices: Optional[Sequence[str]] = None, **profile_kwargs: Any
) -> Dict[str, Any]:
    """Probe torch + optional fedlearn.hardware capabilities across MPS/Orin/GH200/CPU targets."""
    torch = importlib.import_module("torch")
    hw_profile: Optional[Dict[str, Any]] = None
    small_model_device = "cpu"
    jetson_pin_memory = True
    gh200_recommended = False
    try:
        hw = importlib.import_module("fedlearn.hardware")
        hw_available = True
        prof = hw.detect_hardware()
        plan_small = hw.plan_runtime(prof, trainable_params=4096, device_choice="auto")
        small_model_device = plan_small.device
        jetson_pin_memory = bool(plan_small.dataloader.pin_memory)
        gh200_recommended = bool(prof.is_gh200)
        hw_profile = {
            "arch": prof.arch,
            "os_name": prof.os_name,
            "is_mps": bool(prof.is_mps),
            "is_jetson": bool(prof.is_jetson),
            "is_gh200": bool(prof.is_gh200),
            "unified_memory": bool(prof.unified_memory),
            "cuda_mps_active": bool(prof.cuda_mps_active),
            "usable_cores": int(prof.usable_cores),
            "avail_ram_mb": float(prof.avail_ram_mb),
            "shm_free_mb": prof.shm_free_mb,
        }
    except ImportError:
        hw_available = False
        small_model_device = "cpu"
    avail = _available_devices(torch)
    profiles = {dev: profile_device_step(dev, **profile_kwargs) for dev in (devices or avail)}
    # Verify CPU small-model fallback step throughput cleanly regardless of accelerator availability.
    small_kwargs = dict(profile_kwargs)
    small_kwargs.setdefault("hidden_features", 16)
    small_profile = profile_device_step(small_model_device, **small_kwargs)
    fastest = min(
        (p for p in profiles.values() if p.get("available")),
        key=lambda p: p["mean_step_ms"],
        default=None,
    )
    return {
        "platform": platform.platform(), "python_version": platform.python_version(),
        "torch_available": True, "torch_version": torch.__version__,
        "fedlearn_hardware_available": hw_available, "available_devices": avail,
        "hardware_profile": hw_profile,
        "targets": {
            "mps": {"available": "mps" in avail},
            "jetson_agx_orin": {
                "detected": bool(hw_profile and hw_profile.get("is_jetson")),
                "unified_memory": bool(hw_profile and hw_profile.get("unified_memory")),
                "pin_memory": False if (hw_profile and hw_profile.get("is_jetson")) else jetson_pin_memory,
            },
            "gh200": {
                "detected": gh200_recommended,
                "cuda_mps_active": bool(hw_profile and hw_profile.get("cuda_mps_active")),
            },
            "cpu_small_model_fallback": {
                "resolved_device": small_model_device,
                "mean_step_ms": small_profile["mean_step_ms"],
            },
        },
        "profiles": profiles, "fastest_device": fastest["device"] if fastest else None,
    }
