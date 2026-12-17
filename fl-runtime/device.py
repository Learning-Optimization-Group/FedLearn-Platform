"""Device resolution for the FL client.

Kept out of client.py so it is unit-testable without importing the heavy client
module (torch load, pynvml init, dataset config, etc.).
"""
from __future__ import annotations

import os
import sys
from typing import Optional

_VALID = {"auto", "cpu", "cuda", "mps"}
_SMALL_HEAD_CPU_THRESHOLD = 16_384


def _import_configure_runtime():
    try:
        from fedlearn.hardware import configure_runtime
        return configure_runtime
    except ImportError:
        cur = os.path.dirname(os.path.abspath(__file__))
        for _ in range(6):
            candidate = os.path.join(cur, "framework", "src")
            if os.path.isdir(os.path.join(candidate, "fedlearn")):
                if candidate not in sys.path:
                    sys.path.insert(0, candidate)
                try:
                    from fedlearn.hardware import configure_runtime
                    return configure_runtime
                except ImportError:
                    return None
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    return None


def resolve_device(
    choice: Optional[str] = None,
    trainable_params: Optional[int] = None,
    *,
    parallel_workers: int = 1,
    requested: Optional[str] = None,
) -> str:
    """Resolve a --device choice to a concrete torch device string.

    ``auto`` routes small frozen heads (``0 < trainable_params < 16_384``) to
    ``cpu`` where CPU throughput beats accelerator launch overhead, and otherwise
    selects ``cuda`` > ``mps`` > ``cpu``. An explicitly requested accelerator that
    is unavailable falls back to ``cpu`` with a warning.
    """
    target = requested if choice is None else choice
    if target not in _VALID:
        raise ValueError(f"--device must be one of {sorted(_VALID)}, got {target!r}")

    configure_runtime = _import_configure_runtime()
    if configure_runtime is not None:
        try:
            plan = configure_runtime(
                trainable_params=int(trainable_params or 0),
                device_choice=target,
                parallel_workers=parallel_workers,
            )
            return plan.device
        except Exception as exc:
            print(f"[device] configure_runtime failed ({exc}); using standalone fallback")

    import torch

    cuda = torch.cuda.is_available()
    mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if target == "auto":
        if trainable_params is not None and 0 < trainable_params < _SMALL_HEAD_CPU_THRESHOLD:
            return "cpu"
        return "cuda" if cuda else "mps" if mps else "cpu"
    if target == "cuda" and not cuda:
        print("[device] cuda requested but unavailable; falling back to cpu")
        return "cpu"
    if target == "mps" and not mps:
        print("[device] mps requested but unavailable; falling back to cpu")
        return "cpu"
    return target
