"""Mixed-precision policy, strict FP32 DP boundary checks, and compile guards."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, ContextManager, Optional, Union

from fedlearn.hardware.device_profiler import HardwareProfile

AMP_PARAM_THRESHOLD = 50_000


def _resolve_device_and_bf16(
    profile_or_device: Union[HardwareProfile, str, None],
    bf16_supported: Optional[bool] = None,
) -> tuple[str, bool, Optional[str]]:
    scratch: Optional[str] = None
    if isinstance(profile_or_device, HardwareProfile):
        scratch = profile_or_device.local_scratch_dir
        dev = "cuda" if profile_or_device.has_cuda else ("mps" if profile_or_device.is_mps else "cpu")
        if bf16_supported is None and dev == "cuda":
            if profile_or_device.gpu_cc is not None:
                bf16_supported = profile_or_device.gpu_cc >= (8, 0)
    elif isinstance(profile_or_device, str):
        dev = profile_or_device.split(":", 1)[0].lower()
    else:
        dev = "cpu"

    if bf16_supported is None and dev == "cuda":
        try:
            import torch
            bf16_supported = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = False
    return dev, bool(bf16_supported), scratch


@dataclass(frozen=True)
class PrecisionPolicy:
    """Precision and compilation policy keeping DP boundaries in strict FP32."""

    device: str = "cpu"
    matmul_precision: str = "highest"
    amp_enabled: bool = False
    amp_dtype: str = "float32"
    use_grad_scaler: bool = False
    dp_boundary_dtype: str = "float32"
    compile_allowed: bool = False
    local_scratch_dir: Optional[str] = None

    def apply(self) -> "PrecisionPolicy":
        """Apply global float32 matmul precision setting when torch is available."""
        if self.device in ("cuda", "mps"):
            try:
                import torch
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision(self.matmul_precision)
            except Exception:
                pass
        return self

    def autocast(self) -> ContextManager[Any]:
        return autocast_context(self)

    def grad_scaler(self) -> Any:
        return make_grad_scaler(self)

    def compile(self, model: Any) -> Any:
        return maybe_compile(model, self, local_scratch=self.local_scratch_dir,
                             static_shapes=self.compile_allowed)


def build_precision_policy(
    profile_or_device: Union[HardwareProfile, str, None] = None,
    *,
    trainable_params: int = 0,
    strict_determinism: bool = False,
    static_shapes: bool = False,
    bf16_supported: Optional[bool] = None,
) -> PrecisionPolicy:
    """Construct PrecisionPolicy: TF32 + bf16/fp16 autocast for large models, FP32 otherwise."""
    dev, has_bf16, scratch = _resolve_device_and_bf16(profile_or_device, bf16_supported)
    amp_enabled = bool(
        dev == "cuda"
        and trainable_params >= AMP_PARAM_THRESHOLD
        and not strict_determinism
    )
    if amp_enabled:
        amp_dtype = "bfloat16" if has_bf16 else "float16"
        use_grad_scaler = amp_dtype == "float16"
    else:
        amp_dtype = "float32"
        use_grad_scaler = False

    matmul_precision = "high" if (dev == "cuda" and not strict_determinism) else "highest"
    compile_allowed = bool(dev == "cuda" and static_shapes and not strict_determinism)
    return PrecisionPolicy(
        device=dev,
        matmul_precision=matmul_precision,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        use_grad_scaler=use_grad_scaler,
        dp_boundary_dtype="float32",
        compile_allowed=compile_allowed,
        local_scratch_dir=scratch,
    )


def autocast_context(
    policy_or_device: Union[PrecisionPolicy, HardwareProfile, str, None] = None,
    *,
    trainable_params: int = 0,
    strict_determinism: bool = False,
) -> ContextManager[Any]:
    """Return a torch.amp.autocast context when enabled, else a no-op nullcontext."""
    policy = (
        policy_or_device
        if isinstance(policy_or_device, PrecisionPolicy)
        else build_precision_policy(
            policy_or_device,
            trainable_params=trainable_params,
            strict_determinism=strict_determinism,
        )
    )
    if not policy.amp_enabled:
        return nullcontext()
    import torch

    dtype = torch.bfloat16 if policy.amp_dtype == "bfloat16" else torch.float16
    return torch.amp.autocast(device_type=policy.device, dtype=dtype)


def make_grad_scaler(
    policy_or_device: Union[PrecisionPolicy, HardwareProfile, str, None] = None,
    *,
    trainable_params: int = 0,
    strict_determinism: bool = False,
) -> Any:
    """Return a GradScaler enabled only for float16 CUDA AMP (disabled for bf16/CPU/MPS)."""
    policy = (
        policy_or_device
        if isinstance(policy_or_device, PrecisionPolicy)
        else build_precision_policy(
            policy_or_device,
            trainable_params=trainable_params,
            strict_determinism=strict_determinism,
        )
    )
    import torch

    try:
        return torch.amp.GradScaler(policy.device, enabled=policy.use_grad_scaler)
    except TypeError:
        return torch.amp.GradScaler(enabled=policy.use_grad_scaler)


def assert_dp_fp32(tensors: Any, *, name: str = "dp_tensor") -> None:
    """Enforce strict float32 precision at DP clipping, trimmed-mean, and noise boundaries."""
    import torch

    if isinstance(tensors, torch.Tensor):
        if tensors.dtype != torch.float32:
            raise ValueError(f"{name} must be torch.float32 at DP boundary, got {tensors.dtype}")
        return
    if isinstance(tensors, Mapping):
        for key, value in tensors.items():
            assert_dp_fp32(value, name=f"{name}[{key!r}]")
        return
    if isinstance(tensors, Iterable) and not isinstance(tensors, (str, bytes)):
        for idx, value in enumerate(tensors):
            assert_dp_fp32(value, name=f"{name}[{idx}]")
        return
    raise TypeError(f"{name} must be a torch.Tensor or tensor collection, got {type(tensors).__name__}")


def maybe_compile(
    model: Any,
    policy_or_device: Union[PrecisionPolicy, HardwareProfile, str, None] = None,
    *,
    local_scratch: Optional[str] = None,
    static_shapes: bool = False,
    strict_determinism: bool = False,
) -> Any:
    """Conditionally apply torch.compile with isolated local scratch and combo-kernels disabled."""
    if isinstance(policy_or_device, PrecisionPolicy):
        allowed = policy_or_device.compile_allowed and not strict_determinism
        scratch = local_scratch or policy_or_device.local_scratch_dir
    else:
        policy = build_precision_policy(
            policy_or_device,
            strict_determinism=strict_determinism,
            static_shapes=static_shapes,
        )
        allowed = policy.compile_allowed
        scratch = local_scratch or policy.local_scratch_dir

    if not allowed:
        return model

    try:
        import torch
    except ImportError:
        return model
    if not hasattr(torch, "compile"):
        return model

    base = Path(scratch or os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir())
    inductor_dir = base / "torchinductor"
    triton_dir = base / "triton"
    try:
        inductor_dir.mkdir(parents=True, exist_ok=True)
        triton_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
        os.environ.setdefault("TRITON_CACHE_DIR", str(triton_dir))
    except OSError:
        pass
    os.environ.setdefault("TORCHINDUCTOR_COMBO_KERNELS", "0")

    try:
        return torch.compile(model, dynamic=False)
    except Exception:
        return model
