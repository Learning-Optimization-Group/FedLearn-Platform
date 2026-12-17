"""HiSo (arXiv:2506.02370): Hessian-informed diagonal curvature sketch for zeroth-order FL.

Maintains a lightweight O(d) diagonal curvature sketch locally (from ZO gradient
scalars or 2nd-order finite differences) and scales canonical isotropic
perturbations z ~ N(0, I_d) as (s * z) where s_i ~ (h_i + damping)^(-power).
Because s_t evolves deterministically from shared public seeds and averaged
scalars, federated wire payloads stay strictly O(K * P) scalars + seeds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from fedlearn.estimators.perturbation import canonical_perturbation
from fedlearn.estimators.zeroth_order import ZerothOrderEstimator, normalize_estimator_method

__all__ = [
    "HiSoConfig",
    "DiagonalCurvatureSketch",
    "HiSoEstimator",
]


@dataclass(frozen=True)
class HiSoConfig:
    """Configuration for HiSo Hessian-informed zeroth-order curvature sketching."""

    smoothing_param: float = 0.001
    ema_beta: float = 0.9
    damping: float = 1e-4
    scale_min: float = 0.1
    scale_max: float = 10.0
    power: float = 0.5
    estimator_method: str = "central"
    sketch_mode: str = "fisher"
    normalize_scale: bool = True
    warmup_steps: int = 1

    def __post_init__(self) -> None:
        if self.smoothing_param <= 0:
            raise ValueError(f"smoothing_param must be > 0, got {self.smoothing_param}")
        if not (0.0 <= self.ema_beta < 1.0):
            raise ValueError(f"ema_beta must be in [0, 1), got {self.ema_beta}")
        if self.damping <= 0:
            raise ValueError(f"damping must be > 0, got {self.damping}")
        if not (0.0 < self.scale_min <= self.scale_max):
            raise ValueError(f"require 0 < scale_min <= scale_max, got ({self.scale_min}, {self.scale_max})")
        if self.power <= 0:
            raise ValueError(f"power must be > 0, got {self.power}")
        normalize_estimator_method(self.estimator_method)
        if self.sketch_mode not in ("fisher", "hessian_diag"):
            raise ValueError(f"sketch_mode must be 'fisher' or 'hessian_diag', got {self.sketch_mode!r}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")


class DiagonalCurvatureSketch:
    """Deterministic diagonal curvature tracker producing preconditioning scales s in R^d."""

    def __init__(self, dim: int, config: Optional[HiSoConfig] = None, device: str = "cpu") -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)
        self.config = config or HiSoConfig()
        self.device = device
        self.diag_hessian = torch.zeros(self.dim, dtype=torch.float32, device=device)
        self.step_count = 0

    def reset(self) -> None:
        self.diag_hessian.zero_()
        self.step_count = 0

    def scale_vector(self, device: Optional[Union[str, torch.device]] = None) -> torch.Tensor:
        """Return preconditioning diagonal vector s_i ~ (h_i + damping)^(-power), clamped."""
        target_dev = self.device if device is None else device
        if self.step_count < self.config.warmup_steps:
            return torch.ones(self.dim, dtype=torch.float32, device=target_dev)
        h = self.diag_hessian.to(target_dev)
        raw = (h + self.config.damping).pow(-self.config.power)
        if self.config.normalize_scale:
            rms = torch.sqrt(torch.mean(raw * raw)).clamp_min(1e-12)
            raw = raw / rms
        return torch.clamp(raw, min=self.config.scale_min, max=self.config.scale_max)

    def _apply_ema(self, instant_h: torch.Tensor) -> torch.Tensor:
        h_val = instant_h.to(dtype=torch.float32, device=self.diag_hessian.device).clamp_min(0.0)
        if self.step_count == 0:
            self.diag_hessian = h_val.clone()
        else:
            beta = self.config.ema_beta
            self.diag_hessian = beta * self.diag_hessian + (1.0 - beta) * h_val
        self.step_count += 1
        return self.diag_hessian

    def update_from_zo_scalars(
        self,
        scalars: Sequence[float],
        perturbations: Sequence[torch.Tensor],
        scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Update diagonal curvature sketch from P scalar estimates (g_p, z_p) and current scale.

        For preconditioned perturbation s * z_p, the unbiased x-space gradient
        estimator is (1/P) * sum_p g_p * (z_p / s), whose squared coordinates
        give the empirical Gauss-Newton / Fisher diagonal curvature sketch.
        """
        if not scalars or len(scalars) != len(perturbations):
            raise ValueError("scalars and perturbations must be non-empty and equal length")
        s_vec = self.scale_vector() if scale is None else scale.to(dtype=torch.float32, device=self.diag_hessian.device)
        inv_s = 1.0 / s_vec.clamp_min(1e-8)

        grad_est = torch.zeros(self.dim, dtype=torch.float32, device=self.diag_hessian.device)
        for g_val, z in zip(scalars, perturbations):
            grad_est += float(g_val) * (z.to(dtype=torch.float32, device=self.diag_hessian.device) * inv_s)
        grad_est /= float(len(scalars))
        return self._apply_ema(grad_est * grad_est)

    def update_from_second_order(
        self,
        loss_plus: float,
        loss_minus: float,
        loss_base: float,
        perturbation: torch.Tensor,
        mu: float,
        scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Update diagonal curvature using 2nd-order finite-difference directional curvature."""
        if mu <= 0:
            raise ValueError(f"mu must be > 0, got {mu}")
        s_vec = self.scale_vector() if scale is None else scale.to(dtype=torch.float32, device=self.diag_hessian.device)
        z = perturbation.to(dtype=torch.float32, device=self.diag_hessian.device)
        curv_dir = abs(float(loss_plus) + float(loss_minus) - 2.0 * float(loss_base)) / (float(mu) ** 2)
        instant_h = curv_dir * (z * z) / (s_vec * s_vec).clamp_min(1e-12)
        return self._apply_ema(instant_h)

    def state_dict(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "step_count": self.step_count,
            "diag_hessian": self.diag_hessian.detach().cpu().clone(),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if int(state["dim"]) != self.dim:
            raise ValueError(f"sketch dim mismatch: expected {self.dim}, got {state['dim']}")
        self.step_count = int(state["step_count"])
        self.diag_hessian = state["diag_hessian"].to(dtype=torch.float32, device=self.device).clone()  # type: ignore[union-attr]


class HiSoEstimator(ZerothOrderEstimator):
    """Zeroth-order estimator augmented with HiSo diagonal curvature preconditioning."""

    def __init__(
        self,
        num_params: int,
        config: Optional[HiSoConfig] = None,
        device: str = "cpu",
    ) -> None:
        cfg = config or HiSoConfig()
        super().__init__(
            smoothing_param=cfg.smoothing_param,
            device=device,
            method=cfg.estimator_method,
        )
        self.config = cfg
        self.sketch = DiagonalCurvatureSketch(dim=num_params, config=cfg, device=device)

    def current_scale(self) -> torch.Tensor:
        return self.sketch.scale_vector(device=self.device)

    def generate_scaled_perturbation(
        self,
        seed: int,
        num_params: int,
        scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(isotropic_z, scaled_perturbation = scale * z)``."""
        z = canonical_perturbation(seed, num_params).to(self.device)
        s = self.current_scale() if scale is None else scale.to(dtype=torch.float32, device=self.device)
        return z, z * s

    def compute_gradient_scalar(
        self,
        model: nn.Module,
        flat_params: torch.Tensor,
        perturbation: torch.Tensor,
        inputs: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
        base_loss: Optional[float] = None,
        method: Optional[str] = None,
        scale: Optional[torch.Tensor] = None,
    ) -> float:
        """Evaluate finite-difference scalar along ``scale * perturbation``."""
        s = self.current_scale() if scale is None else scale.to(dtype=torch.float32, device=flat_params.device)
        scaled_z = perturbation.to(dtype=torch.float32, device=flat_params.device) * s
        return super().compute_gradient_scalar(
            model=model,
            flat_params=flat_params,
            perturbation=scaled_z,
            inputs=inputs,
            targets=targets,
            base_loss=base_loss,
            method=method,
        )

    def estimate_step(
        self,
        model: nn.Module,
        flat_params: torch.Tensor,
        seeds: Sequence[int],
        inputs: Union[torch.Tensor, Dict[str, torch.Tensor]],
        targets: torch.Tensor,
        *,
        update_sketch: bool = True,
    ) -> Tuple[List[float], torch.Tensor, torch.Tensor]:
        """Run one P-perturbation HiSo step; returns ``(scalars, preconditioned_direction, scale)``."""
        scale = self.current_scale()
        resolved = normalize_estimator_method(self.method)
        base_loss: Optional[float] = None
        if resolved == "forward" or self.config.sketch_mode == "hessian_diag":
            base_loss = self.compute_base_loss(model, flat_params, inputs, targets)

        scalars: List[float] = []
        raw_zs: List[torch.Tensor] = []
        delta = torch.zeros_like(flat_params)

        buf = self._get_perturbed_buffer(flat_params)
        model.eval()
        with torch.no_grad():
            for seed in seeds:
                z, scaled_z = self.generate_scaled_perturbation(seed, flat_params.numel(), scale=scale)
                raw_zs.append(z)
                if self.config.sketch_mode == "hessian_diag":
                    torch.add(flat_params, scaled_z, alpha=self.mu, out=buf)
                    self._set_flat_params(model, buf)
                    lp = self._evaluate_loss(model, inputs, targets).item()
                    torch.add(flat_params, scaled_z, alpha=-self.mu, out=buf)
                    self._set_flat_params(model, buf)
                    lm = self._evaluate_loss(model, inputs, targets).item()
                    g = (lp - lm) / (2.0 * self.mu) if resolved == "central" else (lp - float(base_loss)) / self.mu
                    if update_sketch:
                        self.sketch.update_from_second_order(lp, lm, float(base_loss), z, self.mu, scale=scale)
                else:
                    g = super().compute_gradient_scalar(
                        model=model,
                        flat_params=flat_params,
                        perturbation=scaled_z,
                        inputs=inputs,
                        targets=targets,
                        base_loss=base_loss,
                        method=resolved,
                    )
                scalars.append(g)
                delta += g * scaled_z

        delta /= float(max(len(seeds), 1))
        if update_sketch and self.config.sketch_mode == "fisher":
            self.sketch.update_from_zo_scalars(scalars, raw_zs, scale=scale)
        return scalars, delta, scale
