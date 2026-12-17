"""HiSo federated strategy (arXiv:2506.02370): Hessian-informed DeComFL server.

Maintains a shared deterministic diagonal curvature sketch s_r from public
round seeds and aggregated gradient scalars, scaling random perturbations as
(s_r * z) while keeping per-round communication strictly O(K * P) scalars.
"""
from __future__ import annotations

from collections import OrderedDict
import logging
from typing import Callable, Dict, List, Optional

import torch

from fedlearn.estimators.hiso import DiagonalCurvatureSketch, HiSoConfig
from fedlearn.server.decomfl_strategy import DeComFL

log = logging.getLogger(__name__)

__all__ = ["HiSoStrategy"]


class HiSoStrategy(DeComFL):
    """Hessian-informed Zeroth-Order (HiSo) aggregation strategy extending DeComFL."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        num_local_steps: int = 1,
        num_perturbations: int = 10,
        learning_rate: float = 0.001,
        smoothing_param: float = 0.001,
        seed: int = 42,
        allow_unstable_lr: bool = False,
        hiso_config: Optional[HiSoConfig] = None,
        **decomfl_kwargs,
    ) -> None:
        cfg = hiso_config or HiSoConfig(smoothing_param=smoothing_param)
        decomfl_kwargs.setdefault("grad_estimate_method", cfg.estimator_method)
        super().__init__(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=min_fit_clients,
            clients_per_round=clients_per_round,
            num_local_steps=num_local_steps,
            num_perturbations=num_perturbations,
            learning_rate=learning_rate,
            smoothing_param=cfg.smoothing_param,
            seed=seed,
            allow_unstable_lr=allow_unstable_lr,
            **decomfl_kwargs,
        )
        self.hiso_config = cfg
        self.curvature_sketch = DiagonalCurvatureSketch(
            dim=len(self.global_params_flat),
            config=cfg,
            device=self.device,
        )
        self.last_scale_stats: Dict[str, float] = {}

    def current_scale_vector(self) -> torch.Tensor:
        """Current diagonal preconditioner s_r in R^d."""
        return self.curvature_sketch.scale_vector(device=self.device)

    def client_hiso_config(self) -> Dict[str, str]:
        """Config dictionary entries synchronizing clients with server HiSo parameters."""
        return {
            "grad_estimate_method": self.grad_estimate_method,
            "hiso_enabled": "1",
            "hiso_ema_beta": str(self.hiso_config.ema_beta),
            "hiso_damping": str(self.hiso_config.damping),
            "hiso_scale_min": str(self.hiso_config.scale_min),
            "hiso_scale_max": str(self.hiso_config.scale_max),
            "hiso_power": str(self.hiso_config.power),
            "hiso_warmup_steps": str(self.hiso_config.warmup_steps),
            "hiso_normalize_scale": "1" if self.hiso_config.normalize_scale else "0",
        }

    def _apply_zo_update(
        self,
        server_round: int,
        g_sums: List[List[float]],
        num_clients: int,
    ) -> OrderedDict[str, torch.Tensor]:
        """Apply preconditioned HiSo update and deterministically advance the curvature sketch."""
        x_current = self.global_params_flat.clone()
        denom = float(max(num_clients * self.P, 1))
        n_div = float(max(num_clients, 1))

        for k in range(self.K):
            scale = self.curvature_sketch.scale_vector(device=self.device)
            delta = torch.zeros_like(x_current)
            zs_k: List[torch.Tensor] = []
            avg_k: List[float] = []

            for p in range(self.P):
                z = self._generate_perturbation(self.seed_history[server_round][k][p])
                zs_k.append(z)
                avg_scalar = float(g_sums[k][p]) / n_div
                avg_k.append(avg_scalar)
                delta += float(g_sums[k][p]) * (scale * z)

            x_current = x_current - self.eta * (delta / denom)
            self.curvature_sketch.update_from_zo_scalars(avg_k, zs_k, scale=scale)

        self.global_params_flat = x_current
        final_scale = self.curvature_sketch.scale_vector(device=self.device)
        self.last_scale_stats = {
            "scale_min": float(final_scale.min().item()),
            "scale_max": float(final_scale.max().item()),
            "scale_mean": float(final_scale.mean().item()),
            "sketch_steps": float(self.curvature_sketch.step_count),
        }

        self._prune_history(server_round)
        return self._unflatten_params(x_current, self.initial_parameters)
