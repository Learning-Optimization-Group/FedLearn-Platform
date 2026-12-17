"""Local differential privacy: each honest client privatises its own update before upload.

The client clips its update (delta from the global) jointly to L2 norm C and adds Gaussian noise
of per-coordinate std ``z * 2C``: replacing the client's data can move its clipped update by at
most 2C, so this is the Gaussian mechanism at sensitivity 2C. ``z`` comes from the RDP accountant
for the target (epsilon, delta) over the rounds the client can participate in.
"""
import math
from collections import OrderedDict
from typing import Optional

import torch

from fedlearn.hardware.precision import assert_dp_fp32
from fedlearn.privacy.dp_mechanism import dp_fp32_matmul_scope, sample_gaussian_noise
from fedlearn.server.robust_aggregation import clip_l2_norm


def privatize(
    delta: "OrderedDict[str, torch.Tensor]",
    clip_norm: float,
    noise_multiplier: float,
    generator: Optional[torch.Generator] = None,
    *,
    csprng: Optional[bool] = None,
    high_precision: bool = False,
) -> "OrderedDict[str, torch.Tensor]":
    if clip_norm is None or not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError(f"clip_norm must be positive and finite, got {clip_norm}")
    if noise_multiplier is None or not math.isfinite(noise_multiplier) or noise_multiplier < 0:
        raise ValueError(f"noise_multiplier must be non-negative and finite, got {noise_multiplier}")
    use_csprng = (generator is None) if csprng is None else bool(csprng)
    with dp_fp32_matmul_scope():
        clipped, _ = clip_l2_norm(
            OrderedDict((k, v.detach().float().cpu()) for k, v in delta.items()),
            clip_norm,
        )
        assert_dp_fp32(clipped, name="local_dp_clipped")
        std = float(noise_multiplier) * 2.0 * float(clip_norm)
        if generator is None and std > 0.0 and not use_csprng:
            generator = torch.Generator()
            generator.seed()
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        for k, v in clipped.items():
            if std > 0.0:
                noise = sample_gaussian_noise(
                    v.shape,
                    std,
                    generator=generator,
                    device=v.device,
                    dtype=v.dtype,
                    csprng=use_csprng,
                    high_precision=high_precision,
                )
                v = v + noise
            out[k] = v
        assert_dp_fp32(out, name="local_dp_output")
        return out
