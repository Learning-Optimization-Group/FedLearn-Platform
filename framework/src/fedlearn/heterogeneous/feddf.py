"""Ensemble logit distillation (FedDF) and orthogonal feature distillation (FedFD)."""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_VALID_MODES = ("logit", "feature_ortho")


def _model_device(model: nn.Module) -> torch.device:
    for tensor in (*model.parameters(), *model.buffers()):
        return tensor.device
    return torch.device("cpu")


def _move_inputs(inputs: Any, device: torch.device) -> Any:
    if isinstance(inputs, Mapping):
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    return inputs.to(device)


def _default_extract_features(model: nn.Module, x: Any) -> torch.Tensor:
    if callable(getattr(model, "forward_features", None)):
        feat = model.forward_features(x)
        return torch.flatten(feat, 1) if feat.ndim > 2 else feat
    linear_mods = [m for m in model.modules() if isinstance(m, nn.Linear)]
    leaf_mods = [m for m in model.modules() if len(list(m.children())) == 0]
    if linear_mods and len(leaf_mods) > 1:
        captured: List[torch.Tensor] = []
        handles = [
            m.register_forward_hook(lambda _m, inp, _o: inp and captured.append(inp[0]))
            for m in linear_mods
        ]
        try:
            out = model(x)
        finally:
            for h in handles:
                h.remove()
        feat = captured[-1] if captured else out
    else:
        feat = model(x)
    return torch.flatten(feat, 1) if feat.ndim > 2 else feat


def _clone_sd(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())


def _as_model_list(
    models: Union[Sequence[nn.Module], Mapping[Any, nn.Module], nn.Module], name: str
) -> List[nn.Module]:
    seq = models.values() if isinstance(models, Mapping) else models
    out = [models] if isinstance(models, nn.Module) else list(seq)
    if not out:
        raise ValueError(f"{name} must not be empty.")
    return out


class FedDFStrategy:
    """Server ensemble logit (FedDF) and orthogonal feature (FedFD) distillation."""

    def __init__(
        self,
        student_models: Union[Sequence[nn.Module], Mapping[Any, nn.Module], nn.Module],
        proxy_loader: Iterable,
        mode: str = "logit",
        distill_steps: int = 20,
        lr: float = 1e-3,
        temperature: float = 1.0,
        feature_extractor_fn: Optional[Callable[[nn.Module, Any], torch.Tensor]] = None,
    ) -> None:
        norm_mode = str(mode).lower()
        if norm_mode not in _VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {_VALID_MODES}")
        bad_steps = isinstance(distill_steps, bool) or not isinstance(distill_steps, int)
        if bad_steps or distill_steps < 1:
            raise ValueError(f"distill_steps must be >= 1, got {distill_steps!r}")
        for val, cname in ((lr, "lr"), (temperature, "temperature")):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{cname} must be positive and finite, got {val!r}")

        self.student_models = student_models
        self._students = _as_model_list(student_models, "student_models")
        self.proxy_loader = proxy_loader
        self.mode = norm_mode
        self.distill_steps = distill_steps
        self.lr = float(lr)
        self.temperature = float(temperature)
        self.feature_extractor_fn = feature_extractor_fn

    def _extract_feat(self, model: nn.Module, x: Any) -> torch.Tensor:
        if self.feature_extractor_fn is not None:
            feat = self.feature_extractor_fn(model, x)
            return torch.flatten(feat, 1) if feat.ndim > 2 else feat
        return _default_extract_features(model, x)

    def _next_batch(self, it_state: List[Any]) -> Any:
        try:
            batch = next(it_state[0])
        except StopIteration:
            it_state[0] = iter(self.proxy_loader)
            try:
                batch = next(it_state[0])
            except StopIteration as exc:
                raise ValueError("proxy_loader yielded no batches.") from exc
        return batch[0] if isinstance(batch, (tuple, list)) else batch

    def distill(
        self, teacher_models: Union[Sequence[nn.Module], Mapping[Any, nn.Module], nn.Module]
    ) -> Union[
        OrderedDict[str, torch.Tensor],
        List[OrderedDict[str, torch.Tensor]],
        Dict[Any, OrderedDict[str, torch.Tensor]],
    ]:
        """Distill knowledge from active heterogeneous teachers into each student model."""
        teachers = _as_model_list(teacher_models, "teacher_models")
        t_states = [t.training for t in teachers]
        s_states = [s.training for s in self._students]
        it_state = [iter(self.proxy_loader)]
        try:
            for t in teachers:
                t.eval()
            for s in self._students:
                s.train()
            if self.mode == "logit":
                opts = [
                    torch.optim.Adam([p for p in s.parameters() if p.requires_grad], lr=self.lr)
                    for s in self._students
                ]
                for _ in range(self.distill_steps):
                    x = self._next_batch(it_state)
                    with torch.no_grad():
                        logits = [
                            t(_move_inputs(x, _model_device(t))).detach().float().cpu()
                            for t in teachers
                        ]
                        mean_logits = torch.stack(logits, dim=0).mean(dim=0)
                        t_probs = F.softmax(mean_logits / self.temperature, dim=-1)
                    for s, opt in zip(self._students, opts):
                        s_dev = _model_device(s)
                        opt.zero_grad()
                        s_lp = F.log_softmax(s(_move_inputs(x, s_dev)) / self.temperature, dim=-1)
                        kl = F.kl_div(
                            s_lp,
                            t_probs.to(device=s_dev, dtype=s_lp.dtype),
                            reduction="batchmean",
                        )
                        (kl * (self.temperature ** 2)).backward()
                        opt.step()
            else:
                projs: List[List[nn.Parameter]] = []
                opts = []
                for _ in range(self.distill_steps):
                    x = self._next_batch(it_state)
                    with torch.no_grad():
                        t_feats = [
                            self._extract_feat(t, _move_inputs(x, _model_device(t))).detach()
                            for t in teachers
                        ]
                    for idx, s in enumerate(self._students):
                        s_dev = _model_device(s)
                        h_s = self._extract_feat(s, _move_inputs(x, s_dev))
                        d_s = int(h_s.shape[-1])
                        if idx >= len(projs):
                            w_list = [
                                nn.Parameter(
                                    torch.zeros(
                                        max(d_s, int(tf.shape[-1])),
                                        max(d_s, int(tf.shape[-1])),
                                        device=s_dev,
                                        dtype=h_s.dtype,
                                    )
                                )
                                for tf in t_feats
                            ]
                            projs.append(w_list)
                            s_params = [p for p in s.parameters() if p.requires_grad]
                            opts.append(torch.optim.Adam(s_params + w_list, lr=self.lr))
                        opts[idx].zero_grad()
                        loss = sum(
                            F.mse_loss(
                                h_s @ torch.linalg.matrix_exp(w - w.T)[:d_s, : int(tf.shape[-1])],
                                tf.to(device=s_dev, dtype=h_s.dtype),
                            )
                            for tf, w in zip(t_feats, projs[idx])
                        ) / float(len(t_feats))
                        loss.backward()
                        opts[idx].step()
        finally:
            for t, w in zip(teachers, t_states):
                t.train(w)
            for s, w in zip(self._students, s_states):
                s.train(w)
        if isinstance(self.student_models, nn.Module):
            return _clone_sd(self.student_models)
        if isinstance(self.student_models, Mapping):
            return {k: _clone_sd(m) for k, m in self.student_models.items()}
        return [_clone_sd(m) for m in self._students]

    def aggregate(
        self, teacher_models: Union[Sequence[nn.Module], Mapping[Any, nn.Module], nn.Module]
    ) -> Union[
        OrderedDict[str, torch.Tensor],
        List[OrderedDict[str, torch.Tensor]],
        Dict[Any, OrderedDict[str, torch.Tensor]],
    ]:
        """Alias for :meth:`distill`."""
        return self.distill(teacher_models)
