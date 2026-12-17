"""Federated Test-Time Adaptation: TTAClientAdapter & FedCTTAStrategy (arXiv:2505.13643)."""
from __future__ import annotations

from collections import OrderedDict
import copy
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fedlearn.personalization.ditto import PersonalizedStrategy, _clone_state
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator

_TTA_MODES = frozenset({"bn", "tent", "fedthe"})


def _resolve_head_module(model: nn.Module, head_attr: Optional[str]) -> Optional[nn.Module]:
    if head_attr is not None:
        return getattr(model, head_attr)
    for name in ("head", "fc", "classifier"):
        mod = getattr(model, name, None)
        if isinstance(mod, nn.Module):
            return mod
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return linears[-1] if linears else None


class TTAClientAdapter:
    """Test-time adaptation adapter supporting ``bn``, ``tent``, and ``fedthe`` + T3A hook."""

    def __init__(
        self,
        model: nn.Module,
        mode: str = "tent",
        lr: float = 1e-3,
        bn_momentum: float = 0.1,
        ema_alpha: float = 0.9,
        fa_weight: float = 0.1,
        t3a_filter_k: Optional[int] = None,
        global_head: Optional[nn.Module] = None,
        head_attr: Optional[str] = None,
    ):
        if mode not in _TTA_MODES:
            raise ValueError(f"TTAClientAdapter mode must be in {sorted(_TTA_MODES)}, got {mode!r}")
        self.model = model
        self.mode = mode
        self.lr = float(lr)
        self.bn_momentum = float(bn_momentum)
        self.ema_alpha = float(ema_alpha)
        self.fa_weight = float(fa_weight)
        self.t3a_filter_k = t3a_filter_k
        self._last_features: Optional[torch.Tensor] = None
        self._ema_feature: Optional[torch.Tensor] = None
        self._t3a_supports: Dict[int, list[Tuple[float, torch.Tensor]]] = {}

        self._head_module = _resolve_head_module(self.model, head_attr)
        self._hook_handle = (
            self._head_module.register_forward_pre_hook(self._capture_features)
            if self._head_module is not None
            else None
        )

        self.global_head = global_head
        self.e_logit: Optional[nn.Parameter] = None
        if mode == "fedthe":
            if self.global_head is None:
                if self._head_module is None:
                    raise ValueError(
                        "TTAClientAdapter(mode='fedthe') requires an explicit global_head or resolved head module; "
                        "full-model fallback copy is disabled"
                    )
                self.global_head = copy.deepcopy(self._head_module)
            for p in self.global_head.parameters():
                p.requires_grad_(False)
            self.global_head.eval()
            dev = next((p.device for p in self.model.parameters()), torch.device("cpu"))
            self.e_logit = nn.Parameter(torch.tensor(0.0, device=dev))

        self._optimizer = self._build_optimizer()

    def _capture_features(self, _module, inputs) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            self._last_features = inputs[0]

    def close(self) -> None:
        """Detach registered forward pre-hook from the adapted model."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    @property
    def e(self) -> float:
        return 0.0 if self.e_logit is None else float(torch.sigmoid(self.e_logit).item())

    def _configure_bn_train(self) -> list[nn.Parameter]:
        norm_params: list[nn.Parameter] = []
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        for mod in self.model.modules():
            if isinstance(mod, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.GroupNorm)):
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.train()
                    mod.momentum = self.bn_momentum
                for p in mod.parameters():
                    p.requires_grad_(True)
                    norm_params.append(p)
        return norm_params

    def _build_optimizer(self) -> Optional[torch.optim.Optimizer]:
        if self.mode == "bn":
            self._configure_bn_train()
            return None
        params = self._configure_bn_train()
        if self.mode == "fedthe" and self.e_logit is not None:
            params.append(self.e_logit)
        return torch.optim.Adam(params, lr=self.lr) if params else None

    def _fedthe_logits(
        self, x: torch.Tensor, logits_p: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        feat = self._last_features
        if self.global_head is None:
            return logits_p, feat
        if feat is not None and not isinstance(self.global_head, type(self.model)):
            try:
                logits_g = self.global_head(feat)
            except RuntimeError:
                logits_g = self.global_head(x)
        else:
            logits_g = self.global_head(x)
        w_e = torch.sigmoid(self.e_logit)
        probs = w_e * F.softmax(logits_g, dim=-1) + (1.0 - w_e) * F.softmax(logits_p, dim=-1)
        return torch.log(probs.clamp(min=1e-12)), feat

    def update_t3a_supports(self, features: torch.Tensor, logits: torch.Tensor) -> None:
        """Update per-class support prototypes with optional entropy-filtered cap."""
        z = F.normalize(features.detach(), dim=-1)
        probs = F.softmax(logits.detach(), dim=-1)
        entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)
        preds = probs.argmax(dim=-1)
        for idx in range(z.shape[0]):
            bucket = self._t3a_supports.setdefault(int(preds[idx].item()), [])
            bucket.append((float(entropy[idx].item()), z[idx].clone()))
            if self.t3a_filter_k is not None and len(bucket) > self.t3a_filter_k:
                bucket.sort(key=lambda item: item[0])
                del bucket[self.t3a_filter_k:]

    def t3a_logits(self, features: torch.Tensor, num_classes: int) -> torch.Tensor:
        """Compute prototype similarity logits from stored T3A support vectors."""
        z = F.normalize(features, dim=-1)
        protos = torch.zeros(num_classes, z.shape[-1], device=z.device, dtype=z.dtype)
        for cls, bucket in self._t3a_supports.items():
            if 0 <= cls < num_classes and bucket:
                mean_vec = torch.stack([v.to(z.device) for _, v in bucket]).mean(dim=0)
                protos[cls] = F.normalize(mean_vec, dim=-1)
        return z @ protos.T

    def adapt_step(self, x: torch.Tensor) -> torch.Tensor:
        """Run one test-time adaptation step on ``x`` and return adapted logits."""
        self._last_features = None
        if self.mode == "bn":
            self._configure_bn_train()
            with torch.no_grad():
                logits = self.model(x)
        else:
            logits_p = self.model(x)
            if self.mode == "fedthe":
                logits, feat = self._fedthe_logits(x, logits_p)
                probs = torch.exp(logits)
                loss = -(probs * logits).sum(dim=-1).mean()
                if feat is not None:
                    batch_feat = feat.mean(dim=0)
                    if self._ema_feature is not None:
                        ema_ref = self._ema_feature.to(
                            device=batch_feat.device, dtype=batch_feat.dtype
                        )
                        loss = loss + self.fa_weight * F.mse_loss(batch_feat, ema_ref)
                        self._ema_feature = (
                            self.ema_alpha * ema_ref
                            + (1.0 - self.ema_alpha) * batch_feat.detach()
                        )
                    else:
                        self._ema_feature = batch_feat.detach().clone()
            else:
                logits = logits_p
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(F.softmax(logits, dim=-1) * log_p).sum(dim=-1).mean()

            if not torch.isfinite(loss):
                raise ValueError("TTAClientAdapter encountered non-finite adaptation loss")
            if self._optimizer is not None and loss.requires_grad:
                self._optimizer.zero_grad()
                loss.backward()
                self._optimizer.step()

        if self.t3a_filter_k is not None and self._last_features is not None:
            self.update_t3a_supports(self._last_features, logits)
            logits = self.t3a_logits(self._last_features, logits.shape[-1])
        return logits.detach()

    def noise_probe_logits(self, noise_batch: torch.Tensor) -> torch.Tensor:
        """Evaluate frozen model outputs on deterministic server probe batch ``D_noise``."""
        bn_states = [
            (m, m.training)
            for m in self.model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)
        ]
        model_training = self.model.training
        self.model.eval()
        self._last_features = None
        try:
            with torch.no_grad():
                dev = next((p.device for p in self.model.parameters()), noise_batch.device)
                xb = noise_batch.to(dev)
                logits = self.model(xb)
                if self.mode == "fedthe":
                    logits, _ = self._fedthe_logits(xb, logits)
        finally:
            self.model.train(model_training)
            for mod, st in bn_states:
                mod.train(st)
        return logits.detach()


class FedCTTAStrategy(PersonalizedStrategy):
    """FedCTTA server generating deterministic ``D_noise`` and negative-L2 softmax aggregation."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        noise_shape: Tuple[int, ...] = (16, 3, 32, 32),
        noise_seed: int = 42,
        temperature: float = 1.0,
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
    ):
        if temperature <= 0.0:
            raise ValueError(f"FedCTTA temperature must be positive, got {temperature}")
        super().__init__(initial_parameters, evaluate_fn, min_fit_clients, clients_per_round)
        self.temperature = float(temperature)
        self.noise_seed = int(noise_seed)
        gen = torch.Generator().manual_seed(self.noise_seed)
        self.noise_batch = torch.randn(noise_shape, generator=gen)
        self.D_noise = self.noise_batch
        self._client_models: Dict[str, OrderedDict[str, torch.Tensor]] = {}
        self._round_probes: Dict[str, torch.Tensor] = {}

    def record_client_probe(self, client_id: str, probe_logits: torch.Tensor) -> None:
        self._round_probes[client_id] = probe_logits.detach().cpu().clone()

    def get_client_parameters(
        self, client_id: str
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        state = self._client_models.get(client_id, self._global)
        return None if state is None else _clone_state(state)

    def aggregate_with_probes(
        self,
        server_round: int,
        results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
        client_probes: Dict[str, torch.Tensor] | Sequence[torch.Tensor],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        return self.aggregate_fit(server_round, results, client_probes=client_probes)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
        client_probes: Optional[Dict[str, torch.Tensor] | Sequence[torch.Tensor]] = None,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        if not results:
            return None
        valid = [
            (
                cid if cid is not None else f"client_{idx}",
                p,
                min(int(n), FedAvgAggregator.MAX_SAMPLES),
            )
            for idx, (cid, p, n) in enumerate(normalize_updates(results))
            if n > 0
        ]
        if not valid:
            raise ValueError("No valid client updates with positive sample counts.")

        probes = client_probes if client_probes is not None else self._round_probes
        raw_probes = (
            [probes[cid] for cid, _p, _n in valid if cid in probes]
            if isinstance(probes, dict)
            else list(probes) if probes is not None else []
        )
        if len(raw_probes) == len(valid):
            for idx, probe in enumerate(raw_probes):
                if not torch.isfinite(probe).all():
                    raise ValueError(f"Non-finite probe logits recorded for client index {idx}")
            mus = torch.stack([
                t.detach().float().cpu().mean(dim=0)
                if t.ndim >= 2
                else t.detach().float().cpu().reshape(-1)
                for t in raw_probes
            ])
            weights = torch.softmax(-torch.cdist(mus, mus, p=2) / self.temperature, dim=-1)
            all_keys = list(self.initial_parameters.keys())
            for i, (cid_i, params_i, _n_i) in enumerate(valid):
                self._client_models[cid_i] = self._weighted_state(
                    valid, weights[i], all_keys, params_i
                )

        self._round_probes.clear()
        copied = [(cid, OrderedDict(pm), n) for cid, pm, n in valid]
        self._global = self.aggregator.aggregate(copied)
        return _clone_state(self._global)
