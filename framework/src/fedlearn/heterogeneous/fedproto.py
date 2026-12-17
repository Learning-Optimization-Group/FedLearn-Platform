"""Unified prototype-based model-heterogeneous FL: FedProto, FedTGP, ProtoNorm, and FedGH."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

_VALID_MODES = ("fedproto", "fedtgp", "protonorm")
_EPS = 1e-12


@dataclass
class PrototypePacket:
    """Client upload containing per-class feature prototypes and sample counts."""

    client_id: str
    prototypes: Dict[int, torch.Tensor]
    class_counts: Dict[int, int]


class TrainableGlobalPrototypes(nn.Module):
    """Two-layer server MLP mapping class IDs to global prototypes (FedTGP)."""

    def __init__(self, num_classes: int, feature_dim: int) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(num_classes, feature_dim)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim), nn.ReLU(), nn.Linear(feature_dim, feature_dim)
        )

    def forward(self, class_ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.embeddings(class_ids))


def _check_num(val, name: str, *, is_int: bool = False, allow_zero: bool = False) -> float:
    bad_int = is_int and not isinstance(val, int)
    if isinstance(val, bool) or bad_int or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a valid {'int' if is_int else 'number'}, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or (fval < 0.0 if allow_zero else fval <= 0.0):
        raise ValueError(f"{name} out of valid range: {val!r}")
    return int(val) if is_int else fval


def _resolve_mod(model: nn.Module, target: Union[str, nn.Module], name: str) -> nn.Module:
    if not isinstance(target, str):
        return target
    try:
        return model.get_submodule(target)
    except AttributeError as exc:
        raise ValueError(f"Unknown {name} submodule {target!r}") from exc


def _move_inputs(inputs, device: str):
    if isinstance(inputs, Mapping):
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    return inputs.to(device)


class PrototypeStrategy:
    """Server prototype aggregator supporting FedProto, FedTGP, ProtoNorm, and FedGH."""

    def __init__(
        self,
        num_classes: int,
        feature_dim: int,
        mode: str = "protonorm",
        margin_threshold: float = 100.0,
        align_steps: int = 50,
        align_lr: float = 0.05,
        align_momentum: float = 0.9,
        shared_header: Optional[nn.Module] = None,
        header_lr: float = 0.01,
    ) -> None:
        self.num_classes = int(_check_num(num_classes, "num_classes", is_int=True))
        self.feature_dim = int(_check_num(feature_dim, "feature_dim", is_int=True))
        norm_mode = str(mode).lower()
        if norm_mode not in _VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {_VALID_MODES}")
        self.mode = norm_mode
        self.margin_threshold = float(
            _check_num(margin_threshold, "margin_threshold", allow_zero=True)
        )
        self.align_steps = int(_check_num(align_steps, "align_steps", is_int=True, allow_zero=True))
        self.align_lr = float(_check_num(align_lr, "align_lr", allow_zero=True))
        self.align_momentum = float(_check_num(align_momentum, "align_momentum", allow_zero=True))
        self.header_lr = float(_check_num(header_lr, "header_lr"))
        self.shared_header = shared_header
        self.tgp_model = (
            TrainableGlobalPrototypes(self.num_classes, self.feature_dim)
            if self.mode == "fedtgp" else None
        )
        self._tgp_opt: Optional[torch.optim.SGD] = None
        self._header_opt: Optional[torch.optim.SGD] = None
        self._global_protos: Dict[int, torch.Tensor] = {}

    @property
    def global_protos(self) -> Dict[int, torch.Tensor]:
        return {c: p.detach().clone() for c, p in self._global_protos.items()}

    def _collect_uploads(
        self, packets: Sequence[PrototypePacket]
    ) -> Tuple[torch.device, Dict[int, List[Tuple[torch.Tensor, int]]], torch.Tensor, torch.Tensor]:
        if not packets:
            raise ValueError("Cannot aggregate an empty list of PrototypePackets.")
        device: Optional[torch.device] = None
        per_class: Dict[int, List[Tuple[torch.Tensor, int]]] = {}
        flat_protos, flat_labels = [], []
        for pkt in packets:
            for raw_cls, raw_proto in pkt.prototypes.items():
                cls = int(raw_cls)
                if cls < 0 or cls >= self.num_classes:
                    raise ValueError(f"Class id {cls} out of range [0, {self.num_classes})")
                count = int(pkt.class_counts.get(raw_cls, pkt.class_counts.get(cls, 0)))
                if count <= 0:
                    continue
                if not isinstance(raw_proto, torch.Tensor):
                    raise ValueError(f"Prototype for class {cls} must be a torch.Tensor.")
                proto = (
                    raw_proto.squeeze(0)
                    if raw_proto.ndim == 2 and raw_proto.shape[0] == 1
                    else raw_proto
                )
                bad = proto.ndim != 1 or proto.shape[0] != self.feature_dim
                if bad or not torch.isfinite(proto).all():
                    raise ValueError(f"Invalid prototype from {pkt.client_id!r} for class {cls}")
                device = device or proto.device
                vec = proto.detach().to(device=device, dtype=torch.float32)
                per_class.setdefault(cls, []).append((vec, count))
                flat_protos.append(vec)
                flat_labels.append(cls)
        if device is None or not flat_protos:
            raise ValueError("No valid prototype entries with positive class counts.")
        labels_t = torch.tensor(flat_labels, device=device, dtype=torch.long)
        return device, per_class, torch.stack(flat_protos, 0), labels_t

    def _convex_class_means(
        self,
        per_class: Dict[int, List[Tuple[torch.Tensor, int]]],
        device: torch.device,
        *,
        unit_norm: bool = False,
    ) -> Dict[int, torch.Tensor]:
        means: Dict[int, torch.Tensor] = {}
        for cls, entries in per_class.items():
            protos = torch.stack([p for p, _ in entries], dim=0)
            if unit_norm:
                protos = F.normalize(protos, dim=-1, eps=_EPS)
            if device.type == "mps":
                counts = torch.tensor([c for _, c in entries], device="cpu", dtype=torch.float64)
                weights = counts / counts.sum()
                mean = (
                    (weights.unsqueeze(-1) * protos.detach().cpu().to(torch.float64))
                    .sum(dim=0)
                    .to(device=device, dtype=torch.float32)
                )
            else:
                counts = torch.tensor([c for _, c in entries], device=device, dtype=torch.float64)
                weights = counts / counts.sum()
                mean = (weights.unsqueeze(-1) * protos.to(torch.float64)).sum(dim=0).to(torch.float32)
            if unit_norm:
                if mean.norm().item() <= _EPS:
                    mean = torch.zeros_like(mean)
                    mean[cls % self.feature_dim] = 1.0
                else:
                    mean = F.normalize(mean.unsqueeze(0), dim=-1, eps=_EPS).squeeze(0)
            means[cls] = mean
        return means

    def _run_fedtgp(
        self,
        active_means: Dict[int, torch.Tensor],
        protos: torch.Tensor,
        labels: torch.Tensor,
        device: torch.device,
    ) -> Dict[int, torch.Tensor]:
        assert self.tgp_model is not None
        if next(self.tgp_model.parameters()).device != device or self._tgp_opt is None:
            self.tgp_model = self.tgp_model.to(device)
            self._tgp_opt = torch.optim.SGD(
                self.tgp_model.parameters(), lr=self.align_lr, momentum=self.align_momentum
            )
        active = sorted(active_means)
        delta = 0.0
        if len(active) >= 2:
            centers = torch.stack([active_means[c] for c in active], dim=0)
            cdist = torch.cdist(centers, centers, p=2).fill_diagonal_(float("inf"))
            delta = min(float(cdist.min(dim=1).values.max().item()), self.margin_threshold)
        all_ids = torch.arange(self.num_classes, device=device, dtype=torch.long)
        one_hot_y = F.one_hot(labels, num_classes=self.num_classes).to(protos.dtype)
        self.tgp_model.train()
        for _ in range(self.align_steps):
            self._tgp_opt.zero_grad()
            diff = protos.unsqueeze(1) - self.tgp_model(all_ids).unsqueeze(0)
            dist = torch.sqrt((diff * diff).sum(dim=-1) + _EPS)
            F.cross_entropy(-(dist + one_hot_y * delta), labels).backward()
            self._tgp_opt.step()
        self.tgp_model.eval()
        with torch.no_grad():
            bank = self.tgp_model(all_ids).detach()
        return {c: bank[c].clone() for c in active}

    def _run_protonorm(
        self, active_unit: Dict[int, torch.Tensor], device: torch.device
    ) -> Dict[int, torch.Tensor]:
        merged = {
            c: p.to(device=device, dtype=torch.float32) for c, p in self._global_protos.items()
        }
        merged.update(active_unit)
        classes = sorted(merged)
        u = F.normalize(torch.stack([merged[c] for c in classes], dim=0), dim=-1, eps=_EPS)
        k = len(classes)
        if k >= 2 and self.align_steps > 0:
            if torch.cdist(u, u, p=2).pow(2).fill_diagonal_(1.0).min().item() < 1e-10:
                for i in range(k):
                    u[i, i % self.feature_dim] += 1e-4 * (i + 1)
                u = F.normalize(u, dim=-1, eps=_EPS)
            vel = torch.zeros_like(u)
            for _ in range(self.align_steps):
                diff = u.unsqueeze(1) - u.unsqueeze(0)
                w = ((diff * diff).sum(dim=-1) + 1e-4).pow(-1.5).fill_diagonal_(0.0)
                force = (diff * w.unsqueeze(-1)).sum(dim=1) / float(k - 1)
                grad = force - (force * u).sum(dim=-1, keepdim=True) * u
                gn = grad.norm(dim=-1, keepdim=True).clamp(min=_EPS)
                vel = self.align_momentum * vel + grad * (gn.clamp(max=5.0) / gn)
                u = F.normalize(u + self.align_lr * vel, dim=-1, eps=_EPS)
        return {c: u[i].detach().clone() for i, c in enumerate(classes)}

    def _train_shared_header(
        self, protos: torch.Tensor, labels: torch.Tensor, device: torch.device
    ) -> OrderedDict[str, torch.Tensor]:
        assert self.shared_header is not None
        params = [p for p in self.shared_header.parameters() if p.requires_grad]
        if not params:
            raise ValueError("shared_header has no trainable parameters.")
        if params[0].device != device or self._header_opt is None:
            self.shared_header = self.shared_header.to(device)
            params = [p for p in self.shared_header.parameters() if p.requires_grad]
            self._header_opt = torch.optim.SGD(params, lr=self.header_lr)
        self.shared_header.train()
        for _ in range(max(1, self.align_steps)):
            self._header_opt.zero_grad()
            F.cross_entropy(self.shared_header(protos), labels).backward()
            self._header_opt.step()
        self.shared_header.eval()
        sd = self.shared_header.state_dict()
        return OrderedDict((k, v.detach().clone()) for k, v in sd.items())

    def aggregate(
        self, packets: Sequence[PrototypePacket]
    ) -> Union[
        Dict[int, torch.Tensor],
        Tuple[Dict[int, torch.Tensor], OrderedDict[str, torch.Tensor]],
    ]:
        """Aggregate client prototype packets and optionally train the shared FedGH header."""
        device, per_class, flat_protos, flat_labels = self._collect_uploads(packets)
        if self.mode == "fedproto":
            updated = self._convex_class_means(per_class, device)
        elif self.mode == "fedtgp":
            means = self._convex_class_means(per_class, device)
            updated = self._run_fedtgp(means, flat_protos, flat_labels, device)
        else:
            unit = self._convex_class_means(per_class, device, unit_norm=True)
            updated = self._run_protonorm(unit, device)
        for cls, proto in updated.items():
            self._global_protos[cls] = proto.detach().clone()
        if self.shared_header is not None:
            return self.global_protos, self._train_shared_header(flat_protos, flat_labels, device)
        return self.global_protos


class PrototypeClient:
    """Heterogeneous-architecture client extracting intermediate features via a forward hook."""

    def __init__(
        self,
        model: nn.Module,
        feature_layer: Union[str, nn.Module],
        train_loader,
        proto_lam: float = 1.0,
        proto_scale: float = 1.0,
        head_module: Optional[Union[str, nn.Module]] = None,
        device: str = "cpu",
        client_id: str = "client",
    ) -> None:
        self.model = model.to(device)
        self.feature_layer = _resolve_mod(self.model, feature_layer, "feature_layer")
        self.train_loader = train_loader
        self.proto_lam = float(_check_num(proto_lam, "proto_lam", allow_zero=True))
        self.proto_scale = float(_check_num(proto_scale, "proto_scale"))
        if head_module is None:
            self.head_module: Optional[nn.Module] = None
        elif isinstance(head_module, str):
            self.head_module = _resolve_mod(self.model, head_module, "head_module")
        else:
            self.head_module = head_module.to(device)
        self._external_head = self.head_module is not None and not any(
            m is self.head_module for m in self.model.modules()
        )
        self.device = device
        self.client_id = client_id

    def _forward_with_features(self, inputs) -> Tuple[torch.Tensor, torch.Tensor]:
        captured: List[torch.Tensor] = []

        def _hook(_mod: nn.Module, _in, output) -> None:
            feat = output[0] if isinstance(output, tuple) else output
            captured.append(torch.flatten(feat, 1) if feat.ndim > 2 else feat)

        handle = self.feature_layer.register_forward_hook(_hook)
        try:
            out = self.model(inputs)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("feature_layer hook did not capture any activations.")
        features = captured[-1]
        logits = self.head_module(features) if self._external_head else out
        return logits, features

    def fit(
        self,
        global_protos: Optional[Dict[int, torch.Tensor]] = None,
        header_state_dict: Optional[Mapping[str, torch.Tensor]] = None,
        epochs: int = 1,
        lr: float = 0.01,
    ) -> PrototypePacket:
        """Train locally with CE + prototype MSE regularization and extract class prototypes."""
        _check_num(epochs, "epochs", is_int=True, allow_zero=True)
        _check_num(lr, "lr")
        if header_state_dict is not None:
            if self.head_module is None:
                raise ValueError("header_state_dict provided, but head_module is None.")
            self.head_module.load_state_dict(header_state_dict)

        mods = [self.model] + ([self.head_module] if self._external_head else [])
        params = [p for m in mods for p in m.parameters()]
        opt = torch.optim.SGD(params, lr=lr)
        prev_states = [m.training for m in mods]
        try:
            for m in mods:
                m.train()
            for _ in range(epochs):
                for batch in self.train_loader:
                    inputs = _move_inputs(batch[0], self.device)
                    targets = batch[1].to(device=self.device, dtype=torch.long)
                    opt.zero_grad()
                    logits, features = self._forward_with_features(inputs)
                    loss = F.cross_entropy(logits, targets)
                    if global_protos and self.proto_lam > 0.0:
                        mask = torch.tensor(
                            [int(y) in global_protos for y in targets.tolist()],
                            device=self.device, dtype=torch.bool,
                        )
                        if mask.any():
                            p_t = torch.stack(
                                [global_protos[int(y)] for y in targets[mask].tolist()], 0
                            ).to(device=self.device, dtype=features.dtype)
                            reg = F.mse_loss(features[mask], self.proto_scale * p_t)
                            loss = loss + self.proto_lam * reg
                    loss.backward()
                    opt.step()

            for m in mods:
                m.eval()
            sums: Dict[int, torch.Tensor] = {}
            counts: Dict[int, int] = {}
            with torch.no_grad():
                for batch in self.train_loader:
                    inputs = _move_inputs(batch[0], self.device)
                    targets = batch[1].to(device=self.device, dtype=torch.long)
                    _, features = self._forward_with_features(inputs)
                    for c_val in targets.unique().tolist():
                        c = int(c_val)
                        c_feats = features[targets == c_val]
                        bsum = c_feats.sum(dim=0).detach()
                        sums[c] = bsum if c not in sums else sums[c] + bsum
                        counts[c] = counts.get(c, 0) + int(c_feats.shape[0])
            if not counts:
                raise ValueError("train_loader yielded no samples for prototype extraction.")
            return PrototypePacket(
                client_id=self.client_id,
                prototypes={c: (sums[c] / counts[c]).detach() for c in sorted(counts)},
                class_counts={c: counts[c] for c in sorted(counts)},
            )
        finally:
            for m, was_train in zip(mods, prev_states):
                m.train(was_train)
