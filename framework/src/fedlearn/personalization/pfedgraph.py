"""pFedGraph collaboration-graph personalization (Ye et al., ICML 2023)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn

from fedlearn.client.local_trainer import LocalTrainer
from fedlearn.personalization.ditto import PersonalizedStrategy, _clone_state, _move_inputs
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.strategy import FedAvgAggregator

_BN_BUFFER_SUFFIXES = (".running_mean", ".running_var", ".num_batches_tracked")


def project_simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto the unit simplex via Duchi et al. O(N log N) threshold."""
    if v.ndim != 1:
        raise ValueError(f"Expected 1D tensor for simplex projection, got shape {tuple(v.shape)}")
    if v.numel() == 0:
        raise ValueError("Cannot project an empty vector onto the simplex.")
    if not torch.isfinite(v).all():
        raise ValueError("Simplex projection input contains NaN or Inf.")
    orig_device, orig_dtype = v.device, v.dtype
    v64 = v.detach().cpu().to(torch.float64) if orig_device.type == "mps" else v.to(torch.float64)
    u, _ = torch.sort(v64, descending=True)
    cssv = torch.cumsum(u, dim=0) - 1.0
    ind = torch.arange(1, v64.numel() + 1, device=v64.device, dtype=v64.dtype)
    nz = torch.nonzero((u - cssv / ind) > 0.0, as_tuple=False)
    rho = int(nz[-1].item()) if nz.numel() > 0 else 0
    theta = cssv[rho] / float(rho + 1)
    return torch.clamp(v64 - theta, min=0.0).to(device=orig_device, dtype=orig_dtype)


class PFedGraphStrategy(PersonalizedStrategy):
    """pFedGraph server inferring per-client collaboration weights over the simplex."""

    def __init__(
        self,
        initial_parameters: OrderedDict[str, torch.Tensor],
        alpha: float = 0.8,
        evaluate_fn: Optional[Callable] = None,
        min_fit_clients: int = 1,
        clients_per_round: Optional[int] = None,
        buffer_names: Iterable[str] = (),
    ):
        if alpha <= 0.0:
            raise ValueError(f"pFedGraph alpha must be positive, got {alpha}")
        super().__init__(initial_parameters, evaluate_fn, min_fit_clients, clients_per_round)
        self.alpha = float(alpha)
        self.buffer_names = frozenset(buffer_names)
        self._vector_keys = [
            k
            for k, v in initial_parameters.items()
            if v.is_floating_point()
            and k not in self.buffer_names
            and not k.endswith(_BN_BUFFER_SUFFIXES)
        ]
        self._client_models: Dict[str, OrderedDict[str, torch.Tensor]] = {}
        self._cluster_vectors: Dict[str, torch.Tensor] = {}
        self._collaboration_weights: Dict[str, torch.Tensor] = {}

    def _flatten_params(self, state_dict: OrderedDict[str, torch.Tensor]) -> torch.Tensor:
        parts = [
            state_dict[k].detach().float().reshape(-1).cpu()
            for k in self._vector_keys
            if k in state_dict
        ]
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float32)

    def get_client_parameters(
        self, client_id: str
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        state = self._client_models.get(client_id, self._global)
        return None if state is None else _clone_state(state)

    def get_cluster_vector(self, client_id: str) -> Optional[torch.Tensor]:
        """Return unit-normalized cluster reference vector ``bar_u_i`` for ``client_id``."""
        vec = self._cluster_vectors.get(client_id)
        return None if vec is None else vec.clone()

    def aggregate_fit(
        self,
        server_round: int,
        results: list[Tuple[OrderedDict[str, torch.Tensor], int]],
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
        for cid, params, _n in valid:
            for key, tensor in params.items():
                if not torch.isfinite(tensor).all():
                    raise ValueError(
                        f"Client {cid!r} update contains non-finite values in parameter {key!r}"
                    )

        counts = torch.tensor([float(n) for _cid, _p, n in valid], dtype=torch.float32)
        p = counts / counts.sum()
        deltas = torch.stack([
            self._flatten_params(params)
            - self._flatten_params(self._client_models.get(cid, self._global))
            for cid, params, _n in valid
        ])
        norms = deltas.norm(dim=1, keepdim=True)
        unit = torch.where(norms > 1e-12, deltas / norms.clamp(min=1e-12), torch.zeros_like(deltas))
        d_mat = -(unit @ unit.T).clamp(-1.0, 1.0)
        d_mat = torch.where(d_mat < -0.9, torch.full_like(d_mat, -1.0), d_mat)

        all_keys = list(self.initial_parameters.keys())
        for i, (cid_i, params_i, _n_i) in enumerate(valid):
            w_i = project_simplex(p - d_mat[i] / (2.0 * self.alpha))
            self._collaboration_weights[cid_i] = w_i.detach().clone()
            agg_state = self._weighted_state(valid, w_i, all_keys, params_i)
            self._client_models[cid_i] = agg_state
            vec = self._flatten_params(agg_state)
            vec_norm = vec.norm()
            self._cluster_vectors[cid_i] = (vec / vec_norm) if vec_norm > 0 else vec

        copied = [(cid, OrderedDict(pm), n) for cid, pm, n in valid]
        self._global = self.aggregator.aggregate(copied)
        return _clone_state(self._global)


class PFedGraphClient(LocalTrainer):
    """pFedGraph client maximizing cosine alignment ``-lam * dot(theta, bar_u) / ||theta||_2``."""

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        device: str = "cpu",
        criterion: Optional[nn.Module] = None,
        lam: float = 0.01,
        cluster_vector: Optional[torch.Tensor] = None,
    ):
        super().__init__(model, train_loader, device=device, criterion=criterion)
        if lam < 0.0:
            raise ValueError(f"pFedGraph lam must be non-negative, got {lam}")
        self.lam = float(lam)
        self.cluster_vector = cluster_vector

    def set_cluster_vector(self, cluster_vector: Optional[torch.Tensor]) -> None:
        self.cluster_vector = cluster_vector

    def _resolve_ref_vector(self, ref) -> Optional[torch.Tensor]:
        if ref is None:
            return None
        if isinstance(ref, dict):
            parts = [
                ref[n].detach().float().reshape(-1)
                for n, _ in self.model.named_parameters()
                if n in ref
            ]
            vec = torch.cat(parts) if parts else None
        else:
            vec = ref.detach().float().reshape(-1)
        if vec is None or vec.numel() == 0:
            return None
        vec = vec.to(self.device)
        norm = vec.norm()
        return vec / norm if norm > 0 else None

    def fit(
        self,
        parameters: Optional[OrderedDict[str, torch.Tensor]],
        config: dict,
    ) -> Tuple[OrderedDict[str, torch.Tensor], int]:
        if parameters is not None:
            self.model.load_state_dict(parameters)

        lr = float(config.get("learning_rate", 0.01))
        local_epochs = int(config.get("local_epochs", 1))
        lam = float(config.get("pfedgraph_lambda", config.get("lam", self.lam)))
        if lam < 0.0:
            raise ValueError(f"pFedGraph lam must be non-negative, got {lam}")
        ref_vec = self._resolve_ref_vector(config.get("cluster_vector", self.cluster_vector))

        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        self.model.train()
        for _ in range(local_epochs):
            for inputs, targets in self.train_loader:
                if self.grpc_client is not None and self.grpc_client.should_stop_training():
                    break
                optimizer.zero_grad()
                logits = self.model(_move_inputs(inputs, self.device))
                loss = self.criterion(logits, targets.to(self.device))
                if lam > 0.0 and ref_vec is not None:
                    theta_vec = torch.cat([p.reshape(-1) for p in self.model.parameters()])
                    theta_norm = theta_vec.norm()
                    if theta_norm > 0:
                        loss = loss - lam * torch.dot(theta_vec, ref_vec) / theta_norm
                loss.backward()
                optimizer.step()

        out = OrderedDict((k, v.detach().cpu().clone()) for k, v in self.model.state_dict().items())
        return out, len(self.train_loader.dataset)
