# src/fedlearn/client/decomfl_client.py
"""
DeComFL Client implementing Algorithm 4 from the paper.
"""

import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .client import Client
from fedlearn.estimators.hiso import DiagonalCurvatureSketch, HiSoConfig
from fedlearn.estimators.zeroth_order import ZerothOrderEstimator, normalize_estimator_method
from fedlearn.security.verifiable_decomfl import (
    VerifiableScalarSubmission,
    clip_scalar_vector,
    prove_scalar_vector_range,
)

log = logging.getLogger(__name__)


class DeComFLClient(Client):
    """
    DeComFL client that computes gradient scalars using zeroth-order optimization.

    Key differences from standard FL client:
    - Uses zeroth-order gradient estimation instead of backpropagation
    - Returns gradient scalars instead of full model parameters
    - Implements model rebuilding for missed rounds
    """

    def __init__(
            self,
            model: nn.Module,
            train_loader,
            smoothing_param: float = 0.001,
            device: str = 'cpu',
            grad_estimate_method: str = 'forward',
            hiso_config: Optional[HiSoConfig] = None,
    ):
        """
        Args:
            model: PyTorch model to train
            train_loader: DataLoader for training data
            smoothing_param: mu - smoothing parameter for ZO estimation
            device: Device to run on
            grad_estimate_method: 'forward' or 'central' finite-difference estimator
            hiso_config: Optional HiSoConfig enabling diagonal curvature scaling
        """
        # Called with each round's config before any training; raises to refuse the round. A caller holding an
        # execution contract uses it to hold the server's per-round settings to the contract.
        self.round_check = None
        self.model = model.to(device)
        self.train_loader = train_loader
        self.device = device
        self.grad_estimate_method = normalize_estimator_method(grad_estimate_method)

        # Zeroth-order estimator
        self.zo_estimator = ZerothOrderEstimator(
            smoothing_param=smoothing_param,
            device=device,
            method=self.grad_estimate_method,
        )

        # Current model parameters (flattened)
        self.x_current = self.zo_estimator._get_flat_params(self.model)
        self.hiso_sketch: Optional[DiagonalCurvatureSketch] = (
            DiagonalCurvatureSketch(len(self.x_current), config=hiso_config, device=device)
            if hiso_config is not None else None
        )

        # FR-15: highest round whose averaged update has already been applied to x_current.
        self._synced_through: int = -1

        # For heartbeat integration
        self.grpc_client = None

        log.info(
            "DeComFLClient initialised with %d parameters (estimator=%s)",
            self.zo_estimator.get_num_params(self.model),
            self.grad_estimate_method,
        )

    def set_grpc_client(self, grpc_client):
        """Set gRPC client for heartbeat updates."""
        self.grpc_client = grpc_client

    def assert_dim_matches(self, server_model_dim: int) -> None:
        """MO-19/FR-14: fail loud if the server's trainable flat dimension differs from this client's.

        The server advertises ``model_dim`` in the DeComFL config; the shared-seed perturbation ``z``
        it generates has that length. If this client's trainable parameter vector is a different
        length, ``z`` misaligns and the model diverges silently — so we reject the run up front rather
        than train garbage. Almost always the server was built from a full ``state_dict()`` (buffers +
        frozen params) instead of the ``requires_grad``-filtered trainable layout
        (:func:`estimators.params.trainable_state`). The server-side complement is
        :meth:`fedlearn.server.decomfl_strategy.DeComFL.validate_participant_dim`.
        """
        client_dim = self.zo_estimator.get_num_params(self.model)
        if client_dim != server_model_dim:
            raise ValueError(
                f"DeComFL trainable-dimension mismatch: this client has {client_dim} trainable "
                f"params but the server's model_dim is {server_model_dim}. The shared-seed "
                f"perturbation would misalign and the model would diverge. Ensure the server's "
                f"initial_parameters are the requires_grad-filtered trainable layout "
                f"(estimators.params.trainable_state), NOT a full state_dict() (buffers + frozen "
                f"params inflate the server's flat vector)."
            )

    def load_global_model(
            self,
            parameters: OrderedDict[str, torch.Tensor],
            synced_through_round: "int | None" = None,
    ) -> None:
        """Adopt the server's global model (DeComFL requires every party to share x_0).

        Loads ``parameters`` into the local model and resets the flattened working copy
        ``x_current`` so the zeroth-order trajectory starts from the *shared* global model,
        not this client's constructor-time random init. Called once at startup; this is the
        O(d) initial download the paper assumes — per-round communication stays O(1).

        FR-16 (restart / late join): the downloaded global already reflects every aggregated round
        below the server's current round, so ``synced_through_round`` records how far this client is
        synced (``current_round - 1`` at download time). Without it, a restarted client — which
        reuses its deterministic client_id and re-downloads x_{r-1} — would reset its watermark to
        -1 while the server still remembers its pre-crash baseline and re-hands rounds it already
        holds, double-applying them. Setting the watermark here makes those re-handed rounds a
        no-op. A from-scratch client passes round 0 (or None), leaving the watermark at -1.

        Trainable-only sync (FR-14): DeComFL only ever synchronises the ``requires_grad``-filtered
        trainable layout (:func:`estimators.params.trainable_state`) — the exact d-vector the
        shared-seed perturbation ``z`` indexes. FROZEN parameters (e.g. a frozen backbone / partial
        fine-tune) and buffers are NOT sent; they keep this net's deterministic build-time init,
        which every peer reproduces identically. A plain strict ``load_state_dict`` therefore
        crashes on those legitimately-absent keys. So we load non-strict but enforce the invariant
        that actually matters, model-agnostically: EVERY trainable param must be present (a missing
        one would silently misalign ``z`` and diverge the model), and NO unexpected key may appear.
        For a fully-trainable model this is exactly as strict as before — no per-model special case.
        """
        incoming = set(parameters.keys())
        known = set(self.model.state_dict().keys())

        unexpected = incoming - known
        if unexpected:
            raise ValueError(
                f"load_global_model received keys that are not in the model: {sorted(unexpected)}"
            )

        trainable_keys = {name for name, p in self.model.named_parameters() if p.requires_grad}
        missing_trainable = trainable_keys - incoming
        if missing_trainable:
            raise ValueError(
                f"load_global_model is missing trainable parameter keys the shared-seed "
                f"perturbation requires: {sorted(missing_trainable)}. DeComFL syncs the full "
                f"trainable layout (estimators.params.trainable_state); only frozen params and "
                f"buffers may be omitted."
            )

        self.model.load_state_dict(parameters, strict=False)
        self.x_current = self.zo_estimator._get_flat_params(self.model).to(self.device)

        # FR-16: the downloaded global already folds in every round below the server's current round.
        if synced_through_round is not None:
            self._synced_through = synced_through_round

        log.debug("Synced local model to server global (%d params, synced through round %s)",
                  len(self.x_current), self._synced_through)

    def get_parameters(self) -> OrderedDict[str, torch.Tensor]:
        """Return current model parameters."""
        return self.model.state_dict()

    def _ensure_hiso_sketch(self, config: Optional[dict]) -> Optional[DiagonalCurvatureSketch]:
        """Initialize or return the active HiSo curvature sketch when enabled in config."""
        if config and str(config.get("hiso_enabled", "0")) == "1":
            if self.hiso_sketch is None:
                cfg = HiSoConfig(
                    smoothing_param=self.zo_estimator.mu,
                    ema_beta=float(config.get("hiso_ema_beta", 0.9)),
                    damping=float(config.get("hiso_damping", 1e-4)),
                    scale_min=float(config.get("hiso_scale_min", 0.1)),
                    scale_max=float(config.get("hiso_scale_max", 10.0)),
                    power=float(config.get("hiso_power", 0.5)),
                    estimator_method=normalize_estimator_method(
                        config.get("grad_estimate_method", self.grad_estimate_method)
                    ),
                    normalize_scale=str(config.get("hiso_normalize_scale", "1")) == "1",
                    warmup_steps=int(config.get("hiso_warmup_steps", 1)),
                )
                self.hiso_sketch = DiagonalCurvatureSketch(
                    dim=len(self.x_current), config=cfg, device=self.device
                )
        return self.hiso_sketch

    def rebuild_model(
            self,
            rebuild_history: List[Dict],
            learning_rate: float,
            config: Optional[dict] = None,
    ):
        """
        Rebuild model from missed rounds.
        Algorithm 2, Lines 2-9

        Args:
            rebuild_history: List of {round_number, seeds, gradients}
            learning_rate: Learning rate eta
            config: Optional round config (used when HiSo curvature sketch is active)
        """
        if not rebuild_history:
            return

        sketch = self._ensure_hiso_sketch(config)
        log.debug("Rebuilding model from %d missed rounds", len(rebuild_history))

        for round_data in rebuild_history:
            round_num = round_data['round_number']

            if round_num <= self._synced_through:
                log.debug("Skipping already-applied rebuild round %d (synced through %d)",
                          round_num, self._synced_through)
                continue

            seeds = round_data['seeds']
            avg_gradients = round_data['gradients']

            K = len(seeds)
            P = len(seeds[0]) if K > 0 else 0

            # Replay each local step
            for k in range(K):
                delta = torch.zeros_like(self.x_current)
                scale = sketch.scale_vector(device=self.device) if sketch is not None else None
                zs_k = []

                for p in range(P):
                    z = self.zo_estimator.generate_perturbation(
                        seeds[k][p],
                        len(self.x_current)
                    )
                    g = avg_gradients[k][p]
                    if scale is not None:
                        zs_k.append(z)
                        delta += g * (scale * z)
                    else:
                        delta += g * z

                self.x_current = self.x_current - (learning_rate / P) * delta
                if sketch is not None and P > 0:
                    sketch.update_from_zo_scalars(avg_gradients[k], zs_k, scale=scale)

            self._synced_through = round_num

        # Apply rebuilt parameters to model
        self.zo_estimator._set_flat_params(self.model, self.x_current)
        log.debug("Model rebuild complete")

    def fit(
            self,
            parameters: OrderedDict[str, torch.Tensor],
            config: dict
    ) -> Tuple[List[List[float]], int]:
        """
        Perform local training using zeroth-order optimization.
        Algorithm 4, Procedure 2 (Lines 13-24)

        Args:
            parameters: Initial model parameters (unused for DeComFL - uses seeds instead)
            config: Training configuration with seeds and hyperparameters

        Returns:
            gradient_scalars: Nested list [local_step][perturbation]
            num_examples: Number of training examples
        """
        if self.round_check is not None:
            self.round_check(config)
        seeds = config.get('seeds', [])
        K = len(seeds)
        P = len(seeds[0]) if K > 0 else 0
        eta = float(config.get('learning_rate', 0.001))
        mu = config.get('smoothing_param')
        if mu is not None:
            self.zo_estimator.mu = float(mu)
        method = normalize_estimator_method(config.get('grad_estimate_method', self.grad_estimate_method))
        sketch = self._ensure_hiso_sketch(config)
        saved_sketch_state = sketch.state_dict() if sketch is not None else None

        log.debug("Starting local DeComFL training (K=%d, P=%d, mu=%s, method=%s)", K, P, self.zo_estimator.mu, method)

        total_perturbation = torch.zeros_like(self.x_current)

        gradient_scalars = []
        data_iter = iter(self.train_loader)
        total_steps = K

        for k in range(K):
            if self.grpc_client is not None and self.grpc_client.should_stop_training():
                log.info("Server requested stop; aborting local training at step %d/%d", k, K)
                break

            delta = torch.zeros_like(self.x_current)
            k_gradient_scalars = []
            scale = sketch.scale_vector(device=self.device) if sketch is not None else None
            zs_k = []

            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)

            if isinstance(batch, (tuple, list)):
                inputs, targets = batch
            else:
                inputs, targets = batch, None

            if isinstance(inputs, dict):
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            else:
                inputs = inputs.to(self.device)

            targets = targets.to(self.device)

            if self.grpc_client:
                self.grpc_client.update_status("training", k + 1, total_steps)

            base_loss = (
                self.zo_estimator.compute_base_loss(self.model, self.x_current, inputs, targets)
                if method == "forward"
                else None
            )

            for p in range(P):
                z = self.zo_estimator.generate_perturbation(seeds[k][p], len(self.x_current))
                pert = (scale * z) if scale is not None else z
                if sketch is not None:
                    zs_k.append(z)

                g = self.zo_estimator.compute_gradient_scalar(
                    self.model,
                    self.x_current,
                    pert,
                    inputs,
                    targets,
                    base_loss=base_loss,
                    method=method,
                )
                k_gradient_scalars.append(g)
                delta += g * pert

            step_update = (eta / P) * delta
            self.x_current -= step_update
            total_perturbation -= step_update
            if sketch is not None and P > 0:
                sketch.update_from_zo_scalars(k_gradient_scalars, zs_k, scale=scale)

            gradient_scalars.append(k_gradient_scalars)

            if (k + 1) % max(1, K // 5) == 0:
                log.debug("Completed local step %d/%d", k + 1, K)

        # Revert both parameters and local sketch to pre-round state
        self.x_current -= total_perturbation
        self.zo_estimator._set_flat_params(self.model, self.x_current)
        if sketch is not None and saved_sketch_state is not None:
            sketch.load_state_dict(saved_sketch_state)

        num_examples = len(self.train_loader.dataset)

        log.debug(
            "Local training complete: %d local steps x %d perturbations",
            len(gradient_scalars),
            len(gradient_scalars[0]) if gradient_scalars else 0,
        )

        return gradient_scalars, num_examples

    def fit_verifiable(
            self,
            parameters: OrderedDict[str, torch.Tensor],
            config: dict,
            *,
            zkp_bound: int,
            zkp_scale: int = 1_000_000,
            scalar_clip_norm: Optional[float] = None,
            round_index: int = 0,
            client_id: str = "",
    ) -> Tuple[List[List[float]], int, VerifiableScalarSubmission]:
        """Run local ZO training and produce Pedersen range ZKPs for quantized scalars."""
        grad_scalars, num_examples = self.fit(parameters, config)
        if scalar_clip_norm is not None:
            grad_scalars, _ = clip_scalar_vector(grad_scalars, float(scalar_clip_norm))
        flat = [float(v) for row in grad_scalars for v in row]
        max_val = zkp_bound / float(zkp_scale)
        clamped_flat = [max(-max_val, min(max_val, v)) for v in flat]
        P = len(grad_scalars[0]) if grad_scalars else 0
        if P > 0:
            grad_scalars = [clamped_flat[i:i + P] for i in range(0, len(clamped_flat), P)]
        prefix = f"round={int(round_index)}|client={client_id}".encode()
        bundle = prove_scalar_vector_range(
            clamped_flat,
            bound=int(zkp_bound),
            scale=int(zkp_scale),
            context_prefix=prefix,
        )
        submission = VerifiableScalarSubmission(
            client_id=str(client_id),
            round_index=int(round_index),
            grad_scalars=grad_scalars,
            num_examples=int(num_examples),
            commitments=bundle.commitments,
            proofs=bundle.proofs,
            bound=int(zkp_bound),
            scale=int(zkp_scale),
            blindings=bundle.blindings,
        )
        return grad_scalars, num_examples, submission
