# src/fedlearn/estimators/zeroth_order.py
"""
Zeroth-order (forward and central finite-difference) gradient estimation for DeComFL.

Implements the client-side ZO gradient estimator of DeComFL — "Achieving
Dimension-Free Communication in Federated Learning via Zeroth-Order
Optimization" (Li, Ying, Liu, Dong, Yang; ICLR 2025;
https://arxiv.org/abs/2405.15861).

Aligned with the authors' reference implementation
https://github.com/ZidongLiu/DeComFL (Apache-2.0); that attribution and license
are retained here per Apache-2.0 section 4.
"""

from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from fedlearn.estimators import params
from fedlearn.estimators.perturbation import canonical_perturbation

_METHOD_ALIASES = {
    "forward": "forward",
    "estimator_forward": "forward",
    "forward_difference": "forward",
    "central": "central",
    "estimator_central": "central",
    "central_difference": "central",
}


def normalize_estimator_method(method: Optional[str]) -> str:
    """Normalize estimator method aliases (including proto enum names) to 'forward' or 'central'."""
    if method is None:
        return "forward"
    key = str(method).strip().lower().replace("-", "_")
    normalized = _METHOD_ALIASES.get(key)
    if normalized is None:
        raise ValueError(
            f"Unsupported zeroth-order estimator method {method!r}; expected 'forward' or 'central'"
        )
    return normalized


class ZerothOrderEstimator:
    """
    Zeroth-order gradient estimator supporting forward and central finite differences.

    Forward: g = (f(x + mu*z; xi) - f(x; xi)) / mu
    Central: g = (f(x + mu*z; xi) - f(x - mu*z; xi)) / (2 * mu)
    """

    def __init__(
        self,
        smoothing_param: float = 0.001,
        device: str = 'cpu',
        method: str = 'forward',
    ):
        """
        Args:
            smoothing_param: Smoothing parameter mu for ZO estimation
            device: Device to run computations on
            method: Default finite-difference estimator ('forward' or 'central')
        """
        self.mu = smoothing_param
        self.device = device
        self.method = normalize_estimator_method(method)
        self.criterion = nn.CrossEntropyLoss()
        self._perturbed_buf: Optional[torch.Tensor] = None

    def _get_perturbed_buffer(self, flat_params: torch.Tensor) -> torch.Tensor:
        """Return reusable buffer matching ``flat_params`` shape, dtype, and device."""
        buf = self._perturbed_buf
        if (
            buf is None
            or buf.shape != flat_params.shape
            or buf.dtype != flat_params.dtype
            or buf.device != flat_params.device
        ):
            buf = torch.empty_like(flat_params)
            self._perturbed_buf = buf
        return buf

    def generate_perturbation(
            self,
            seed: int,
            num_params: int
    ) -> torch.Tensor:
        """
        Generate perturbation vector z ~ N(0, I_d) from seed.

        Args:
            seed: Random seed for reproducibility
            num_params: Number of parameters (dimension d)

        Returns:
            Perturbation vector of shape (num_params,)
        """
        # CPU-canonical (Bug-2 fix): identical to the server's perturbation for the same seed,
        # regardless of device. Generated on CPU, then moved to the compute device.
        return canonical_perturbation(seed, num_params).to(self.device)

    def _evaluate_loss(
            self,
            model: nn.Module,
            inputs: Union[torch.Tensor, Dict[str, torch.Tensor]],
            targets: torch.Tensor
    ) -> torch.Tensor:
        """One forward pass at the model's CURRENT parameters. Caller owns eval()/no_grad()."""
        if isinstance(inputs, dict):
            # LLM: unpack dict as kwargs
            return model(**inputs, labels=targets).loss
        # Standard: direct forward pass
        return self.criterion(model(inputs), targets)

    def compute_base_loss(
            self,
            model: nn.Module,
            flat_params: torch.Tensor,
            inputs: Union[torch.Tensor, Dict[str, torch.Tensor]],
            targets: torch.Tensor
    ) -> float:
        """Evaluate the UNPERTURBED loss f(x; ξ) once, for reuse across a local step's P
        perturbations.

        Within one DeComFL local step k both the base point ``flat_params`` and the batch ξ are
        fixed — only z varies — so f(x; ξ) is the same number for every perturbation. Hoisting it
        here turns a local step's cost from 2P forward passes into P+1, matching the authors'
        reference implementation, which computes ``pert_minus_loss`` once above the perturbation
        loop for the forward-difference method.

        The result is only valid for THIS (flat_params, inputs, targets) triple: x advances
        between local steps, so re-evaluate once per step. Determinism relies on ``model.eval()``
        (no dropout, batch-norm on running stats) — pass ``base_loss=None`` for any model whose
        forward is stochastic at inference.
        """
        model.eval()
        with torch.no_grad():
            self._set_flat_params(model, flat_params)
            return self._evaluate_loss(model, inputs, targets).item()

    def compute_gradient_scalar(
            self,
            model: nn.Module,
            flat_params: torch.Tensor,
            perturbation: torch.Tensor,
            inputs: Union[torch.Tensor, Dict[str, torch.Tensor]],
            targets: torch.Tensor,
            base_loss: Optional[float] = None,
            method: Optional[str] = None,
    ) -> float:
        """
        Compute zeroth-order gradient scalar g^k_{i,r,p}.

        For ``method='forward'``: g = (f(x + mu*z; xi) - f(x; xi)) / mu
        For ``method='central'``: g = (f(x + mu*z; xi) - f(x - mu*z; xi)) / (2 * mu)

        Args:
            model: Neural network model
            flat_params: Current flattened model parameters
            perturbation: Perturbation vector z
            inputs: Input batch (tensor for CNN/MLP, dict for LLM)
            targets: Target labels
            base_loss: Pre-computed f(x; xi) for forward-difference caching (ignored for central)
            method: Optional per-call override ('forward' or 'central'); defaults to ``self.method``

        Returns:
            Gradient scalar (float)
        """
        resolved = self.method if method is None else normalize_estimator_method(method)
        model.eval()
        buf = self._get_perturbed_buffer(flat_params)
        if perturbation.device != flat_params.device or perturbation.dtype != flat_params.dtype:
            perturbation = perturbation.to(device=flat_params.device, dtype=flat_params.dtype)

        with torch.no_grad():
            if resolved == "central":
                torch.add(flat_params, perturbation, alpha=self.mu, out=buf)
                self._set_flat_params(model, buf)
                loss_plus = self._evaluate_loss(model, inputs, targets).item()
                torch.add(flat_params, perturbation, alpha=-self.mu, out=buf)
                self._set_flat_params(model, buf)
                loss_minus = self._evaluate_loss(model, inputs, targets).item()
                return (loss_plus - loss_minus) / (2.0 * self.mu)

            if base_loss is None:
                self._set_flat_params(model, flat_params)
                loss_x = self._evaluate_loss(model, inputs, targets).item()
            else:
                loss_x = base_loss

            torch.add(flat_params, perturbation, alpha=self.mu, out=buf)
            self._set_flat_params(model, buf)
            loss_x_perturbed = self._evaluate_loss(model, inputs, targets).item()
            return (loss_x_perturbed - loss_x) / self.mu

    # FR-14: the flat-param layout is owned by the canonical manifest (estimators/params.py) so the
    # client, the estimator, and the mobile export share ONE requires_grad-filtered named_parameters()
    # order. These stay as thin, back-compatible delegators (call sites + the golden generator keep
    # calling ZerothOrderEstimator._get_flat_params / _set_flat_params / get_num_params).
    @staticmethod
    def _get_flat_params(model: nn.Module) -> torch.Tensor:
        """Get the model's trainable parameters as a flat vector (canonical layout)."""
        return params.flat_params(model)

    @staticmethod
    def _set_flat_params(model: nn.Module, flat_params: torch.Tensor):
        """Set the model's trainable parameters from a flat vector (canonical layout)."""
        params.set_flat_params(model, flat_params)

    @staticmethod
    def get_num_params(model: nn.Module) -> int:
        """Number of trainable parameters (canonical count)."""
        return params.num_trainable(model)
