"""Banded Matrix Factorization (BandMF) & Buffered Linear Toeplitz (BLT) Correlated Noise.

Implements pure-NumPy/PyTorch matrix factorization A = C * B, b-banded Toeplitz
correlators, and O(b)-state Buffered Linear Toeplitz (BLT) streaming mechanisms
for correlated-noise differentially private federated learning.

References:
    - Choquette-Choo, C. A., McMahan, H. B., Rush, K., & Thakurta, A. (2023).
      (Amplified) Banded Matrix Factorization: A Unified Approach to Private Training. NeurIPS 2023.
    - McMahan, H. B., Pillutla, K., Steinke, T., & Thakurta, A. (2024).
      Efficient Differentially Private Matrix Factorization via Buffered Linear Toeplitz Matrices.
    - McKenna, R. (2025). Scaling Up the Banded Matrix Factorization Mechanism for
      Differentially Private ML. ICLR 2025.
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np
import torch

__all__ = [
    "BandMFFactorization",
    "BandMFNoiseCorrelator",
    "BLTMechanism",
    "build_banded_toeplitz",
    "build_workload_matrix",
    "calibrate_blt_parameters",
    "factorize_banded_toeplitz",
]


def build_workload_matrix(steps: int, kind: str = "prefix_sum", momentum: float = 0.0) -> np.ndarray:
    """Construct a T x T lower-triangular workload matrix A.

    Args:
        steps: Number of rounds T >= 1.
        kind: ``"prefix_sum"`` (A_{t,s} = 1 for s <= t), ``"ema"`` (A_{t,s} = beta^(t-s)),
            or ``"sgd_momentum"`` (cumulative sum of momentum-decayed updates).
        momentum: Momentum decay factor beta in [0, 1) for ``"ema"`` / ``"sgd_momentum"``.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an int >= 1, got {steps!r}")
    if not (math.isfinite(momentum) and 0.0 <= momentum < 1.0):
        raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")

    t = int(steps)
    a = np.zeros((t, t), dtype=np.float64)
    if kind == "prefix_sum":
        idx = np.tril_indices(t)
        a[idx] = 1.0
        return a
    if kind == "ema":
        for row in range(t):
            for col in range(row + 1):
                a[row, col] = momentum ** (row - col)
        return a
    if kind == "sgd_momentum":
        for row in range(t):
            for col in range(row + 1):
                if momentum == 0.0:
                    a[row, col] = 1.0
                else:
                    a[row, col] = (1.0 - momentum ** (row - col + 1)) / (1.0 - momentum)
        return a
    raise ValueError(f"Unknown workload kind {kind!r}; expected 'prefix_sum', 'ema', or 'sgd_momentum'.")


def build_banded_toeplitz(steps: int, coeffs: Sequence[float]) -> np.ndarray:
    """Construct a T x T lower-triangular b-banded Toeplitz matrix B from ``coeffs``."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an int >= 1, got {steps!r}")
    c = np.asarray(coeffs, dtype=np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("coeffs must be a non-empty 1D sequence")
    if not np.all(np.isfinite(c)) or c[0] <= 0.0:
        raise ValueError(f"coeffs must be finite with coeffs[0] > 0, got {coeffs!r}")

    t = int(steps)
    b = np.zeros((t, t), dtype=np.float64)
    bw = min(t, int(c.size))
    for offset in range(bw):
        val = float(c[offset])
        if val != 0.0:
            idx = np.arange(offset, t)
            b[idx, idx - offset] = val
    return b


def _pava_nonincreasing(v: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm projecting ``v`` onto non-increasing order."""
    blocks: List[List[float]] = []
    for x in v:
        blocks.append([float(x), 1.0])  # [sum, count]
        while len(blocks) >= 2:
            m_prev = blocks[-2][0] / blocks[-2][1]
            m_curr = blocks[-1][0] / blocks[-1][1]
            if m_prev < m_curr:
                blocks[-2][0] += blocks[-1][0]
                blocks[-2][1] += blocks[-1][1]
                blocks.pop()
            else:
                break
    out = np.empty(v.size, dtype=np.float64)
    pos = 0
    for s, cnt in blocks:
        n = int(cnt)
        out[pos : pos + n] = s / cnt
        pos += n
    return out


def _project_monotone_stable(tail: np.ndarray, max_val: float = 0.999) -> np.ndarray:
    """Project coeffs[1:] onto [0, max_val] with non-increasing order (Enestrom-Kakeya stable)."""
    if tail.size == 0:
        return tail
    clipped = np.clip(tail, 0.0, max_val)
    mono = _pava_nonincreasing(clipped)
    return np.clip(mono, 0.0, max_val)


def _banded_loss(workload: np.ndarray, coeffs: np.ndarray) -> float:
    """Compute reconstruction error ||A B^-1||_F^2 * max_j ||B_{:,j}||_2^2."""
    t = workload.shape[0]
    bw = min(t, coeffs.size)
    # Invert lower-triangular Toeplitz B via impulse response h
    h = np.zeros(t, dtype=np.float64)
    c0 = float(coeffs[0])
    h[0] = 1.0 / c0
    for i in range(1, t):
        acc = 0.0
        for j in range(1, min(bw, i + 1)):
            acc += coeffs[j] * h[i - j]
        h[i] = -acc / c0

    # Build B^-1 lower-triangular Toeplitz and compute C = A @ B^-1
    b_inv = build_banded_toeplitz(t, h)
    c_mat = np.dot(workload, b_inv)
    c_frob_sq = float(np.sum(c_mat * c_mat))
    # max_j ||B_{:, j}||_2^2 is attained at column 0 since T >= 1 and we include up to min(T, b) entries
    col0_norm_sq = float(np.sum(coeffs[:bw] ** 2))
    return c_frob_sq * col0_norm_sq


def _default_sqrt_coeffs(bandwidth: int) -> np.ndarray:
    """Truncated binomial series of (1 - x)^(-1/2): strictly decreasing positive sequence."""
    r = np.empty(bandwidth, dtype=np.float64)
    r[0] = 1.0
    for j in range(1, bandwidth):
        r[j] = r[j - 1] * ((j - 0.5) / float(j))
    return r


@dataclass(frozen=True)
class BandMFFactorization:
    """Exact matrix factorization A = C @ B for b-banded Toeplitz DP-MF."""

    workload: np.ndarray
    decoder: np.ndarray
    encoder: np.ndarray
    coeffs: np.ndarray
    bandwidth: int
    max_col_norm: float
    frobenius_decoder_norm: float
    rmse_factor: float

    def reconstruction_error(self) -> float:
        """Max entrywise error ||A - C @ B||_inf."""
        return float(np.max(np.abs(self.workload - np.dot(self.decoder, self.encoder))))

    def sensitivity(
        self,
        base_sensitivity: float,
        *,
        participations: int = 1,
        min_separation: Optional[int] = None,
    ) -> float:
        """Sensitivity of B G when a client participates ``participations`` times.

        When ``min_separation >= bandwidth``, column supports are disjoint so the
        L2 sensitivity scales as sqrt(participations) * max_col_norm * base_sensitivity
        (Choquette-Choo et al., NeurIPS 2023, Theorem 2.1). Without min-separation,
        uses the exact worst-case k-column triangle bound (or max subset for k<=T).
        """
        if not (math.isfinite(base_sensitivity) and base_sensitivity >= 0.0):
            raise ValueError(f"base_sensitivity must be >= 0 and finite, got {base_sensitivity!r}")
        if isinstance(participations, bool) or not isinstance(participations, int) or participations < 1:
            raise ValueError(f"participations must be an int >= 1, got {participations!r}")
        if participations == 1:
            return float(base_sensitivity * self.max_col_norm)
        if min_separation is not None:
            if min_separation >= self.bandwidth:
                return float(base_sensitivity * self.max_col_norm * math.sqrt(participations))
        # General bound without b-separation: sum of top-k column L2 norms (capped at matrix norm)
        col_norms = np.sort(np.linalg.norm(self.encoder, axis=0))[::-1]
        k = min(participations, col_norms.size)
        return float(base_sensitivity * float(np.sum(col_norms[:k])))


def factorize_banded_toeplitz(
    workload: np.ndarray,
    bandwidth: int,
    *,
    coeffs: Optional[Sequence[float]] = None,
    optimize: bool = True,
    max_iters: int = 120,
    normalize_columns: bool = True,
) -> BandMFFactorization:
    """Factorize lower-triangular ``workload`` A = C B with b-banded Toeplitz B.

    Args:
        workload: T x T invertible/arbitrary lower-triangular workload matrix A.
        bandwidth: Band width b >= 1 (b=1 recovers identity matrix B = I).
        coeffs: Optional explicit Toeplitz coefficients (length <= bandwidth).
        optimize: Whether to optimize the b-banded coefficients via pure-NumPy PGD.
        max_iters: Optimization iterations when ``optimize=True``.
        normalize_columns: If True, normalize B so ``max_j ||B_{:, j}||_2 == 1.0``
            (and absorb the scale into C so A = C B remains exact).
    """
    a = np.asarray(workload, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 1:
        raise ValueError(f"workload must be a non-empty square 2D matrix, got shape {a.shape}")
    t = a.shape[0]
    if isinstance(bandwidth, bool) or not isinstance(bandwidth, int) or bandwidth < 1:
        raise ValueError(f"bandwidth must be an int >= 1, got {bandwidth!r}")
    eff_bw = min(t, int(bandwidth))

    if coeffs is not None:
        theta = np.asarray(coeffs, dtype=np.float64)
        if theta.ndim != 1 or theta.size == 0 or theta.size > bandwidth:
            raise ValueError(f"coeffs must have length in [1, {bandwidth}], got {theta.size}")
        if not np.all(np.isfinite(theta)) or theta[0] <= 0.0:
            raise ValueError("coeffs must be finite with coeffs[0] > 0")
        eff_bw = min(t, theta.size)
        theta = theta[:eff_bw].copy()
    elif eff_bw == 1:
        theta = np.array([1.0], dtype=np.float64)
    else:
        cand_sqrt = _default_sqrt_coeffs(eff_bw)
        cand_id = np.zeros(eff_bw, dtype=np.float64)
        cand_id[0] = 1.0
        best_theta = cand_sqrt if _banded_loss(a, cand_sqrt) <= _banded_loss(a, cand_id) else cand_id
        best_loss = _banded_loss(a, best_theta)

        if optimize and max_iters > 0:
            cur = best_theta.copy()
            lr = 0.05
            eps_fd = 1e-5
            m_adam = np.zeros(eff_bw - 1, dtype=np.float64)
            v_adam = np.zeros(eff_bw - 1, dtype=np.float64)
            for it in range(1, max_iters + 1):
                grad = np.zeros(eff_bw - 1, dtype=np.float64)
                base_l = _banded_loss(a, cur)
                for j in range(1, eff_bw):
                    probe = cur.copy()
                    probe[j] += eps_fd
                    grad[j - 1] = (_banded_loss(a, probe) - base_l) / eps_fd
                if float(np.linalg.norm(grad)) < 1e-8:
                    break
                # Normalize gradient scale for scale-invariant step size
                g_norm = float(np.linalg.norm(grad))
                if g_norm > 1.0:
                    grad /= g_norm
                m_adam = 0.9 * m_adam + 0.1 * grad
                v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
                m_hat = m_adam / (1.0 - 0.9 ** it)
                v_hat = v_adam / (1.0 - 0.999 ** it)
                step_tail = cur[1:] - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                cand_tail = _project_monotone_stable(step_tail)
                cand = np.concatenate([[1.0], cand_tail])
                cand_loss = _banded_loss(a, cand)
                if cand_loss < best_loss:
                    best_loss = cand_loss
                    best_theta = cand.copy()
                cur = cand
        theta = best_theta

    b_mat = build_banded_toeplitz(t, theta)
    col_norms = np.linalg.norm(b_mat, axis=0)
    max_col = float(np.max(col_norms))
    if normalize_columns and max_col > 0.0:
        theta = theta / max_col
        b_mat = b_mat / max_col
        max_col = 1.0

    # Solve C @ B = A -> B^T @ C^T = A^T
    c_mat = np.linalg.solve(b_mat.T, a.T).T
    frob_c = float(np.linalg.norm(c_mat, ord="fro"))
    rmse_factor = (frob_c * max_col) / math.sqrt(float(t))
    return BandMFFactorization(
        workload=a,
        decoder=c_mat,
        encoder=b_mat,
        coeffs=theta,
        bandwidth=int(eff_bw),
        max_col_norm=max_col,
        frobenius_decoder_norm=frob_c,
        rmse_factor=rmse_factor,
    )


class BandMFNoiseCorrelator:
    """Stateful O(b)-memory correlated Gaussian noise generator for b-banded Toeplitz BandMF.

    Given independent per-round Gaussian innovations Z_t ~ N(0, sigma_Z^2 I), emits
    correlated round perturbations xi_t = (B^{-1} Z)_t via the exact causal recursion:
        xi_t = (1 / theta_0) * (Z_t - sum_{j=1}^{b-1} theta_j * xi_{t-j}).
    """

    def __init__(
        self,
        coeffs: Sequence[float],
        *,
        max_col_norm: Optional[float] = None,
        participations: int = 1,
        min_separation: Optional[int] = None,
    ) -> None:
        c = np.asarray(coeffs, dtype=np.float64)
        if c.ndim != 1 or c.size == 0:
            raise ValueError("coeffs must be a non-empty 1D sequence")
        if not np.all(np.isfinite(c)) or c[0] <= 0.0:
            raise ValueError(f"coeffs must be finite with coeffs[0] > 0, got {coeffs!r}")
        if isinstance(participations, bool) or not isinstance(participations, int) or participations < 1:
            raise ValueError(f"participations must be >= 1, got {participations!r}")

        self.coeffs: np.ndarray = c.copy()
        self.bandwidth: int = int(c.size)
        self.max_col_norm: float = float(np.linalg.norm(c)) if max_col_norm is None else float(max_col_norm)
        self.participations: int = int(participations)
        self.min_separation: Optional[int] = min_separation
        self._history: Deque[OrderedDict[str, torch.Tensor]] = deque(maxlen=max(0, self.bandwidth - 1))
        self.round_count: int = 0

    @classmethod
    def from_factorization(
        cls,
        fact: BandMFFactorization,
        *,
        participations: int = 1,
        min_separation: Optional[int] = None,
    ) -> "BandMFNoiseCorrelator":
        return cls(
            coeffs=fact.coeffs,
            max_col_norm=fact.max_col_norm,
            participations=participations,
            min_separation=min_separation,
        )

    @classmethod
    def create(
        cls,
        steps: int,
        bandwidth: int = 4,
        *,
        workload_kind: str = "prefix_sum",
        momentum: float = 0.0,
        optimize: bool = True,
        participations: int = 1,
        min_separation: Optional[int] = None,
    ) -> "BandMFNoiseCorrelator":
        workload = build_workload_matrix(steps, kind=workload_kind, momentum=momentum)
        fact = factorize_banded_toeplitz(workload, bandwidth=bandwidth, optimize=optimize, normalize_columns=True)
        return cls.from_factorization(fact, participations=participations, min_separation=min_separation)

    def reset(self) -> None:
        """Clear correlated-noise ring buffer."""
        self._history.clear()
        self.round_count = 0

    def sensitivity_factor(self) -> float:
        """Multiplier translating per-round sensitivity to required innovation noise std."""
        if self.participations == 1:
            return self.max_col_norm
        if self.min_separation is not None and self.min_separation >= self.bandwidth:
            return self.max_col_norm * math.sqrt(self.participations)
        return self.max_col_norm * float(self.participations)

    def step_dict(
        self,
        ref_shapes: "OrderedDict[str, torch.Tensor]",
        keys: Sequence[str],
        base_std: float,
        generator: Optional[torch.Generator] = None,
        *,
        csprng: bool = False,
        high_precision: bool = False,
    ) -> "OrderedDict[str, torch.Tensor]":
        """Generate correlated perturbation xi_t matching ``ref_shapes[k]`` for ``k`` in ``keys``.

        ``base_std`` is the un-correlated DP noise std ``z * sens``. Internally scales
        Z_t by ``self.sensitivity_factor()`` so B G + Z preserves the exact privacy parameter z.
        """
        if not (math.isfinite(base_std) and base_std >= 0.0):
            raise ValueError(f"base_std must be >= 0 and finite, got {base_std!r}")
        if base_std == 0.0:
            xi = OrderedDict((k, torch.zeros_like(ref_shapes[k], dtype=torch.float32)) for k in keys)
            if self._history.maxlen:
                self._history.append(xi)
            self.round_count += 1
            return xi

        if generator is None and not csprng:
            generator = torch.Generator()
            generator.seed()

        from fedlearn.privacy.dp_mechanism import sample_gaussian_noise

        z_std = float(base_std) * self.sensitivity_factor()
        theta0 = float(self.coeffs[0])
        xi: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        hist_list = list(self._history)
        hist_len = len(hist_list)
        for k in keys:
            z_t = sample_gaussian_noise(
                ref_shapes[k].shape,
                z_std,
                generator=generator,
                device=ref_shapes[k].device,
                dtype=torch.float32,
                csprng=csprng,
                high_precision=high_precision,
            )
            acc = z_t
            for j in range(1, min(self.bandwidth, hist_len + 1)):
                prev = hist_list[-j][k]
                acc = acc - float(self.coeffs[j]) * prev
            xi[k] = acc / theta0

        if self._history.maxlen:
            self._history.append(OrderedDict((k, v.clone()) for k, v in xi.items()))
        self.round_count += 1
        return xi

    def step_tensor(
        self,
        shape: Tuple[int, ...],
        base_std: float,
        generator: Optional[torch.Generator] = None,
        *,
        csprng: bool = False,
        high_precision: bool = False,
    ) -> torch.Tensor:
        """Convenience single-tensor wrapper around :meth:`step_dict`."""
        ref = OrderedDict([("_", torch.zeros(shape, dtype=torch.float32))])
        return self.step_dict(
            ref, ["_"], base_std, generator=generator, csprng=csprng, high_precision=high_precision
        )["_"]


class BLTMechanism:
    """Buffered Linear Toeplitz (BLT) correlated-noise streaming mechanism.

    Parameterizes an infinite-horizon lower-triangular Toeplitz encoder
        B_{t, s} = scale * (1_{t=s} + 1_{t>s} * sum_{m=1}^b weights[m] * poles[m]^(t-s-1))
    and generates exact xi_t = (B^{-1} Z)_t in O(b) state memory using ``b`` exponential
    buffer tensors s_{t, m} = poles[m] * s_{t-1, m} + xi_{t-1}.
    """

    def __init__(
        self,
        poles: Sequence[float],
        weights: Sequence[float],
        *,
        normalize_infinite_horizon: bool = True,
        participations: int = 1,
    ) -> None:
        lam = np.asarray(poles, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        if lam.ndim != 1 or w.ndim != 1 or lam.size != w.size or lam.size == 0:
            raise ValueError("poles and weights must be non-empty 1D sequences of equal length.")
        if not np.all(np.isfinite(lam)) or np.any(lam < 0.0) or np.any(lam >= 1.0):
            raise ValueError(f"BLT poles must be in [0, 1), got {poles!r}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError(f"BLT weights must be finite and >= 0, got {weights!r}")
        # Positive-real stability criterion: sum_m w_m / (1 + lam_m) < 1 guarantees B^{-1} stability
        passivity_margin = float(np.sum(w / (1.0 + lam)))
        if passivity_margin >= 1.0:
            raise ValueError(
                f"BLT parameters fail positive-real stability criterion sum(w/(1+lambda))={passivity_margin:.4f} >= 1."
            )
        if isinstance(participations, bool) or not isinstance(participations, int) or participations < 1:
            raise ValueError(f"participations must be >= 1, got {participations!r}")

        self.poles: np.ndarray = lam.copy()
        self.weights: np.ndarray = w.copy()
        self.num_buffers: int = int(lam.size)
        self.participations: int = int(participations)

        # Unnormalized infinite-horizon ||B_{:,0}||_2^2 = 1 + sum_{m,n} w_m w_n / (1 - lam_m lam_n)
        gram = np.outer(self.weights, self.weights) / (1.0 - np.outer(self.poles, self.poles))
        raw_inf_norm = math.sqrt(1.0 + float(np.sum(gram)))
        self.scale: float = (1.0 / raw_inf_norm) if normalize_infinite_horizon else 1.0
        self.infinite_col_norm: float = 1.0 if normalize_infinite_horizon else raw_inf_norm
        self._buffers: Optional[List[OrderedDict[str, torch.Tensor]]] = None
        self.round_count: int = 0

    def reset(self) -> None:
        self._buffers = None
        self.round_count = 0

    def encoder_matrix(self, steps: int) -> np.ndarray:
        """Materialize the finite T x T BLT encoder matrix B."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps!r}")
        coeffs = np.zeros(steps, dtype=np.float64)
        coeffs[0] = 1.0
        for r in range(1, steps):
            coeffs[r] = float(np.sum(self.weights * (self.poles ** (r - 1))))
        return self.scale * build_banded_toeplitz(steps, coeffs)

    def max_col_norm(self, steps: Optional[int] = None) -> float:
        """Finite-horizon max column L2 norm (or infinite-horizon norm if ``steps`` is None)."""
        if steps is None:
            return self.infinite_col_norm
        b_mat = self.encoder_matrix(steps)
        return float(np.max(np.linalg.norm(b_mat, axis=0)))

    def factorization(self, workload: np.ndarray) -> BandMFFactorization:
        """Compute exact factorization A = C B for the given finite-horizon workload."""
        a = np.asarray(workload, dtype=np.float64)
        t = a.shape[0]
        b_mat = self.encoder_matrix(t)
        c_mat = np.linalg.solve(b_mat.T, a.T).T
        max_col = float(np.max(np.linalg.norm(b_mat, axis=0)))
        frob_c = float(np.linalg.norm(c_mat, ord="fro"))
        return BandMFFactorization(
            workload=a,
            decoder=c_mat,
            encoder=b_mat,
            coeffs=b_mat[:, 0],
            bandwidth=t,
            max_col_norm=max_col,
            frobenius_decoder_norm=frob_c,
            rmse_factor=(frob_c * max_col) / math.sqrt(float(t)),
        )

    def sensitivity_factor(self, steps: Optional[int] = None) -> float:
        col = self.max_col_norm(steps)
        return float(col * self.participations)

    def step_dict(
        self,
        ref_shapes: "OrderedDict[str, torch.Tensor]",
        keys: Sequence[str],
        base_std: float,
        generator: Optional[torch.Generator] = None,
        *,
        csprng: bool = False,
        high_precision: bool = False,
    ) -> "OrderedDict[str, torch.Tensor]":
        """Stream exact correlated perturbation xi_t = (B^{-1} Z)_t using O(b) buffer states."""
        if not (math.isfinite(base_std) and base_std >= 0.0):
            raise ValueError(f"base_std must be >= 0 and finite, got {base_std!r}")
        if self._buffers is None:
            self._buffers = [
                OrderedDict((k, torch.zeros_like(ref_shapes[k], dtype=torch.float32)) for k in keys)
                for _ in range(self.num_buffers)
            ]

        if base_std == 0.0:
            xi = OrderedDict((k, torch.zeros_like(ref_shapes[k], dtype=torch.float32)) for k in keys)
            for m in range(self.num_buffers):
                lam_m = float(self.poles[m])
                for k in keys:
                    self._buffers[m][k] = lam_m * self._buffers[m][k]
            self.round_count += 1
            return xi

        if generator is None and not csprng:
            generator = torch.Generator()
            generator.seed()

        from fedlearn.privacy.dp_mechanism import sample_gaussian_noise

        z_std = float(base_std) * self.sensitivity_factor()
        xi: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        for k in keys:
            z_t = sample_gaussian_noise(
                ref_shapes[k].shape,
                z_std,
                generator=generator,
                device=ref_shapes[k].device,
                dtype=torch.float32,
                csprng=csprng,
                high_precision=high_precision,
            )
            # B = scale * (I + sum_m w_m T_{lam_m}), so Z_t / scale = xi_t + sum_m w_m s_{t,m}
            rhs = z_t / self.scale
            for m in range(self.num_buffers):
                rhs = rhs - float(self.weights[m]) * self._buffers[m][k]
            xi[k] = rhs
            for m in range(self.num_buffers):
                lam_m = float(self.poles[m])
                self._buffers[m][k] = lam_m * self._buffers[m][k] + rhs

        self.round_count += 1
        return xi

    def step_tensor(
        self,
        shape: Tuple[int, ...],
        base_std: float,
        generator: Optional[torch.Generator] = None,
        *,
        csprng: bool = False,
        high_precision: bool = False,
    ) -> torch.Tensor:
        """Convenience single-tensor wrapper around :meth:`step_dict`."""
        ref = OrderedDict([("_", torch.zeros(shape, dtype=torch.float32))])
        return self.step_dict(
            ref, ["_"], base_std, generator=generator, csprng=csprng, high_precision=high_precision
        )["_"]


def calibrate_blt_parameters(
    num_buffers: int = 3,
    steps: int = 64,
    *,
    workload_kind: str = "prefix_sum",
    momentum: float = 0.0,
    max_iters: int = 100,
) -> Tuple[List[float], List[float]]:
    """Calibrate stable BLT poles and weights for ``num_buffers`` buffer states."""
    if isinstance(num_buffers, bool) or not isinstance(num_buffers, int) or num_buffers < 1:
        raise ValueError(f"num_buffers must be an int >= 1, got {num_buffers!r}")
    workload = build_workload_matrix(steps, kind=workload_kind, momentum=momentum)

    # Geometric pole spacing in [0.1, 0.96]
    if num_buffers == 1:
        poles = np.array([0.75], dtype=np.float64)
    else:
        poles = 1.0 - np.geomspace(0.04, 0.85, num=num_buffers)

    # Initialize weights strictly inside passivity margin sum(w / (1 + lam)) <= 0.90
    raw_w = np.linspace(0.4, 0.1, num=num_buffers)
    margin = float(np.sum(raw_w / (1.0 + poles)))
    weights = raw_w * min(1.0, 0.85 / max(margin, 1e-12))

    def eval_loss(p: np.ndarray, w: np.ndarray) -> float:
        m = float(np.sum(w / (1.0 + p)))
        if m >= 0.995 or np.any(w < 0.0) or np.any(p < 0.0) or np.any(p >= 0.999):
            return float("inf")
        mech = BLTMechanism(p.tolist(), w.tolist(), normalize_infinite_horizon=True)
        return mech.factorization(workload).rmse_factor

    best_p, best_w = poles.copy(), weights.copy()
    best_loss = eval_loss(best_p, best_w)

    # Coordinate/projected finite-difference refinement
    step_w = 0.04
    for _ in range(max_iters):
        improved = False
        for m in range(num_buffers):
            for delta in (-step_w, step_w):
                cand_w = best_w.copy()
                cand_w[m] = max(0.0, cand_w[m] + delta)
                loss = eval_loss(best_p, cand_w)
                if loss < best_loss - 1e-7:
                    best_loss = loss
                    best_w = cand_w
                    improved = True
        if not improved:
            step_w *= 0.5
            if step_w < 1e-4:
                break

    return [float(x) for x in best_p], [float(x) for x in best_w]
