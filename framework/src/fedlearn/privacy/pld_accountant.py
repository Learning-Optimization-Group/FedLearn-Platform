"""Discretized FFT Privacy Loss Distribution (PLD) Accountant (pure NumPy + stdlib math).

Implements conservative (pessimistic) and optimistic discretized Privacy Loss Distributions
for the Gaussian Mechanism and Poisson-subsampled Gaussian Mechanism (0 < q <= 1), using
zero-padded non-aliasing FFT linear convolution (`np.fft.rfft` / `np.fft.irfft`) and explicit
tail-truncation mass tracking.

References:
    - Sommer, Meiser, Mohammadi (2019), "Privacy Loss Classes: The Central Limit Theorem
      in Differential Privacy", PoPETS 2019.
    - Koskela, Jälkö, Honkela (2020), "Computing Tight Differential Privacy Guarantees
      Using FFT", AISTATS 2020.
    - Koskela, Jälkö, Prediger, Honkela (2021), "Tight Differential Privacy for
      Discrete-Valued Mechanisms and for the Subsampled Gaussian Mechanism Using FFT", AISTATS 2021.
    - Doroshenko, Ghazi, Kamath, Kumar, Manurangsi (2022), "Connect the Dots: Tighter
      Discrete Approximations of Privacy Loss Distributions", PoPETS 2022.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from fedlearn.privacy.dp_accountant import _log_erfc

__all__ = [
    "DiscretizedPLD",
    "GaussianPLD",
    "PLDAccountant",
    "SubsampledGaussianPLD",
    "calibrate_noise_multiplier",
    "cross_validate_accountants",
    "pld_delta",
    "pld_epsilon",
    "pld_required_noise_multiplier",
]

_LOG_HALF = math.log(0.5)
_SQRT2 = math.sqrt(2.0)
_DEFAULT_DY = 1e-3
_DEFAULT_TAIL_TOL = 1e-14
_DEFAULT_MAX_GRID_POINTS = 131072
_SIGMA_TAIL_Z = 8.5  # Phi(-8.5) ~ 9.5e-18


def _norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x), stable deep into lower and upper tails."""
    if x >= 0.0:
        return 1.0 - 0.5 * math.exp(_log_erfc(x / _SQRT2)) if x > 25.0 else 0.5 * (1.0 + math.erf(x / _SQRT2))
    if x < -25.0:
        return 0.5 * math.exp(_log_erfc(-x / _SQRT2))
    return 0.5 * math.erfc(-x / _SQRT2)


def _norm_sf(x: float) -> float:
    """Standard normal survival function 1 - Phi(x), stable far into the upper tail."""
    if x < 0.0:
        return 1.0 - _norm_cdf(x)
    if x > 25.0:
        return 0.5 * math.exp(_log_erfc(x / _SQRT2))
    return 0.5 * math.erfc(x / _SQRT2)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@dataclass
class DiscretizedPLD:
    """Discretized Privacy Loss Distribution on a uniform log-loss grid ``k * dy``.

    Grid index ``i`` corresponds to log-privacy-loss ``y = (offset + i) * dy``.
    ``p_neg_inf`` tracks probability mass at ``-inf`` (contributes 0 to hockey-stick divergence).
    ``p_inf`` tracks probability mass at ``+inf`` (contributes 1 to hockey-stick divergence).
    """

    pmf: np.ndarray
    offset: int
    dy: float
    p_neg_inf: float = 0.0
    p_inf: float = 0.0
    pessimistic: bool = True

    def __post_init__(self) -> None:
        self.pmf = np.asarray(self.pmf, dtype=np.float64)
        if self.pmf.ndim != 1 or self.pmf.size == 0:
            raise ValueError("pmf must be a non-empty 1D array")
        if self.dy <= 0.0 or not math.isfinite(self.dy):
            raise ValueError(f"dy must be positive and finite, got {self.dy!r}")
        if np.any(self.pmf < 0.0):
            self.pmf = np.maximum(self.pmf, 0.0)
        self.p_neg_inf = max(0.0, float(self.p_neg_inf))
        self.p_inf = max(0.0, float(self.p_inf))

    @classmethod
    def identity(cls, dy: float = _DEFAULT_DY, pessimistic: bool = True) -> "DiscretizedPLD":
        """Point mass 1.0 at privacy loss 0 (zero privacy loss)."""
        return cls(pmf=np.array([1.0], dtype=np.float64), offset=0, dy=float(dy), pessimistic=pessimistic)

    def y_grid(self) -> np.ndarray:
        """Array of log-privacy-loss values corresponding to ``self.pmf`` bins."""
        return (self.offset + np.arange(self.pmf.size, dtype=np.float64)) * self.dy

    def trim_and_compress(
        self,
        tail_tol: float = _DEFAULT_TAIL_TOL,
        max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
    ) -> "DiscretizedPLD":
        """Trim negligible outer bins conservatively and coarsen by 2x if grid exceeds cap.

        Under ``pessimistic=True`` (upper bound):
        - Any trimmed lower-tail mass is placed at the new leftmost grid point ``left_idx * dy``
          so the distribution never shifts downward.
        - Any trimmed upper-tail mass is moved to ``p_inf`` (at ``+inf``).
        - Any 2x coarsening shifts odd bins upward by ``+dy`` onto the next even grid point.

        Under ``pessimistic=False`` (lower bound):
        - Any trimmed lower-tail mass is moved to ``p_neg_inf``.
        - Any trimmed upper-tail mass is placed at the new rightmost grid point.
        - Any 2x coarsening shifts odd bins downward by ``-dy`` onto the preceding even grid point.
        """
        pmf = self.pmf
        offset = int(self.offset)
        dy = float(self.dy)
        p_neg = float(self.p_neg_inf)
        p_inf = float(self.p_inf)

        # Remove exact/underflow outer zeros first without changing mass or values.
        nz = np.flatnonzero(pmf > 0.0)
        if nz.size == 0:
            return DiscretizedPLD(
                pmf=np.array([0.0], dtype=np.float64),
                offset=offset,
                dy=dy,
                p_neg_inf=p_neg,
                p_inf=p_inf,
                pessimistic=self.pessimistic,
            )
        first, last = int(nz[0]), int(nz[-1])
        pmf = pmf[first : last + 1].copy()
        offset += first

        # Trim ultra-small tails while tracking truncated mass conservatively.
        if tail_tol > 0.0 and pmf.size > 1:
            per_side_tol = 0.5 * tail_tol
            csum = np.cumsum(pmf)
            low_cut = int(np.searchsorted(csum, per_side_tol, side="right"))
            if low_cut > 0 and low_cut < pmf.size:
                dropped_low = float(pmf[:low_cut].sum())
                pmf = pmf[low_cut:].copy()
                offset += low_cut
                if self.pessimistic:
                    pmf[0] += dropped_low
                else:
                    p_neg += dropped_low

            rcsum = np.cumsum(pmf[::-1])[::-1]
            below = np.flatnonzero(rcsum <= per_side_tol)
            if below.size > 0 and int(below[0]) > 0:
                cut_idx = int(below[0])
                dropped_hi = float(pmf[cut_idx:].sum())
                pmf = pmf[:cut_idx].copy()
                if self.pessimistic:
                    p_inf += dropped_hi
                else:
                    pmf[-1] += dropped_hi

        # Coarsen conservatively by factors of 2 if grid exceeds max_grid_points.
        out = DiscretizedPLD(
            pmf=pmf,
            offset=offset,
            dy=dy,
            p_neg_inf=p_neg,
            p_inf=p_inf,
            pessimistic=self.pessimistic,
        )
        while out.pmf.size > max_grid_points:
            out = out._coarsen_by_two()
        return out

    def _coarsen_by_two(self) -> "DiscretizedPLD":
        """Halve grid resolution (dy -> 2*dy) while preserving conservative stochastic order."""
        pmf = self.pmf
        offset = int(self.offset)
        if offset % 2 != 0:
            pmf = np.concatenate([np.zeros(1, dtype=np.float64), pmf])
            offset -= 1
        if self.pessimistic:
            # Odd index 2k+1 moves UP to even index 2k+2.
            even = pmf[0::2]
            odd = pmf[1::2]
            out_len = max(even.size, odd.size + 1)
            merged = np.zeros(out_len, dtype=np.float64)
            merged[: even.size] += even
            merged[1 : 1 + odd.size] += odd
        else:
            # Odd index 2k+1 moves DOWN to even index 2k.
            if pmf.size % 2 != 0:
                pmf = np.concatenate([pmf, np.zeros(1, dtype=np.float64)])
            merged = pmf[0::2] + pmf[1::2]
        return DiscretizedPLD(
            pmf=merged,
            offset=offset // 2,
            dy=self.dy * 2.0,
            p_neg_inf=self.p_neg_inf,
            p_inf=self.p_inf,
            pessimistic=self.pessimistic,
        )

    def coarsen_to_dy(self, target_dy: float) -> "DiscretizedPLD":
        """Coarsen by factors of 2 until ``self.dy >= target_dy`` (exact lattice match)."""
        cur = self
        while cur.dy < target_dy * (1.0 - 1e-12):
            cur = cur._coarsen_by_two()
        return cur

    def convolve(
        self,
        other: "DiscretizedPLD",
        *,
        tail_tol: float = _DEFAULT_TAIL_TOL,
        max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
    ) -> "DiscretizedPLD":
        """Non-aliasing zero-padded FFT convolution of two independent PLDs."""
        if self.pessimistic != other.pessimistic:
            raise ValueError("Cannot convolve pessimistic and optimistic PLDs together.")
        if not math.isclose(self.dy, other.dy, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"Discretization intervals must match for convolution: {self.dy} vs {other.dy}")

        n_conv = self.pmf.size + other.pmf.size - 1
        n_fft = _next_pow2(n_conv)
        f1 = np.fft.rfft(self.pmf, n=n_fft)
        f2 = np.fft.rfft(other.pmf, n=n_fft)
        conv = np.fft.irfft(f1 * f2, n=n_fft)[:n_conv]
        conv = np.maximum(conv, 0.0)

        p_f1 = max(0.0, 1.0 - self.p_neg_inf - self.p_inf)
        p_f2 = max(0.0, 1.0 - other.p_neg_inf - other.p_inf)
        if self.pessimistic:
            # Treat (+inf) + (-inf) conservatively as +inf.
            p_inf_new = self.p_inf + (1.0 - self.p_inf) * other.p_inf
            p_neg_new = (1.0 - self.p_inf) * other.p_neg_inf + self.p_neg_inf * p_f2
        else:
            # Treat (+inf) + (-inf) optimistically as -inf.
            p_neg_new = self.p_neg_inf + (1.0 - self.p_neg_inf) * other.p_neg_inf
            p_inf_new = (1.0 - self.p_neg_inf) * other.p_inf + self.p_inf * p_f2

        # Preserve finite sum consistency against minor FFT rounding.
        target_finite = max(0.0, p_f1 * p_f2)
        cur_sum = float(conv.sum())
        if cur_sum > 0.0 and target_finite > 0.0:
            conv *= target_finite / cur_sum
        elif target_finite == 0.0:
            conv.fill(0.0)

        out = DiscretizedPLD(
            pmf=conv,
            offset=self.offset + other.offset,
            dy=self.dy,
            p_neg_inf=min(1.0, p_neg_new),
            p_inf=min(1.0, p_inf_new),
            pessimistic=self.pessimistic,
        )
        return out.trim_and_compress(tail_tol=tail_tol, max_grid_points=max_grid_points)

    def self_compose(
        self,
        num_steps: int,
        *,
        tail_tol: float = _DEFAULT_TAIL_TOL,
        max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
    ) -> "DiscretizedPLD":
        """Compose this PLD with itself ``num_steps`` times via binary exponentiation."""
        if num_steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {num_steps!r}")
        if num_steps == 0:
            return DiscretizedPLD.identity(dy=self.dy, pessimistic=self.pessimistic)
        if num_steps == 1:
            return self.trim_and_compress(tail_tol=tail_tol, max_grid_points=max_grid_points)

        result: Optional[DiscretizedPLD] = None
        power = self
        n = int(num_steps)
        per_op_tol = tail_tol / max(1, 2 * n.bit_length())
        while n > 0:
            if n & 1:
                if result is None:
                    result = power
                else:
                    if power.dy > result.dy:
                        result = result.coarsen_to_dy(power.dy)
                    p_step = power.coarsen_to_dy(result.dy) if result.dy > power.dy else power
                    result = result.convolve(
                        p_step, tail_tol=per_op_tol, max_grid_points=max_grid_points
                    )
            n >>= 1
            if n > 0:
                power = power.convolve(power, tail_tol=per_op_tol, max_grid_points=max_grid_points)
        assert result is not None
        return result

    def get_delta(self, epsilon: float) -> float:
        """Hockey-stick divergence delta(epsilon) = E[max(0, 1 - exp(epsilon - Y))]."""
        if epsilon < 0.0 or not math.isfinite(epsilon):
            raise ValueError(f"epsilon must be finite and >= 0, got {epsilon!r}")
        y_vals = self.y_grid()
        mask = y_vals > epsilon
        if not np.any(mask):
            return min(1.0, max(0.0, self.p_inf))
        diff = epsilon - y_vals[mask]
        # -expm1(diff) = 1 - exp(epsilon - y) > 0 stably for small and large negative diff
        weights = -np.expm1(diff)
        val = self.p_inf + float(np.dot(self.pmf[mask], weights))
        return min(1.0, max(0.0, val))

    def get_epsilon(self, delta: float, *, tol: float = 1e-7) -> float:
        """Smallest epsilon >= 0 with get_delta(epsilon) <= delta."""
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta!r}")
        if self.p_inf > delta:
            return math.inf
        if self.get_delta(0.0) <= delta:
            return 0.0
        lo, hi = 0.0, 1.0
        while self.get_delta(hi) > delta:
            lo = hi
            hi *= 2.0
            if hi > 1e6:
                return math.inf
        for _ in range(100):
            if hi - lo <= tol * max(1.0, hi):
                break
            mid = 0.5 * (lo + hi)
            if self.get_delta(mid) > delta:
                lo = mid
            else:
                hi = mid
        return hi


def _build_pld_from_cdf(
    cdf_fn,
    sf_fn,
    y_min: float,
    y_max: float,
    dy: float,
    *,
    pessimistic: bool = True,
    tail_tol: float = _DEFAULT_TAIL_TOL,
    max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
) -> DiscretizedPLD:
    """Build conservative upper or lower DiscretizedPLD from exact CDF/SF."""
    if not (math.isfinite(y_min) and math.isfinite(y_max) and y_max >= y_min):
        raise ValueError(f"Invalid PLD support [{y_min}, {y_max}]")
    eff_dy = float(dy)
    span = y_max - y_min
    max_pts = max(16, (max_grid_points // 2) - 2)
    while span > 0.0 and int(math.ceil(span / eff_dy)) + 2 > max_pts:
        eff_dy *= 2.0

    k_min = int(math.floor(y_min / eff_dy))
    k_max = int(math.ceil(y_max / eff_dy))
    if k_max <= k_min:
        k_max = k_min + 1

    grid_k = np.arange(k_min, k_max + 1, dtype=np.int64)
    y_pts = grid_k.astype(np.float64) * eff_dy
    m = y_pts.size

    cdfs = np.array([cdf_fn(float(y)) for y in y_pts], dtype=np.float64)
    sfs = np.array([sf_fn(float(y)) for y in y_pts], dtype=np.float64)
    cdfs = np.clip(cdfs, 0.0, 1.0)
    sfs = np.clip(sfs, 0.0, 1.0)

    # Use SF differences in the upper half to prevent catastrophic cancellation in far tails.
    diffs = np.empty(m - 1, dtype=np.float64)
    for i in range(m - 1):
        if cdfs[i + 1] <= 0.5:
            diffs[i] = max(0.0, cdfs[i + 1] - cdfs[i])
        else:
            diffs[i] = max(0.0, sfs[i] - sfs[i + 1])

    left_mass = float(cdfs[0])
    right_mass = float(sfs[-1])

    if pessimistic:
        pmf = np.zeros(m, dtype=np.float64)
        pmf[0] = left_mass
        pmf[1:] = diffs
        p_neg = 0.0
        p_inf = right_mass
        offset = k_min
    else:
        pmf = np.zeros(m, dtype=np.float64)
        pmf[:-1] = diffs
        pmf[-1] = right_mass
        p_neg = left_mass
        p_inf = 0.0
        offset = k_min

    return DiscretizedPLD(
        pmf=pmf,
        offset=offset,
        dy=eff_dy,
        p_neg_inf=p_neg,
        p_inf=p_inf,
        pessimistic=pessimistic,
    ).trim_and_compress(tail_tol=tail_tol, max_grid_points=max_grid_points)


class GaussianPLD:
    """Privacy Loss Distribution for the non-subsampled Gaussian mechanism (q = 1)."""

    def __init__(
        self,
        noise_multiplier: float,
        *,
        discretization_interval: float = _DEFAULT_DY,
        tail_truncation_tol: float = _DEFAULT_TAIL_TOL,
        max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
        pessimistic: bool = True,
    ) -> None:
        if not (math.isfinite(noise_multiplier) and noise_multiplier > 0.0):
            raise ValueError(f"noise_multiplier must be > 0 and finite, got {noise_multiplier!r}")
        if not (math.isfinite(discretization_interval) and discretization_interval > 0.0):
            raise ValueError(f"discretization_interval must be > 0, got {discretization_interval!r}")
        self.sigma = float(noise_multiplier)
        self.dy = float(discretization_interval)
        self.tail_tol = float(tail_truncation_tol)
        self.max_grid_points = int(max_grid_points)
        self.pessimistic = bool(pessimistic)

    def to_discretized_pld(self, dy: Optional[float] = None) -> DiscretizedPLD:
        sigma = self.sigma
        mean = 0.5 / (sigma * sigma)
        std = 1.0 / sigma
        z_bound = _SIGMA_TAIL_Z
        y_min = mean - z_bound * std
        y_max = mean + z_bound * std

        def cdf_fn(y: float) -> float:
            return _norm_cdf(sigma * (y - mean))

        def sf_fn(y: float) -> float:
            return _norm_sf(sigma * (y - mean))

        return _build_pld_from_cdf(
            cdf_fn,
            sf_fn,
            y_min,
            y_max,
            self.dy if dy is None else float(dy),
            pessimistic=self.pessimistic,
            tail_tol=self.tail_tol,
            max_grid_points=self.max_grid_points,
        )


class SubsampledGaussianPLD:
    """Privacy Loss Distribution for the Poisson-subsampled Gaussian mechanism (0 < q <= 1).

    Computes both add-direction P = (1-q)N(0, sigma^2) + q N(1, sigma^2) vs Q = N(0, sigma^2)
    and remove-direction P = N(0, sigma^2) vs Q = (1-q)N(0, sigma^2) + q N(1, sigma^2),
    and takes the worst-case (max) hockey-stick divergence across both directions unless
    ``direction`` is restricted.
    """

    def __init__(
        self,
        sample_rate: float,
        noise_multiplier: float,
        *,
        discretization_interval: float = _DEFAULT_DY,
        tail_truncation_tol: float = _DEFAULT_TAIL_TOL,
        max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
        pessimistic: bool = True,
    ) -> None:
        if not (0.0 < sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate!r}")
        if not (math.isfinite(noise_multiplier) and noise_multiplier > 0.0):
            raise ValueError(f"noise_multiplier must be > 0 and finite, got {noise_multiplier!r}")
        if not (math.isfinite(discretization_interval) and discretization_interval > 0.0):
            raise ValueError(f"discretization_interval must be > 0, got {discretization_interval!r}")
        self.q = float(sample_rate)
        self.sigma = float(noise_multiplier)
        self.dy = float(discretization_interval)
        self.tail_tol = float(tail_truncation_tol)
        self.max_grid_points = int(max_grid_points)
        self.pessimistic = bool(pessimistic)

    def _x_threshold(self, abs_loss: float) -> float:
        """Inverse privacy loss threshold x(y) where log((1-q) + q exp((2x-1)/(2*sigma^2))) = abs_loss."""
        y0 = math.log1p(-self.q)
        diff = abs_loss - y0
        if diff <= 0.0:
            return -math.inf
        if diff > 50.0:
            log_ratio = diff + y0 - math.log(self.q)
        else:
            log_ratio = math.log(math.expm1(diff)) + y0 - math.log(self.q)
        return 0.5 + (self.sigma * self.sigma) * log_ratio

    def add_pld(self, dy: Optional[float] = None) -> DiscretizedPLD:
        if self.q == 1.0:
            return GaussianPLD(
                self.sigma,
                discretization_interval=self.dy if dy is None else float(dy),
                tail_truncation_tol=self.tail_tol,
                max_grid_points=self.max_grid_points,
                pessimistic=self.pessimistic,
            ).to_discretized_pld()
        q, sigma = self.q, self.sigma
        y_min = math.log1p(-q)
        x_max = 1.0 + _SIGMA_TAIL_Z * sigma
        exponent = (2.0 * x_max - 1.0) / (2.0 * sigma * sigma)
        if exponent > 50.0:
            y_max = math.log(q) + exponent
        else:
            y_max = math.log((1.0 - q) + q * math.exp(exponent))

        def cdf_fn(y: float) -> float:
            if y <= y_min:
                return 0.0
            x = self._x_threshold(y)
            return (1.0 - q) * _norm_cdf(x / sigma) + q * _norm_cdf((x - 1.0) / sigma)

        def sf_fn(y: float) -> float:
            if y <= y_min:
                return 1.0
            x = self._x_threshold(y)
            return (1.0 - q) * _norm_sf(x / sigma) + q * _norm_sf((x - 1.0) / sigma)

        return _build_pld_from_cdf(
            cdf_fn,
            sf_fn,
            y_min,
            y_max,
            self.dy if dy is None else float(dy),
            pessimistic=self.pessimistic,
            tail_tol=self.tail_tol,
            max_grid_points=self.max_grid_points,
        )

    def remove_pld(self, dy: Optional[float] = None) -> DiscretizedPLD:
        if self.q == 1.0:
            return GaussianPLD(
                self.sigma,
                discretization_interval=self.dy if dy is None else float(dy),
                tail_truncation_tol=self.tail_tol,
                max_grid_points=self.max_grid_points,
                pessimistic=self.pessimistic,
            ).to_discretized_pld()
        q, sigma = self.q, self.sigma
        y_max = -math.log1p(-q)
        x_min_thresh = _SIGMA_TAIL_Z * sigma
        exponent = (2.0 * x_min_thresh - 1.0) / (2.0 * sigma * sigma)
        if exponent > 50.0:
            y_min = -(math.log(q) + exponent)
        else:
            y_min = -math.log((1.0 - q) + q * math.exp(exponent))
        if y_min > y_max:
            y_min = y_max

        def cdf_fn(y: float) -> float:
            if y >= y_max:
                return 1.0
            x = self._x_threshold(-y)
            return _norm_cdf(-x / sigma)

        def sf_fn(y: float) -> float:
            if y >= y_max:
                return 0.0
            x = self._x_threshold(-y)
            return _norm_sf(-x / sigma)

        return _build_pld_from_cdf(
            cdf_fn,
            sf_fn,
            y_min,
            y_max,
            self.dy if dy is None else float(dy),
            pessimistic=self.pessimistic,
            tail_tol=self.tail_tol,
            max_grid_points=self.max_grid_points,
        )


class PLDAccountant:
    """FFT-based Privacy Loss Distribution (PLD) accountant for heterogeneous FL rounds.

    Tracks both the add and remove adjacency directions under Poisson subsampling
    and always reports the conservative worst-case bound across both.
    """

    def __init__(
        self,
        value_discretization_interval: float = _DEFAULT_DY,
        *,
        tail_truncation_tol: float = _DEFAULT_TAIL_TOL,
        max_grid_points: int = _DEFAULT_MAX_GRID_POINTS,
        pessimistic: bool = True,
    ) -> None:
        if not (math.isfinite(value_discretization_interval) and value_discretization_interval > 0.0):
            raise ValueError(
                f"value_discretization_interval must be positive and finite, got {value_discretization_interval!r}"
            )
        self.dy = float(value_discretization_interval)
        self.tail_tol = float(tail_truncation_tol)
        self.max_grid_points = int(max_grid_points)
        self.pessimistic = bool(pessimistic)
        self._add_pld: DiscretizedPLD = DiscretizedPLD.identity(dy=self.dy, pessimistic=self.pessimistic)
        self._remove_pld: DiscretizedPLD = DiscretizedPLD.identity(dy=self.dy, pessimistic=self.pessimistic)
        self._steps: int = 0

    def reset(self) -> None:
        self._add_pld = DiscretizedPLD.identity(dy=self.dy, pessimistic=self.pessimistic)
        self._remove_pld = DiscretizedPLD.identity(dy=self.dy, pessimistic=self.pessimistic)
        self._steps = 0

    @property
    def steps(self) -> int:
        return self._steps

    def step(self, noise_multiplier: float, sample_rate: float = 1.0, num_steps: int = 1) -> None:
        """Compose ``num_steps`` rounds of (Subsampled) Gaussian Mechanism."""
        if not (0.0 <= sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in [0, 1], got {sample_rate!r}")
        if not (math.isfinite(noise_multiplier) and noise_multiplier > 0.0):
            raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier!r}")
        if num_steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {num_steps!r}")
        if num_steps == 0 or sample_rate == 0.0:
            return

        if sample_rate == 1.0:
            step_add = GaussianPLD(
                noise_multiplier,
                discretization_interval=self._add_pld.dy,
                tail_truncation_tol=self.tail_tol,
                max_grid_points=self.max_grid_points,
                pessimistic=self.pessimistic,
            ).to_discretized_pld(dy=self._add_pld.dy)
            composed_add = step_add.self_compose(
                num_steps, tail_tol=self.tail_tol, max_grid_points=self.max_grid_points
            )
            composed_rem = composed_add
        else:
            sgm = SubsampledGaussianPLD(
                sample_rate,
                noise_multiplier,
                discretization_interval=self._add_pld.dy,
                tail_truncation_tol=self.tail_tol,
                max_grid_points=self.max_grid_points,
                pessimistic=self.pessimistic,
            )
            composed_add = sgm.add_pld(dy=self._add_pld.dy).self_compose(
                num_steps, tail_tol=self.tail_tol, max_grid_points=self.max_grid_points
            )
            composed_rem = sgm.remove_pld(dy=self._remove_pld.dy).self_compose(
                num_steps, tail_tol=self.tail_tol, max_grid_points=self.max_grid_points
            )

        # Harmonize dy if previous or new compositions coarsened the lattice.
        composed_add = composed_add.coarsen_to_dy(self._add_pld.dy)
        composed_rem = composed_rem.coarsen_to_dy(self._remove_pld.dy)

        if self._steps == 0:
            self._add_pld = composed_add
            self._remove_pld = composed_rem
        else:
            self._add_pld = self._add_pld.coarsen_to_dy(composed_add.dy)
            self._remove_pld = self._remove_pld.coarsen_to_dy(composed_rem.dy)
            self._add_pld = self._add_pld.convolve(
                composed_add, tail_tol=self.tail_tol, max_grid_points=self.max_grid_points
            )
            self._remove_pld = self._remove_pld.convolve(
                composed_rem, tail_tol=self.tail_tol, max_grid_points=self.max_grid_points
            )
        self._steps += int(num_steps)

    def get_delta(self, epsilon: float) -> float:
        """Worst-case delta(epsilon) across add and remove adjacency directions."""
        return max(self._add_pld.get_delta(epsilon), self._remove_pld.get_delta(epsilon))

    def get_epsilon(self, delta: float, *, tol: float = 1e-7) -> float:
        """Worst-case epsilon(delta) across add and remove adjacency directions."""
        return max(
            self._add_pld.get_epsilon(delta, tol=tol),
            self._remove_pld.get_epsilon(delta, tol=tol),
        )

    def get_privacy_spent(self, delta: float, *, tol: float = 1e-7) -> float:
        """Alias for ``get_epsilon(delta)``."""
        return self.get_epsilon(delta, tol=tol)

    @property
    def tail_truncation_mass(self) -> Dict[str, float]:
        """Explicitly tracked upper/lower truncated mass across add and remove PLDs."""
        return {
            "add_p_inf": float(self._add_pld.p_inf),
            "add_p_neg_inf": float(self._add_pld.p_neg_inf),
            "remove_p_inf": float(self._remove_pld.p_inf),
            "remove_p_neg_inf": float(self._remove_pld.p_neg_inf),
        }


def pld_delta(
    epsilon: float,
    q: float,
    noise_multiplier: float,
    steps: int,
    *,
    discretization_interval: float = _DEFAULT_DY,
    pessimistic: bool = True,
) -> float:
    """Compute delta(epsilon) for ``steps`` rounds of (q, noise_multiplier)-SGM via PLD."""
    acct = PLDAccountant(value_discretization_interval=discretization_interval, pessimistic=pessimistic)
    acct.step(noise_multiplier=noise_multiplier, sample_rate=q, num_steps=steps)
    return acct.get_delta(epsilon)


def pld_epsilon(
    q: float,
    noise_multiplier: float,
    steps: int,
    delta: float,
    *,
    discretization_interval: float = _DEFAULT_DY,
    pessimistic: bool = True,
    tol: float = 1e-7,
) -> float:
    """Compute epsilon(delta) for ``steps`` rounds of (q, noise_multiplier)-SGM via PLD."""
    acct = PLDAccountant(value_discretization_interval=discretization_interval, pessimistic=pessimistic)
    acct.step(noise_multiplier=noise_multiplier, sample_rate=q, num_steps=steps)
    return acct.get_epsilon(delta, tol=tol)


def calibrate_noise_multiplier(
    target_epsilon: float,
    q: float,
    steps: int,
    delta: float,
    *,
    discretization_interval: float = _DEFAULT_DY,
    z_min: float = 1e-3,
    z_max: float = 1e6,
    tol: float = 1e-6,
) -> float:
    """Smallest noise multiplier z such that conservative PLD reports epsilon <= target_epsilon."""
    if not (math.isfinite(target_epsilon) and target_epsilon > 0.0):
        raise ValueError(f"target_epsilon must be > 0 and finite, got {target_epsilon!r}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta!r}")
    if not (0.0 < q <= 1.0):
        raise ValueError(f"q must be in (0, 1], got {q!r}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")

    def eps_at(z: float) -> float:
        return pld_epsilon(
            q=q,
            noise_multiplier=z,
            steps=steps,
            delta=delta,
            discretization_interval=discretization_interval,
            pessimistic=True,
        )

    if eps_at(z_max) > target_epsilon:
        raise ValueError(
            f"target_epsilon={target_epsilon} is infeasible for q={q}, steps={steps}, "
            f"delta={delta} with z up to {z_max:g}."
        )
    if eps_at(z_min) <= target_epsilon:
        return float(z_min)

    lo, hi = float(z_min), float(z_max)
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if eps_at(mid) <= target_epsilon:
            hi = mid
        else:
            lo = mid
        if hi / lo <= 1.0 + tol:
            break
    return hi


pld_required_noise_multiplier = calibrate_noise_multiplier


def cross_validate_accountants(
    q: float,
    noise_multiplier: float,
    steps: int,
    delta: float,
    *,
    discretization_interval: float = _DEFAULT_DY,
) -> Dict[str, Optional[float]]:
    """Cross-validate PLD against RDP (and exact GDP when q == 1).

    Returns a summary dict comparing upper/lower PLD bounds, RDP classic epsilon,
    and exact GDP epsilon (when q == 1).
    """
    from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon as rdp_get_epsilon

    rdp_eps, rdp_order = rdp_get_epsilon(compute_rdp(q, noise_multiplier, steps), delta)
    pld_upper = pld_epsilon(
        q, noise_multiplier, steps, delta,
        discretization_interval=discretization_interval, pessimistic=True,
    )
    pld_lower = pld_epsilon(
        q, noise_multiplier, steps, delta,
        discretization_interval=discretization_interval, pessimistic=False,
    )
    gdp_eps: Optional[float] = None
    pld_vs_gdp_gap: Optional[float] = None
    if math.isclose(q, 1.0):
        from fedlearn.privacy.gdp_accountant import gdp_epsilon

        gdp_eps = float(gdp_epsilon(noise_multiplier, steps, delta))
        pld_vs_gdp_gap = float(pld_upper - gdp_eps)

    return {
        "q": float(q),
        "noise_multiplier": float(noise_multiplier),
        "steps": int(steps),
        "delta": float(delta),
        "pld_epsilon_upper": float(pld_upper),
        "pld_epsilon_lower": float(pld_lower),
        "rdp_epsilon": float(rdp_eps),
        "rdp_best_order": float(rdp_order),
        "gdp_epsilon": gdp_eps,
        "rdp_conservatism_over_pld": float(rdp_eps - pld_upper),
        "pld_discretization_gap": float(pld_upper - pld_lower),
        "pld_vs_gdp_gap": pld_vs_gdp_gap,
    }
