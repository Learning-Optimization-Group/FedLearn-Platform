"""Privacy Auditing Suite: Canary Audit, One-Run f-DP Auditor, Order-Statistic Boundary Witness,
Statistical Power Calculator, and Lightweight Gradient-Inversion Diagnostic.

References:
    - Andrew, G., Kairouz, P., Oh, S., Oprea, A., McMahan, H. B., & Suriyakumar, V. (2024).
      One-shot Empirical Privacy Estimation for Federated Learning. ICLR 2024.
    - Mahloujifar, S., Melis, L., & Chaudhuri, K. (2025).
      Auditing f-Differential Privacy in One Run. ICML 2025.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fedlearn.privacy.gdp_accountant import gdp_delta

__all__ = [
    "BoundaryWitnessGenerator",
    "GradientInversionDiagnostic",
    "OneRunFDPAuditResult",
    "audit_power",
    "canary_audit",
    "empirical_tradeoff_curve",
    "gdp_epsilon_for_mu",
    "norm_cdf",
    "norm_ppf",
    "one_run_fdp_audit",
    "required_audit_samples",
]

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) via stdlib math.erf."""
    return 0.5 * (1.0 + math.erf(float(x) / _SQRT2))


def norm_ppf(p: float) -> float:
    """Standard normal inverse CDF Phi^{-1}(p) (Wichura AS241 + Newton refinement, no scipy)."""
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError(f"probability p must be in (0, 1), got {p!r}")

    q = p - 0.5
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
                   + 6.7265770927008700853e4) * r + 4.5921953931549871457e4) * r
                  + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r
                 + 1.3314166789178437745e2) * r + 3.3871328727963666080e0) * q
        den = (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
                   + 3.9307895800092710610e4) * r + 2.1213794301586595867e4) * r
                  + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r
                 + 4.2313330701600911252e1) * r + 1.0)
        x = num / den
    else:
        r = p if q < 0.0 else (1.0 - p)
        s = math.sqrt(-math.log(r))
        if s <= 5.0:
            s -= 1.6
            num = (((((((7.74545014278341407640e-4 * s + 2.27238449892691845833e-2) * s
                       + 2.41780725177450611770e-1) * s + 1.27045825245236838258e0) * s
                      + 3.64784832476320460504e0) * s + 5.76949722146069140550e0) * s
                     + 4.63033784615654529590e0) * s + 1.42343711074968357734e0)
            den = (((((((1.05075007164441684324e-9 * s + 5.47593808499534494600e-4) * s
                       + 1.51986665636164571966e-2) * s + 1.48103976427480074590e-1) * s
                      + 6.89767334985100004550e-1) * s + 1.67638483018380384930e0) * s
                     + 2.05319162663775882187e0) * s + 1.0)
        else:
            s -= 5.0
            num = (((((((2.01033439929228813265e-7 * s + 2.71155556874348757815e-5) * s
                       + 1.24266094738807843860e-3) * s + 2.65321895265761230930e-2) * s
                      + 2.96560571828504891230e-1) * s + 1.78482653991729133580e0) * s
                     + 5.46378491116411436990e0) * s + 6.65790464350110377720e0)
            den = (((((((2.04426310338993978564e-15 * s + 1.42151175831644588870e-7) * s
                       + 1.84631831751005468180e-5) * s + 7.86869131145613259100e-4) * s
                      + 1.48753612908506148525e-2) * s + 1.36929880922735805310e-1) * s
                     + 5.99832206555887937690e-1) * s + 1.0)
        x = num / den
        if q < 0.0:
            x = -x

    # Two Newton-Raphson steps using exact erf/erfc CDF for near-machine-epsilon precision.
    for _ in range(2):
        err = norm_cdf(x) - p
        pdf = _INV_SQRT2PI * math.exp(-0.5 * x * x)
        if pdf > 0.0:
            x -= err / pdf
    return x


def gdp_epsilon_for_mu(mu: float, delta: float, *, tol: float = 1e-10) -> float:
    """The smallest epsilon with delta(epsilon) <= ``delta`` for mu-GDP (0 when mu <= 0)."""
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta!r}")
    if mu <= 0.0 or gdp_delta(0.0, mu) <= delta:
        return 0.0
    lo, hi = 0.0, 1.0
    while gdp_delta(hi, mu) > delta:
        lo, hi = hi, hi * 2.0
        if hi > 1e6:
            return math.inf
    while hi - lo > tol * max(1.0, hi):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if gdp_delta(mid, mu) > delta else (lo, mid)
    return hi


def canary_audit(inserted: Sequence[float], unseen: Sequence[float], delta: float, *,
                 bootstrap: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """Empirical mu and epsilon from inserted-canary and unseen-direction scores.

    Returns the point estimates plus a percentile-bootstrap 95% interval that resamples both
    score sets. Needs at least 2 scores in each set.
    """
    a = np.asarray(inserted, dtype=np.float64)
    b = np.asarray(unseen, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        raise ValueError("canary_audit needs at least 2 inserted and 2 unseen scores")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("canary_audit scores must be finite")

    def mu_of(x: np.ndarray, y: np.ndarray) -> float:
        sd = float(y.std(ddof=1))
        return float((x.mean() - y.mean()) / sd) if sd > 0 else math.inf

    mu = mu_of(a, b)
    rng = np.random.default_rng(seed)
    draws = np.array([mu_of(rng.choice(a, a.size), rng.choice(b, b.size)) for _ in range(bootstrap)])
    lo, hi = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
    return {
        "mu": mu, "mu_interval95": [lo, hi],
        "epsilon": gdp_epsilon_for_mu(mu, delta),
        "epsilon_interval95": [gdp_epsilon_for_mu(lo, delta), gdp_epsilon_for_mu(hi, delta)],
        "inserted": int(a.size), "unseen": int(b.size), "delta": float(delta),
        "inserted_sd_over_unseen_sd": float(a.std(ddof=1) / b.std(ddof=1)) if b.std(ddof=1) > 0 else math.inf,
    }


def _lower_convex_hull(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Compute the lower convex hull of (alpha, beta) points on [0, 1] x [0, 1]."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    # Keep minimum y for identical x
    dedup: List[Tuple[float, float]] = []
    for x, y in pts:
        if dedup and math.isclose(dedup[-1][0], x, abs_tol=1e-15):
            if y < dedup[-1][1]:
                dedup[-1] = (x, y)
        else:
            dedup.append((x, y))

    hull: List[Tuple[float, float]] = []
    for p in dedup:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            # Cross product <= 0 means non-convex turn -> pop middle
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append(p)
    # Enforce monotone non-increasing beta(alpha)
    out: List[Tuple[float, float]] = []
    best_y = 1.0
    for x, y in hull:
        best_y = min(best_y, max(0.0, min(1.0, y)))
        out.append((max(0.0, min(1.0, x)), best_y))
    return out


def _eval_piecewise_linear(hull: Sequence[Tuple[float, float]], alpha_vals: np.ndarray) -> np.ndarray:
    xs = np.array([p[0] for p in hull], dtype=np.float64)
    ys = np.array([p[1] for p in hull], dtype=np.float64)
    return np.interp(alpha_vals, xs, ys)


def empirical_tradeoff_curve(
    inserted: Sequence[float],
    unseen: Sequence[float],
    *,
    confidence: Optional[float] = None,
    direction: str = "greater",
    alpha_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Estimate empirical f-DP trade-off curve (alpha, beta(alpha)) from one-run scores.

    Sweeps decision thresholds over ``inserted`` (H1) and ``unseen`` (H0) scores, constructs
    the lower convex hull of empirical (alpha, beta) pairs, and optionally adds a simultaneous
    DKW confidence upper envelope for finite-sample lower-bound privacy auditing.
    """
    s1 = np.asarray(inserted, dtype=np.float64)
    s0 = np.asarray(unseen, dtype=np.float64)
    if s1.size < 2 or s0.size < 2:
        raise ValueError("empirical_tradeoff_curve needs at least 2 inserted and 2 unseen scores")
    if not (np.isfinite(s1).all() and np.isfinite(s0).all()):
        raise ValueError("scores must be finite")
    if direction not in ("greater", "less", "two_sided"):
        raise ValueError(f"direction must be 'greater', 'less', or 'two_sided', got {direction!r}")

    if direction == "less":
        s1, s0 = -s1, -s0
    elif direction == "two_sided":
        center = float(np.mean(s0))
        s1 = np.abs(s1 - center)
        s0 = np.abs(s0 - center)

    s0_sorted = np.sort(s0)
    s1_sorted = np.sort(s1)
    m0, m1 = float(s0.size), float(s1.size)

    thresholds = np.unique(np.concatenate([s0_sorted, s1_sorted]))
    # Reject H0 if score > tau -> alpha = P_0[S > tau], beta = P_1[S <= tau]
    idx0 = np.searchsorted(s0_sorted, thresholds, side="right")
    idx1 = np.searchsorted(s1_sorted, thresholds, side="right")
    alphas = (m0 - idx0) / m0
    betas = idx1 / m1

    raw_pts = [(0.0, 1.0), (1.0, 0.0)] + list(zip(alphas.tolist(), betas.tolist()))
    hull = _lower_convex_hull(raw_pts)

    grid = (
        np.linspace(0.0, 1.0, 101)
        if alpha_grid is None
        else np.asarray(alpha_grid, dtype=np.float64)
    )
    beta_grid = _eval_piecewise_linear(hull, grid)

    out: Dict[str, Any] = {
        "alphas": grid,
        "betas": beta_grid,
        "hull_alphas": np.array([p[0] for p in hull], dtype=np.float64),
        "hull_betas": np.array([p[1] for p in hull], dtype=np.float64),
    }

    if confidence is not None:
        if not (0.0 < confidence < 1.0):
            raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
        gamma = 1.0 - float(confidence)
        dkw_0 = math.sqrt(math.log(4.0 / gamma) / (2.0 * m0))
        dkw_1 = math.sqrt(math.log(4.0 / gamma) / (2.0 * m1))
        # Upper-bounded error rates (simultaneous across all thresholds) -> conservative privacy lower bound
        ub_pts = [(0.0, 1.0), (1.0, 0.0)] + [
            (min(1.0, float(a) + dkw_0), min(1.0, float(b) + dkw_1))
            for a, b in zip(alphas.tolist(), betas.tolist())
        ]
        ub_hull = _lower_convex_hull(ub_pts)
        out["dkw_margin_unseen"] = dkw_0
        out["dkw_margin_inserted"] = dkw_1
        out["upper_alphas"] = grid
        out["upper_betas"] = _eval_piecewise_linear(ub_hull, grid)
        out["upper_hull_alphas"] = np.array([p[0] for p in ub_hull], dtype=np.float64)
        out["upper_hull_betas"] = np.array([p[1] for p in ub_hull], dtype=np.float64)

    return out


@dataclass(frozen=True)
class OneRunFDPAuditResult:
    """Result of One-Run f-DP Trade-off Curve auditing (Mahloujifar et al., ICML '25)."""

    mu_empirical: float
    mu_lower_bound: float
    epsilon_from_mu: float
    epsilon_lower_bound: float
    epsilon_nonparametric: float
    delta: float
    confidence: float
    alpha_grid: np.ndarray
    beta_empirical: np.ndarray
    beta_confidence_upper: np.ndarray
    mu_per_alpha: np.ndarray
    inserted_count: int
    unseen_count: int

    def delta_at_epsilon(self, epsilon: float) -> float:
        """Non-parametric empirical delta(epsilon) = sup_alpha (1 - beta(alpha) - e^eps * alpha)."""
        if epsilon < 0.0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon!r}")
        scale = math.inf if epsilon > 709.0 else math.exp(epsilon)
        if math.isinf(scale):
            vals = np.where(self.alpha_grid == 0.0, 1.0 - self.beta_empirical, -math.inf)
        else:
            vals = 1.0 - self.beta_empirical - scale * self.alpha_grid
        return float(max(0.0, float(np.max(vals))))


def _mu_from_tradeoff_points(alphas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """Compute implied mu = Phi^{-1}(1 - alpha) - Phi^{-1}(beta) on interior points."""
    mus = []
    for a, b in zip(alphas, betas):
        if 0.01 <= a <= 0.85 and 1e-12 < b < (1.0 - a) and b < 0.99:
            mu_val = norm_ppf(1.0 - float(a)) - norm_ppf(float(b))
            if math.isfinite(mu_val):
                mus.append(max(0.0, mu_val))
    return np.asarray(mus, dtype=np.float64)


def one_run_fdp_audit(
    inserted: Sequence[float],
    unseen: Sequence[float],
    delta: float,
    *,
    confidence: float = 0.95,
    alpha_grid: Optional[Sequence[float]] = None,
    direction: str = "greater",
) -> OneRunFDPAuditResult:
    """Audit empirical privacy via One-Run f-DP trade-off curve (Mahloujifar et al., ICML '25).

    Unlike Clopper-Pearson (epsilon, delta) auditing which saturates at small delta or
    moderate sample sizes, extracting mu_emp across the well-powered interior of the
    empirical (alpha, beta(alpha)) curve avoids epsilon saturation while providing a
    simultaneous DKW confidence lower bound on (mu, epsilon) and a dual (eps, delta) envelope.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta!r}")
    grid = (
        np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float64)
        if alpha_grid is None
        else np.asarray(alpha_grid, dtype=np.float64)
    )
    curve = empirical_tradeoff_curve(
        inserted, unseen, confidence=confidence, direction=direction, alpha_grid=grid
    )
    beta_emp = curve["betas"]
    beta_ub = curve["upper_betas"]

    mus_emp = _mu_from_tradeoff_points(grid, beta_emp)
    mu_emp = float(np.median(mus_emp)) if mus_emp.size > 0 else 0.0

    # Simultaneous DKW band permits taking supremum over all interior points at fixed confidence
    lb_alphas = np.concatenate([grid, curve["upper_hull_alphas"]])
    lb_betas = np.concatenate([beta_ub, curve["upper_hull_betas"]])
    mus_lb = _mu_from_tradeoff_points(lb_alphas, lb_betas)
    mu_lb = float(np.max(mus_lb)) if mus_lb.size > 0 else 0.0

    # Non-parametric dual epsilon(delta) from empirical hull
    h_a = curve["hull_alphas"]
    h_b = curve["hull_betas"]

    def dual_delta(eps: float) -> float:
        if eps > 709.0:
            zero_mask = h_a == 0.0
            if not np.any(zero_mask):
                return 0.0
            return float(max(0.0, float(np.max(1.0 - h_b[zero_mask]))))
        scale = math.exp(eps)
        return float(max(0.0, float(np.max(1.0 - h_b - scale * h_a))))

    if dual_delta(0.0) <= delta:
        eps_np = 0.0
    elif np.any((h_a == 0.0) & ((1.0 - h_b) > delta)):
        eps_np = math.inf
    else:
        lo_e, hi_e = 0.0, 1.0
        while hi_e < 709.0 and dual_delta(hi_e) > delta:
            lo_e = hi_e
            hi_e = min(709.0, hi_e * 2.0)
            if hi_e == lo_e:
                break
        if dual_delta(hi_e) > delta:
            eps_np = math.inf
        else:
            for _ in range(60):
                mid = 0.5 * (lo_e + hi_e)
                if dual_delta(mid) > delta:
                    lo_e = mid
                else:
                    hi_e = mid
            eps_np = hi_e

    return OneRunFDPAuditResult(
        mu_empirical=mu_emp,
        mu_lower_bound=mu_lb,
        epsilon_from_mu=gdp_epsilon_for_mu(mu_emp, delta),
        epsilon_lower_bound=gdp_epsilon_for_mu(mu_lb, delta),
        epsilon_nonparametric=eps_np,
        delta=float(delta),
        confidence=float(confidence),
        alpha_grid=grid,
        beta_empirical=beta_emp,
        beta_confidence_upper=beta_ub,
        mu_per_alpha=mus_emp,
        inserted_count=len(inserted),
        unseen_count=len(unseen),
    )


def audit_power(
    mu_true: float,
    mu_claimed: float = 0.0,
    *,
    num_inserted: int = 100,
    num_unseen: Optional[int] = None,
    alpha: float = 0.05,
    two_sided: bool = False,
) -> float:
    """Compute statistical power for detecting mu_true > mu_claimed using pure math.erf/norm_ppf.

    When ``num_unseen`` is None, models a one-sample / known-null-distribution test
    (SE = 1 / sqrt(num_inserted)); otherwise two-sample SE = sqrt(1/n1 + 1/n0).
    """
    if num_inserted < 1:
        raise ValueError(f"num_inserted must be >= 1, got {num_inserted!r}")
    if num_unseen is not None and num_unseen < 1:
        raise ValueError(f"num_unseen must be >= 1 when provided, got {num_unseen!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    se = math.sqrt(1.0 / float(num_inserted) + (0.0 if num_unseen is None else 1.0 / float(num_unseen)))
    delta_mu = float(mu_true) - float(mu_claimed)
    if two_sided:
        z_crit = norm_ppf(1.0 - 0.5 * alpha)
        ncp = delta_mu / se
        return min(1.0, max(0.0, norm_cdf(ncp - z_crit) + norm_cdf(-ncp - z_crit)))
    z_crit = norm_ppf(1.0 - alpha)
    return min(1.0, max(0.0, norm_cdf(delta_mu / se - z_crit)))


def required_audit_samples(
    mu_true: float,
    mu_claimed: float = 0.0,
    *,
    alpha: float = 0.05,
    power: float = 0.90,
    unseen_ratio: float = 1.0,
    two_sided: bool = False,
) -> int:
    """Minimum number of inserted canary samples to detect mu_true > mu_claimed at target power."""
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        raise ValueError(f"alpha and power must be in (0, 1), got alpha={alpha!r}, power={power!r}")
    delta_mu = float(mu_true) - float(mu_claimed)
    if delta_mu <= 0.0:
        raise ValueError(f"mu_true ({mu_true}) must exceed mu_claimed ({mu_claimed})")
    if unseen_ratio <= 0.0:
        raise ValueError(f"unseen_ratio must be > 0 (or math.inf), got {unseen_ratio!r}")

    var_factor = 1.0 if math.isinf(unseen_ratio) else (1.0 + 1.0 / float(unseen_ratio))
    z_alpha = norm_ppf(1.0 - (0.5 * alpha if two_sided else alpha))
    z_power = norm_ppf(power)
    n_req = var_factor * ((z_alpha + z_power) / delta_mu) ** 2
    return int(math.ceil(n_req))


class BoundaryWitnessGenerator:
    """Order-statistic boundary-witness generator targeting the (k+1)-th trimmed-mean rank.

    Constructs adversarial neighbouring cohorts (D_pos, D_neg) where ``k = floor(beta * N)``
    clients saturate the upper bound +C*u and ``k`` clients saturate -C*u, placing the
    witness canary directly on the (k+1)-th retained order statistic. Under a 1.67x
    sensitivity mismatch (e.g. beta=0.2 claiming 2C/N instead of 2C/(N - 2k)), the
    resulting directional separation amplifies by N / (N - 2k).
    """

    def __init__(
        self,
        num_clients: int,
        dim: int,
        clip_norm: float,
        trim_ratio: float = 0.2,
        *,
        axis: int = 0,
        seed: int = 0,
    ) -> None:
        if num_clients < 3:
            raise ValueError(f"num_clients must be >= 3, got {num_clients!r}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim!r}")
        if clip_norm <= 0.0 or not math.isfinite(clip_norm):
            raise ValueError(f"clip_norm must be > 0 and finite, got {clip_norm!r}")
        if not (0.0 <= trim_ratio < 0.5):
            raise ValueError(f"trim_ratio must be in [0, 0.5), got {trim_ratio!r}")
        k = int(trim_ratio * num_clients)
        if num_clients - 2 * k < 1:
            raise ValueError(f"trim_ratio={trim_ratio} leaves no retained clients for N={num_clients}")
        if not (0 <= axis < dim):
            raise ValueError(f"axis must be in [0, {dim}), got {axis!r}")

        self.num_clients = int(num_clients)
        self.dim = int(dim)
        self.clip_norm = float(clip_norm)
        self.trim_ratio = float(trim_ratio)
        self.k = k
        self.kept = self.num_clients - 2 * k
        self.axis = int(axis)
        self.rng = np.random.default_rng(seed)

    @property
    def sensitivity_mismatch_factor(self) -> float:
        """Ratio of true trimmed-mean sensitivity 2C/(N-2k) to nominal mean sensitivity 2C/N."""
        return float(self.num_clients) / float(self.kept)

    def true_sensitivity(self, adjacency: str = "replace_one") -> float:
        """Exact boundary sensitivity along the witness direction."""
        factor = 2.0 if adjacency == "replace_one" else 1.0
        return factor * self.clip_norm / float(self.kept)

    def unit_direction(self, multi_axis: bool = False) -> torch.Tensor:
        """Unit direction vector ``u`` (single axis or dense Rademacher multi-axis)."""
        u = torch.zeros(self.dim, dtype=torch.float32)
        if not multi_axis:
            u[self.axis] = 1.0
            return u
        signs = self.rng.choice([-1.0, 1.0], size=self.dim)
        return torch.tensor(signs, dtype=torch.float32) / math.sqrt(float(self.dim))

    def generate_cohort(
        self,
        *,
        canary_sign: float = 1.0,
        direction: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build an [N, dim] cohort placing the witness at the (k+1)-th order statistic."""
        if canary_sign not in (-1.0, 1.0, 0.0):
            raise ValueError(f"canary_sign must be -1.0, 0.0, or +1.0, got {canary_sign!r}")
        u = self.unit_direction() if direction is None else direction.detach().float().reshape(self.dim)
        cohort = torch.zeros((self.num_clients, self.dim), dtype=torch.float32)
        if self.k > 0:
            cohort[: self.k] = -self.clip_norm * u
            cohort[self.k : 2 * self.k] = self.clip_norm * u
        # Last client holds the witness canary; remaining (N - 2k - 1) stay at 0
        cohort[-1] = float(canary_sign) * self.clip_norm * u
        return cohort

    def generate_neighbour_pair(
        self,
        *,
        multi_axis: bool = False,
        adjacency: str = "replace_one",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate (cohort_pos, cohort_neg_or_base, unit_direction) targeting the (k+1)-th boundary."""
        u = self.unit_direction(multi_axis=multi_axis)
        c_pos = self.generate_cohort(canary_sign=1.0, direction=u)
        if adjacency == "replace_one":
            c_other = self.generate_cohort(canary_sign=-1.0, direction=u)
        elif adjacency == "add_remove":
            c_other = c_pos[:-1].clone()
        else:
            raise ValueError(f"adjacency must be 'replace_one' or 'add_remove', got {adjacency!r}")
        return c_pos, c_other, u

    def to_client_updates(
        self,
        cohort: torch.Tensor,
        global_params: "OrderedDict[str, torch.Tensor]",
        *,
        key: Optional[str] = None,
    ) -> List[Tuple[str, "OrderedDict[str, torch.Tensor]", int]]:
        """Pack a [N, dim] witness tensor into FedLearn client update tuples."""
        target_key = key if key is not None else next(iter(global_params.keys()))
        shape = global_params[target_key].shape
        if cohort.shape[1] != global_params[target_key].numel():
            raise ValueError(
                f"Witness dim {cohort.shape[1]} does not match parameter numel {global_params[target_key].numel()}"
            )
        updates: List[Tuple[str, OrderedDict[str, torch.Tensor], int]] = []
        for idx in range(cohort.shape[0]):
            params = OrderedDict((k, v.clone()) for k, v in global_params.items())
            params[target_key] = global_params[target_key] + cohort[idx].reshape(shape)
            updates.append((f"witness_{idx}", params, 1))
        return updates

    def power_analysis(
        self,
        noise_multiplier: float,
        *,
        steps: int = 1,
        num_samples: int = 100,
        alpha: float = 0.05,
        claimed_mismatch: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute exact theoretical detection power under nominal vs true trimmed-mean sensitivity."""
        mismatch = self.sensitivity_mismatch_factor if claimed_mismatch is None else float(claimed_mismatch)
        mu_claimed = math.sqrt(steps) / float(noise_multiplier)
        mu_true = mismatch * mu_claimed
        pwr = audit_power(mu_true, mu_claimed, num_inserted=num_samples, num_unseen=num_samples, alpha=alpha)
        n_90 = required_audit_samples(mu_true, mu_claimed, alpha=alpha, power=0.90, unseen_ratio=1.0)
        return {
            "mismatch_factor": mismatch,
            "mu_claimed": mu_claimed,
            "mu_true": mu_true,
            "power": pwr,
            "samples_for_90_power": float(n_90),
        }


def _to_flat_numpy(x: Union[torch.Tensor, np.ndarray, "OrderedDict[str, torch.Tensor]"]) -> np.ndarray:
    if isinstance(x, OrderedDict) or isinstance(x, dict):
        return np.concatenate([np.asarray(v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v, dtype=np.float64).reshape(-1)
                               for v in x.values()])
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy().astype(np.float64).reshape(-1)
    return np.asarray(x, dtype=np.float64).reshape(-1)


class GradientInversionDiagnostic:
    """Lightweight gradient-inversion scoring & analytic attack diagnostic (breaching-compatible)."""

    def __init__(self, *, data_range: float = 1.0, success_cosine_threshold: float = 0.8) -> None:
        if data_range <= 0.0 or not math.isfinite(data_range):
            raise ValueError(f"data_range must be > 0 and finite, got {data_range!r}")
        self.data_range = float(data_range)
        self.success_cosine_threshold = float(success_cosine_threshold)

    def score(
        self,
        target: Union[torch.Tensor, np.ndarray, "OrderedDict[str, torch.Tensor]"],
        reconstruction: Union[torch.Tensor, np.ndarray, "OrderedDict[str, torch.Tensor]"],
    ) -> Dict[str, float]:
        """Compute breaching-compatible reconstruction metrics between target and reconstruction."""
        t = _to_flat_numpy(target)
        r = _to_flat_numpy(reconstruction)
        if t.shape != r.shape or t.size == 0:
            raise ValueError(f"target and reconstruction must have identical non-empty shape: {t.shape} vs {r.shape}")
        if not (np.isfinite(t).all() and np.isfinite(r).all()):
            raise ValueError("target and reconstruction must be finite")

        diff = t - r
        mse = float(np.mean(diff * diff))
        rmse = math.sqrt(mse)
        l2_err = float(np.linalg.norm(diff))
        t_norm = float(np.linalg.norm(t))
        r_norm = float(np.linalg.norm(r))

        rel_l2 = l2_err / t_norm if t_norm > 0.0 else (0.0 if l2_err == 0.0 else math.inf)
        denom = t_norm * r_norm
        cosine = float(np.dot(t, r) / denom) if denom > 0.0 else (1.0 if l2_err == 0.0 else 0.0)
        cosine = max(-1.0, min(1.0, cosine))
        psnr = 20.0 * math.log10(self.data_range) - 10.0 * math.log10(mse) if mse > 0.0 else math.inf
        snr_db = 10.0 * math.log10((t_norm * t_norm) / (l2_err * l2_err)) if (l2_err > 0.0 and t_norm > 0.0) else (
            math.inf if l2_err == 0.0 else -math.inf
        )
        max_abs = float(np.max(np.abs(diff)))

        return {
            "mse": mse,
            "rmse": rmse,
            "psnr": float(psnr),
            "cosine_similarity": cosine,
            "l2_error": l2_err,
            "relative_l2_error": float(rel_l2),
            "max_abs_error": max_abs,
            "snr_db": float(snr_db),
            "num_elements": float(t.size),
            "attack_success": 1.0 if cosine >= self.success_cosine_threshold else 0.0,
        }

    def invert_linear_bias_ratio(
        self,
        grad_weight: Union[torch.Tensor, np.ndarray],
        grad_bias: Union[torch.Tensor, np.ndarray],
        *,
        row_index: Optional[int] = None,
        eps: float = 1e-12,
    ) -> np.ndarray:
        """Exact single-sample linear-layer gradient inversion x = dL/dW[j] / (dL/db[j])."""
        gw = np.asarray(grad_weight.detach().cpu().numpy() if isinstance(grad_weight, torch.Tensor) else grad_weight, dtype=np.float64)
        gb = np.asarray(grad_bias.detach().cpu().numpy() if isinstance(grad_bias, torch.Tensor) else grad_bias, dtype=np.float64).reshape(-1)
        if gw.ndim != 2 or gw.shape[0] != gb.size:
            raise ValueError(f"Expected grad_weight shape (out, in) matching grad_bias ({gb.size},), got {gw.shape}")
        j = int(np.argmax(np.abs(gb))) if row_index is None else int(row_index)
        denom = float(gb[j])
        if abs(denom) < eps:
            return np.zeros(gw.shape[1], dtype=np.float64)
        return gw[j] / denom
