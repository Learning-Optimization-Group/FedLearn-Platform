"""Composable server pipeline: validate -> clip -> rule -> central noise -> server optimizer.

One Strategy instead of a separate class per combination. Updates are aggregated as DELTAS from
the current global, which is how ``dp_robust_aggregate`` works; for the mean and trimmed mean the
staged code below performs the same per-key operations in the same order and draws noise from one
generator persisting across rounds, so it is bit-identical to ``dp_robust_aggregate``. The other
rules are translation-equivariant, so delta aggregation equals ``RobustAggregator``'s absolute
aggregation in exact arithmetic (float32-close, not bit-identical).

The server optimizer reuses ``FedOpt`` unchanged by handing it the pipeline's output as a single
client of weight 1, which its weighted mean returns exactly.
"""
from contextlib import nullcontext
import logging
import math
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from fedlearn.hardware.precision import assert_dp_fp32
from fedlearn.privacy.dp_mechanism import sample_gaussian_noise
from fedlearn.server._update_normalize import normalize_updates
from fedlearn.server.robust_aggregation import (
    WindowedMomentumAnchor, _cpu_l2_norm_dict, _safe_l2_norm, bulyan_aggregate, centered_clip,
    coordinate_wise_median, krum_select, multi_krum_select, trimmed_mean,
)
from fedlearn.server.strategy import FedOpt, Strategy, _tf32_off_scope

log = logging.getLogger(__name__)

RULES = ("mean", "weighted_mean", "trimmed_mean", "median", "krum", "multi_krum", "bulyan",
         "centered_clip")
CENTRAL_DP_RULES = ("mean", "trimmed_mean", "centered_clip")
_MAX_SAMPLES = 100_000  # same cap as FedAvgAggregator
_RULE_DEFAULTS = {"trim_ratio": 0.2, "byzantine_fraction": 0.0, "tau": 1.0, "iterations": 1,
                  "multi_krum_m": None}


def reduce_deltas(deltas: List["OrderedDict[str, torch.Tensor]"], weights: List[int], keys: List[str],
                  rule: str, rule_params: Dict) -> Tuple["OrderedDict[str, torch.Tensor]", Optional[List[float]]]:
    """Reduce per-client deltas with ``rule``; returns the reduced delta and, for the trimmed mean,
    Krum and Multi-Krum, each client's share of coordinates kept (``None`` for other rules)."""
    n = len(deltas)
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    kept: Optional[List[float]] = None
    if rule in ("mean", "trimmed_mean", "median", "weighted_mean"):
        k = int(rule_params["trim_ratio"] * n) if rule == "trimmed_mean" else 0
        counts = [0] * n
        total = 0
        w = [min(int(x), _MAX_SAMPLES) for x in weights]
        for key in keys:
            stacked = torch.stack([d[key] for d in deltas], dim=0)
            if rule == "mean":
                out[key] = stacked.mean(dim=0)
            elif rule == "median":
                out[key] = coordinate_wise_median(stacked)
            elif rule == "weighted_mean":
                acc = torch.zeros_like(stacked[0])
                for i in range(n):
                    torch.add(acc, stacked[i], alpha=w[i] / sum(w), out=acc)
                out[key] = acc
            else:
                out[key] = trimmed_mean(stacked, rule_params["trim_ratio"])
                order = torch.argsort(stacked.reshape(n, -1), dim=0)[k:n - k]
                for i, c in enumerate(torch.bincount(order.reshape(-1), minlength=n).tolist()):
                    counts[i] += c
                total += stacked[0].numel()
        if rule == "trimmed_mean":
            kept = [c / total for c in counts]
        return out, kept
    flat = torch.stack([torch.cat([d[key].reshape(-1) for key in keys]) for d in deltas], dim=0)
    f = int(float(rule_params["byzantine_fraction"] or 0.0) * n)
    if rule == "krum":
        sel = krum_select(flat, f)
        reduced, kept = flat[sel], [1.0 if i == sel else 0.0 for i in range(n)]
    elif rule == "multi_krum":
        m = rule_params["multi_krum_m"] or max(1, n - 2 * f)
        chosen = multi_krum_select(flat, f, min(m, n))
        reduced, kept = flat[chosen].mean(dim=0), [1.0 if i in chosen else 0.0 for i in range(n)]
    elif rule == "bulyan":
        reduced = bulyan_aggregate(flat, f)
    else:  # centered_clip around the current global, i.e. the zero delta
        reduced = centered_clip(flat, torch.zeros_like(flat[0]), tau=rule_params["tau"],
                                iterations=int(rule_params["iterations"]))
    offset = 0
    for key in keys:
        numel = deltas[0][key].numel()
        out[key] = reduced[offset:offset + numel].reshape(deltas[0][key].shape).clone()
        offset += numel
    return out, kept


def ks_statistic(values: "torch.Tensor", std: float) -> float:
    """Kolmogorov-Smirnov distance between the empirical distribution of ``values`` and N(0, std^2)."""
    v64 = values.detach().cpu().double().reshape(-1) if values.device.type == "mps" else values.double().reshape(-1)
    x, _ = torch.sort(v64)
    n = x.numel()
    cdf = 0.5 * torch.erfc(-x / (std * math.sqrt(2.0)))
    i = torch.arange(1, n + 1, dtype=torch.float64, device=x.device)
    return float(torch.maximum(i / n - cdf, cdf - (i - 1) / n).max())


def ks_critical(n: int, alpha: float) -> float:
    """Asymptotic critical KS distance at level ``alpha`` for ``n`` values: sqrt(-ln(alpha/2) / 2) / sqrt(n)."""
    return math.sqrt(-math.log(alpha / 2.0) / 2.0) / math.sqrt(n)


def _finite_number(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _unwrap_selector_chain(selector: Any, *, max_depth: int = 16) -> List[Any]:
    chain: List[Any] = []
    seen: set[int] = set()
    cur = selector
    while cur is not None and id(cur) not in seen and len(chain) < max_depth:
        seen.add(id(cur))
        chain.append(cur)
        if hasattr(cur, "assert_called"):
            break
        nxt = getattr(cur, "inner_selector", None)
        if nxt is None:
            nxt = getattr(cur, "_inner", None)
        cur = nxt
    return chain


def validate_client_selector(
    selector: Any,
    *,
    sampling_rate: Optional[float] = None,
    is_private: Optional[bool] = None,
    strict_dp_ledger: bool = False,
) -> None:
    """Enforce DP/SecAgg compatibility rules on a configured client selector."""
    if selector is None:
        return
    is_priv = (
        bool(is_private)
        if isinstance(is_private, (bool, int)) and not hasattr(is_private, "assert_called")
        else False
    )
    if not is_priv:
        return

    q = _finite_number(sampling_rate)
    chain = _unwrap_selector_chain(selector)

    from fedlearn.selection.oort import OortSelector

    for node in chain:
        if isinstance(node, OortSelector):
            raise ValueError(
                "OortSelector uses per-client private telemetry and is disallowed under central DP or SecAgg"
            )
        if (
            getattr(node, "requires_private_telemetry", False) is True
            or getattr(node, "uses_private_telemetry", False) is True
        ):
            raise ValueError(
                f"{type(node).__name__} requires private per-client telemetry and is disallowed under DP or SecAgg"
            )

    if q is not None and q < 1.0 - 1e-12:
        if not (
            getattr(selector, "is_uniform_poisson", False) is True
            and all(getattr(node, "is_uniform_poisson", False) is True for node in chain)
        ):
            raise ValueError(
                f"Subsampled DP (q={q}) requires a certified uniform Poisson selector; "
                f"refusing adaptive/non-uniform selector {type(selector).__name__}"
            )

    strict_ledger = (
        bool(strict_dp_ledger)
        if isinstance(strict_dp_ledger, (bool, int)) and not hasattr(strict_dp_ledger, "assert_called")
        else False
    )
    if strict_ledger:
        for node in chain:
            if _finite_number(getattr(node, "target_duration_s", None)) is not None:
                raise ValueError(
                    f"{type(node).__name__} with target_duration_s is disallowed under strict_dp_ledger=True"
                )


class ComposedStrategy(Strategy):
    def __init__(self, initial_parameters, rule: str = "mean", clip_norm: Optional[float] = None,
                 rule_params: Optional[Dict] = None, central_noise_multiplier: float = 0.0,
                 noise_seed: Optional[int] = None, optimizer: str = "none", optimizer_lr: float = 0.01,
                 evaluate_fn: Optional[Callable] = None, min_fit_clients: int = 1,
                 clients_per_round: Optional[int] = None,
                 norm_band: Optional[Tuple[float, float]] = None,
                 ks_reference_std: Optional[float] = None, ks_alpha: float = 1e-4,
                 subspace_dim: Optional[int] = None, subspace_seed: int = 42,
                 adjacency: str = "replace_one",
                 public_cohort: Optional[int] = None,
                 fixed_denominator: Optional[float] = None,
                 strict_dp_ledger: bool = True,
                 use_dp_arc: bool = False,
                 dp_arc_config: Optional[Any] = None,
                 use_dp_brem: bool = False,
                 brem_momentum: float = 0.0,
                 brem_anchor_reset_window: Optional[int] = None,
                 brem_anchor_max_norm: Optional[float] = None,
                 noise_correlator: Optional[Any] = None,
                 use_bandmf: bool = False,
                 bandmf_bandwidth: int = 4,
                 bandmf_steps: Optional[int] = None,
                 bandmf_mode: str = "banded",
                 bandmf_participations: int = 1,
                 bandmf_min_separation: Optional[int] = None,
                 privacy_filter: Optional[Any] = None,
                 privacy_filter_config: Optional[Any] = None,
                 sample_rate: float = 1.0,
                 dropout_rate: float = 0.0,
                 csprng_noise: Optional[bool] = None,
                 high_precision_noise: bool = False,
                 client_selector: Optional[Any] = None):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
        if clip_norm is not None and (not math.isfinite(clip_norm) or clip_norm <= 0):
            raise ValueError(f"clip_norm must be positive and finite or None, got {clip_norm}")
        if not math.isfinite(central_noise_multiplier) or central_noise_multiplier < 0:
            raise ValueError(f"central_noise_multiplier must be finite and >= 0, got {central_noise_multiplier}")
        if adjacency not in ("replace_one", "add_remove"):
            raise ValueError(f"adjacency must be 'replace_one' or 'add_remove', got {adjacency!r}")
        if public_cohort is not None and (not math.isfinite(public_cohort) or public_cohort < 1):
            raise ValueError(f"public_cohort must be >= 1, got {public_cohort}")
        if fixed_denominator is not None and (not math.isfinite(fixed_denominator) or fixed_denominator <= 0):
            raise ValueError(f"fixed_denominator must be positive and finite, got {fixed_denominator}")
        if fixed_denominator is not None and rule not in ("mean", "centered_clip", "trimmed_mean"):
            raise ValueError(
                f"fixed_denominator is only implemented for rules in ('mean', 'centered_clip', 'trimmed_mean'), got {rule!r}: every other rule divides "
                f"by the clients that reported, so noise sized to the fixed denominator would not cover it"
            )
        if not (0.0 < sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in (0, 1], got {sample_rate!r}")
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate!r}")
        if not (math.isfinite(brem_momentum) and 0.0 <= brem_momentum < 1.0):
            raise ValueError(f"brem_momentum must be in [0, 1), got {brem_momentum!r}")
        if brem_anchor_reset_window is not None and (isinstance(brem_anchor_reset_window, bool) or brem_anchor_reset_window < 1):
            raise ValueError(f"brem_anchor_reset_window must be >= 1 or None, got {brem_anchor_reset_window!r}")
        if brem_anchor_max_norm is not None and (not math.isfinite(brem_anchor_max_norm) or brem_anchor_max_norm <= 0.0):
            raise ValueError(f"brem_anchor_max_norm must be positive and finite or None, got {brem_anchor_max_norm!r}")

        dp_arc_enabled = bool(use_dp_arc or dp_arc_config is not None)
        if central_noise_multiplier > 0:
            from fedlearn.privacy.sensitivity import GLOBAL_SENSITIVITY_REGISTRY
            if not GLOBAL_SENSITIVITY_REGISTRY.is_registered(rule, adjacency) or rule not in CENTRAL_DP_RULES:
                raise ValueError(
                    f"central DP needs a registered sensitivity claim: ({rule!r}, {adjacency!r}) "
                    f"is not in GLOBAL_SENSITIVITY_REGISTRY (admitted: {CENTRAL_DP_RULES})"
                )
            if clip_norm is None and not dp_arc_enabled:
                raise ValueError("central DP needs a clip_norm")
            if adjacency == "add_remove" and fixed_denominator is None:
                raise ValueError(
                    "central DP under add_remove adjacency requires fixed_denominator: a mean over the clients "
                    "that reported moves by 2C/(n+1) when one client is added, twice the C/n the claim assumes"
                )
            if rule == "centered_clip" and int((rule_params or {}).get("iterations", 1)) != 1:
                if not (use_dp_brem and adjacency == "replace_one"):
                    raise ValueError("central DP with centered_clip requires iterations=1 for valid sensitivity bound")
            if fixed_denominator is not None and rule == "trimmed_mean":
                raise ValueError(
                    "central DP does not support fixed_denominator with rule='trimmed_mean': "
                    "('trimmed_mean', 'add_remove') is not in GLOBAL_SENSITIVITY_REGISTRY"
                )
        if norm_band is not None and not (0.0 <= float(norm_band[0]) < float(norm_band[1])):
            raise ValueError(f"norm_band must be (low, high) with 0 <= low < high, got {norm_band}")
        if optimizer not in ("none", "adam", "yogi"):
            raise ValueError(f"optimizer must be 'none', 'adam' or 'yogi', got {optimizer!r}")
        self.initial_parameters = initial_parameters
        self.rule = rule
        self.clip_norm = None if clip_norm is None else float(clip_norm)
        self.rule_params = {**_RULE_DEFAULTS, **(rule_params or {})}
        if self.rule_params["byzantine_fraction"] is None:
            self.rule_params["byzantine_fraction"] = 0.0
        self.z = float(central_noise_multiplier)
        self.dp_enabled = (self.z > 0.0)
        if self.rule == "centered_clip":
            tau = self.rule_params.get("tau", 1.0)
            if tau is None or not math.isfinite(tau) or tau <= 0:
                raise ValueError(f"tau (clipping radius) must be a positive finite float, got {tau}")
        if self.rule == "trimmed_mean":
            trim_ratio = self.rule_params.get("trim_ratio", 0.0)
            if trim_ratio is None or not math.isfinite(trim_ratio) or not (0.0 <= trim_ratio < 0.5):
                raise ValueError(f"trim_ratio must be finite and in [0, 0.5), got {trim_ratio}")
        self.subspace_dim = None if subspace_dim is None else int(subspace_dim)
        self.subspace_seed = int(subspace_seed)
        # Noise-aware filtering (Xiang et al., SIGMOD'23): an upload whose delta norm falls outside the band
        # an honest privatized update occupies is dropped before clipping. It reads only privatized uploads,
        # so it is post-processing and costs no privacy.
        self.norm_band = None if norm_band is None else (float(norm_band[0]), float(norm_band[1]))
        # With ks_reference_std, an in-band upload is also dropped when its delta coordinates are not
        # plausibly N(0, s^2): a noise-free update rescaled to the band's norm passes the norm test but not this.
        if ks_reference_std is not None and not (float(ks_reference_std) > 0 and 0 < float(ks_alpha) < 1):
            raise ValueError("ks_reference_std must be > 0 and ks_alpha in (0, 1)")
        self.ks_reference_std = None if ks_reference_std is None else float(ks_reference_std)
        self.ks_alpha = float(ks_alpha)
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = clients_per_round if clients_per_round is not None else min_fit_clients
        self.adjacency = adjacency
        self.public_cohort = None if public_cohort is None else int(public_cohort)
        self.fixed_denominator = None if fixed_denominator is None else float(fixed_denominator)
        self.strict_dp_ledger = bool(strict_dp_ledger)
        if not self.strict_dp_ledger and self.z > 0.0:
            import warnings
            warnings.warn(
                "strict_dp_ledger is False while central_noise_multiplier > 0; "
                "un-noised client statistics (clip_rate, mean_shrink, aggregate_delta_norm) "
                "will leak in round stats.",
                UserWarning,
                stacklevel=2,
            )
        if noise_seed is None:
            self._generator = torch.Generator()
            self._generator.seed()
        else:
            self._generator = torch.Generator().manual_seed(int(noise_seed))
        self.csprng_noise = (noise_seed is None and bool(strict_dp_ledger)) if csprng_noise is None else bool(csprng_noise)
        self.high_precision_noise = bool(high_precision_noise)
        self._global = OrderedDict((k, v.detach().float().cpu().clone()) for k, v in initial_parameters.items())
        self._fedopt = (FedOpt(initial_parameters, server_learning_rate=optimizer_lr, variant=optimizer)
                        if optimizer != "none" else None)

        # Opt-in DP-ARC (Allouah et al., ICLR 2025)
        self.use_dp_arc = dp_arc_enabled
        if dp_arc_enabled:
            from fedlearn.privacy.dp_arc import DPARCConfig, DPAdaptiveRobustClipper

            if dp_arc_config is None:
                dp_arc_config = DPARCConfig(
                    initial_clip_norm=(float(clip_norm) if clip_norm is not None else 1.0),
                    byzantine_fraction=float(self.rule_params.get("byzantine_fraction", 0.0) or 0.0),
                )
            if self.z > 0.0:
                if dp_arc_config.mode == "indicator" and dp_arc_config.indicator_noise_multiplier <= 0.0:
                    raise ValueError("DP-ARC indicator mode requires indicator_noise_multiplier > 0 under DP.")
                if dp_arc_config.mode == "trimmed_quantile" and dp_arc_config.quantile_epsilon <= 0.0:
                    raise ValueError("DP-ARC trimmed_quantile mode requires quantile_epsilon > 0 under DP.")
            self._dp_arc = DPAdaptiveRobustClipper(dp_arc_config)
            if self.clip_norm is None:
                self.clip_norm = self._dp_arc.clip_norm
        else:
            self._dp_arc = None

        # Opt-in DP-BREM bounded/window-reset momentum anchor (Gu et al., USENIX Sec 2025)
        self.use_dp_brem = bool(use_dp_brem)
        self.brem_momentum = float(brem_momentum)
        self.brem_anchor_reset_window = None if brem_anchor_reset_window is None else int(brem_anchor_reset_window)
        self.brem_anchor_max_norm = None if brem_anchor_max_norm is None else float(brem_anchor_max_norm)
        if self.use_dp_brem:
            d_ambient = sum(v.numel() for v in self._global.values())
            self._brem_anchor: Optional[WindowedMomentumAnchor] = WindowedMomentumAnchor(
                d_ambient,
                momentum_beta=self.brem_momentum,
                reset_window=self.brem_anchor_reset_window,
                max_norm=self.brem_anchor_max_norm,
            )
        else:
            self._brem_anchor = None

        # Opt-in BandMF / BLT correlated noise (Choquette-Choo et al., NeurIPS 2023; McKenna, ICLR 2025)
        if noise_correlator is not None:
            self._noise_correlator = noise_correlator
        elif use_bandmf:
            from fedlearn.privacy.bandmf import BandMFNoiseCorrelator, BLTMechanism, calibrate_blt_parameters

            steps_hint = int(bandmf_steps) if bandmf_steps is not None else 64
            if bandmf_mode == "banded":
                self._noise_correlator = BandMFNoiseCorrelator.create(
                    steps=steps_hint,
                    bandwidth=int(bandmf_bandwidth),
                    participations=int(bandmf_participations),
                    min_separation=bandmf_min_separation,
                )
            elif bandmf_mode == "blt":
                poles, weights = calibrate_blt_parameters(
                    num_buffers=int(bandmf_bandwidth), steps=steps_hint
                )
                self._noise_correlator = BLTMechanism(
                    poles=poles, weights=weights, participations=int(bandmf_participations)
                )
            else:
                raise ValueError(f"bandmf_mode must be 'banded' or 'blt', got {bandmf_mode!r}")
        else:
            self._noise_correlator = None

        # Opt-in Martingale Fully Adaptive Privacy Filter (Whitehouse et al., ICML 2023)
        self.sample_rate = float(sample_rate)
        self.dropout_rate = float(dropout_rate)
        if privacy_filter is not None:
            self._privacy_filter = privacy_filter
        elif privacy_filter_config is not None:
            from fedlearn.privacy.adaptive_filter import MartingalePrivacyFilter

            self._privacy_filter = MartingalePrivacyFilter(privacy_filter_config)
        else:
            self._privacy_filter = None

        self.client_selector = client_selector
        if self.client_selector is not None:
            validate_client_selector(
                self.client_selector,
                sampling_rate=self.sample_rate,
                is_private=self.dp_enabled,
                strict_dp_ledger=self.strict_dp_ledger,
            )

        self.last_round_stats: Dict = {}

    def initialize_parameters(self):
        return self.initial_parameters

    def effective_joint_noise_multiplier(self) -> float:
        """Effective per-round Gaussian noise multiplier including DP-ARC indicator composition."""
        if self.z <= 0.0:
            return 0.0
        if self._dp_arc is not None and self._dp_arc.config.mode == "indicator":
            return float(self._dp_arc.joint_noise_multiplier(self.z))
        return float(self.z)

    def _reduce_deltas(self, deltas, weights, keys):
        return reduce_deltas(deltas, weights, keys, self.rule, self.rule_params)

    def _sensitivity(self, n, *, clip_override: Optional[float] = None, anchor_norm: float = 0.0):
        clip_val = self.clip_norm if clip_override is None else float(clip_override)
        if self.rule not in CENTRAL_DP_RULES or clip_val is None:
            return None
        centered_tau = self.rule_params.get("tau", clip_val) if self.rule == "centered_clip" else None
        eff_n = float(self.fixed_denominator) if self.fixed_denominator is not None else (
            self.public_cohort if self.public_cohort is not None else n
        )

        if self._brem_anchor is not None and self.rule == "centered_clip":
            from fedlearn.privacy.sensitivity import dp_brem_add_remove_sensitivity, dp_brem_replace_one_sensitivity

            iters = int(self.rule_params.get("iterations", 1))
            if self.adjacency == "replace_one":
                return dp_brem_replace_one_sensitivity(
                    num_clients=eff_n,
                    clip_norm=clip_val,
                    tau=centered_tau,
                    iterations=iters,
                    momentum_beta=self.brem_momentum,
                )
            return dp_brem_add_remove_sensitivity(
                num_clients=eff_n,
                clip_norm=clip_val,
                tau=centered_tau,
                anchor_norm=anchor_norm,
                iterations=iters,
                momentum_beta=self.brem_momentum,
            )

        from fedlearn.privacy.sensitivity import GLOBAL_SENSITIVITY_REGISTRY
        if not GLOBAL_SENSITIVITY_REGISTRY.is_registered(self.rule, self.adjacency):
            return None
        claim = GLOBAL_SENSITIVITY_REGISTRY.get_claim(self.rule, self.adjacency)
        return claim.compute(
            num_clients=eff_n,
            clip_norm=clip_val,
            trim_ratio=self.rule_params.get("trim_ratio", 0.0),
            tau=centered_tau,
        )

    def _reduction_diagnostics(self, deltas, keys):
        return {}

    def _valid(self, params) -> bool:
        if set(params.keys()) != set(self._global.keys()):
            return False
        for k, ref in self._global.items():
            v = params[k]
            if tuple(v.shape) != tuple(ref.shape) or not torch.isfinite(v.float()).all():
                return False
        return True

    def _unflatten_to_dict(self, flat: torch.Tensor, keys: List[str]) -> "OrderedDict[str, torch.Tensor]":
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        offset = 0
        for key in keys:
            numel = self._global[key].numel()
            out[key] = flat[offset : offset + numel].reshape(self._global[key].shape).clone()
            offset += numel
        return out

    def _pipeline(self, server_round, results, *, apply_noise: bool):
        keys = list(self._global.keys())
        stats = {"aggregated": 0, "dropped": [], "failed": False, "filtered": [],
                 "message": None, "timings": {"clip": 0.0, "rule": 0.0, "noise": 0.0, "optimizer": 0.0}}
        active_clip = self._dp_arc.clip_norm if self._dp_arc is not None else self.clip_norm
        saved_dp_arc_clip = active_clip
        anchor_vec = self._brem_anchor.current_anchor() if self._brem_anchor is not None else None
        anchor_norm = self._brem_anchor.anchor_norm() if self._brem_anchor is not None else 0.0

        if not results:
            if not (apply_noise and self.z > 0.0):
                out = OrderedDict((k, v.clone()) for k, v in self._global.items())
                stats.update(
                    aggregate_delta_norm=0.0,
                    noisy_aggregate_delta_norm=None,
                    orig_norms=None,
                    clip_rate=0.0,
                    mean_shrink=1.0,
                    sensitivity=None,
                    noise_std=0.0,
                    effective_joint_noise_multiplier=0.0,
                    subspace_dim=self.subspace_dim,
                    snr_amplification=1.0,
                    noise_reduction_factor=1.0,
                    kept_share=None,
                )
                return out, stats
            if self.fixed_denominator is None:
                stats.update(failed=True, message=f"round {server_round}: empty cohort without fixed_denominator cannot size DP noise")
                if self.strict_dp_ledger:
                    stats.update(aggregated=None, dropped=[], filtered=[], timings=None)
                return None, stats
            ok, norms, shrink, kept = [], [], [], None
            if self._dp_arc is not None and self._dp_arc.config.mode == "trimmed_quantile":
                active_clip = self._dp_arc.prepare_round_clip_norm(
                    [], cohort_size=int(round(self.fixed_denominator)), dp_active=True
                )
            if self._brem_anchor is not None and self.rule == "centered_clip" and anchor_vec is not None:
                reduced = self._unflatten_to_dict(anchor_vec, keys)
                raw_reduced_norm = anchor_norm
            else:
                reduced = OrderedDict((k, torch.zeros_like(v)) for k, v in self._global.items())
                raw_reduced_norm = 0.0
        else:
            normalized = normalize_updates(results)
            ok, dropped = [], []
            for cid, params, n in normalized:
                (ok if n > 0 and self._valid(params) else dropped).append((cid, params, n))
            filtered = []
            precomputed_raw: Dict[int, Tuple["OrderedDict[str, torch.Tensor]", float]] = {}
            if self.norm_band is not None:
                lo, hi = self.norm_band
                keep = []
                for cid, params, n in ok:
                    delta_d = OrderedDict((k, params[k].detach().float().cpu() - self._global[k]) for k in keys)
                    norm = _cpu_l2_norm_dict(delta_d, keys)
                    in_band = lo <= norm <= hi
                    if in_band and self.ks_reference_std is not None:
                        delta = torch.cat([delta_d[k].reshape(-1) for k in keys])
                        in_band = ks_statistic(delta, self.ks_reference_std) <= ks_critical(delta.numel(), self.ks_alpha)
                    if in_band:
                        precomputed_raw[len(keep)] = (delta_d, norm)
                        keep.append((cid, params, n))
                    else:
                        filtered.append((cid, params, n))
                ok = keep
            stats = {"aggregated": len(ok), "dropped": [str(c) for c, _, _ in dropped], "failed": False,
                     "filtered": [str(c) for c, _, _ in filtered],
                     "message": None, "timings": {"clip": 0.0, "rule": 0.0, "noise": 0.0, "optimizer": 0.0}}
            if not ok:
                stats.update(failed=True, message=f"round {server_round}: every client update was invalid or filtered")
                if apply_noise and self.z > 0.0 and self.strict_dp_ledger:
                    stats.update(aggregated=None, dropped=[], filtered=[], timings=None)
                return None, stats
            if (apply_noise and self.z > 0.0 and self.public_cohort is not None
                    and self.fixed_denominator is None and len(ok) != self.public_cohort):
                if self.strict_dp_ledger:
                    msg = (
                        f"round {server_round}: reporting cohort does not match public_cohort={self.public_cohort}; noise "
                        f"sized to the public cohort would not cover a {self.rule} over the clients that reported"
                    )
                    stats.update(failed=True, message=msg, aggregated=None, dropped=[], filtered=[], timings=None)
                else:
                    msg = (
                        f"round {server_round}: {len(ok)} clients reported but public_cohort={self.public_cohort}; noise "
                        f"sized to the public cohort would not cover a {self.rule} over the clients that reported"
                    )
                    stats.update(failed=True, message=msg)
                return None, stats
            is_dp_round = apply_noise and self.z > 0.0
            with (_tf32_off_scope() if is_dp_round else nullcontext()):
                if is_dp_round:
                    assert_dp_fp32(self._global, name="ComposedStrategy._global")
                t = time.perf_counter()
                raw: List["OrderedDict[str, torch.Tensor]"] = []
                norms: List[float] = []
                for idx, (cid, p, _) in enumerate(ok):
                    if idx in precomputed_raw:
                        d, norm_val = precomputed_raw[idx]
                    else:
                        d = OrderedDict((k, p[k].detach().float().cpu() - self._global[k]) for k in keys)
                        norm_val = _cpu_l2_norm_dict(d, keys)
                    for k in keys:
                        if not torch.isfinite(d[k]).all():
                            raise ValueError(
                                f"client {cid!r} sent a non-finite value in aggregatable key {k!r} "
                                "(NaN/Inf); a non-finite update defeats the DP L2 clip and would corrupt the "
                                "aggregate — rejecting the round."
                            )
                    raw.append(d)
                    norms.append(norm_val)
                if self._dp_arc is not None:
                    eff_cohort_arc = (
                        int(round(self.fixed_denominator))
                        if self.fixed_denominator is not None
                        else (self.public_cohort or len(ok))
                    )
                    if apply_noise:
                        active_clip = self._dp_arc.prepare_round_clip_norm(
                            norms, cohort_size=eff_cohort_arc, dp_active=(self.z > 0.0)
                        )
                    else:
                        active_clip = self._dp_arc.clip_norm

                effective_clip = active_clip
                if (
                    self.rule == "centered_clip"
                    and self.fixed_denominator is not None
                    and self._brem_anchor is None
                ):
                    tau = float(self.rule_params.get("tau", _RULE_DEFAULTS["tau"]))
                    effective_clip = tau if active_clip is None else min(active_clip, tau)

                if effective_clip is not None:
                    deltas = []
                    shrink = []
                    for d, orig in zip(raw, norms):
                        if math.isnan(orig) or math.isinf(orig):
                            raise ValueError("Cannot clip update with non-finite norm (NaN/Inf).")
                        scale = min(1.0, effective_clip / (orig + 1e-12))
                        shrink.append(scale)
                        if scale < 1.0:
                            deltas.append(OrderedDict((k, d[k] * scale) for k in keys))
                        else:
                            deltas.append(OrderedDict((k, d[k].clone()) for k in keys))
                else:
                    deltas, shrink = raw, [1.0] * len(raw)
                if is_dp_round:
                    assert_dp_fp32(deltas, name="ComposedStrategy.deltas")
                stats["timings"]["clip"] = time.perf_counter() - t
                t = time.perf_counter()
                try:
                    if self.fixed_denominator is not None:
                        if self.rule == "mean" or (self.rule == "centered_clip" and self._brem_anchor is None):
                            reduced = OrderedDict()
                            for key in keys:
                                stacked = torch.stack([d[key] for d in deltas], dim=0)
                                reduced[key] = stacked.sum(dim=0) / float(self.fixed_denominator)
                            kept = None
                        elif self.rule == "centered_clip" and self._brem_anchor is not None and anchor_vec is not None:
                            tau = float(self.rule_params.get("tau", _RULE_DEFAULTS["tau"]))
                            flat = torch.stack([torch.cat([d[k].reshape(-1) for k in keys]) for d in deltas], dim=0)
                            res = flat - anchor_vec
                            res_norms = torch.linalg.vector_norm(res, dim=1, keepdim=True)
                            res_scale = torch.clamp(tau / (res_norms + 1e-12), max=1.0)
                            reduced_flat = anchor_vec + (res * res_scale).sum(dim=0) / float(self.fixed_denominator)
                            reduced = self._unflatten_to_dict(reduced_flat, keys)
                            kept = None
                        elif self.rule == "trimmed_mean":
                            beta = float(self.rule_params.get("trim_ratio", 0.0))
                            D = float(self.fixed_denominator)
                            k = int(beta * D)
                            D_trim = max(1.0, D - 2 * k)
                            n_curr = len(deltas)
                            reduced = OrderedDict()
                            for key in keys:
                                if n_curr <= 2 * k:
                                    reduced[key] = torch.zeros_like(deltas[0][key])
                                else:
                                    stacked = torch.stack([d[key] for d in deltas], dim=0)
                                    s_stacked, _ = torch.sort(stacked, dim=0)
                                    retained = s_stacked[k : n_curr - k]
                                    reduced[key] = retained.sum(dim=0) / float(D_trim)
                            kept = None
                        else:
                            reduced, kept = self._reduce_deltas(deltas, [n for _, _, n in ok], keys)
                    elif self.rule == "centered_clip" and self._brem_anchor is not None and anchor_vec is not None:
                        flat = torch.stack([torch.cat([d[k].reshape(-1) for k in keys]) for d in deltas], dim=0)
                        reduced_flat = centered_clip(
                            flat,
                            anchor_vec,
                            tau=float(self.rule_params["tau"]),
                            iterations=int(self.rule_params["iterations"]),
                        )
                        reduced = self._unflatten_to_dict(reduced_flat, keys)
                        kept = None
                    else:
                        reduced, kept = self._reduce_deltas(deltas, [n for _, _, n in ok], keys)
                    stats.update(self._reduction_diagnostics(deltas, keys))
                except ValueError as exc:  # the rule's own precondition, e.g. Krum's n >= 2f + 3
                    if apply_noise and self.z > 0.0 and self.strict_dp_ledger:
                        # Rule preconditions interpolate the reporting count into their message; withhold it.
                        stats.update(failed=True, message=f"round {server_round}: rule {self.rule!r} refused: precondition not met",
                                     aggregated=None, dropped=[], filtered=[], timings=None)
                    else:
                        stats.update(failed=True, message=f"round {server_round}: rule {self.rule!r} refused: {exc}")
                    return None, stats
                if is_dp_round:
                    assert_dp_fp32(reduced, name="ComposedStrategy.reduced")
                stats["timings"]["rule"] = time.perf_counter() - t
                raw_reduced_norm = math.sqrt(sum(float((reduced[k] ** 2).sum()) for k in keys))

        if self._dp_arc is not None or self._brem_anchor is not None:
            sens = self._sensitivity(len(ok), clip_override=active_clip, anchor_norm=anchor_norm)
        else:
            sens = self._sensitivity(len(ok))
        std = self.z * sens if (sens is not None and self.z > 0) else 0.0
        if apply_noise and self.z > 0.0 and not std > 0.0:
            # DP was requested but no positive noise scale could be sized: fail closed rather than
            # release an un-noised aggregate.
            stats.update(failed=True, message=f"round {server_round}: central DP noise scale is not positive; round refused")
            if self.strict_dp_ledger:
                stats.update(aggregated=None, dropped=[], filtered=[], timings=None)
            return None, stats

        # Pre-flight Martingale Privacy Filter check (before drawing noise or mutating state)
        pending_filter_charge = None
        if apply_noise and self.z > 0.0 and self._privacy_filter is not None:
            from fedlearn.privacy.adaptive_filter import RoundPrivacyCharge

            ind_z = (
                self._dp_arc.config.indicator_noise_multiplier
                if (self._dp_arc is not None and self._dp_arc.config.mode == "indicator")
                else None
            )
            q_eps = (
                self._dp_arc.config.quantile_epsilon
                if (self._dp_arc is not None and self._dp_arc.config.mode == "trimmed_quantile")
                else None
            )
            pending_filter_charge = RoundPrivacyCharge(
                round_idx=int(server_round),
                noise_multiplier=self.z,
                sample_rate=self.sample_rate,
                clip_norm=active_clip,
                sensitivity=sens,
                dropout_rate=self.dropout_rate,
                expected_cohort=self.public_cohort or (
                    int(round(self.fixed_denominator)) if self.fixed_denominator is not None else len(ok)
                ),
                realized_cohort=len(ok),
                fixed_denominator=self.fixed_denominator,
                indicator_noise_multiplier=ind_z,
                quantile_epsilon=q_eps,
            )
            approved, info = self._privacy_filter.can_spend(pending_filter_charge)
            if not approved:
                if self._dp_arc is not None and saved_dp_arc_clip is not None:
                    self._dp_arc._clip_norm = float(saved_dp_arc_clip)
                    self._dp_arc._indicator_clipper.clip_norm = float(saved_dp_arc_clip)
                self._privacy_filter.step(pending_filter_charge, raise_on_refusal=False)
                stats.update(
                    failed=True,
                    message=f"round {server_round}: privacy filter refused ({info['reason']})",
                    privacy_filter=self._privacy_filter.ledger_summary(),
                )
                if self.strict_dp_ledger:
                    stats.update(aggregated=None, dropped=[], filtered=[], timings=None)
                return None, stats

        t = time.perf_counter()
        d_ambient = sum(reduced[k].numel() for k in keys)
        with (_tf32_off_scope() if (apply_noise and std > 0.0) else nullcontext()):
            if apply_noise and std > 0.0:
                assert_dp_fp32(reduced, name="ComposedStrategy.pre_noise_reduced")
            if self.subspace_dim is not None and self.subspace_dim < d_ambient:
                from fedlearn.privacy.subspace import SubspaceProjector
                canonical_keys = sorted(keys)
                projector = SubspaceProjector(
                    in_dim=d_ambient,
                    subspace_dim=self.subspace_dim,
                    base_seed=self.subspace_seed,
                )
                z = projector.project_dict(reduced, canonical_keys, server_round=server_round)
                if apply_noise and std > 0.0:
                    if self._noise_correlator is not None:
                        from fedlearn.privacy.bandmf import BandMFNoiseCorrelator, BLTMechanism

                        if isinstance(self._noise_correlator, (BandMFNoiseCorrelator, BLTMechanism)):
                            noise_k = self._noise_correlator.step_tensor(
                                z.shape,
                                std,
                                generator=self._generator,
                                csprng=self.csprng_noise,
                                high_precision=self.high_precision_noise,
                            )
                        else:
                            noise_k = self._noise_correlator.step_tensor(z.shape, std, generator=self._generator)
                    else:
                        noise_k = sample_gaussian_noise(
                            z.shape,
                            std,
                            generator=self._generator,
                            device=z.device,
                            dtype=z.dtype,
                            csprng=self.csprng_noise,
                            high_precision=self.high_precision_noise,
                        )
                    noisy_z = z + noise_k
                else:
                    noisy_z = z
                reduced = projector.reconstruct_dict(noisy_z, reduced, canonical_keys, server_round=server_round)
            elif apply_noise and std > 0.0:
                if self._noise_correlator is not None:
                    from fedlearn.privacy.bandmf import BandMFNoiseCorrelator, BLTMechanism

                    if isinstance(self._noise_correlator, (BandMFNoiseCorrelator, BLTMechanism)):
                        noise_dict = self._noise_correlator.step_dict(
                            reduced,
                            keys,
                            std,
                            generator=self._generator,
                            csprng=self.csprng_noise,
                            high_precision=self.high_precision_noise,
                        )
                    else:
                        noise_dict = self._noise_correlator.step_dict(reduced, keys, std, generator=self._generator)
                    for k in keys:
                        reduced[k] = reduced[k] + noise_dict[k]
                else:
                    for k in keys:
                        noise = sample_gaussian_noise(
                            reduced[k].shape,
                            std,
                            generator=self._generator,
                            device=reduced[k].device,
                            dtype=reduced[k].dtype,
                            csprng=self.csprng_noise,
                            high_precision=self.high_precision_noise,
                        )
                        reduced[k] = reduced[k] + noise
            if apply_noise and std > 0.0:
                assert_dp_fp32(reduced, name="ComposedStrategy.post_noise_reduced")
        stats["timings"]["noise"] = time.perf_counter() - t

        # Commit post-release stateful trackers (apply_noise=True only)
        if apply_noise and self._dp_arc is not None:
            eff_denom = (
                int(round(self.fixed_denominator))
                if self.fixed_denominator is not None
                else (self.public_cohort or len(ok))
            )
            next_clip, arc_stats = self._dp_arc.step_from_norms(
                norms, cohort_size=eff_denom, dp_active=(self.z > 0.0)
            )
            self.clip_norm = next_clip
            arc_stats["effective_joint_noise_multiplier"] = self.effective_joint_noise_multiplier()
            stats["dp_arc"] = arc_stats

        if apply_noise and self._brem_anchor is not None:
            flat_release = torch.cat([reduced[k].reshape(-1) for k in keys])
            updated_anchor = self._brem_anchor.update(flat_release)
            if self.rule != "centered_clip":
                reduced = self._unflatten_to_dict(updated_anchor, keys)
            stats["dp_brem"] = {
                "anchor_norm": _safe_l2_norm(updated_anchor),
                "momentum_beta": self.brem_momentum,
                "reset_window": self.brem_anchor_reset_window,
                "step_count": self._brem_anchor.step_count,
            }

        if pending_filter_charge is not None and self._privacy_filter is not None:
            entry = self._privacy_filter.step(pending_filter_charge, raise_on_refusal=False)
            stats["privacy_filter"] = {
                "mode": self._privacy_filter.config.mode,
                "epsilon_spent": entry.cumulative_epsilon,
                "remaining_epsilon": entry.remaining_epsilon,
                "approx_gdp_epsilon": entry.approx_gdp_epsilon,
                "rounds_completed": self._privacy_filter.rounds_completed,
                "effective_noise_multiplier": entry.effective_noise_multiplier,
                "effective_sample_rate": entry.effective_sample_rate,
            }

        out = OrderedDict()
        for k in keys:
            val = self._global[k] + reduced[k]
            if "running_var" in k or k.endswith(".var"):
                val = torch.clamp(val, min=1e-6)
            out[k] = val

        # --- Release Ledger Enforcement (WS2) ---
        # When central DP noise is active, un-noised statistics derived from client inputs
        # (aggregate_delta_norm, clip_rate, mean_shrink, orig_norms, kept_share) leak private
        # information across the release boundary. Under strict_dp_ledger, these are censored (None).
        # The norm of the post-perturbation release (noisy_aggregate_delta_norm) is safe by post-processing.
        is_dp_active = apply_noise and std > 0.0
        noisy_norm = (
            math.sqrt(sum(float((reduced[k] ** 2).sum()) for k in keys))
            if is_dp_active
            else None
        )
        if is_dp_active and self.strict_dp_ledger:
            agg_norm = None
            c_rate = None
            m_shrink = None
            o_norms = None
            k_share = None
            if self.adjacency == "add_remove":
                stats["aggregated"] = None
            stats["dropped"] = []
            stats["filtered"] = []
            # Under central DP with strict_dp_ledger, per-stage execution timings (clip, rule, noise, optimizer)
            # scale with the participant cohort size and leak composition/filtering details across the release
            # boundary (Loophole L7). Therefore, timings is censored (None) under strict DP ledger.
            # Consumers like simulation engine.py run with strict_dp_ledger=False when profiling timings.
            stats["timings"] = None
        else:
            agg_norm = raw_reduced_norm
            c_rate = (sum(1 for s in shrink if s < 1.0) / len(shrink)) if shrink else 0.0
            m_shrink = (sum(shrink) / len(shrink)) if shrink else 1.0
            o_norms = ({str(c): x for (c, _, _), x in zip(ok, norms)} if (self.z == 0.0 and ok) else None)
            k_share = ({str(c): s for (c, _, _), s in zip(ok, kept)} if kept is not None else None)

        stats.update(
            expected_cohort=self.public_cohort or self.fixed_denominator,
            aggregate_delta_norm=agg_norm,
            noisy_aggregate_delta_norm=noisy_norm,
            orig_norms=o_norms,
            clip_rate=c_rate,
            mean_shrink=m_shrink,
            sensitivity=sens,
            noise_std=std,
            effective_joint_noise_multiplier=(
                self.effective_joint_noise_multiplier() if is_dp_active else 0.0
            ),
            subspace_dim=self.subspace_dim,
            snr_amplification=(
                math.sqrt(d_ambient / self.subspace_dim)
                if (self.subspace_dim is not None and self.subspace_dim < d_ambient)
                else 1.0
            ),
            noise_reduction_factor=(
                float(self.subspace_dim) / float(d_ambient)
                if (self.subspace_dim is not None and self.subspace_dim < d_ambient)
                else 1.0
            ),
            kept_share=k_share,
        )
        return out, stats

    def aggregate_fit(self, server_round, results):
        out, stats = self._pipeline(server_round, results, apply_noise=True)
        if out is None:
            self.last_round_stats = stats
            log.error(stats["message"])
            return None
        if (results or (self.z > 0.0 and self.fixed_denominator is not None)) and self._fedopt is not None:
            t = time.perf_counter()
            out = self._fedopt.aggregate_fit(server_round, [(OrderedDict((k, v.clone()) for k, v in out.items()), 1)])
            if stats.get("timings") is not None:
                stats["timings"]["optimizer"] = time.perf_counter() - t
        self._global = OrderedDict((k, v.detach().float().cpu().clone()) for k, v in out.items())
        self.last_round_stats = stats
        return out

    def preview(self, results, server_round: int = 0):
        """Noise-free aggregate of ``results`` with this strategy's rule and clip, without changing
        any state (used to measure an attack's deviation from the honest-only aggregate)."""
        out, _ = self._pipeline(server_round, results, apply_noise=False)
        return out

    def evaluate(self, server_round, parameters):
        if self.evaluate_fn is None:
            return None
        return self.evaluate_fn(server_round, parameters)
