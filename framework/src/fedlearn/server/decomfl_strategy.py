# src/fedlearn/server/decomfl_strategy.py
"""
DeComFL server-side aggregation strategy.

Implements the server protocol of DeComFL — "Achieving Dimension-Free
Communication in Federated Learning via Zeroth-Order Optimization"
(Li, Ying, Liu, Dong, Yang; ICLR 2025; https://arxiv.org/abs/2405.15861).

Aligned with the authors' reference implementation
https://github.com/ZidongLiu/DeComFL (Apache-2.0); that attribution and license
are retained here per Apache-2.0 section 4.
"""

import logging
import math
import threading
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from fedlearn.estimators.perturbation import canonical_perturbation
from fedlearn.estimators.zeroth_order import normalize_estimator_method
from fedlearn.security.verifiable_decomfl import (
    ScalarDPAccountant,
    ScalarDPConfig,
    VerifiableScalarSubmission,
    aggregate_decomfl_scalars,
    apply_scalar_central_dp,
    verify_verifiable_submission,
)
from .strategy import Strategy

log = logging.getLogger(__name__)


# --- Learning-rate stability envelope (measured, not assumed) -------------------------------
# DeComFL's learning rate is NOT dimension-transferable. The zeroth-order estimate has
# ||g_hat|| ~ sqrt(d/P) * ||grad f||, so it is systematically LONGER than the true gradient as d
# grows — an eta tuned at one dimension overshoots at a larger one and the run diverges.
#
# Measured; see the project's DeComFL experiment records:
#   mu_eta_dimension_scaling.json — at d=103,002 the reference eta diverges to loss ~1e19;
#       scaling eta by sqrt(d0/d) ALONE restores it (0.9815 AUC). Scaling mu alone does not.
#   stability_ladder.json — at the reference eta: stable through d=20,602, diverged from
#       d=30,902. The d=30,902 cell reaches 0.9805 AUC and THEN explodes, so the accuracy column
#       cannot see it coming; only the shared-seed replay check caught it.
#
# The invariant is S = eta * sqrt(d), constant along the scaling law.
LR_REFERENCE_D = 1026            # the shipped frozen head, Linear(512 -> 2)
LR_REFERENCE_ETA = 0.01          # measured stable there
LR_MEASURED_STABLE_D = 20602     # largest d that converged at LR_REFERENCE_ETA
LR_MEASURED_DIVERGENT_D = 30902  # smallest d that diverged at LR_REFERENCE_ETA
LR_STABLE_MAX_S = LR_REFERENCE_ETA * math.sqrt(LR_MEASURED_STABLE_D)        # ~1.435
LR_DIVERGENT_MIN_S = LR_REFERENCE_ETA * math.sqrt(LR_MEASURED_DIVERGENT_D)  # ~1.758

# Rounds a stalled client may pin the history floor before we say so out loud.
HISTORY_PIN_WARN_LAG = 16


def lr_stability_statistic(eta: float, d: int) -> float:
    """S = eta*sqrt(d) — the quantity held constant by DeComFL's learning-rate scaling law."""
    return eta * math.sqrt(d)


def suggested_eta(d: int) -> float:
    """The dimension-scaled learning rate: eta0 * sqrt(d0/d).

    Reproduces the value that rescued the diverged d=103,002 cell in
    `mu_eta_dimension_scaling.json` (0.0009980466738393954) exactly.
    """
    return LR_REFERENCE_ETA * math.sqrt(LR_REFERENCE_D / d)


class DeComFLRebuildGap(RuntimeError):
    """A client's DeComFL rebuild chain has a missing round: the server lacks the shared
    seeds and/or averaged gradients for a round the client must replay to catch up. Handing
    back a history with that round SILENTLY DROPPED (the old behaviour) would let the client
    rebuild on an incomplete update chain and diverge from the true global model with no
    error surfaced anywhere — so we fail loud instead (FR-4)."""


class DeComFL(Strategy):
    """
    DeComFL strategy with dimension-free communication.

    Key features:
    - Communicates gradient scalars + seeds instead of full model parameters
    - Maintains seed history and gradient history for model rebuilding
    - Tracks client participation for proper synchronization
    """

    def __init__(
            self,
            initial_parameters: OrderedDict[str, torch.Tensor],
            evaluate_fn: Optional[Callable] = None,
            min_fit_clients: int = 1,
            clients_per_round: int = None,
            num_local_steps: int = 1,
            num_perturbations: int = 10,
            learning_rate: float = 0.001,
            smoothing_param: float = 0.001,
            seed: int = 42,
            allow_unstable_lr: bool = False,
            grad_estimate_method: str = "forward",
            aggregation_method: str = "mean",
            trim_ratio: float = 0.1,
            byzantine_fraction: float = 0.0,
            scalar_clip_norm: Optional[float] = None,
            dp_config: Optional[ScalarDPConfig] = None,
            dp_noise_seed: Optional[int] = None,
            zkp_bound: Optional[int] = None,
            zkp_scale: int = 1_000_000,
            require_zkp: bool = False,
    ):
        """
        Args:
            initial_parameters: Initial model parameters
            evaluate_fn: Function to evaluate global model
            min_fit_clients: Minimum clients for aggregation
            clients_per_round: Number of clients per round
            num_local_steps: K - local SGD steps per round
            num_perturbations: P - number of perturbations
            learning_rate: eta - learning rate
            smoothing_param: mu - smoothing parameter for ZO estimation
            seed: Random seed
            allow_unstable_lr: Downgrade the measured-divergent learning-rate check from an error
                to a warning.
            grad_estimate_method: 'forward' or 'central' finite-difference estimator.
            aggregation_method: Scalar aggregation rule ('mean', 'median', or 'trimmed_mean').
            trim_ratio: Per-tail trim fraction beta in [0, 0.5) for 'trimmed_mean'.
            byzantine_fraction: Estimated malicious fraction checked against estimator breakdown.
            scalar_clip_norm: Optional L2 clip norm applied to each client's K x P scalar vector.
            dp_config: Optional ScalarDPConfig for dimension-free central DP on scalars.
            dp_noise_seed: Optional RNG seed for central DP Gaussian noise (None uses CSPRNG).
            zkp_bound: Optional integer bound B for Pedersen range proofs [-B, B].
            zkp_scale: Fixed-point quantization scale for Pedersen range proofs.
            require_zkp: If True, reject verifiable submissions failing ZKP verification.
        """
        self.initial_parameters = initial_parameters
        self.evaluate_fn = evaluate_fn
        self.min_fit_clients = min_fit_clients
        self.clients_per_round = clients_per_round if clients_per_round is not None else min_fit_clients

        # DeComFL hyperparameters
        self.K = num_local_steps
        self.P = num_perturbations
        self.eta = learning_rate
        self.mu = smoothing_param
        self.grad_estimate_method = normalize_estimator_method(grad_estimate_method)

        agg_rule = str(aggregation_method).lower().replace("-", "_")
        if agg_rule not in ("mean", "median", "trimmed_mean"):
            raise ValueError(
                f"aggregation_method must be 'mean', 'median', or 'trimmed_mean', got {aggregation_method!r}"
            )
        if not (0.0 <= float(trim_ratio) < 0.5):
            raise ValueError(f"trim_ratio must be in [0, 0.5), got {trim_ratio}")
        if scalar_clip_norm is not None and (scalar_clip_norm <= 0 or not math.isfinite(scalar_clip_norm)):
            raise ValueError(f"scalar_clip_norm must be positive finite or None, got {scalar_clip_norm}")
        if zkp_bound is not None and int(zkp_bound) < 0:
            raise ValueError(f"zkp_bound must be >= 0 or None, got {zkp_bound}")
        if int(zkp_scale) <= 0:
            raise ValueError(f"zkp_scale must be > 0, got {zkp_scale}")

        self.aggregation_method = agg_rule
        self.trim_ratio = float(trim_ratio)
        self.byzantine_fraction = float(byzantine_fraction)
        self.scalar_clip_norm = None if scalar_clip_norm is None else float(scalar_clip_norm)
        self.dp_config = dp_config
        self.dp_enabled = dp_config is not None
        self._dp_rng = np.random.default_rng(int(dp_noise_seed)) if dp_noise_seed is not None else None
        self.zkp_bound = None if zkp_bound is None else int(zkp_bound)
        self.zkp_scale = int(zkp_scale)
        self.require_zkp = bool(require_zkp)
        self.dp_accountant: Optional[ScalarDPAccountant] = None
        if dp_config is not None and agg_rule == "mean":
            self.dp_accountant = ScalarDPAccountant(dp_config)
        self.last_round_failed = False
        self.last_round_message: Optional[str] = None
        self.last_round_stats: Dict[str, object] = {}

        # Algorithm 3, Line 2: Initialize history. Keyed by ROUND NUMBER (1-based, matching
        # coordinator.current_round) so aggregate_fit / get_rebuild_history index by round
        # unambiguously.
        self.seed_history: Dict[int, List[List[int]]] = {}        # round -> seeds[k][p]
        self.gradient_history: Dict[int, List[List[float]]] = {}  # round -> avg_grad[k][p]
        self._seed_lock = threading.Lock()  # guards get_or_create_seeds against concurrent client RPCs

        # Track last participation round for each client
        self.client_last_round: Dict[str, int] = {}

        # Current global model parameters (flattened)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.global_params_flat = self._flatten_params(initial_parameters)

        # Local RNG for seed generation. Does NOT mutate the process-global numpy/torch RNG.
        self._seed_rng = np.random.default_rng(seed)

        self._validate_learning_rate(allow_unstable_lr)

        # One-shot startup banner — INFO so it's captured in normal logs.
        log.info(
            "DeComFL initialised: K=%d, P=%d, eta=%g, mu=%g, estimator=%s, agg=%s, model_dim=%d",
            self.K, self.P, self.eta, self.mu, self.grad_estimate_method,
            self.aggregation_method, len(self.global_params_flat),
        )

    def _validate_learning_rate(self, allow_unstable: bool) -> None:
        """Check eta against the MEASURED dimension-stability envelope (see the module constants).

        The strategy has always known both d and eta at construction and validated neither, and the
        record shows the same divergence being hit twice — once documented
        (`decomfl_unscaled_lr_divergence.json`) and then repeated at d=1.6M
        (`ondevice_large_d_diverged_unscaled_lr.json`). This is that check.

        Deliberately three-tiered rather than a single threshold: below the largest measured-stable
        S we say nothing, above the smallest measured-DIVERGENT S we refuse, and the band between
        them is unmeasured, so it warns instead of pretending to know.
        """
        d = len(self.global_params_flat)
        s = lr_stability_statistic(self.eta, d)
        if s <= LR_STABLE_MAX_S:
            return

        advice = (
            f"eta*sqrt(d) = {s:.3f} at eta={self.eta:g}, d={d}. The measured envelope is "
            f"stable to {LR_STABLE_MAX_S:.3f} (d={LR_MEASURED_STABLE_D}) and divergent from "
            f"{LR_DIVERGENT_MIN_S:.3f} (d={LR_MEASURED_DIVERGENT_D}) at eta={LR_REFERENCE_ETA:g}. "
            f"The dimension-scaled rate for d={d} is eta={suggested_eta(d):.3g}."
        )

        if s < LR_DIVERGENT_MIN_S:
            log.warning(
                "DeComFL learning rate is above the largest measured-stable value and inside the "
                "UNMEASURED band; it may diverge. %s Suggested: eta=%.3g.", advice, suggested_eta(d),
            )
            return

        if allow_unstable:
            log.warning(
                "DeComFL learning rate is in the measured-DIVERGENT regime and was explicitly "
                "permitted via allow_unstable_lr. Expect the run to learn and then explode. %s",
                advice,
            )
            return

        raise ValueError(
            "DeComFL learning rate is in the regime measured to DIVERGE. " + advice + " "
            "This failure is silent — the diverging cell reached 0.9805 AUC before exploding to "
            "loss 9.2e18, so an accuracy curve will not warn you. Pass allow_unstable_lr=True to "
            "proceed anyway."
        )

    def initialize_parameters(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        """Initialize global model parameters."""
        return self.initial_parameters

    def generate_seeds(self, round_idx: int) -> List[List[int]]:
        """
        Generate random seeds for perturbations.
        Algorithm 3, Line 5

        Returns:
            seeds[k][p] = seed for local step k, perturbation p
        """
        seeds = []
        for k in range(self.K):
            k_seeds = []
            for p in range(self.P):
                seed = int(self._seed_rng.integers(0, 2 ** 31 - 1))
                k_seeds.append(seed)
            seeds.append(k_seeds)

        return seeds

    def get_or_create_seeds(self, round_idx: int) -> List[List[int]]:
        """Return the seeds for ``round_idx``, generating them EXACTLY ONCE.

        DeComFL requires every client in a round to perturb along the same
        seed-derived direction z, so seeds must be generated once per round and
        shared by all clients — never regenerated per client RPC (audit #28).
        This is the single entry point grpc_servicer must call: it is idempotent
        and thread-safe, and records each round's seeds in ``seed_history`` once,
        keyed by the round number that ``aggregate_fit`` indexes with.
        """
        with self._seed_lock:
            seeds = self.seed_history.get(round_idx)
            if seeds is None:
                seeds = self.generate_seeds(round_idx)
                self.seed_history[round_idx] = seeds
            return seeds

    def get_rebuild_history(self, client_id: str, current_round: int) -> List[Dict]:
        """Get history needed for client to rebuild model."""
        last_round = self.client_last_round.get(client_id)
        if last_round is None:
            # First contact: the client has just downloaded the CURRENT global model
            # (x_{current_round-1}) via get_global_model, so it is already synced through
            # round current_round-1. Record that baseline so a LATE joiner does not replay
            # pre-join rounds on top of the model it just downloaded (which would double-apply,
            # FR-1 late-join). For a client present from round 1 this is 0, correctly yielding
            # an empty history.
            last_round = current_round - 1
            self.client_last_round[client_id] = last_round

        if last_round >= current_round - 1:
            return []

        rebuild_history = []
        for r in range(last_round + 1, current_round):
            # Every completed round in the catch-up range MUST have both its shared seeds
            # (recorded once by get_or_create_seeds) and its averaged gradients (recorded by
            # aggregate_fit). A missing round is a torn server history: silently dropping it
            # (the old behaviour) handed the client an incomplete update chain and diverged
            # its local model from the true global model with no error anywhere. Fail loud
            # (FR-4) — the servicer maps this to a hard RPC error and logs it, so the gap is
            # detected instead of corrupting the client.
            has_seeds = r in self.seed_history
            has_grads = r in self.gradient_history
            if not (has_seeds and has_grads):
                missing = []
                if not has_seeds:
                    missing.append("seeds")
                if not has_grads:
                    missing.append("gradients")
                raise DeComFLRebuildGap(
                    f"DeComFL rebuild history for client '{client_id}' is missing "
                    f"{' and '.join(missing)} for round {r} "
                    f"(catch-up range {last_round + 1}..{current_round - 1}). Refusing to hand "
                    "back a torn rebuild chain that would silently diverge the client's model."
                )
            rebuild_history.append({
                'round_number': r,
                'seeds': self.seed_history[r],
                'gradients': self.gradient_history[r]
            })

        return rebuild_history

    def aggregate_fit(
            self,
            server_round: int,
            results: List[Tuple[str, List[List[float]], int]],  # (client_id, gradients, num_examples)
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        """
        Aggregate gradient scalars and update global model.
        Algorithm 3, Lines 10-12

        Supports standard FedAvg mean, scalar L2 clipping, Byzantine-robust
        coordinate-wise median / trimmed-mean, and dimension-free scalar central DP.
        """
        self.last_round_failed = False
        self.last_round_message = None
        self.last_round_stats = {}

        if not results:
            return None

        log.debug("Aggregating %d client updates for round %d", len(results), server_round)

        client_gradients = {}
        for client_id, grad_scalars, _num_examples in results:
            if not isinstance(grad_scalars, (list, tuple)) or len(grad_scalars) != self.K:
                raise ValueError(f"Client {client_id} sent invalid grad_scalars: expected outer length {self.K}")
            for k_idx, row in enumerate(grad_scalars):
                if not isinstance(row, (list, tuple)) or len(row) != self.P:
                    raise ValueError(f"Client {client_id} sent invalid grad_scalars row {k_idx}: expected length {self.P}")
                for p_idx, s in enumerate(row):
                    if not (isinstance(s, (int, float)) and math.isfinite(s)):
                        raise ValueError(f"Client {client_id} sent non-finite grad_scalar at ({k_idx}, {p_idx}): {s}")
            client_gradients[client_id] = grad_scalars
            self.client_last_round[client_id] = server_round - 1

        n_clients = len(client_gradients)
        if self.aggregation_method == "mean" and self.scalar_clip_norm is None and self.dp_config is None:
            g_sums = [
                [sum(gs[k][p] for gs in client_gradients.values()) for p in range(self.P)]
                for k in range(self.K)
            ]
            self.gradient_history[server_round] = [
                [g / max(n_clients, 1) for g in row] for row in g_sums
            ]
            self.last_round_stats = {"aggregation_method": "mean", "num_clients": n_clients}
            return self._apply_zo_update(server_round, g_sums, n_clients)

        client_matrices = list(client_gradients.values())
        try:
            if self.dp_config is not None:
                effective_cfg = self.dp_config
                if self.scalar_clip_norm is not None and self.scalar_clip_norm != self.dp_config.clip_norm:
                    effective_cfg = ScalarDPConfig(
                        clip_norm=self.scalar_clip_norm,
                        target_epsilon=self.dp_config.target_epsilon,
                        delta=self.dp_config.delta,
                        rounds=self.dp_config.rounds,
                        sample_rate=self.dp_config.sample_rate,
                        adjacency=self.dp_config.adjacency,
                        accountant=self.dp_config.accountant,
                        noise_multiplier=self.dp_config.noise_multiplier,
                    )
                if self.dp_accountant is None:
                    sens_scale = 1.0
                    if self.aggregation_method == "trimmed_mean":
                        tk = int(self.trim_ratio * n_clients)
                        if 2 * tk >= n_clients:
                            raise ValueError(f"trim_ratio={self.trim_ratio} trims all clients (n={n_clients})")
                        sens_scale = math.sqrt(max(1, self.K * self.P)) * (n_clients / float(n_clients - 2 * tk))
                    elif self.aggregation_method == "median":
                        if n_clients < 3:
                            raise ValueError("scalar DP with median requires at least 3 clients")
                        sens_scale = math.sqrt(max(1, self.K * self.P)) * float(n_clients)
                    self.dp_accountant = ScalarDPAccountant(effective_cfg, sensitivity_scale=sens_scale)
                avg_scalars, stats = apply_scalar_central_dp(
                    client_matrices,
                    effective_cfg,
                    method=self.aggregation_method,
                    trim_ratio=self.trim_ratio,
                    byzantine_fraction=self.byzantine_fraction,
                    rng=self._dp_rng,
                    accountant=self.dp_accountant,
                )
            else:
                avg_scalars, stats = aggregate_decomfl_scalars(
                    client_matrices,
                    method=self.aggregation_method,
                    trim_ratio=self.trim_ratio,
                    byzantine_fraction=self.byzantine_fraction,
                    clip_norm=self.scalar_clip_norm,
                )
        except ValueError as exc:
            self.last_round_failed = True
            self.last_round_message = f"DeComFL round {server_round} aggregation refused: {exc}"
            log.error(self.last_round_message)
            return None

        self.last_round_stats = {"aggregation_method": self.aggregation_method, **stats}
        self.gradient_history[server_round] = [[float(v) for v in row] for row in avg_scalars]
        g_sums = [[float(v) * n_clients for v in row] for row in avg_scalars]
        return self._apply_zo_update(server_round, g_sums, n_clients)

    def aggregate_fit_verifiable(
            self,
            server_round: int,
            submissions: Sequence[VerifiableScalarSubmission],
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        """Verify each submission's Pedersen range ZKP before aggregating survivors."""
        self.last_round_failed = False
        self.last_round_message = None
        self.last_round_stats = {}

        if not submissions:
            return None

        verified_results: List[Tuple[str, List[List[float]], int]] = []
        rejected: List[str] = []
        for sub in submissions:
            if int(sub.round_index) != int(server_round):
                rejected.append(sub.client_id)
                continue
            if self.zkp_bound is not None and int(sub.bound) != self.zkp_bound:
                rejected.append(sub.client_id)
                continue
            if not verify_verifiable_submission(sub):
                rejected.append(sub.client_id)
                log.warning(
                    "Rejected DeComFL ZKP submission from client %s in round %d",
                    sub.client_id, server_round,
                )
                continue
            verified_results.append((sub.client_id, sub.grad_scalars, sub.num_examples))

        if rejected and self.require_zkp and not verified_results:
            self.last_round_failed = True
            self.last_round_message = (
                f"DeComFL round {server_round}: all {len(rejected)} verifiable submissions failed ZKP check"
            )
            self.last_round_stats = {"rejected_zkp_clients": rejected}
            log.error(self.last_round_message)
            return None

        if not verified_results:
            self.last_round_stats = {"rejected_zkp_clients": rejected}
            return None

        updated = self.aggregate_fit(server_round, verified_results)
        self.last_round_stats["rejected_zkp_clients"] = rejected
        self.last_round_stats["verified_zkp_clients"] = len(verified_results)
        return updated

    def _apply_zo_update(
            self,
            server_round: int,
            g_sums: List[List[float]],
            num_clients: int,
    ) -> OrderedDict[str, torch.Tensor]:
        """Apply one DeComFL update from the per-(k,p) summed gradient scalars.

        Shared by the plaintext and secure paths so the two cannot drift: whichever way the sums
        were obtained, the model moves identically.
        """
        x_current = self.global_params_flat.clone()

        # For each local step
        for k in range(self.K):
            delta = torch.zeros_like(x_current)

            for p in range(self.P):
                # z depends only on (k, p), NOT on the client — regenerate it once and use the
                # summed gradient scalar (O(K*P) instead of the v1 O(K*P*N) loop, C-1).
                z = self._generate_perturbation(self.seed_history[server_round][k][p])
                delta += g_sums[k][p] * z

            # Average across clients and perturbations.
            delta = delta / max(num_clients * self.P, 1)

            # Update model parameters. The 1/P averaging above IS the paper's update; the v1 code
            # cancelled it with an extra * self.P, stepping the global model P x too far and off the
            # rebuild trajectory (Bug 1, B1-C1). No * self.P here.
            x_current = x_current - self.eta * delta

        # Update global model
        self.global_params_flat = x_current

        self._prune_history(server_round)

        # Convert back to OrderedDict format
        updated_params = self._unflatten_params(x_current, self.initial_parameters)

        return updated_params

    def aggregate_fit_secure(
            self,
            server_round: int,
            masked_values: List[torch.Tensor],
            summed_shares: Dict[int, torch.Tensor],
            threshold: int,
            num_clients: int,
    ) -> Optional[OrderedDict[str, torch.Tensor]]:
        """P2-2: aggregate a round in which clients sent MASKED scalars (LightSecAgg).

        The server recovers ``sum_i x_i`` over the survivors without ever seeing any individual
        client's contribution, then feeds it to the same :meth:`_apply_zo_update` the plaintext
        path uses — so the resulting model matches the plaintext one to within the quantisation
        bound (``n / (2 * scale)`` per scalar; see fedlearn.security.secure_aggregation).

        This is cheap here precisely because the payload is ``K * P`` scalars rather than a
        d-dimensional vector: the masking cost does not scale with the model.

        Args:
            masked_values: each survivor's ``y_i``, a flat ``[K*P]`` int64 field vector.
            summed_shares: ``{holder_index: summed_share}`` — one vector per holder, whatever the
                dropout count (the one-shot property).
            threshold: Shamir reconstruction threshold.
            num_clients: survivor count, used for the 1/N averaging.

        Returns:
            The updated global model, or ``None`` if no masked values were supplied.
        """
        from fedlearn.security.lightsecagg import recover_aggregate

        if not masked_values:
            return None

        recovered = recover_aggregate(
            masked_values=masked_values,
            summed_shares=summed_shares,
            threshold=threshold,
        )
        expected = self.K * self.P
        if recovered.numel() != expected:
            raise ValueError(
                f"secure round recovered {recovered.numel()} scalars, expected K*P = {expected}"
            )

        flat = recovered.tolist()
        g_sums = [[flat[k * self.P + p] for p in range(self.P)] for k in range(self.K)]

        # Record the round's AVERAGED scalars so a client catching up can replay it.
        #
        # The plaintext path stores this from the coordinator, which holds the per-client results.
        # The secure path has none to hold -- that is the point -- so the strategy records it
        # here, from the recovered sum. Skipping it is not a missing optimisation but a torn
        # rebuild chain: get_rebuild_history refuses a round with no gradients (correctly, since
        # a silent gap diverges the client), so a secure round would make rejoin raise
        # DeComFLRebuildGap outright rather than degrade.
        #
        # The AVERAGE, not the sum: clients replay this value directly, and a sum would step every
        # rejoining client num_clients times too far. Nothing individual is exposed -- the average
        # is the aggregate the round already published.
        self.gradient_history[server_round] = [
            [g / max(num_clients, 1) for g in row] for row in g_sums
        ]

        log.debug("Secure aggregation recovered %d scalars for round %d", expected, server_round)
        return self._apply_zo_update(server_round, g_sums, num_clients)

    def _prune_history(self, server_round: int) -> None:
        """Drop history no client can still ask for.

        ``get_rebuild_history`` hands a client synced through round L the rounds L+1..current-1,
        so every round at or below ``min(client_last_round)`` is unreachable and is dead weight.
        Without this the two histories grow as O(rounds) — 20,000-round runs are routine here —
        which is a poor look for an algorithm whose whole claim is O(1) communication.

        The floor is derived from what clients actually need rather than a fixed window, so a
        round a lagging client still requires is NEVER discarded; that is what keeps this from
        turning a legitimate rejoin into a :class:`DeComFLRebuildGap`. The cost is that one
        stalled client pins the floor and blocks all pruning — correct, but worth saying out
        loud, so it warns instead of growing silently.
        """
        if not self.client_last_round:
            return  # nobody has synced yet; nothing is provably unreachable

        floor = min(self.client_last_round.values())
        for rnd in [r for r in self.seed_history if r <= floor]:
            del self.seed_history[rnd]
            self.gradient_history.pop(rnd, None)
        for rnd in [r for r in self.gradient_history if r <= floor]:
            del self.gradient_history[rnd]

        lag = server_round - floor
        if lag >= HISTORY_PIN_WARN_LAG and lag % HISTORY_PIN_WARN_LAG == 0:
            stalled = sorted(c for c, r in self.client_last_round.items() if r == floor)
            log.warning(
                "DeComFL history pinned at round %d by client(s) %s (synced through %d, %d rounds "
                "behind round %d); %d rounds of seed/gradient history are being retained for their "
                "rebuild chain and cannot be pruned.",
                floor, ", ".join(stalled), floor, lag, server_round, len(self.seed_history),
            )

    def _generate_perturbation(self, seed: int) -> torch.Tensor:
        """Generate perturbation vector from seed.

        CPU-canonical and device-independent (Bug-2 fix): the server and every client must
        regenerate bit-identical z from the same seed, which a seeded torch.randn does NOT
        guarantee across CPU/CUDA/MPS. Delegates to the shared canonical helper, then moves the
        result to the compute device.
        """
        return canonical_perturbation(seed, len(self.global_params_flat)).to(self.device)

    @property
    def model_dim(self) -> int:
        """Length of the server's flat parameter vector — the dimension the shared-seed perturbation
        ``z`` spans. MUST equal each participating client's trainable flat dim (its
        ``estimators.params.num_trainable(model)``); see :meth:`validate_participant_dim`."""
        return len(self.global_params_flat)

    def validate_participant_dim(self, client_flat_dim: int, client_id: str = "") -> None:
        """FR-14 fail-loud guard: reject a client whose trainable flat dimension does not match the
        server's, instead of letting the shared-seed perturbation misalign and the model diverge
        silently. The mismatch means the server was built with a different parameter set than the
        client trains — almost always a full ``state_dict()`` (buffers + frozen params) was passed as
        ``initial_parameters`` where :func:`estimators.params.trainable_state` should have been."""
        if client_flat_dim != self.model_dim:
            who = f" (client {client_id})" if client_id else ""
            raise ValueError(
                f"DeComFL participant dimension mismatch{who}: client reports {client_flat_dim} "
                f"trainable params but the server model_dim is {self.model_dim}. The server's "
                f"initial_parameters must be the requires_grad-filtered trainable layout "
                f"(estimators.params.trainable_state(model)), NOT a full state_dict() — buffers and "
                f"frozen params otherwise inflate the server's flat vector and misalign the "
                f"shared-seed perturbation."
            )

    def _flatten_params(self, params: OrderedDict[str, torch.Tensor]) -> torch.Tensor:
        """Flatten OrderedDict parameters to a 1D tensor.

        CONTRACT (FR-14): ``params`` must be the client's TRAINABLE layout — the requires_grad-filtered
        ``named_parameters()`` order (build it with ``estimators.params.trainable_state(model)``). It is
        NOT a full ``state_dict()``: buffers + frozen params would extend this vector beyond the
        client's and silently misalign the shared-seed perturbation z. Validated per client via
        :meth:`validate_participant_dim`.
        """
        flat = []
        for name, tensor in params.items():
            flat.append(tensor.view(-1))
        return torch.cat(flat).to(self.device)

    def _unflatten_params(
            self,
            flat_params: torch.Tensor,
            template: OrderedDict[str, torch.Tensor]
    ) -> OrderedDict[str, torch.Tensor]:
        """Unflatten 1D tensor back to OrderedDict format."""
        params = OrderedDict()
        offset = 0
        for name, tensor in template.items():
            numel = tensor.numel()
            params[name] = flat_params[offset:offset + numel].view_as(tensor).cpu()
            offset += numel
        return params

    def evaluate(
            self,
            server_round: int,
            parameters: OrderedDict[str, torch.Tensor]
    ) -> Optional[Tuple[float, dict]]:
        """Evaluate the global model."""
        if self.evaluate_fn is None:
            return None

        loss, metrics = self.evaluate_fn(server_round, parameters)
        log.info(
            "DeComFL eval round=%d loss=%.4f metrics=%s",
            server_round, loss, metrics,
        )
        return loss, metrics
