import logging
from inspect import getattr_static
import math
import os
import random
import secrets
import threading
from collections import OrderedDict
from unittest.mock import NonCallableMock
import torch
from typing import Optional, List, Sequence, Tuple, Dict, Any
import time
from threading import Lock
from .strategy import Strategy
from .fedbuff import FedBuff
from .robust_aggregation import clip_l2_norm
from .decomfl_strategy import DeComFL   # FR-6: typed dispatch (no circular import — decomfl_strategy doesn't import coordinator)

log = logging.getLogger(__name__)

# Default per-round client-dropout deadline (seconds). A synchronous FedAvg
# round otherwise blocks forever if a selected client never reports.
DEFAULT_ROUND_TIMEOUT_S = 120.0


def _round_timeout_from_env(default: float) -> float:
    """Read FEDLEARN_ROUND_TIMEOUT_S with a safe int/float parse + fallback."""
    raw = os.environ.get("FEDLEARN_ROUND_TIMEOUT_S")
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        log.warning(
            "Invalid FEDLEARN_ROUND_TIMEOUT_S=%r; falling back to %.1fs",
            raw, default,
        )
        return default
    if value <= 0:
        log.warning(
            "Non-positive FEDLEARN_ROUND_TIMEOUT_S=%r; falling back to %.1fs",
            raw, default,
        )
        return default
    return value


class MalformedDeComFLSubmission(ValueError):
    """A DeComFL gradient-scalar submission whose shape is not the round's expected K x P grid.

    Raised at coordinator ingress so the gRPC servicer can surface it as INVALID_ARGUMENT — a
    malformed grid would otherwise reach aggregate_fit (which indexes grad_scalars[k][p]) and crash
    the aggregation thread after the client was already acknowledged.
    """


def _real_finite_float(val: object) -> Optional[float]:
    if isinstance(val, bool) or isinstance(val, NonCallableMock) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def is_strategy_privacy_protected(strat: object) -> bool:
    """True when ``strat`` enables central differential privacy (with MagicMock guards)."""
    if strat is None:
        return False
    if getattr(strat, "dp_enabled", False) is True:
        return True
    for attr in ("z", "dp_noise_multiplier", "central_noise_multiplier"):
        val = _real_finite_float(getattr(strat, attr, None))
        if val is not None and val > 0.0:
            return True
    dp_cfg = getattr(strat, "dp_config", None)
    if (
        dp_cfg is not None
        and not isinstance(dp_cfg, (bool, str, bytes, int, float, NonCallableMock))
        and not (isinstance(dp_cfg, dict) and not dp_cfg)
        and getattr(dp_cfg, "mechanism", None) != "none"
    ):
        return True
    dp_acc = getattr(strat, "dp_accountant", None)
    if (
        dp_acc is not None
        and not isinstance(dp_acc, (bool, str, bytes, int, float, NonCallableMock))
        and not (isinstance(dp_acc, dict) and not dp_acc)
        and getattr(dp_acc, "mechanism", None) != "none"
    ):
        return True
    return False


class FLCoordinator:
    """
    A class that owns the concept of rounds and signals the main loop when a round is complete.
    """

    def __init__(self, strategy: Strategy, min_clients_for_aggregation: int, clients_per_round: int,
                 round_timeout_s: Optional[float] = None,
                 grad_clip_threshold: Optional[float] = 1000.0,
                 client_update_l2_clip: Optional[float] = None,
                 num_rounds: Optional[int] = None,
                 async_round_completion: bool = False,
                 checkpoint_store=None,
                 async_buffer_mode: Optional[bool] = None,
                 sampling_rate: Optional[float] = None,
                 sampling_seed: Optional[int] = None,
                 client_selector=None,
                 readiness_gate=None):
        self.strategy = strategy
        self.min_clients = min_clients_for_aggregation
        self.clients_per_round = clients_per_round
        self.client_selector = client_selector
        self.readiness_gate = readiness_gate
        self.async_buffer_mode = (
            isinstance(strategy, FedBuff) if async_buffer_mode is None else bool(async_buffer_mode)
        )
        if sampling_rate is not None:
            q_val = float(sampling_rate)
            if not math.isfinite(q_val) or not (0.0 < q_val <= 1.0):
                raise ValueError(f"sampling_rate must be finite and in (0, 1], got {sampling_rate}")
            self.sampling_rate: Optional[float] = q_val
        else:
            self.sampling_rate = None
        self._sampling_rng = (
            random.Random(int(sampling_seed)) if sampling_seed is not None else secrets.SystemRandom()
        )
        self._sampled_decisions: Dict[str, bool] = {}
        self._sampled_cohort: Optional[set[str]] = set() if self.sampling_rate is not None else None
        self._cohort_sampled_explicitly = False
        self._allowed_client_order = None
        self._fixed_head_layout = None
        undeclared = object()
        if getattr_static(strategy, "allowed_client_ids", undeclared) is not undeclared:
            client_ids = strategy.allowed_client_ids
            if (not isinstance(client_ids, (tuple, list)) or not client_ids
                    or any(not isinstance(cid, str) or not cid.strip() for cid in client_ids)
                    or len(set(client_ids)) != len(client_ids)):
                raise ValueError("allowed_client_ids must be a nonempty ordered list of unique identities")
            if min_clients_for_aggregation != len(client_ids) or clients_per_round != len(client_ids):
                raise ValueError("fixed cohort requires minimum and target to equal allowed_client_ids count")
            self._allowed_client_order = {cid: index for index, cid in enumerate(client_ids)}
        # Network servers acknowledge receipt before potentially slow evaluation.
        # In-process callers can retain synchronous round completion.
        self.async_round_completion = async_round_completion
        self._aggregation_in_progress = False
        self._aggregation_worker = None
        self._completed_round_number = 0
        self._completed_round_metrics = {}
        self._completed_round_timings = {}
        self._round_client_timings = {}
        self._round_wire_decode_times = {}
        self.latest_timings = None
        # Cancellation shares this brief publication lock, never the disk-write interval.
        self._publication_lock = threading.Lock()
        self.checkpoint_store = checkpoint_store
        if checkpoint_store is not None:
            from .recovery import validate_checkpoint_strategy
            validate_checkpoint_strategy(strategy)
            if type(num_rounds) is not int or num_rounds < 1:
                raise ValueError("checkpoint recovery requires a fixed positive round budget")

        # SE-3 poisoning defense (layer 2): clamp each DeComFL gradient scalar into
        # [-grad_clip_threshold, +grad_clip_threshold] at ingress. The honest zeroth-order scalar
        # envelope is ~O(10) (O(100) at init), so the 1e3 default sits >=10x above honest support:
        # the clamp is the identity map on honest values, preserving DeComFL's bounded-gradient
        # convergence assumption with zero trajectory bias, while capping a 1e9-scale hijack to a
        # bounded, recoverable per-round step. Set to None to disable. NOT covered here (documented
        # scope): within-bound stealth bias and rail collusion need client identity (SE-1) +
        # reputation; robust aggregation (trimmed-mean/median) is a large-cohort feature deferred
        # behind a min-cohort gate, being a no-op at the 1-3 client cohorts this platform runs.
        self.grad_clip_threshold = grad_clip_threshold

        # Research-only record of each accepted client update (fedlearn.server.update_recorder). None records
        # nothing; build_coordinator sets it from FEDLEARN_RECORD_CLIENT_UPDATES.
        self.update_recorder = None
        # Commitment-only per-round hash-chained transcript recorder (privacy/SecAgg safe).
        self.transcript_recorder = None
        self._last_recorded_global_sha256: Optional[str] = None

        # SE-3 poisoning defense (FedAvg path): optional server-side L2 clip of each client's UPDATE
        # DELTA (params - current global) to this budget, so no single client can move the global by
        # more than it. None disables it (the default): unlike the DeComFL scalar clamp, a too-tight
        # bound on dense FedAvg deltas can bias honest convergence, so it is an opt-in knob. Non-finite
        # rejection (below and in the serializer) is always on and has no such tradeoff.
        self.client_update_l2_clip = client_update_l2_clip

        # Per-round dropout deadline. Precedence: explicit constructor arg >
        # FEDLEARN_ROUND_TIMEOUT_S env var > module default.
        if round_timeout_s is not None:
            self.round_timeout_s = float(round_timeout_s)
        else:
            self.round_timeout_s = _round_timeout_from_env(DEFAULT_ROUND_TIMEOUT_S)

        self._lock = threading.Lock()
        self._round_complete_event = threading.Event()

        self._global_model_params: Optional[OrderedDict[str, torch.Tensor]] = None
        self._client_updates_received: List[Tuple[str, OrderedDict[str, torch.Tensor], int]] = []
        self._client_update_rounds: List[int] = []
        self._registered_clients: set[str] = set()
        # SE-15: pin one connection-token partition to one wire client_id (a 1:1 bijection), so a
        # single valid token cannot be replayed under many client_ids to Sybil the cohort / dominate
        # aggregation. Populated lazily on first use per identity (trust-on-first-use).
        self._partition_to_client: dict[int, str] = {}
        self._client_to_partition: dict[str, int] = {}
        self.current_round = 1  # Start at round 1
        self._round_started_number = 0
        # The run's length, when the server knows it: no round beyond it is ever handed out. None keeps the
        # historical open-ended behaviour for callers that drive rounds themselves.
        self.num_rounds = num_rounds
        self.stop_requested = False
        # True only after all configured rounds finished successfully (distinct
        # from stop_requested, which also covers user-stop / error teardown).
        self.training_complete = False
        self.latest_metrics: Optional[dict] = None
        # Client-reported training telemetry (loss/accuracy/compute), fed by ReportClientMetrics (v2).
        self.client_metrics_log: List[dict] = []
        self.client_heartbeats: Dict[str, dict] = {}
        self.heartbeat_lock = Lock()
        self.heartbeat_timeout = 300

        # Failure state surfaced when a round is force-aggregated or aborted on timeout.
        self.last_round_failed = False
        self.last_round_message: Optional[str] = None

        # Monotonic timestamp marking when the current round began. Used to
        # enforce round_timeout_s independently of wall-clock adjustments. The wall-clock start is
        # kept beside it only to report the deadline to clients (round_deadline_unix_ms).
        self._round_started_at = time.monotonic()
        self._round_started_wall = time.time()

        # P2-2: set by the gRPC servicer, which owns the per-round secure-aggregation sessions.
        # The coordinator needs to reach the current round's session on the deadline path, but it
        # must not own that state -- a plaintext deployment has none, and the servicer is where
        # the verified-partition context lives. Returns None when the round is not secure.
        self._secure_session_provider = None

        self._validate_client_selector()

    def _draw_cohort_locked(self, clients: Optional[Sequence[str]] = None) -> Optional[set[str]]:
        """Draw a fresh Poisson client sampling mask for the current round. Caller holds self._lock."""
        if self.sampling_rate is None:
            self._sampled_decisions.clear()
            self._sampled_cohort = None
            return None
        if clients is not None:
            pool = [str(cid) for cid in clients]
        elif self._allowed_client_order is not None:
            pool = list(self._allowed_client_order)
        else:
            pool = sorted(self._registered_clients)
        self._sampled_decisions = {
            cid: (self._sampling_rng.random() < self.sampling_rate) for cid in pool
        }
        self._sampled_cohort = {cid for cid, picked in self._sampled_decisions.items() if picked}
        return set(self._sampled_cohort)

    def sample_cohort(self, clients: Optional[Sequence[str]] = None) -> Optional[set[str]]:
        """Opt-in server-side Poisson client sampling mask for the current round."""
        with self._lock:
            if self.sampling_rate is None:
                return None
            self._cohort_sampled_explicitly = True
            return self._draw_cohort_locked(clients)

    def _ensure_client_sampling_decision_locked(self, client_id: str) -> bool:
        """Return whether ``client_id`` is included in the current round's Poisson cohort mask."""
        if self.sampling_rate is None:
            return True
        if client_id not in self._sampled_decisions:
            picked = self._sampling_rng.random() < self.sampling_rate
            self._sampled_decisions[client_id] = picked
            if self._sampled_cohort is None:
                self._sampled_cohort = set()
            if picked:
                self._sampled_cohort.add(client_id)
        return self._sampled_decisions[client_id]

    def is_client_sampled(self, client_id: str) -> bool:
        """Check (or lazily draw once for this round) whether ``client_id`` is in the Poisson mask."""
        with self._lock:
            return self._ensure_client_sampling_decision_locked(client_id)

    def get_sampled_cohort(self) -> Optional[set[str]]:
        """Return the current round's sampled cohort mask, or None when sampling is disabled."""
        with self._lock:
            if self._sampled_cohort is None:
                return None
            return set(self._sampled_cohort)

    def start_round(self, round_number=None):
        """Called by the main loop to begin a new round."""
        with self._lock:
            if self.async_round_completion and self._round_started_number == self.current_round:
                expected = self.current_round if round_number is None else round_number
                if self._completed_round_number < expected and not self.stop_requested:
                    self._round_complete_event.clear()
                else:
                    self._round_complete_event.set()
                return  # the worker already opened this round atomically
            self._client_updates_received.clear()  # Prevent stale state leakage across rounds
            self._client_update_rounds.clear()
            self._cohort_sampled_explicitly = False
            self._draw_cohort_locked()
            self._round_started_at = time.monotonic()  # Reset the dropout deadline for this round
            self._round_started_wall = time.time()
            self._round_started_number = self.current_round
            self._round_complete_event.clear()
            if self.clients_per_round == 0:
                self._trigger_round_completion()

    def wait_for_round_to_complete(self):
        """Called by the main loop. Blocks until the current round finishes.

        If the configured per-round dropout timeout elapses before all
        ``clients_per_round`` report, the round is resolved instead of hanging
        forever: force-aggregated with whatever arrived if at least
        ``min_clients`` (>=1) reported, otherwise the server is signalled to stop.

        A secure round is resolved in steps, not at once: a deadline may only close its cohort or
        freeze its surviving set, after which clients still have work to do. So the wait carries
        on with a fresh deadline until the round completes or is stopped. Returning after the
        first step made the main loop log the round complete and start the next one while the
        holders were still finishing it, and a run ended a round short.
        """
        while not self._round_complete_event.wait(timeout=1.0):
            if self.stop_requested:
                break
            if (time.monotonic() - self._round_started_at) >= self.round_timeout_s:
                self._handle_round_timeout()
                if self._round_complete_event.is_set() or self.stop_requested:
                    break
                with self._lock:
                    self._round_started_at = time.monotonic()
                    self._round_started_wall = time.time()

    def round_deadline_unix_ms(self) -> int:
        """When the current round's dropout deadline passes, as Unix milliseconds: its start plus round_timeout_s.

        The same deadline the coordinator enforces, so a client's countdown advances between status polls.
        """
        with self._lock:
            return int((self._round_started_wall + self.round_timeout_s) * 1000)

    def set_secure_session_provider(self, provider) -> None:
        """Register how to reach a round's secure-aggregation session (P2-2).

        Called by the servicer at construction. Left unset on a plaintext deployment, where every
        secure branch below is then inert.
        """
        self._secure_session_provider = provider
        self._validate_client_selector()

    def _current_secure_session(self):
        """The secure session for the current round, or None if this round is not secure."""
        if self._secure_session_provider is None:
            return None
        return self._secure_session_provider(self.current_round)

    def _handle_round_timeout(self):
        """Resolve a round that blew its dropout deadline.

        The wall-clock *policy* lives here (and in wait_for_round_to_complete, which decides
        when the deadline has passed); the resolution *mechanism* is
        resolve_round_incomplete(). Splitting them (P0-1c) lets the in-process simulator model
        dropout deterministically — calling the mechanism directly — without sleeping out a
        120s deadline per dropped round, while leaving deployed behaviour byte-for-byte the
        same: this is still the only caller on the server path, and it still phrases the
        failure as a timeout.
        """
        self.resolve_round_incomplete(
            f"timed out after {self.round_timeout_s:.1f}s"
        )

    def resolve_round_incomplete(self, reason: str):
        """Force-resolve the current round without waiting for the remaining clients.

        Called when the cohort will not complete: by _handle_round_timeout on the deployed
        server (deadline elapsed) and directly by the simulator (dropout was *modelled*, so
        there is nothing to wait for). Deliberately does NOT consult the clock — the caller
        owns that decision.

        If at least ``max(1, min_clients)`` updates arrived, the round is force-aggregated with
        whatever is present. Otherwise the run is stopped rather than aggregating an empty
        cohort, which would produce a zero-key aggregate and silently wipe the global model.

        Idempotent: a round already resolved inline (the Nth submit fires the trigger itself)
        is left alone, so a redundant call cannot double-aggregate.

        Mirrors the locking discipline of submit_client_update: re-check the received-count and
        invoke the aggregation trigger while holding self._lock so we don't race a client
        update that completes the round at the same instant.
        """
        with self._lock:
            # A client may have completed the round between the caller's decision and our
            # acquiring the lock; if so, the trigger already fired.
            if self._round_complete_event.is_set() or self._aggregation_in_progress:
                return

            # P2-2: a secure round resolves differently, and the difference is not a special case
            # so much as a different question. The plaintext deadline asks "aggregate what
            # arrived?"; a secure round cannot, because holders have not produced summed shares
            # yet -- there is nothing to recover from. What the deadline does here is FREEZE the
            # surviving set, which is precisely what unblocks the holders.
            session = self._current_secure_session()
            if session is not None and not session.is_cohort_closed and len(session.cohort_keys()):
                # Clients wait for a closed cohort before sealing shares, so a round where fewer
                # than clients_per_round ever published would otherwise never get started at all.
                keys = session.close_cohort()
                if not session.survivors:
                    # Nobody can have submitted yet: every client was waiting for this close, so the
                    # round has only just started and is not judged here. Judging it as a short
                    # plaintext round ("0 of N reported") stopped every run at the first round after
                    # a client left for good.
                    required = max(1, self.min_clients, session.threshold)
                    if len(keys) >= required:
                        log.warning(
                            "Secure round %d %s; closing the cohort at %d key(s): %s. Clients can "
                            "now seal shares, and the round has until the next deadline to submit.",
                            self.current_round, reason, len(keys), sorted(keys),
                        )
                        return
                    log.error(
                        "Secure round %d %s with only %d client(s) publishing a key (min "
                        "required=%d); stopping server",
                        self.current_round, reason, len(keys), required,
                    )
                    self.last_round_failed = True
                    self.last_round_message = (
                        f"Round {self.current_round} {reason} with only {len(keys)} client(s) "
                        f"publishing a key (min required={required}); server stopped."
                    )
                    self.stop_requested = True
                    self._round_complete_event.set()
                    return
            if session is not None and session.survivors:
                self._resolve_secure_round_incomplete(session, reason)
                return

            received = len(self._client_updates_received)
            total = self.clients_per_round
            # The strategy aggregates from min_clients; require at least 1.
            required = max(1, self.min_clients)

            if received >= required:
                log.warning(
                    "Round %d %s; force-aggregating %d of %d clients "
                    "that reported (min required=%d)",
                    self.current_round, reason, received, total, required,
                )
                self.last_round_failed = True
                self.last_round_message = (
                    f"Round {self.current_round} {reason}; "
                    f"force-aggregated {received}/{total} clients (min required={required})."
                )
                # FR-4: dispatch to the strategy-appropriate trigger. The submit paths are protocol-
                # specific (FedAvg->submit_client_update, DeComFL->submit_decomfl_update) so they call
                # their trigger directly, but this path is strategy-agnostic and must not
                # hardcode the FedAvg trigger — that would skip DeComFL's gradient_history write.
                self._trigger_round_completion()
            else:
                log.error(
                    "Round %d %s with only %d of %d clients reported "
                    "(min required=%d); stopping server",
                    self.current_round, reason, received, total, required,
                )
                self.last_round_failed = True
                self.last_round_message = (
                    f"Round {self.current_round} {reason} "
                    f"with only {received}/{total} clients reported (min required={required}); "
                    f"server stopped."
                )
                self.stop_requested = True
                self._round_complete_event.set()  # Release the main loop

    def _resolve_secure_round_incomplete(self, session, reason: str) -> None:
        """Resolve a secure round that will not complete on its own. Caller holds self._lock.

        Three outcomes, in the order the round passes through them:

        * **Not yet frozen** -- freeze the surviving set and return. The round is not finished;
          it is now *finishable*, because holders can compute summed shares over an agreed set.
          This is the ordinary dropout case and the reason the deadline exists.
        * **Frozen, but too few survivors** -- stop the run rather than aggregate a thin cohort,
          mirroring the plaintext rule. A survivor count below the Shamir threshold could not be
          reconstructed anyway, so this is a hard floor and not just a quality judgement.
        * **Frozen, enough survivors, still not recoverable** -- the holders did not return their
          summed shares within a second deadline. Freezing was not a cure, and the round must
          fail loudly rather than hang.
        """
        survivors = session.survivors
        required = max(1, self.min_clients, session.threshold)

        # The floor is checked BEFORE freezing, because freezing a cohort this thin only delays a
        # certain failure: the holders who return summed shares ARE the survivors, so a survivor
        # count below the Shamir threshold can never reach it however long we wait.
        if len(survivors) >= required and not session.is_closed:
            frozen = session.close_submissions()
            log.warning(
                "Secure round %d %s; freezing the surviving set at %d client(s): %s. Holders can "
                "now return summed shares over an agreed set.",
                self.current_round, reason, len(frozen), frozen,
            )
            return

        if len(survivors) < required:
            log.error(
                "Secure round %d %s with only %d survivor(s) (min required=%d, Shamir "
                "threshold=%d); stopping server",
                self.current_round, reason, len(survivors), required, session.threshold,
            )
            self.last_round_failed = True
            self.last_round_message = (
                f"Round {self.current_round} {reason} with only {len(survivors)} secure "
                f"survivor(s) (min required={required}); server stopped."
            )
            self.stop_requested = True
            self._round_complete_event.set()
            return

        # Two very different failures reach this point, and saying the wrong one sends an
        # operator to the wrong place. If the round is READY, the holders did their part and
        # recovery itself failed -- which the servicer swallowed, because the share was
        # legitimately accepted and a retry would not have helped.
        if session.ready():
            log.error(
                "Secure round %d %s: the round was recoverable (%d survivor(s), %d/%d summed "
                "shares) but recovery did not complete -- see the earlier traceback, typically a "
                "server-supplied evaluate_fn. Stopping server.",
                self.current_round, reason, len(survivors),
                session.summed_share_count, session.threshold,
            )
            self.last_round_failed = True
            self.last_round_message = (
                f"Round {self.current_round} {reason}: the round was recoverable "
                f"({len(survivors)} survivors, {session.summed_share_count}/{session.threshold} "
                f"shares) but recovery failed on the server; see the server log. Server stopped."
            )
            self.stop_requested = True
            self._round_complete_event.set()
            return

        log.error(
            "Secure round %d %s: the set was frozen at %d survivor(s) but only %d of %d "
            "summed shares came back; the round cannot be recovered. Stopping server.",
            self.current_round, reason, len(survivors),
            session.summed_share_count, session.threshold,
        )
        self.last_round_failed = True
        self.last_round_message = (
            f"Round {self.current_round} {reason}: frozen at {len(survivors)} survivor(s) but "
            f"only {session.summed_share_count}/{session.threshold} summed share(s) returned; "
            f"server stopped."
        )
        self.stop_requested = True
        self._round_complete_event.set()

    def _past_last_round(self) -> bool:
        """The run's last round has aggregated (only knowable when the coordinator was told the run's length).

        The server loop marks completion a moment later; everything that decides whether the run is over -- the
        download sentinel, the status clients poll, and whether an update counts -- treats this as over already.
        Call with the lock held.
        """
        return self.num_rounds is not None and self.current_round > self.num_rounds

    def run_is_over(self) -> bool:
        """Whether no further round will be trained: the run stopped, or its last round has aggregated."""
        with self._lock:
            return self.stop_requested or self._past_last_round()

    def get_global_model_for_client(
        self, client_id: Optional[str] = None
    ) -> Tuple[Optional[OrderedDict[str, torch.Tensor]], int, dict]:
        with self._lock:
            # -1 is the terminal sentinel. The run is over once stopped, and also as soon as its last round has
            # aggregated: the server loop marks completion a moment later, and a client that fetched in between
            # used to be handed a round that would never aggregate.
            if self.stop_requested or self._past_last_round():
                return None, -1, {}
            params = self._global_model_params
            if client_id is not None:
                get_client = getattr(self.strategy, "get_client_parameters", None)
                if callable(get_client):
                    client_params = get_client(client_id)
                    if client_params is not None:
                        params = client_params
            return params, self.current_round, self._strategy_client_config()

    def _effective_sampling_rate(self) -> Optional[float]:
        """Extract configured sampling rate q across coordinator and strategy, guarding MagicMocks."""
        candidates: List[object] = [self.sampling_rate]
        strat = self.strategy
        if strat is not None:
            candidates.extend([
                getattr(strat, "dp_q", None),
                getattr(strat, "sample_rate", None),
                getattr(strat, "q", None),
            ])
            dp_cfg = getattr(strat, "dp_config", None)
            if dp_cfg is not None and not isinstance(dp_cfg, NonCallableMock):
                candidates.append(getattr(dp_cfg, "sample_rate", None))
        rates = [r for r in (_real_finite_float(c) for c in candidates) if r is not None]
        return min(rates) if rates else None

    def _validate_client_selector(self) -> None:
        """D19 DP x Selector compatibility gate: fail closed on private-telemetry or subsampled non-uniform selectors."""
        if self.client_selector is None:
            return
        secagg_active = getattr(self, "secure_aggregation", False) is True or self._secure_session_provider is not None
        dp_active = is_strategy_privacy_protected(self.strategy)
        if not (secagg_active or dp_active):
            return

        from fedlearn.selection import BRFLThompsonSelector, OortSelector

        q_val = self._effective_sampling_rate()
        subsampled = q_val is not None and q_val < 1.0 - 1e-12

        chain: List[object] = []
        seen: set[int] = set()
        cur: Optional[object] = self.client_selector
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            chain.append(cur)
            if isinstance(cur, NonCallableMock):
                break
            nxt = getattr(cur, "inner_selector", None)
            if nxt is None:
                nxt = getattr(cur, "_inner_selector", None)
            cur = nxt

        for idx, sel in enumerate(chain):
            is_leaf = idx == len(chain) - 1
            if isinstance(sel, OortSelector) or type(sel).__name__ == "OortSelector":
                raise ValueError(
                    "OortSelector uses private per-client telemetry and is incompatible with central DP or secure aggregation"
                )
            for priv_attr in (
                "uses_private_telemetry",
                "reads_private_telemetry",
                "requires_private_telemetry",
                "requires_client_loss",
            ):
                if getattr(sel, priv_attr, None) is True:
                    raise ValueError(
                        f"Client selector {type(sel).__name__} accesses private per-client telemetry "
                        "and is incompatible with central DP or secure aggregation"
                    )
            if getattr(sel, "privacy_safe", None) is False or getattr(sel, "privacy_compatible", None) is False:
                raise ValueError(
                    f"Client selector {type(sel).__name__} is marked incompatible with privacy protection"
                )
            if dp_active and (
                getattr(sel, "dp_safe", None) is False or getattr(sel, "supports_dp", None) is False
            ):
                raise ValueError(
                    f"Client selector {type(sel).__name__} is incompatible with central differential privacy"
                )
            if secagg_active and (
                getattr(sel, "secagg_safe", None) is False or getattr(sel, "supports_secagg", None) is False
            ):
                raise ValueError(
                    f"Client selector {type(sel).__name__} is incompatible with secure aggregation"
                )

            is_uniform = (
                getattr(sel, "is_uniform", None) is True or getattr(sel, "uniform", None) is True
            ) and not (
                getattr(sel, "is_adaptive", None) is True or getattr(sel, "adaptive", None) is True
            )

            if subsampled and not is_uniform:
                raise ValueError(
                    f"Non-uniform/adaptive client selector {type(sel).__name__} cannot be used with "
                    f"subsampling rate q={q_val:.4g} < 1.0 under central DP/SecAgg"
                )

            if is_leaf:
                if isinstance(sel, NonCallableMock):
                    raise ValueError(
                        "Unverified mock client_selector cannot be used under central DP or secure aggregation"
                    )
                explicitly_safe = (
                    isinstance(sel, BRFLThompsonSelector)
                    or is_uniform
                    or getattr(sel, "privacy_safe", None) is True
                    or getattr(sel, "privacy_compatible", None) is True
                    or (dp_active and not secagg_active and (
                        getattr(sel, "dp_safe", None) is True or getattr(sel, "supports_dp", None) is True
                    ))
                    or (secagg_active and not dp_active and (
                        getattr(sel, "secagg_safe", None) is True or getattr(sel, "supports_secagg", None) is True
                    ))
                    or (dp_active and secagg_active and (
                        (getattr(sel, "dp_safe", None) is True or getattr(sel, "supports_dp", None) is True)
                        and (getattr(sel, "secagg_safe", None) is True or getattr(sel, "supports_secagg", None) is True)
                    ))
                )
                if not explicitly_safe:
                    raise ValueError(
                        f"Client selector {type(sel).__name__} failed closed under central DP/SecAgg: "
                        "selector is not verified privacy-compatible"
                    )

    def select_round_clients(self, candidates, *, target_k: Optional[int] = None):
        """Select a cohort via an optional M19 client selector when attached."""
        if self.client_selector is None:
            return list(candidates)
        self._validate_client_selector()
        k = self.clients_per_round if target_k is None else int(target_k)
        return self.client_selector.select(self.current_round, candidates, k)

    def evaluate_readiness(self, profiles):
        """Run pre-round cohort readiness validation via an attached M19 gate."""
        if self.readiness_gate is None:
            return None
        return self.readiness_gate.evaluate(profiles)

    def _strategy_client_config(self) -> dict:
        """Per-round client-side hyperparameters the strategy wants delivered to clients.

        This is the params-path analogue of DeComFL's GetDeComFLConfig (which ships lr + seeds):
        a strategy that needs to push client-side knobs — e.g. FedProx's proximal ``mu`` — exposes
        ``get_client_config()`` returning a str->str dict (the proto config is map<string,string>).
        Strategies without it (FedAvg / DeComFL / FedLoRA) yield an empty config, preserving the
        prior behaviour exactly. The result is read by the client trainer's fit(), mirroring how
        ``learning_rate`` is plumbed.
        """
        get_cfg = getattr(self.strategy, "get_client_config", None)
        if get_cfg is None:
            return {}
        return get_cfg()

    # Maximum allowed num_examples to prevent model poisoning via inflated dataset sizes
    MAX_NUM_EXAMPLES = 100_000

    def submit_client_update(self, client_id: str, params: OrderedDict[str, torch.Tensor], num_examples: int,
                             trained_on_round: int, client_metrics: Optional[dict] = None,
                             wire_decode_s: Optional[float] = None) -> bool:
        """Count one client's update toward the current round. Returns whether it was counted.

        An update is not counted when the run has ended, when it was trained on another round, when the client
        already reported this round, or when it claims no examples. Callers must not report an uncounted update as
        accepted.
        """
        with self._lock:
            private_run = self.is_privacy_protected()
            if self.training_complete or self.stop_requested or self._past_last_round() or self._aggregation_in_progress:
                return False  # the run is over: a late update belongs to no round that will aggregate
            if trained_on_round < 1:
                return False
            if not self.async_buffer_mode and trained_on_round < self.current_round:
                return False  # Ignore stale updates in synchronous mode

            if trained_on_round > self.current_round:
                # Client is ahead, something is wrong. Ignore.
                return False

            if self.async_buffer_mode and isinstance(self.strategy, FedBuff):
                max_stale = getattr(self.strategy, "max_staleness", None)
                if max_stale is not None and (self.current_round - trained_on_round) > max_stale:
                    return False

            if self._allowed_client_order is not None:
                if (client_id not in self._allowed_client_order
                        or client_id not in self._registered_clients):
                    return False

            if not self._ensure_client_sampling_decision_locked(client_id):
                return False

            # FR-5: dedup. In synchronous mode, one update per client per round; in async buffer
            # mode, reject duplicate (client_id, trained_on_round) in the active buffer.
            if self.async_buffer_mode:
                duplicate = any(
                    cid == client_id and r == trained_on_round
                    for (cid, _p, _n), r in zip(self._client_updates_received, self._client_update_rounds)
                )
            else:
                duplicate = any(cid == client_id for cid, _p, _n in self._client_updates_received)
            if duplicate:
                if private_run:
                    log.warning("Ignoring duplicate update in round %d (already counted)", self.current_round)
                else:
                    log.warning(
                        "Ignoring duplicate update from %s in round %d (already counted)",
                        client_id, self.current_round,
                    )
                return False

            if self._allowed_client_order is not None:
                if self._fixed_head_layout is None:
                    raise ValueError("fixed cohort requires initial head parameters before accepting updates")
                if not isinstance(params, dict) or set(params) != set(self._fixed_head_layout):
                    raise ValueError("head keys differ from the fixed cohort initial parameters")
                for key, (shape, dtype) in self._fixed_head_layout.items():
                    value = params[key]
                    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                            or value.dtype != dtype):
                        raise ValueError(f"head layout mismatch for '{key}' against initial parameters")

            # Sanitize num_examples to prevent model poisoning
            if num_examples <= 0:
                # Suspicious payload — keep at WARNING so it shows up without DEBUG noise.
                if private_run:
                    log.warning("Invalid num_examples (%s); skipping update", num_examples)
                else:
                    log.warning(
                        "Invalid num_examples (%s) from client %s; skipping update",
                        num_examples, client_id,
                    )
                return False
            num_examples = min(num_examples, self.MAX_NUM_EXAMPLES)

            # An empty update carries no parameters — never a legitimate training result.
            if not params:
                src = "client" if private_run else client_id
                raise ValueError(
                    f"empty model update from {src} (no parameters); a client update must "
                    "carry its trained parameters")

            # SE-3: reject non-finite params before they reach aggregation.
            if not self._params_are_finite(params):
                src = "client" if private_run else client_id
                raise ValueError(
                    f"non-finite tensor value in model update from {src} (poisoning defense)")

            # FR-17: reject a shape-mismatched update at ingress.
            if self._global_model_params is not None:
                for key, tensor in params.items():
                    ref = self._global_model_params.get(key)
                    if ref is not None and tuple(tensor.shape) != tuple(ref.shape):
                        src = "client" if private_run else client_id
                        raise ValueError(
                            f"shape mismatch in model update from {src}: key '{key}' has "
                            f"shape {tuple(tensor.shape)} but the global model expects "
                            f"{tuple(ref.shape)} (poisoning/version-skew defense)"
                        )

            # SE-3: optionally clip the client's update delta to a configured L2 budget.
            if self.client_update_l2_clip is not None and self._global_model_params is not None:
                params = self._clip_update_delta(client_id, params)

            log.debug("Received update for round %d", self.current_round)
            if client_metrics and not private_run:
                self._round_client_timings[client_id] = dict(client_metrics)
            if wire_decode_s is not None and not private_run:
                self._round_wire_decode_times[client_id] = float(wire_decode_s)
            if (
                self.update_recorder is not None
                and not private_run
                and getattr(self.update_recorder, "commitment_only", False) is not True
            ):
                sensitivity = (
                    self._compute_update_delta_norm(params)
                    if self._global_model_params is not None
                    else None
                )
                self.update_recorder.record_model(
                    self.current_round,
                    client_id,
                    params,
                    num_examples,
                    timings=client_metrics,
                    sensitivity=sensitivity,
                )
            # SE-3: tag with the client identity so a poisoned update is attributable (and consistent
            # with the DeComFL path). Strategy aggregators accept this 3-tuple form.
            self._client_updates_received.append((client_id, params, num_examples))
            self._client_update_rounds.append(trained_on_round)

            if self._round_ready_to_aggregate_locked():
                log.info(
                    "All %d required client update(s) reported for round %d; aggregating",
                    len(self._client_updates_received), self.current_round,
                )
                self._trigger_aggregation_and_evaluation()
            return True

    def _round_ready_to_aggregate_locked(self) -> bool:
        """Determine whether accumulated updates satisfy the round's completion trigger."""
        if self.async_buffer_mode:
            target = getattr(self.strategy, "buffer_size", None) or self.clients_per_round
            return len(self._client_updates_received) >= int(target)
        if (self.sampling_rate is not None and self._sampled_cohort is not None
                and (self._cohort_sampled_explicitly or len(self._sampled_decisions) >= self.clients_per_round)):
            return (len(self._sampled_cohort) > 0
                    and len(self._client_updates_received) >= len(self._sampled_cohort))
        return len(self._client_updates_received) == self.clients_per_round

    @staticmethod
    def _tensor_is_finite(t: "torch.Tensor") -> bool:
        """SE-3: finite in the tensor's own dtype AND in float32 (the aggregation precision).

        A value finite only in a wider dtype — e.g. 1e300 as float64 — overflows to inf when downcast
        to float32 and would silently corrupt the average, or become NaN inside the delta clip
        (clip_l2_norm scales an inf delta by 0 -> NaN). Treating it as non-finite here rejects it at
        ingress instead. Integer/bool buffers are always finite (and torch.isfinite is float/complex
        only, so we short-circuit them).
        """
        if not (t.is_floating_point() or t.is_complex()):
            return True
        if t.dtype == torch.float64:
            return bool(torch.stack([torch.isfinite(t).all(), torch.isfinite(t.to(torch.float32)).all()]).all().item())
        return bool(torch.isfinite(t).all().item())

    @staticmethod
    def _params_are_finite(params: "OrderedDict[str, torch.Tensor]") -> bool:
        """Batched per-device finiteness check reducing GPU/MPS syncs to one `.item()` per device."""
        by_device: Dict[torch.device, List[torch.Tensor]] = {}
        for t in params.values():
            if not (t.is_floating_point() or t.is_complex()):
                continue
            checks = by_device.setdefault(t.device, [])
            checks.append(torch.isfinite(t).all())
            if t.dtype == torch.float64:
                checks.append(torch.isfinite(t.to(torch.float32)).all())
        for checks in by_device.values():
            if not bool(torch.stack(checks).all().item()):
                return False
        return True

    @staticmethod
    def _foreach_op_by_device(
        op,
        lhs: Sequence[torch.Tensor],
        rhs: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        if not lhs:
            return []
        first_dev = lhs[0].device
        if all(a.device == first_dev and b.device == first_dev for a, b in zip(lhs, rhs)):
            return list(op(lhs, rhs))
        groups: Dict[torch.device, List[int]] = {}
        for idx, tensor in enumerate(lhs):
            groups.setdefault(tensor.device, []).append(idx)
        out: List[Optional[torch.Tensor]] = [None] * len(lhs)
        for indices in groups.values():
            res = op([lhs[i] for i in indices], [rhs[i] for i in indices])
            for idx, tensor in zip(indices, res):
                out[idx] = tensor
        return [t for t in out if t is not None]

    def _compute_update_delta_norm(self, params: "OrderedDict[str, torch.Tensor]") -> Optional[float]:
        global_params = self._global_model_params
        if not global_params:
            return None
        v_aligned: List[torch.Tensor] = []
        g_aligned: List[torch.Tensor] = []
        extra_floats: List[torch.Tensor] = []
        for k, v in params.items():
            if not isinstance(v, torch.Tensor) or not v.is_floating_point():
                continue
            g = global_params.get(k)
            if isinstance(g, torch.Tensor) and g.shape == v.shape:
                vf = v.detach().float()
                if vf.device != g.device:
                    vf = vf.to(g.device)
                v_aligned.append(vf)
                g_aligned.append(g.detach().float())
            elif g is None:
                extra_floats.append(v.detach().float())
        if not v_aligned and not extra_floats:
            return None
        diffs = self._foreach_op_by_device(torch._foreach_sub, v_aligned, g_aligned)
        diffs.extend(extra_floats)
        total_sq = 0.0
        for d in diffs:
            t64 = d.cpu().double() if d.device.type == "mps" else d.double()
            total_sq += float((t64 * t64).sum().item())
        return float(math.sqrt(total_sq))

    def _clip_update_delta(self, client_id: str, params: "OrderedDict[str, torch.Tensor]"):
        """SE-3: clip the client's update DELTA (``params - current global``) to ``client_update_l2_clip``
        in joint L2 norm, returning ``global + clipped_delta``. Only floating-point tensors that match a
        global key/shape are clipped; non-float buffers (e.g. BatchNorm counters) and shape-mismatched or
        new keys pass through unchanged. Bounds any single client's per-round influence on the global.
        Called while ``self._lock`` is held.
        """
        global_params = self._global_model_params
        keys_to_clip: List[str] = []
        v_list: List[torch.Tensor] = []
        g_list: List[torch.Tensor] = []
        for k, v in params.items():
            g = global_params.get(k)
            if v.is_floating_point() and g is not None and g.shape == v.shape:
                # Align to the global's device: a CUDA-hosted server holds the global on cuda while a
                # deserialized client update is on cpu, and mixing devices in the subtraction raises.
                vf = v.float()
                if vf.device != g.device:
                    vf = vf.to(g.device)
                keys_to_clip.append(k)
                v_list.append(vf)
                g_list.append(g.float())
        if not keys_to_clip:
            return params  # nothing clippable (e.g. all-integer buffers) — leave as-is

        delta_list = self._foreach_op_by_device(torch._foreach_sub, v_list, g_list)
        delta: "OrderedDict[str, torch.Tensor]" = OrderedDict(zip(keys_to_clip, delta_list))

        clipped, orig_norm = clip_l2_norm(delta, self.client_update_l2_clip)
        if orig_norm > self.client_update_l2_clip:
            if self.is_privacy_protected():
                log.warning(
                    "Clipped a client update delta to L2 budget %.4g (SE-3 poisoning defense)",
                    self.client_update_l2_clip,
                )
            else:
                log.warning(
                    "Clipped update delta from %s: L2 norm %.4g -> %.4g (SE-3 poisoning defense)",
                    client_id, orig_norm, self.client_update_l2_clip,
                )

        clipped_list = [clipped[k] for k in keys_to_clip]
        updated_list = self._foreach_op_by_device(torch._foreach_add, g_list, clipped_list)
        updated_map = dict(zip(keys_to_clip, updated_list))
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict(
            (k, updated_map[k] if k in updated_map else v) for k, v in params.items()
        )
        return out

    def _trigger_round_completion(self):
        """Dispatch a completed/force-resolved round to the strategy-appropriate aggregation path.

        DeComFL needs its own trigger: it records gradient_history[round] (clients replay it via
        get_rebuild_history to rebuild locally) and guards a None evaluate. The default FedAvg trigger
        does neither, so routing a DeComFL round through it silently desyncs every client and can
        crash on a run with no evaluate_fn. Uses the same DeComFL detection as the DeComFL trigger.
        Called while self._lock is held.
        """
        if isinstance(self.strategy, DeComFL):
            self._trigger_decomfl_aggregation_and_evaluation()
        else:
            self._trigger_aggregation_and_evaluation()

    def is_privacy_protected(self) -> bool:
        """True when central differential privacy noise or secure aggregation is active."""
        if getattr(self, "secure_aggregation", False) is True or self._secure_session_provider is not None:
            return True
        return is_strategy_privacy_protected(self.strategy)

    def _compute_round_timings(self, aggregation_s: float, eval_s: float) -> dict[str, float]:
        timings: dict[str, float] = {
            "time_aggregation_s": round(float(aggregation_s), 6),
            "time_eval_s": round(float(eval_s), 6),
        }
        if self.is_privacy_protected():
            return timings
        if self._round_wire_decode_times:
            timings["time_wire_decode_s"] = round(
                sum(self._round_wire_decode_times.values()) / len(self._round_wire_decode_times), 6
            )
        else:
            timings["time_wire_decode_s"] = 0.0

        client_timings = list(self._round_client_timings.values())
        for key in ("time_data_loading_s", "time_forward_backward_s", "time_optimizer_step_s", "time_wire_encode_s"):
            vals = [ct[key] for ct in client_timings if key in ct and ct[key] is not None]
            if vals:
                timings[key] = round(sum(vals) / len(vals), 6)
            else:
                timings[key] = 0.0

        return timings

    def get_latest_timings(self, round_number=None) -> Optional[dict]:
        """Returns the timing breakdown from the last completed round (or specified round)."""
        if round_number in self._completed_round_timings:
            return self._completed_round_timings[round_number]
        return self.latest_timings

    def _trigger_aggregation_and_evaluation(self):
        """Aggregate client updates and advance the round counter.

        THREADING CONTRACT: This method MUST only be called while self._lock
        is held (by submit_client_update). The round counter mutation and
        event signal are therefore atomic with respect to concurrent RPC
        threads calling submit_client_update or get_global_model_for_client.
        """
        if self.async_round_completion:
            self._start_async_round_completion()
            return
        log.debug(
            "Aggregating %d updates for round %d",
            len(self._client_updates_received), self.current_round,
        )

        results = self._ordered_client_updates()
        self._client_updates_received.clear()
        self._client_update_rounds.clear()

        t_agg_start = time.perf_counter()
        aggregated_parameters = self.strategy.aggregate_fit(self.current_round, results)
        agg_duration_s = time.perf_counter() - t_agg_start

        eval_duration_s = 0.0
        if aggregated_parameters is not None or self.clients_per_round == 0:
            params_to_eval = aggregated_parameters if aggregated_parameters is not None else self._global_model_params
            # FR-22: Strategy.evaluate is Optional[Tuple[float, dict]] — it returns None when no
            # evaluate_fn is configured (the constructor default for FedAvg/FedProx/FedOpt/FedLoRA/
            # Robust). Unpacking None as a 2-tuple raised a TypeError inside the lock, after updates
            # were cleared, wedging the round. Guard it exactly as the DeComFL trigger already does.
            t_eval_start = time.perf_counter()
            eval_result = self.strategy.evaluate(self.current_round, params_to_eval)
            eval_duration_s = time.perf_counter() - t_eval_start
            if eval_result is not None:
                loss, metrics = eval_result
                round_metrics = {"loss": loss, **metrics}
            else:
                round_metrics = None

            round_timings = self._compute_round_timings(agg_duration_s, eval_duration_s)
            self._completed_round_timings[self.current_round] = round_timings
            self.latest_timings = round_timings
            self._round_client_timings.clear()
            self._round_wire_decode_times.clear()

            if self.checkpoint_store is not None:
                try:
                    self.checkpoint_store.save(self._capture_checkpoint(
                        self.current_round, params_to_eval, round_metrics))
                except Exception:
                    log.exception("Checkpoint commit failed for round %d", self.current_round)
                    self.last_round_failed = True
                    self.last_round_message = f'Round {self.current_round} checkpoint failed; server stopped.'
                    self.stop_requested = True
                    self._round_complete_event.set()
                    return
        else:
            # Aggregation returning None is a hard failure for the round, but
            # the server can continue — log at WARNING so operators see it
            # without breaking out of the federated loop.
            log.warning("Aggregation for round %d failed", self.current_round)
            round_metrics = None
            if self.checkpoint_store is not None:
                self.last_round_failed = True
                self.last_round_message = f'Round {self.current_round} aggregation failed; server stopped.'
                self.stop_requested = True
                self._round_complete_event.set()
                return

        self._publish_completed_round(
            self.current_round,
            aggregated_parameters if aggregated_parameters is not None else self._global_model_params,
            round_metrics,
            client_ids=tuple(str(item[0]) for item in results if item),
        )

    def _start_async_round_completion(self):
        """Freeze one cohort under the lock; publish its result only after evaluation.

        The worker runs model work outside the coordinator lock. While it runs,
        uploads for this round are refused and control RPCs still see the old
        parent and round. Stop discards a late result; worker failures terminate
        the round instead of leaving the main loop waiting forever.
        """
        if self._aggregation_in_progress:
            return
        round_number = self.current_round
        results = self._ordered_client_updates()
        self._client_updates_received.clear()
        self._client_update_rounds.clear()
        self._aggregation_in_progress = True

        def complete():
            try:
                t_agg_start = time.perf_counter()
                aggregate = self.strategy.aggregate_fit(round_number, results)
                agg_duration_s = time.perf_counter() - t_agg_start
                if aggregate is None:
                    raise RuntimeError('aggregation returned no model')
                t_eval_start = time.perf_counter()
                evaluation = self.strategy.evaluate(round_number, aggregate)
                eval_duration_s = time.perf_counter() - t_eval_start
                metrics = None if evaluation is None else {'loss': evaluation[0], **evaluation[1]}
                round_timings = self._compute_round_timings(agg_duration_s, eval_duration_s)
                self._completed_round_timings[round_number] = round_timings
                self.latest_timings = round_timings
                self._round_client_timings.clear()
                self._round_wire_decode_times.clear()
                if self.checkpoint_store is not None:
                    with self._lock:
                        if self.stop_requested or self.current_round != round_number:
                            self._aggregation_in_progress = False
                            return
                        snapshot = self._capture_checkpoint(round_number, aggregate, metrics)
                    # Keep control RPCs responsive while storage is flushed. Uploads remain closed.
                    self.checkpoint_store.save(snapshot)
            except Exception:
                log.exception('Aggregation/evaluation/checkpoint failed for round %d', round_number)
                with self._lock:
                    self._aggregation_in_progress = False
                    if not self.stop_requested:
                        self.last_round_failed = True
                        self.last_round_message = f'Round {round_number} aggregation/evaluation/checkpoint failed; server stopped.'
                        self.stop_requested = True
                    self._round_complete_event.set()
                return
            with self._lock:
                self._aggregation_in_progress = False
                self._publish_completed_round(
                    round_number,
                    aggregate,
                    metrics,
                    open_next_round=True,
                    client_ids=tuple(str(item[0]) for item in results if item),
                )

        self._aggregation_worker = threading.Thread(target=complete, daemon=True,
                                                    name=f'round-{round_number}-completion')
        self._aggregation_worker.start()

    def _record_round_artifacts(
        self,
        round_number: int,
        before_params: Optional[OrderedDict[str, torch.Tensor]],
        after_params: Optional[OrderedDict[str, torch.Tensor]],
        client_ids: Tuple[str, ...],
        metrics: Optional[dict],
    ) -> None:
        """Persist M9 round deltas, checkpoints, and tamper-evident transcripts when active."""
        if not after_params:
            return
        private_run = self.is_privacy_protected()
        u_rec = self.update_recorder
        u_commit_only = getattr(u_rec, "commitment_only", False) is True
        t_rec = self.transcript_recorder

        has_full_recorder = u_rec is not None and not private_run and not u_commit_only
        commit_targets: List[Any] = []
        if t_rec is not None and (private_run or u_commit_only or t_rec is not u_rec):
            commit_targets.append(t_rec)
        if (private_run or u_commit_only) and u_commit_only and u_rec is not None and u_rec is not t_rec:
            commit_targets.append(u_rec)

        if not has_full_recorder and not commit_targets:
            return

        from .update_recorder import hash_state_dict

        if has_full_recorder:
            prev_ckpt = u_rec.get_checkpoint(round_number - 1)
            prev_sha = getattr(prev_ckpt, "sha256", None) if prev_ckpt is not None else None
            before_sha = (
                prev_sha
                if isinstance(prev_sha, str) and prev_sha
                else self._last_recorded_global_sha256
            )
            if before_sha is None and before_params:
                before_sha = hash_state_dict(before_params)

            ckpt = u_rec.record_checkpoint(
                round_number,
                after_params,
                participating_clients=client_ids,
                metadata={"metrics": dict(metrics)} if metrics else None,
            )
            ckpt_sha = getattr(ckpt, "sha256", None)
            after_sha = ckpt_sha if isinstance(ckpt_sha, str) and ckpt_sha else hash_state_dict(after_params)

            delta: "OrderedDict[str, torch.Tensor]" = OrderedDict()
            for key, new_val in after_params.items():
                if not isinstance(new_val, torch.Tensor):
                    continue
                old_val = before_params.get(key) if before_params else None
                if isinstance(old_val, torch.Tensor) and old_val.shape == new_val.shape:
                    delta[key] = new_val.detach().float().cpu() - old_val.detach().float().cpu()
                else:
                    delta[key] = new_val.detach().float().cpu()
            delta_sha: Optional[str] = None
            if delta:
                delta_rec = u_rec.record_round_delta(
                    round_number,
                    delta,
                    client_ids=client_ids,
                    global_before_sha256=before_sha,
                    global_after_sha256=after_sha,
                )
                raw_dsha = getattr(delta_rec, "delta_sha256", None)
                if isinstance(raw_dsha, str) and raw_dsha:
                    delta_sha = raw_dsha

            u_rec.record_round_transcript(
                round_number,
                global_before_sha256=before_sha,
                global_after_sha256=after_sha,
                delta_sha256=delta_sha,
                participant_count=len(client_ids),
                commitment_only=False,
                privacy_protected=False,
            )
            for target in commit_targets:
                target_commit = getattr(target, "commitment_only", False) is True
                target.record_round_transcript(
                    round_number,
                    global_before_sha256=before_sha,
                    global_after_sha256=after_sha,
                    delta_sha256=None if target_commit else delta_sha,
                    participant_count=None if target_commit else len(client_ids),
                    commitment_only=target_commit,
                    privacy_protected=False,
                )
            self._last_recorded_global_sha256 = after_sha
            return

        before_sha = self._last_recorded_global_sha256
        if before_sha is None and before_params:
            before_sha = hash_state_dict(before_params)
        after_sha = hash_state_dict(after_params)
        for target in commit_targets:
            target.record_round_transcript(
                round_number,
                global_before_sha256=before_sha,
                global_after_sha256=after_sha,
                delta_sha256=None,
                participant_count=None,
                commitment_only=True,
                privacy_protected=private_run,
            )
        self._last_recorded_global_sha256 = after_sha

    def _record_decomfl_transcript(
        self,
        round_number: int,
        before_params: Optional[OrderedDict[str, torch.Tensor]],
        after_params: Optional[OrderedDict[str, torch.Tensor]],
    ) -> None:
        """Record a commitment-only transcript entry when DeComFL completes a round."""
        if not after_params:
            return
        private_run = self.is_privacy_protected()
        u_rec = self.update_recorder
        u_commit_only = getattr(u_rec, "commitment_only", False) is True
        t_rec = self.transcript_recorder

        targets: List[Any] = []
        if t_rec is not None:
            targets.append(t_rec)
        if (
            u_rec is not None
            and u_rec is not t_rec
            and (u_commit_only or (not private_run and not isinstance(u_rec, NonCallableMock)))
        ):
            targets.append(u_rec)
        if not targets:
            return

        from .update_recorder import hash_state_dict

        before_sha = self._last_recorded_global_sha256
        if before_sha is None:
            ref = before_params if before_params else getattr(self.strategy, "initial_parameters", None)
            if isinstance(ref, dict) and ref:
                before_sha = hash_state_dict(ref)
        after_sha = hash_state_dict(after_params)
        for target in targets:
            target.record_round_transcript(
                round_number,
                global_before_sha256=before_sha,
                global_after_sha256=after_sha,
                delta_sha256=None,
                participant_count=None,
                commitment_only=True,
                privacy_protected=private_run,
            )
        self._last_recorded_global_sha256 = after_sha

    def _publish_completed_round(
        self,
        round_number,
        parameters,
        metrics,
        *,
        open_next_round=False,
        client_ids: Tuple[str, ...] = (),
    ):
        """Publish under the coordinator lock and serialize that transition with Stop."""
        with self._publication_lock:
            if self.stop_requested or self.current_round != round_number:
                return
            before_params = self._global_model_params
            self._record_round_artifacts(round_number, before_params, parameters, client_ids, metrics)
            self._global_model_params = parameters
            self.latest_metrics = metrics
            self._completed_round_number = round_number
            self._completed_round_metrics[round_number] = metrics
            self.current_round += 1
            if open_next_round:
                # Open before exposing the new round so start_round cannot discard a fast upload.
                self._round_started_number = self.current_round
                self._round_started_at = time.monotonic()
                self._round_started_wall = time.time()
                self._cohort_sampled_explicitly = False
                self._draw_cohort_locked()
            self._round_complete_event.set()

    def _capture_checkpoint(self, round_number, parameters, metrics):
        """Capture a frozen numerical boundary while the coordinator lock is held."""
        from .recovery import capture_round
        history = dict(self._completed_round_metrics)
        history[round_number] = metrics
        return capture_round(
            self.strategy, completed_round=round_number, total_rounds=self.num_rounds,
            parameters=parameters, history=sorted(history.items()),
            partition_to_client=self._partition_to_client,
        )

    def restore_checkpoint(self, snapshot):
        """Restore only into a fresh coordinator, before accepting any clients."""
        from .recovery import restore_strategy
        with self._lock:
            if (self.checkpoint_store is None or self._aggregation_in_progress
                    or self._completed_round_number or self._client_updates_received
                    or self._registered_clients or self._partition_to_client
                    or self.stop_requested or self.training_complete):
                raise ValueError("checkpoint restore requires a fresh checkpoint-enabled coordinator")
            if snapshot.total_rounds != self.num_rounds:
                raise ValueError("checkpoint round budget does not match the configured run")
            restore_strategy(self.strategy, snapshot)
            target_device = next(
                (t.device for t in self.strategy.initial_parameters.values() if isinstance(t, torch.Tensor)),
                torch.device("cpu"),
            )
            self.set_initial_parameters(OrderedDict(
                (key, value.to(target_device).clone()) for key, value in snapshot.parameters.items()
            ))
            self._completed_round_number = snapshot.completed_round
            self._completed_round_metrics = dict(snapshot.history)
            self.latest_metrics = self._completed_round_metrics.get(snapshot.completed_round)
            self.current_round = snapshot.completed_round + 1
            self._partition_to_client = dict(snapshot.partition_to_client)
            self._client_to_partition = {value: key for key, value in self._partition_to_client.items()}
            self._round_started_number = 0
            self._round_started_at = time.monotonic()
            self._round_started_wall = time.time()
            self._round_complete_event.clear()

    def set_initial_parameters(self, params: Optional[OrderedDict[str, torch.Tensor]]):
        if self._allowed_client_order is not None:
            if (not isinstance(params, dict) or not params
                    or any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                           or not torch.isfinite(value).all() for value in params.values())):
                raise ValueError("fixed cohort initial parameters must be finite float32 head tensors")
            self._fixed_head_layout = {key: (tuple(value.shape), value.dtype) for key, value in params.items()}
        self._global_model_params = params
        if not params:
            return
        private_run = self.is_privacy_protected()
        u_rec = self.update_recorder
        u_commit_only = getattr(u_rec, "commitment_only", False) is True
        if u_rec is not None and not private_run and not u_commit_only:
            existing_ckpt = u_rec.get_checkpoint(0)
            if existing_ckpt is None:
                ckpt = u_rec.record_checkpoint(0, params)
                sha = getattr(ckpt, "sha256", None)
                if isinstance(sha, str) and sha:
                    self._last_recorded_global_sha256 = sha
            else:
                sha = getattr(existing_ckpt, "sha256", None)
                if isinstance(sha, str) and sha:
                    self._last_recorded_global_sha256 = sha
        if self._last_recorded_global_sha256 is None and (self.transcript_recorder is not None or u_commit_only):
            from .update_recorder import hash_state_dict
            self._last_recorded_global_sha256 = hash_state_dict(params)

    def _ordered_client_updates(self):
        """Keep fixed-cohort reduction independent of network arrival order."""
        if self.async_buffer_mode and isinstance(self.strategy, FedBuff):
            results = [
                (cid, params, num_ex, trained_on_round)
                for (cid, params, num_ex), trained_on_round in zip(
                    self._client_updates_received, self._client_update_rounds
                )
            ]
        else:
            results = list(self._client_updates_received)
        if self._allowed_client_order is not None:
            results.sort(key=lambda update: self._allowed_client_order[update[0]])
        return results

    def get_latest_metrics(self, round_number=None) -> Optional[dict]:
        """Returns the metrics from the last completed round."""
        if round_number in self._completed_round_metrics:
            return self._completed_round_metrics[round_number]
        return self.latest_metrics

    def signal_stop(self):
        with self._publication_lock:
            self.stop_requested = True
            self._round_complete_event.set()  # Release any waiting threads

    def mark_training_complete(self):
        """Signal that all configured rounds finished successfully.

        Sets stop_requested so clients polling for the next round receive the
        GetDeComFLConfig -> -1 terminal sentinel, and sets training_complete so
        GetServerStatus reports TRAINING_COMPLETE. Together these let a client
        recognise a *normal* end-of-run and exit 0 instead of retry-looping on
        the CANCELLED/UNAVAILABLE that a hard gRPC teardown would otherwise
        surface. Distinct from signal_stop(), which marks a stop/error teardown
        that is NOT a clean completion.
        """
        with self._lock:
            self.training_complete = True
            self.stop_requested = True
        self._round_complete_event.set()  # Release any waiting threads

    def register_client(self, client_id: str) -> bool:
        with self._lock:
            if self._allowed_client_order is not None and client_id not in self._allowed_client_order:
                return False
            self._registered_clients.add(client_id)
            if self.sampling_rate is not None:
                self._ensure_client_sampling_decision_locked(client_id)
            return True

    def bind_or_check_identity(self, partition_id: int, client_id: str) -> bool:
        """SE-15: enforce a 1:1 binding between a connection token's server-assigned ``partition_id``
        and the wire ``client_id``. The first ``(partition, client_id)`` pair pins the binding
        (trust-on-first-use); thereafter this partition MUST always present that same client_id, and
        that client_id MUST NOT be claimed by any other partition. Returns ``False`` on any conflict —
        a token replayed under a second client_id (the Sybil), or a client_id already owned by a
        different token. The whole check-then-bind runs under the coordinator lock, so two concurrent
        first-use calls for the same partition cannot both win.
        """
        with self._lock:
            bound_client = self._partition_to_client.get(partition_id)
            if bound_client is not None:
                return bound_client == client_id
            if self._client_to_partition.get(client_id, partition_id) != partition_id:
                return False  # this client_id already belongs to a different partition (token)
            self._partition_to_client[partition_id] = client_id
            self._client_to_partition[client_id] = partition_id
            return True

    def get_global_model_params(self) -> Optional[OrderedDict[str, torch.Tensor]]:
        """Safely returns the final global model parameters."""
        with self._lock:
            return self._global_model_params


    def update_client_heartbeat(self, client_id:str, status:str, current_step:int, total_steps:int, current_round:int)->tuple[bool,bool,str]:
        """Record a client heartbeat and return the server's stop directive.

        Returns ``(acknowledged, should_stop, message)``. FR-10: ``should_stop`` reflects the
        coordinator's REAL stop state (``stop_requested``, set by signal_stop() and the
        quorum-lost round-timeout path) instead of a hardcoded False — a globally-stopped
        coordinator asks every heart-beating client to halt its fit loop. The heartbeat is
        still recorded first so liveness bookkeeping stays accurate during teardown.
        """

        with self.heartbeat_lock:
            self.client_heartbeats[client_id] = {
                'status': status,
                'current_step': current_step,
                'total_steps': total_steps,
                'current_round': current_round,
                'last_seen': time.time()
            }

        if current_step % 10 == 0 or current_step == total_steps:
            progress = (current_step / total_steps * 100) if total_steps > 0 else 0
            # Per-step heartbeats are very chatty; keep at DEBUG.
            if self.is_privacy_protected():
                log.debug(
                    "heartbeat status=%s round=%d step=%d/%d (%.1f%%)",
                    status, current_round, current_step, total_steps, progress,
                )
            else:
                log.debug(
                    "heartbeat client=%s status=%s round=%d step=%d/%d (%.1f%%)",
                    client_id, status, current_round, current_step, total_steps, progress,
                )

        if self.stop_requested:
            return True, True, f"Server stop requested; {client_id} should abort training"

        return True, False, f"Heartbeat received for {client_id}"

    def get_active_clients(self)->list[str]:
        """

        Get list of clients that have sent heartbeat recently
        :return:
        """

        current_time = time.time()
        active_clients = []

        with self.heartbeat_lock:
            for client_id, heartbeat_data in self.client_heartbeats.items():
                if current_time - heartbeat_data['last_seen'] < self.heartbeat_timeout:
                    active_clients.append(client_id)

        return active_clients

    def get_client_status(self, client_id: str) -> dict:
        """Get the current status of a specific client."""
        with self.heartbeat_lock:
            return self.client_heartbeats.get(client_id, {})

    def is_client_alive(self, client_id: str) -> bool:
        """Check if a client is still alive based on heartbeat."""
        with self.heartbeat_lock:
            if client_id not in self.client_heartbeats:
                return False

            last_seen = self.client_heartbeats[client_id]['last_seen']
            return (time.time() - last_seen) < self.heartbeat_timeout

    def record_client_metrics(self, metrics: dict) -> None:
        """Store a client's per-round training telemetry (ReportClientMetrics, v2 §6.4)."""
        if self.is_privacy_protected():
            return
        with self.heartbeat_lock:
            self.client_metrics_log.append(metrics)
        self.latest_metrics = metrics

    def get_server_status(self) -> dict:
        """Get current server status."""
        with self._lock:
            received: Optional[int] = len(self._client_updates_received)
            adj = getattr(self.strategy, "adjacency", None) or getattr(self.strategy, "dp_adjacency", None)
            noise_z = getattr(self.strategy, "z", None)
            if noise_z is None:
                noise_z = getattr(self.strategy, "dp_noise_multiplier", 0.0) or 0.0
            if (getattr(self.strategy, "strict_dp_ledger", False)
                    and adj == "add_remove"
                    and float(noise_z) > 0.0):
                received = None
            return {
                "training_complete": self.training_complete or self._past_last_round(),
                "stop_requested": self.stop_requested,
                "last_round_failed": self.last_round_failed,
                "current_round": self.current_round,
                "required_clients_for_round": self.min_clients,
                "received_updates_this_round": received,
            }

    # Add to FLCoordinator class in coordinator.py

    def submit_decomfl_update(
            self,
            client_id: str,
            gradient_scalars: List[List[float]],
            num_examples: int,
            trained_on_round: int,
            client_metrics: Optional[dict] = None,
            wire_decode_s: Optional[float] = None,
    ):
        """
        Handle DeComFL gradient scalar submission.

        Args:
            client_id: Client identifier
            gradient_scalars: Nested list [local_step][perturbation] of gradient scalars
            num_examples: Number of training examples
            trained_on_round: Round number client trained on
        """
        with self._lock:
            private_run = self.is_privacy_protected()
            if self.training_complete or self.stop_requested or self._past_last_round():
                if private_run:
                    log.info("Ignoring DeComFL update: the run is over")
                else:
                    log.info("Ignoring DeComFL update from %s: the run is over", client_id)
                return  # a late update belongs to no round that will aggregate
            if trained_on_round < self.current_round:
                # Stale submission from a slow client; expected during dropout/rejoin.
                if private_run:
                    log.debug(
                        "Ignoring stale DeComFL update (trained=%d, current=%d)",
                        trained_on_round, self.current_round,
                    )
                else:
                    log.debug(
                        "Ignoring stale DeComFL update from %s (trained=%d, current=%d)",
                        client_id, trained_on_round, self.current_round,
                    )
                return

            if trained_on_round > self.current_round:
                # Client claims to be ahead of the server — protocol violation.
                if private_run:
                    log.warning(
                        "Client is ahead of server (trained=%d, current=%d); ignoring",
                        trained_on_round, self.current_round,
                    )
                else:
                    log.warning(
                        "Client %s is ahead of server (trained=%d, current=%d); ignoring",
                        client_id, trained_on_round, self.current_round,
                    )
                return

            if self._allowed_client_order is not None:
                raise ValueError("fixed tensor head cohort does not accept DeComFL scalar updates")

            if not self._ensure_client_sampling_decision_locked(client_id):
                return

            if private_run:
                log.debug(
                    "Received DeComFL update for round %d (%d/%d)",
                    self.current_round,
                    len(self._client_updates_received) + 1, self.clients_per_round,
                )
            else:
                log.debug(
                    "Received DeComFL update from %s for round %d (%d/%d)",
                    client_id, self.current_round,
                    len(self._client_updates_received) + 1, self.clients_per_round,
                )

            # FR-5: validate the K x P grid shape against the strategy's configuration.
            expected_k = getattr(self.strategy, "K", None)
            expected_p = getattr(self.strategy, "P", None)
            if expected_k is not None and expected_p is not None:
                if len(gradient_scalars) != expected_k or any(len(row) != expected_p for row in gradient_scalars):
                    src = "client" if private_run else client_id
                    raise MalformedDeComFLSubmission(
                        f"expected {expected_k}x{expected_p} gradient scalars from {src}, "
                        f"got {len(gradient_scalars)} step(s) with widths {[len(r) for r in gradient_scalars]}"
                    )

            # FR-5: dedup.
            if any(cid == client_id for cid, _, _ in self._client_updates_received):
                if private_run:
                    log.warning(
                        "Ignoring duplicate DeComFL update in round %d",
                        self.current_round,
                    )
                else:
                    log.warning(
                        "Ignoring duplicate DeComFL update from %s in round %d",
                        client_id, self.current_round,
                    )
                return

            # Reject non-finite gradient scalars before they reach aggregation.
            if not all(math.isfinite(g) for row in gradient_scalars for g in row):
                if private_run:
                    log.warning(
                        "Rejecting DeComFL update: non-finite gradient scalars (poisoning defense)"
                    )
                else:
                    log.warning(
                        "Rejecting DeComFL update from %s: non-finite gradient scalars (poisoning defense)",
                        client_id,
                    )
                return

            # Layer 2 (SE-3): clamp finite-but-large scalars to a bounded magnitude.
            tau = self.grad_clip_threshold
            if tau is not None:
                if any(abs(g) > tau for row in gradient_scalars for g in row):
                    if private_run:
                        log.warning(
                            "Clamping out-of-range gradient scalars to +/-%g (SE-3 poisoning defense)",
                            tau,
                        )
                    else:
                        log.warning(
                            "Clamping out-of-range gradient scalars from %s to +/-%g (SE-3 poisoning defense)",
                            client_id, tau,
                        )
                gradient_scalars = [[max(-tau, min(tau, g)) for g in row] for row in gradient_scalars]

            if client_metrics and not private_run:
                self._round_client_timings[client_id] = dict(client_metrics)
            if wire_decode_s is not None and not private_run:
                self._round_wire_decode_times[client_id] = float(wire_decode_s)
            # Store as tuple: (client_id, gradient_scalars, num_examples)
            self._client_updates_received.append((client_id, gradient_scalars, num_examples))
            if (
                self.update_recorder is not None
                and not private_run
                and getattr(self.update_recorder, "commitment_only", False) is not True
            ):   # research-only; see update_recorder.py
                self.update_recorder.record_decomfl(self.current_round, client_id, gradient_scalars, num_examples, timings=client_metrics)

            if len(self._client_updates_received) >= self.clients_per_round:
                log.info(
                    "All %d DeComFL updates received for round %d; aggregating",
                    self.clients_per_round, self.current_round,
                )
                self._trigger_decomfl_aggregation_and_evaluation()

    def _trigger_decomfl_aggregation_and_evaluation(self):
        """Aggregate DeComFL gradient scalar submissions and advance the round.

        THREADING CONTRACT: This method MUST only be called while self._lock
        is held (by submit_decomfl_update). See _trigger_aggregation_and_evaluation
        for the full rationale.
        """
        log.debug(
            "Aggregating %d DeComFL updates for round %d",
            len(self._client_updates_received), self.current_round,
        )

        results = self._ordered_client_updates()
        self._client_updates_received.clear()
        self._client_update_rounds.clear()

        # Aggregate gradient scalars
        t_agg_start = time.perf_counter()
        aggregated_parameters = self.strategy.aggregate_fit(self.current_round, results)
        agg_duration_s = time.perf_counter() - t_agg_start

        if aggregated_parameters is not None:
            before_params = self._global_model_params
            self._global_model_params = aggregated_parameters

            # Calculate average gradients and store in strategy history
            avg_gradients = self._calculate_average_gradients(results)

            # FR-6: typed dispatch — isinstance guarantees gradient_history exists on a DeComFL.
            if isinstance(self.strategy, DeComFL):
                # Keyed by round (dict) so it aligns with seed_history + get_rebuild_history (audit #29)
                self.strategy.gradient_history[self.current_round] = avg_gradients
                log.debug("Stored gradient history for round %d", self.current_round)

            # Evaluate. evaluate() returns None when the server has no evaluate_fn (e.g. a bare
            # scalar-aggregation MVP); guard so a round completes instead of crashing on unpack.
            t_eval_start = time.perf_counter()
            eval_result = self.strategy.evaluate(self.current_round, self._global_model_params)
            eval_duration_s = time.perf_counter() - t_eval_start
            if eval_result is not None:
                loss, metrics = eval_result
                round_metrics = {"loss": loss, **metrics}
                log.info(
                    "Round %d complete (loss=%.4f, metrics=%s)",
                    self.current_round, loss, metrics,
                )
            else:
                round_metrics = None
                log.info("Round %d complete (no evaluate_fn configured; eval skipped)", self.current_round)
            round_timings = self._compute_round_timings(agg_duration_s, eval_duration_s)
            self.latest_metrics = round_metrics
            self._completed_round_timings[self.current_round] = round_timings
            self.latest_timings = round_timings
            self._round_client_timings.clear()
            self._round_wire_decode_times.clear()
            self._record_decomfl_transcript(self.current_round, before_params, aggregated_parameters)
        else:
            log.warning("DeComFL aggregation for round %d failed", self.current_round)
            self.latest_metrics = None

        # Advance round and signal LAST — see _trigger_aggregation_and_evaluation.
        self.current_round += 1
        self._round_complete_event.set()

    def complete_secure_decomfl_round(self, session) -> bool:
        """P2-2: finish a round whose clients sent MASKED scalars, once recovery is possible.

        The secure analogue of _trigger_decomfl_aggregation_and_evaluation, and deliberately a
        separate entry point rather than a branch inside it: the plaintext trigger consumes
        per-client results, and on this path there are none to consume. That absence is the
        privacy property, not a missing feature.

        Unlike the plaintext path, completion is a TWO-stage condition. Masked submissions being
        in is not enough — holders cannot compute their summed shares until the surviving set is
        frozen, so the round completes on the threshold-th summed share arriving, not on the last
        masked value.

        Idempotent and lock-guarded, matching resolve_round_incomplete: the threshold share and a
        deadline may race, and double-aggregating would step the global model twice.

        Returns:
            True if this call completed the round; False if it was not ready or already done.
        """
        with self._lock:
            if self._round_complete_event.is_set():
                return False

            # The session must belong to the round we are about to advance. A holder's summed
            # share for round r can arrive after the server has already moved to r+1 -- the
            # client polls on its own schedule -- and applying r's recovered scalars as r+1's
            # update, against r+1's perturbation seeds, produces a well-formed model that is
            # simply wrong, with nothing downstream able to detect it.
            #
            # The round-complete event is not a guard against this: start_round clears it at the
            # top of every round, which is precisely when the late share lands.
            if session.round_index != self.current_round:
                log.warning(
                    "Ignoring a summed share for round %d: the server is on round %d. The stale "
                    "round already resolved and its scalars must not be applied here.",
                    session.round_index, self.current_round,
                )
                return False

            if not session.is_closed or not session.ready():
                return False

            masked_values, summed_shares = session.recovery_inputs()
            num_clients = len(masked_values)
            log.info(
                "Completing secure DeComFL round %d over %d survivor(s) from %d summed share(s)",
                self.current_round, num_clients, len(summed_shares),
            )

            aggregated = self.strategy.aggregate_fit_secure(
                server_round=self.current_round,
                masked_values=masked_values,
                summed_shares=summed_shares,
                threshold=session.threshold,
                num_clients=num_clients,
            )

            if aggregated is not None:
                before_params = self._global_model_params
                self._global_model_params = aggregated
                eval_result = self.strategy.evaluate(
                    self.current_round, self._global_model_params
                )
                if eval_result is not None:
                    loss, metrics = eval_result
                    self.latest_metrics = {"loss": loss, **metrics}
                    log.info("Secure round %d complete (loss=%.4f, metrics=%s)",
                             self.current_round, loss, metrics)
                else:
                    log.info("Secure round %d complete (no evaluate_fn configured)",
                             self.current_round)
                self._record_decomfl_transcript(self.current_round, before_params, aggregated)
            else:
                log.warning("Secure DeComFL aggregation for round %d failed", self.current_round)
                self.latest_metrics = None

            # Advance and signal LAST, matching the plaintext trigger's ordering.
            self.current_round += 1
            self._round_complete_event.set()
            return True

    def _calculate_average_gradients(
            self,
            results: List[Tuple[str, List[List[float]], int]]
    ) -> List[List[float]]:
        """
        Calculate average gradient scalars across clients.

        Returns:
            avg_gradients[k][p] = average gradient scalar for local step k, perturbation p
        """
        if not results:
            return []

        # Get dimensions from first result
        _, first_grads, _ = results[0]
        K = len(first_grads)
        P = len(first_grads[0]) if K > 0 else 0

        # Initialize averages
        avg_gradients = [[0.0 for _ in range(P)] for _ in range(K)]

        # Sum gradients from all clients
        num_clients = len(results)
        for client_id, grad_scalars, num_examples in results:
            for k in range(K):
                for p in range(P):
                    avg_gradients[k][p] += grad_scalars[k][p]

        # Average
        for k in range(K):
            for p in range(P):
                avg_gradients[k][p] /= num_clients

        return avg_gradients
