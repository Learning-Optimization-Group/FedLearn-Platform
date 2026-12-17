from __future__ import annotations

from concurrent import futures
import grpc
import signal
import threading
import time
from dataclasses import dataclass

from .strategy import Strategy, is_strategy_privacy_protected
from .coordinator import FLCoordinator
from fedlearn.server.update_recorder import (
    transcript_recorder_from_env,
    update_recorder_from_env,
)
from .grpc_servicer import FederatedLearningServiceServicer
from ..communication.generated import fedlearn_pb2_grpc
from ..communication.health import (
    KEEPALIVE_SERVER_OPTIONS,
    attach_health_servicer,
    mark_not_serving,
)
from ..security.interceptor import interceptor_from_env
from ..security.identity import partition_extractor_from_env
from ..security.tls import check_server_tls_policy
import logging
import sys
import os
import json
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .checkpoint import CheckpointIdentity

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "message": record.getMessage()
        }
        if record.exc_info:
            log_obj["stackTrace"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)

def configure_logging() -> None:
    """Configure root logging as JSON-on-stdout for the FL-server process.

    Called explicitly by start_server (the entrypoint) — NOT at import time — so importing the
    framework as a library does not hijack the host application's root logger (FR-9). The FL server
    runs as its own process spawned by the backend, which parses this JSON stdout, so owning the
    root logger is appropriate for that entrypoint.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = [handler]


# A secure round needs at least two survivors: a one-client aggregate is that client's own
# contribution, so the mechanism would report success while providing nothing.
MIN_SECURE_AGG_THRESHOLD = 2


@dataclass
class ServerConfig:
    num_rounds: int = 3

    # P2-2. Off by default: turning secure aggregation on changes the wire format for gradient
    # submissions, so a server that enabled it unasked would refuse every existing client.
    secure_aggregation: bool = False
    # Shamir reconstruction threshold -- how many holders must return a summed share. Validated
    # against the cohort in build_servicer, where clients_per_round is known.
    secure_agg_threshold: int = 2
    checkpoint_directory: str | None = None
    checkpoint_identity: CheckpointIdentity | None = None
    resume_from_checkpoint: bool = False


def build_coordinator(strategy, config: ServerConfig) -> FLCoordinator:
    """The run's coordinator. It is told the run's length so that, once the last round has aggregated, no client
    is handed a further round to train in the moment before the loop below marks the run complete.

    FEDLEARN_RECORD_CLIENT_UPDATES turns on the research-only record of each accepted client update; a run with
    secure aggregation or central DP refuses it here, before any port is bound."""
    recorder = update_recorder_from_env(
        secure_aggregation=config.secure_aggregation,
        dp_enabled=is_strategy_privacy_protected(strategy),
    )
    store = None
    snapshot = None
    if config.checkpoint_directory is not None:
        from .checkpoint import CheckpointIdentity, RoundCheckpointStore
        if not isinstance(config.checkpoint_identity, CheckpointIdentity):
            raise ValueError("checkpoint directory requires a run/configuration identity")
        if config.secure_aggregation:
            raise ValueError("checkpoint recovery for secure aggregation is not yet qualified")
        store = RoundCheckpointStore(config.checkpoint_directory, config.checkpoint_identity)
        snapshot = store.load_latest()
        if config.resume_from_checkpoint and snapshot is None:
            raise ValueError("no completed-round checkpoint is available to resume")
        if not config.resume_from_checkpoint and snapshot is not None:
            raise ValueError("existing checkpoint requires an explicit resume request")
    elif config.checkpoint_identity is not None or config.resume_from_checkpoint:
        raise ValueError("checkpoint identity/resume requires a checkpoint directory")
    coordinator = FLCoordinator(
        strategy=strategy,
        min_clients_for_aggregation=strategy.min_fit_clients,
        clients_per_round=strategy.clients_per_round,
        num_rounds=config.num_rounds,
        async_round_completion=True,
        checkpoint_store=store,
    )
    coordinator.update_recorder = recorder
    transcript_recorder = transcript_recorder_from_env()
    if transcript_recorder is not None:
        coordinator.transcript_recorder = transcript_recorder
    if snapshot is not None:
        coordinator.restore_checkpoint(snapshot)
    return coordinator


def build_servicer(coordinator, config: "ServerConfig"):
    """Construct the gRPC servicer for a run, validating the secure-aggregation configuration.

    A seam rather than inline construction inside start_server, which binds a port and blocks:
    the configuration is worth testing on its own, and a bad threshold should be caught here
    rather than discovered when a round fails its deadline.
    """
    if config.secure_aggregation:
        threshold = int(config.secure_agg_threshold)
        if threshold < MIN_SECURE_AGG_THRESHOLD:
            raise ValueError(
                f"secure aggregation threshold must be at least {MIN_SECURE_AGG_THRESHOLD}, got "
                f"{threshold}. A threshold of 1 admits a round with a single survivor, and a "
                f"one-client aggregate IS that client's own contribution in plaintext -- the "
                f"protocol would run and every check would pass while providing no privacy."
            )
        cohort = getattr(coordinator, "clients_per_round", 0) or 0
        if cohort and threshold > cohort:
            raise ValueError(
                f"secure aggregation threshold {threshold} exceeds the cohort of {cohort} "
                f"clients per round. Holders are survivors of that cohort, so the threshold "
                f"could never be met and every round would freeze and then fail its deadline."
            )

    return FederatedLearningServiceServicer(
        coordinator,
        # SE-15: bind each connection token's server-assigned partition to a single client_id.
        # Wired to the same FEDLEARN_REQUIRE_CLIENT_AUTH gate as the auth interceptor; returns
        # None (binding disabled) in local/dev fail-open.
        partition_extractor=partition_extractor_from_env(),
        secure_agg_threshold=int(config.secure_agg_threshold),
        secure_aggregation=bool(config.secure_aggregation),
    )


def start_server(
        server_address: str,
        config: ServerConfig,
        strategy: Strategy
) -> tuple[list, dict]:
    """
    Start a gRPC Federated Learning server with heartbeat support.

    Args:
        server_address: Address to bind server (e.g., "0.0.0.0:50051")
        config: Server configuration
        strategy: Aggregation strategy
        project_id: Project identifier

    Returns:
        Tuple of (history, final_parameters)
    """
    configure_logging()   # FR-9: set up JSON root logging at the entrypoint, not at import time
    logging.info(f"Starting FedLearn server on {server_address}")

    # Create coordinator
    coordinator = build_coordinator(strategy, config)

    if not config.resume_from_checkpoint:
        coordinator.set_initial_parameters(strategy.initial_parameters)
    first_round = coordinator._completed_round_number + 1
    # Create gRPC server with proper options
    max_expected_clients = int(os.environ.get('MAX_CLIENTS', 50))
    optimal_workers = (max_expected_clients * 2) + 10
    # SE-1: gate the FL boundary on a valid connection token when FEDLEARN_REQUIRE_CLIENT_AUTH=1.
    # Absent (local/dev) -> no interceptor -> fail-open. Enforce-on but no secret -> raises here.
    auth_interceptor = interceptor_from_env()
    logging.info("FL-boundary client-token auth %s",
                 "ENABLED" if auth_interceptor is not None else "disabled (dev fail-open)")
    grpc_server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=optimal_workers),
        interceptors=[auth_interceptor] if auth_interceptor is not None else [],
        options=[
            # Keepalive settings for long-running clients
            *KEEPALIVE_SERVER_OPTIONS,
            ('grpc.http2.bdp_probe', False),

            # Connection limits
            ('grpc.max_connection_idle_ms', 7200000),  # 2 hours
            ('grpc.max_connection_age_ms', 14400000),  # 4 hours
            ('grpc.max_connection_age_grace_ms', 600000),  # 10 min

            # Message size limits
            ('grpc.max_send_message_length', 1024 * 1024 * 1024),  # 1 GB
            ('grpc.max_receive_message_length', 1024 * 1024 * 1024),  # 1 GB
        ]
    )

    # Add servicer
    fedlearn_pb2_grpc.add_FederatedLearningServiceServicer_to_server(
        build_servicer(coordinator, config),
        grpc_server
    )
    health_servicer, _ = attach_health_servicer(
        grpc_server,
        ("fedlearn.v2.FederatedLearningService",),
    )
    if config.secure_aggregation:
        logging.info(
            "[Server] Secure aggregation ENABLED (LightSecAgg, threshold=%d). Plaintext "
            "gradient scalars will be refused.", config.secure_agg_threshold,
        )

    # Bind address. Uses TLS when FEDLEARN_GRPC_USE_TLS=1. SE-2: fail closed rather than serve a
    # deployed profile (FEDLEARN_REQUIRE_TLS=1) in plaintext, and require the certs when TLS is on.
    use_tls = check_server_tls_policy()
    if use_tls:
        server_key_path = os.environ["FEDLEARN_GRPC_SERVER_KEY"]
        server_cert_path = os.environ["FEDLEARN_GRPC_SERVER_CERT"]
        root_cert_path = os.environ.get("FEDLEARN_GRPC_ROOT_CERT")
        require_client_auth = os.environ.get("FEDLEARN_GRPC_REQUIRE_CLIENT_AUTH", "0") == "1"

        with open(server_key_path, "rb") as f:
            server_key = f.read()
        with open(server_cert_path, "rb") as f:
            server_cert = f.read()
        root_cert = None
        if root_cert_path:
            with open(root_cert_path, "rb") as f:
                root_cert = f.read()

        server_credentials = grpc.ssl_server_credentials(
            [(server_key, server_cert)],
            root_certificates=root_cert,
            require_client_auth=require_client_auth,
        )
        bound_port = grpc_server.add_secure_port(server_address, server_credentials)
        logging.info("gRPC TLS enabled (require_client_auth=%s)", require_client_auth)
    else:
        bound_port = grpc_server.add_insecure_port(server_address)
        logging.warning("gRPC server running without TLS. Set FEDLEARN_GRPC_USE_TLS=1 for production.")

    if bound_port == 0:
        raise RuntimeError(f"Could not bind gRPC server to {server_address}. Port may already be in use.")

    sigterm_event = threading.Event()
    loop_done = threading.Event()
    wake_event = threading.Event()
    sigterm_at: list[float | None] = [None]
    installed_sigterm = False
    previous_sigterm: Any = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(signum: int, frame: Any) -> None:
            if sigterm_at[0] is None:
                sigterm_at[0] = time.monotonic()
            sigterm_event.set()
            wake_event.set()
            if callable(previous_sigterm) and previous_sigterm not in (signal.SIG_DFL, signal.SIG_IGN):
                previous_sigterm(signum, frame)

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    def _stop_relay() -> None:
        while not loop_done.is_set():
            if sigterm_event.is_set():
                mark_not_serving(health_servicer)
                coordinator.signal_stop()
                return
            wake_event.wait(timeout=0.1)

    stop_relay = threading.Thread(target=_stop_relay, name="stop_relay", daemon=True)
    stop_relay.start()

    server_started = False
    try:
        # Open the first round before clients can submit to the listening server.
        coordinator.start_round(first_round)
        # Start server
        grpc_server.start()
        server_started = True
        logging.info(f"gRPC server started and listening on {server_address}")

        # Run federated learning training loop
        history = [(number, metrics) for number, metrics in sorted(coordinator._completed_round_metrics.items())
                   if number < first_round and metrics]

        for round_num in range(first_round, config.num_rounds + 1):
            if sigterm_event.is_set() or coordinator.stop_requested:
                logging.info("[Server] Stop requested, ending training.")
                break

            coordinator.start_round(round_num)
            logging.info(f"[Server] Starting round {round_num}/{config.num_rounds}")
            logging.info(f"[Server] Waiting for {coordinator.min_clients} clients to submit updates...")

            # Wait for round to complete (blocks until min_clients submit updates)
            coordinator.wait_for_round_to_complete()

            if sigterm_event.is_set() or coordinator.stop_requested:
                logging.info("[Server] Stop requested, ending training.")
                break

            # Get metrics from completed round
            metrics = coordinator.get_latest_metrics(round_num)
            timings = coordinator.get_latest_timings(round_num)
            if metrics:
                combined = dict(metrics)
                if timings:
                    combined["timings"] = timings
                history.append((round_num, combined))
                logging.info(f"[Server] Round {round_num} complete. Metrics: {metrics}")
            else:
                logging.warning(f"[Server] Round {round_num} completed but no metrics available.")

            # Note: Round advancement is handled by coordinator._trigger_aggregation_and_evaluation()
            # Do NOT increment here — it was causing double-increment (rounds 1→3→5).

        if sigterm_event.is_set() or coordinator.stop_requested:
            # A stopped/failed worker has no completed checkpoint to publish.
            return history, {}

        # Get final parameters
        final_parameters = coordinator.get_global_model_params()

        # Signal end-of-run to still-connected clients and give them a brief
        # window to observe it (GetDeComFLConfig -> -1 / GetServerStatus ->
        # TRAINING_COMPLETE) so they exit cleanly, instead of retry-looping on
        # the CANCELLED/UNAVAILABLE that the hard grpc_server.stop() below would
        # otherwise surface as their next poll.
        coordinator.mark_training_complete()
        drain_seconds = float(os.environ.get("FEDLEARN_COMPLETION_DRAIN_SECONDS", "3"))
        remaining = drain_seconds
        if remaining > 0 and not sigterm_event.is_set():
            logging.info("Training complete; draining for %.1fs so clients can exit cleanly", remaining)
            while remaining > 0 and not sigterm_event.is_set():
                step = min(0.1, remaining)
                time.sleep(step)
                remaining = max(0.0, remaining - step)

        if sigterm_event.is_set():
            logging.info("[Server] SIGTERM received during completion drain; stopping without publishing final model.")
            return history, {}

        logging.info("Federated learning complete. Stopping server...")

        return history, final_parameters

    except KeyboardInterrupt:
        logging.info("Server interrupted by user")
        return [], {}
    except Exception as e:
        logging.error(f"Error during federated learning: {e}", exc_info=True)
        coordinator.signal_stop()
        return [], {}
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm if previous_sigterm is not None else signal.SIG_DFL)
        loop_done.set()
        wake_event.set()
        stop_relay.join(timeout=0.1)
        if sigterm_event.is_set():
            if not coordinator.stop_requested:
                coordinator.signal_stop()
            sig_t = sigterm_at[0] if sigterm_at[0] is not None else time.monotonic()
            rem = max(0.0, 2.5 - (time.monotonic() - sig_t))
            worker = getattr(coordinator, "_aggregation_worker", None)
            if worker is not None and worker.is_alive() and rem > 0.0:
                worker.join(timeout=min(1.5, rem))
            mark_not_serving(health_servicer)
            if server_started:
                rem = max(0.0, 2.5 - (time.monotonic() - sig_t))
                grace = max(0.2, min(0.8, rem))
                stop_ev = grpc_server.stop(grace=grace)
                if stop_ev is not None:
                    stop_ev.wait(timeout=grace + 0.25)
        else:
            mark_not_serving(health_servicer)
            if server_started:
                stop_ev = grpc_server.stop(grace=2.0)
                if stop_ev is not None:
                    stop_ev.wait(timeout=2.5)
        logging.info("gRPC server stopped")

