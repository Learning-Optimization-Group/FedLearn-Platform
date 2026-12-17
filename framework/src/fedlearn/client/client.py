# src/fedlearn/client/client.py
import logging
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Tuple

import grpc
import torch

from fedlearn.communication.generated import fedlearn_pb2
from .grpc_client import GrpcClient

log = logging.getLogger(__name__)
_ServerState = fedlearn_pb2.GetServerStatusResponse.ServerState


class Client(ABC):
    """Abstract base class for federated learning clients."""

    @abstractmethod
    def get_parameters(self) -> OrderedDict[str, torch.Tensor]:
        """Return the current local model parameters."""
        pass

    @abstractmethod
    def fit(self, parameters: OrderedDict[str, torch.Tensor], config: dict) -> Tuple[
        OrderedDict[str, torch.Tensor], int]:
        """Train the local model using the provided parameters."""
        pass


def start_client(server_address: str, client: Client, client_id: str):
    """
    Starts a client that connects to a server with heartbeat support.

    Args:
        server_address: gRPC server address (e.g., "localhost:50051")
        client: The Client instance that implements fit() and get_parameters()
        client_id: Unique identifier for this client
    """
    comm_client = GrpcClient(client_id=client_id, server_address=server_address)
    last_completed_round = -1  # Start at -1 to accept round 0 or 1 initially
    waiting_for_round = False

    # Register with the server
    if not comm_client.register():
        log.error("[%s] Could not register with server; exiting", client_id)
        return

    log.info("[%s] Registered with server; starting heartbeat", client_id)
    comm_client.start_heartbeat()

    # Pass comm_client to the client for progress updates
    if hasattr(client, 'set_grpc_client'):
        client.set_grpc_client(comm_client)

    try:
        while True:
            # FR-10: server-driven stop (delivered via the heartbeat response). Exit before
            # starting another round once the server has asked this client to halt.
            if comm_client.should_stop_training():
                log.info("[%s] Server requested stop via heartbeat; shutting down", client_id)
                break
            try:
                # Poll lightweight GetServerStatus while waiting for the round to advance
                # instead of re-downloading the full global model every 2 seconds.
                if last_completed_round >= 0 or waiting_for_round:
                    status = comm_client.get_server_status()
                    if status is not None:
                        server_state = getattr(status, "server_state", None)
                        if isinstance(server_state, int):
                            if server_state == _ServerState.TRAINING_COMPLETE:
                                log.info("[%s] Server signalled training complete; shutting down", client_id)
                                break
                            if server_state == _ServerState.FAILED:
                                log.warning("[%s] Server reported failed run; shutting down", client_id)
                                break
                        status_round = getattr(status, "current_round", None)
                        if isinstance(status_round, int) and status_round <= last_completed_round:
                            log.debug("[%s] Server still on round %d; waiting", client_id, status_round)
                            comm_client.update_status("waiting", 0, 0)
                            waiting_for_round = True
                            time.sleep(2)
                            continue

                # 1. Get model from server only when starting or once the server round advances
                log.debug("[%s] Fetching global model", client_id)
                comm_client.update_status("fetching_model", 0, 0)

                parameters, server_round, config = comm_client.get_global_model()

                if server_round == -1:  # Server signalled completion
                    log.info("[%s] Server signalled training complete; shutting down", client_id)
                    break

                # Only proceed if the server has advanced to a new round
                if server_round > last_completed_round:
                    waiting_for_round = False
                    log.info("[%s] Starting local training for round %d", client_id, server_round)

                    # Update current round in grpc_client for heartbeat
                    comm_client.current_round = server_round
                    comm_client.update_status("training", 0, 1)  # Will be updated by training loop

                    # 2. Train the model (fit). client.fit() should call
                    # comm_client.update_status() during training to drive heartbeats.
                    # Batching and dropout use the streamed round, even when strategy settings are empty.
                    training_config = {**config, "server_round": server_round}
                    fit_result = client.fit(parameters, training_config)
                    if isinstance(fit_result, tuple) and len(fit_result) == 3:
                        new_parameters, num_examples, client_metrics = fit_result
                    else:
                        new_parameters, num_examples = fit_result
                        raw_timings = getattr(client, "latest_timings", None)
                        client_metrics = raw_timings if isinstance(raw_timings, dict) else None

                    # FR-10: if the server stopped mid-fit, fit() aborted early and the
                    # parameters are a partial round — do not submit them; shut down.
                    if comm_client.should_stop_training():
                        log.info("[%s] Round %d aborted by server stop; discarding partial "
                                 "update and shutting down", client_id, server_round)
                        break

                    # 3. Submit the update
                    log.debug("[%s] Submitting update for round %d", client_id, server_round)
                    comm_client.update_status("submitting_update", 0, 0)

                    submit_kwargs = {}
                    if isinstance(client_metrics, dict) and client_metrics:
                        submit_kwargs["client_metrics"] = client_metrics
                    if comm_client.submit_update(new_parameters, num_examples, server_round, **submit_kwargs):
                        log.info("[%s] Submitted update for round %d", client_id, server_round)
                        last_completed_round = server_round
                        waiting_for_round = True
                        if isinstance(client_metrics, dict) and client_metrics:
                            try:
                                comm_client.report_client_metrics(
                                    round_number=server_round,
                                    timing_metrics=client_metrics,
                                )
                            except Exception:
                                log.debug("[%s] Best-effort telemetry report failed", client_id, exc_info=True)
                        comm_client.update_status("idle", 0, 0)
                    else:
                        log.error("[%s] Failed to submit update for round %d", client_id, server_round)
                        comm_client.update_status("error", 0, 0)
                else:
                    log.debug("[%s] Server still on round %d; waiting", client_id, server_round)
                    comm_client.update_status("waiting", 0, 0)
                    waiting_for_round = True
                    time.sleep(2)

            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.UNAVAILABLE:
                    log.warning("[%s] Server unavailable; shutting down", client_id)
                    break  # Server has shut down, exit the loop
                log.warning(
                    "[%s] gRPC error (code=%s): %s. Retrying in 10s",
                    client_id, e.code(), e.details(),
                )
                comm_client.update_status("error", 0, 0)
                time.sleep(10)
            except Exception:
                # Unknown failure path — log full traceback and exit so that
                # the orchestrator can restart the client cleanly. Returning
                # control to a misbehaving inner loop tends to mask root causes.
                log.exception("[%s] Unexpected client error; shutting down", client_id)
                comm_client.update_status("error", 0, 0)
                break

    finally:
        log.info("[%s] Shutting down", client_id)
        comm_client.stop_heartbeat()
        comm_client.close()
        log.info("[%s] Shutdown complete", client_id)

