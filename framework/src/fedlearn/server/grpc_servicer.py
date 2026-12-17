import hashlib
import logging
from inspect import getattr_static
import os
import threading
import time
from typing import List, Dict

import grpc
from concurrent import futures
import io
import itertools
import torch
# Import the generated stubs
from fedlearn.communication.generated import fedlearn_pb2
from fedlearn.communication.generated import fedlearn_pb2_grpc

# The fedlearn.v2 protocol version this server speaks. Must equal the mobile client's kProtocolVersion
# (bridge/common/FedLearnCoreModule.h). RegisterClient rejects a mismatched client.
SERVER_PROTOCOL_VERSION = 2

# Import the business logic layer and helpers
from .coordinator import FLCoordinator, MalformedDeComFLSubmission, is_strategy_privacy_protected
from fedlearn.communication.serializer import (
    CHUNK_SIZE,
    chunks_to_parameters,
    parameters_to_chunks,
    parameters_to_proto,
    proto_to_parameters,
)
from fedlearn.server.decomfl_strategy import DeComFL

# SE-18: default caps on a single streamed model upload. Generous enough for LLM-scale adapters, but
# bounded so one client cannot grow the reassembly buffer without limit (bytes/chunks) or hold a
# server thread indefinitely (seconds). Override via env; a non-positive seconds value disables the
# wall-clock cap.
_DEFAULT_MAX_UPLOAD_BYTES = 2 * 1024 ** 3   # 2 GiB
_DEFAULT_MAX_UPLOAD_CHUNKS = 100_000
_DEFAULT_MAX_UPLOAD_SECONDS = 600.0         # 10 min of active streaming


class _Refusal(Exception):
    """An answer a handler means to give, raised inside its try and turned into context.abort() by its own clause.

    gRPC's context.abort() works by raising a bare Exception. Called inside a handler's broad try, it was caught by
    `except Exception`, logged as "RPC failed" and replaced by INTERNAL, so a client at the end of a run was told
    "An internal server error occurred" instead of "Training complete". Same idea as _StreamLimitExceeded below.
    """

    def __init__(self, code, details):
        super().__init__(details)
        self.code = code
        self.details = details


class _StreamLimitExceeded(Exception):
    """SE-18: a streamed upload exceeded a resource cap (bytes/chunks -> RESOURCE_EXHAUSTED, or the
    wall-clock deadline -> DEADLINE_EXCEEDED). Carries the gRPC status code to abort with.

    A dedicated type (not ValueError/Exception) so the servicer's broad handlers below do not remap
    the abort to INVALID_ARGUMENT/INTERNAL — it is caught by its own clause first.
    """

    def __init__(self, message, code=grpc.StatusCode.RESOURCE_EXHAUSTED):
        super().__init__(message)
        self.code = code


class FederatedLearningServiceServicer(fedlearn_pb2_grpc.FederatedLearningServiceServicer):
    """
    The gRPC servicer class. Acts as a dispatcher, forwarding calls to the FLCoordinator.
    """

    def __init__(self, coordinator: FLCoordinator, partition_extractor=None,
                 secure_agg_threshold: int = 2, secure_aggregation: bool = False):
        self.coordinator = coordinator
        # P2-2: whether THIS deployment runs the secure path. Off by default, and deliberately an
        # explicit switch rather than an inference from "a client sent masked scalars": a server
        # that merely tolerates both cannot refuse a downgrade, and a privacy guarantee a client
        # can opt out of unilaterally is not a guarantee.
        self.secure_aggregation = bool(secure_aggregation)
        self._secure_sessions = {}
        self._active_upload_lock = threading.Lock()
        self._active_upload_streams = set()

        # Register secure session provider ONLY when secure aggregation is enabled.
        if self.secure_aggregation:
            register = getattr(coordinator, "set_secure_session_provider", None)
            if register is not None:
                register(self.secure_session_if_present)
        # Shamir reconstruction threshold. A POLICY knob, not a derived value: it must be set to a
        # majority of the expected cohort for the scheme to mean anything, and the servicer cannot
        # know the cohort size before clients arrive. The default of 2 is the minimum that
        # reconstructs, deliberately conservative rather than silently permissive.
        self.secure_agg_threshold = int(secure_agg_threshold)
        # SE-15: (context) -> Optional[int] returning the verified connection-token partition; None
        # disables identity binding (client-auth off / dev fail-open), preserving existing behavior.
        self._partition_extractor = partition_extractor
        # SE-18: bound the streamed-upload reassembly buffer (memory-exhaustion DoS defense) and the
        # wall-clock time a single upload may spend actively streaming (slow-drip DoS defense).
        self._max_upload_bytes = int(os.environ.get("FEDLEARN_MAX_UPLOAD_BYTES", _DEFAULT_MAX_UPLOAD_BYTES))
        self._max_upload_chunks = int(os.environ.get("FEDLEARN_MAX_UPLOAD_CHUNKS", _DEFAULT_MAX_UPLOAD_CHUNKS))
        self._max_upload_seconds = float(os.environ.get("FEDLEARN_MAX_UPLOAD_SECONDS", _DEFAULT_MAX_UPLOAD_SECONDS))

    def _is_private_run(self) -> bool:
        """True when DP or secure aggregation is active on this server/coordinator."""
        if self.secure_aggregation:
            return True
        checker = getattr(self.coordinator, "is_privacy_protected", None)
        if callable(checker):
            try:
                if checker() is True:
                    return True
            except Exception:
                pass
        strat = getattr(self.coordinator, "strategy", None)
        return is_strategy_privacy_protected(strat)

    def _enforce_client_identity(self, client_id, context):
        """SE-15: pin one connection-token partition to one wire client_id. No-op when identity
        binding is disabled (auth off) or the call carries no verifiable token; otherwise aborts
        PERMISSION_DENIED when this client_id doesn't match the identity already bound to the token —
        stopping one valid token from being replayed under many client_ids to Sybil the cohort.

        MUST be called BEFORE any broad ``try/except`` in the RPC: ``context.abort`` raises, and that
        must reach gRPC rather than be swallowed as an INVALID_ARGUMENT/INTERNAL response.
        """
        if self._partition_extractor is None:
            return
        partition = self._partition_extractor(context)
        if partition is None:
            return
        if not self.coordinator.bind_or_check_identity(partition, client_id):
            context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                "client_id does not match the identity bound to this connection token",
            )

    def RegisterClient(self, request: fedlearn_pb2.RegisterClientRequest, context):
        client_id = request.client_id
        self._enforce_client_identity(client_id, context)  # SE-15: bind partition <-> client_id
        run_id = request.run_id
        client_pv = request.protocol_version
        # enrollment_token: minted by the Spring backend at enroll (P2). MVP validates permissively
        # (log-only) — a hard anti-Sybil check lands with the backend token endpoint.
        _enrollment_token = request.enrollment_token

        # Protocol-version negotiation (v2). A client that sends 0 (unset) is treated permissively;
        # a set-but-mismatched version is rejected so the two sides never silently disagree on the wire.
        if client_pv and client_pv != SERVER_PROTOCOL_VERSION:
            return fedlearn_pb2.RegisterClientResponse(
                status=fedlearn_pb2.RegisterClientResponse.Status.REJECTED,
                message=f"Protocol version mismatch: client={client_pv}, server={SERVER_PROTOCOL_VERSION}.",
                protocol_version=SERVER_PROTOCOL_VERSION,
            )

        success = self.coordinator.register_client(client_id)
        if success:
            return fedlearn_pb2.RegisterClientResponse(
                status=fedlearn_pb2.RegisterClientResponse.Status.ACCEPTED,
                message=f"Client '{client_id}' registered for run '{run_id}'.",
                assigned_round=self.coordinator.current_round,  # late joiners start at the live round
                protocol_version=SERVER_PROTOCOL_VERSION,
            )
        else:  # In case registration logic becomes more complex
            return fedlearn_pb2.RegisterClientResponse(
                status=fedlearn_pb2.RegisterClientResponse.Status.REJECTED,
                message=f"Registration for '{client_id}' failed.",
                protocol_version=SERVER_PROTOCOL_VERSION,
            )

    def GetGlobalModel(self, request: fedlearn_pb2.GetGlobalModelRequest, context):
        try:
            params, current_round, config = self.coordinator.get_global_model_for_client(
                client_id=request.client_id or None
            )

            # If the server is stopping, current_round will be -1
            if current_round == -1:
                return fedlearn_pb2.GetGlobalModelResponse(current_round=-1)

            if params is None:
                # If the server has not been initialized with a model yet
                raise _Refusal(grpc.StatusCode.UNAVAILABLE, "Server is not yet initialized with a model. Please wait.")

            total_params = sum(p.numel() for p in params.values())
            size_mb = (total_params * 4) / (1024 * 1024)

            logging.info(f"[Server] Sending global model: {size_mb:.2f} MB")

            try:
                params_proto = parameters_to_proto(params, num_examples=0)
                return fedlearn_pb2.GetGlobalModelResponse(
                    parameters=params_proto,
                    current_round=current_round,
                    config=config
                )
            except MemoryError:
                logging.info(f"[Server] MemoryError serializing {size_mb:.2f} MB model")
                raise _Refusal(grpc.StatusCode.RESOURCE_EXHAUSTED,
                               f"Model too large ({size_mb:.2f} MB) for unary transfer. Client should use streaming.")

        except _Refusal as refusal:
            context.abort(refusal.code, refusal.details)
        except Exception:
            if self._is_private_run():
                logging.error("RPC failed for GetGlobalModel", exc_info=True)
            else:
                logging.error(f"RPC failed for client {request.client_id}", exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, "An internal server error occurred.")

    def GetGlobalModelStream(self, request: fedlearn_pb2.GetGlobalModelRequest, context):
        """Stream global model to client for large models."""
        try:
            params, current_round, config = self.coordinator.get_global_model_for_client(
                client_id=request.client_id or None
            )

            if current_round == -1:
                raise _Refusal(grpc.StatusCode.UNAVAILABLE, "Training complete")

            if params is None:
                raise _Refusal(grpc.StatusCode.UNAVAILABLE, "Server not initialized")

            if self._is_private_run():
                logging.info(f"[Server] Streaming global model for round {current_round}")
            else:
                logging.info(f"[Server] Streaming global model to {request.client_id} for round {current_round}")

            chunks = list(parameters_to_chunks(params, num_examples=0, chunk_size=CHUNK_SIZE))
            num_chunks = len(chunks)
            total_size = chunks[0]["total_bytes"] if chunks else 0
            payload_sha256 = chunks[0]["sha256"] if chunks else ""
            logging.info(f"[Server] Sending {num_chunks} chunk(s) ({total_size / (1024 ** 2):.2f} MB, "
                         f"sha256={payload_sha256[:12]}..., codec={chunks[0]['codec'] if chunks else 'safetensors'})")

            for chunk_dict in chunks:
                i = chunk_dict["chunk_index"]
                chunk_msg = fedlearn_pb2.ModelChunk(
                    chunk_index=i,
                    total_chunks=chunk_dict["total_chunks"],
                    chunk_data=chunk_dict["chunk_data"],
                    is_final_chunk=chunk_dict["is_final_chunk"],
                    current_round=current_round,
                    config=config if i == 0 else {},
                    codec=chunk_dict["codec"],
                    compressed=chunk_dict["compressed"],
                    total_bytes=chunk_dict["total_bytes"],
                    sha256=chunk_dict["sha256"],
                )

                if (i + 1) % 2 == 0 or chunk_dict["is_final_chunk"]:
                    logging.info(f"[Server] Sending chunk {i + 1}/{num_chunks}")

                yield chunk_msg

            logging.info(f"[Server] Model stream complete")

        except _Refusal as refusal:
            context.abort(refusal.code, refusal.details)
        except Exception:
            if self._is_private_run():
                logging.error("RPC failed for GetGlobalModelStream", exc_info=True)
            else:
                logging.error(f"RPC failed for client {request.client_id}", exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, "An internal server error occurred.")

    def SubmitModelUpdate(self, request: fedlearn_pb2.SubmitModelUpdateRequest, context):
        """Handle standard unary model update (for small models)."""
        client_id = request.client_id
        self._enforce_client_identity(client_id, context)  # SE-15 (before the try: abort must reach gRPC)
        trained_on_round = -1

        try:
            trained_on_round = request.trained_on_round

            private_run = self._is_private_run()
            if not private_run:
                logging.info("=" * 60)
                logging.info("[Server] SubmitModelUpdate START")
                logging.info(f"[Server] Client: {client_id}")
                logging.info(f"[Server] Round: {trained_on_round}")
                logging.info("=" * 60)

            t_dec_start = time.perf_counter()
            params, num_examples = proto_to_parameters(request.parameters)
            wire_decode_s = time.perf_counter() - t_dec_start
            if not private_run:
                logging.info(f"[Server] Deserialized {len(params)} parameters in {wire_decode_s:.4f}s")
                logging.info(f"[Server] Num examples: {num_examples}")
            else:
                logging.info(f"[Server] Deserialized {len(params)} parameters in {wire_decode_s:.4f}s")

            metrics_raw = None if private_run else getattr(request, "client_metrics", None)
            client_metrics = dict(metrics_raw) if metrics_raw else None

            admitted = self.coordinator.submit_client_update(
                client_id, params, num_examples, trained_on_round,
                client_metrics=client_metrics, wire_decode_s=(None if private_run else wire_decode_s)
            )
            if not private_run:
                if admitted:
                    logging.info("[Server] Coordinator accepted update")
                else:
                    logging.info(
                        f"[Server] Update from {client_id} for round {trained_on_round} was not counted "
                        f"(the run ended, another round is current, or it already reported)"
                    )

            logging.info(f"[Server] SubmitModelUpdate SUCCESS")
            logging.info(f"=" * 60)
            fixed_cohort = getattr_static(self.coordinator, '_allowed_client_order', None) is not None
            return fedlearn_pb2.SubmitModelUpdateResponse(received=bool(admitted) if fixed_cohort else True)

        except ValueError as e:
            # A malformed / non-finite payload is rejected by the serializer — a client error, so it
            # surfaces as INVALID_ARGUMENT (not the generic INTERNAL that hides the client's fault).
            if self._is_private_run():
                logging.info(f"[Server] Rejecting invalid model update: {e}")
            else:
                logging.info(f"[Server] Rejecting invalid model update from {client_id}: {e}")
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"invalid model update: {e}")
        except Exception:
            if self._is_private_run():
                logging.error("RPC failed for SubmitModelUpdate", exc_info=True)
            else:
                logging.error(f"RPC failed for client {client_id}", exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, "An internal server error occurred.")

    def SubmitModelUpdateStream(self, request_iterator, context):
        """
        Handle streamed model updates for large models.

        Uses direct BytesIO streaming to avoid 3x memory duplication from
        chunks.append() + b''.join(). See grpc_client.py for the same fix.

        Args:
            request_iterator: Iterator of ModelUpdateChunk messages
            context: gRPC context

        Returns:
            SubmitModelUpdateResponse
        """
        # Pre-stream auth, deadline/liveness, and per-partition concurrency cap BEFORE next(stream)
        partition = self._verified_partition(context)
        if self._partition_extractor is not None and partition is None:
            md_keys = {str(k).lower() for k, _ in (context.invocation_metadata() or ())}
            has_token = any(
                k in md_keys for k in ("authorization", "x-client-token", "x-fedlearn-token", "client-token")
            )
            if has_token:
                context.abort(grpc.StatusCode.PERMISSION_DENIED, "Invalid or unauthorized client token.")
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "Authenticated client identity is required.")

        is_active_fn = getattr(context, "is_active", None)
        if callable(is_active_fn) and is_active_fn() is False:
            context.abort(grpc.StatusCode.CANCELLED, "Client upload stream is no longer active.")

        time_remaining_fn = getattr(context, "time_remaining", None)
        if callable(time_remaining_fn):
            rem = time_remaining_fn()
            if isinstance(rem, (int, float)) and rem <= 0:
                context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Upload RPC deadline already expired.")

        stream_key = None
        if partition is not None:
            stream_key = ("partition", int(partition))
        else:
            peer_fn = getattr(context, "peer", None)
            if callable(peer_fn):
                peer_val = peer_fn()
                if peer_val:
                    stream_key = ("peer", str(peer_val))

        if stream_key is not None:
            with self._active_upload_lock:
                if stream_key in self._active_upload_streams:
                    context.abort(
                        grpc.StatusCode.RESOURCE_EXHAUSTED,
                        "An active model upload stream is already in progress for this client.",
                    )
                self._active_upload_streams.add(stream_key)

        try:
            deadline = time.monotonic() + self._max_upload_seconds
            stream = iter(request_iterator)
            try:
                first_chunk = next(stream)
            except StopIteration:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "empty model update stream")
            self._enforce_client_identity(first_chunk.client_id, context)
            try:
                buffer = io.BytesIO()
                client_id = None
                round_num = None
                num_examples = 0
                total_chunks = 0
                chunks_received = 0
                total_bytes = 0  # SE-18: cumulative payload size, bounds-checked against the cap below
                declared_total_bytes = 0
                declared_codec = ""
                declared_compressed = False
                declared_sha256 = ""
                saw_final_chunk = False
                last_chunk = None
                hasher = hashlib.sha256()
                private_run = self._is_private_run()

                if not private_run:
                    logging.info("[Server] Receiving streamed model update...")

                for chunk in itertools.chain([first_chunk], stream):
                    last_chunk = chunk
                    if client_id is None:
                        client_id = chunk.client_id
                        round_num = chunk.trained_on_round
                        total_chunks = chunk.total_chunks
                        declared_total_bytes = int(getattr(chunk, "total_bytes", 0) or 0)
                        declared_codec = str(getattr(chunk, "codec", "") or "")
                        declared_compressed = bool(getattr(chunk, "compressed", False))
                        declared_sha256 = str(getattr(chunk, "sha256", "") or "")
                        if declared_codec and declared_codec not in ("safetensors", "lz4+safetensors"):
                            raise ValueError(f"unsupported upload codec {declared_codec!r}")
                        if declared_codec == "safetensors" and declared_compressed:
                            raise ValueError("contradictory upload framing: codec='safetensors' with compressed=True")
                        if not private_run:
                            logging.info(f"[Server] Receiving {total_chunks} chunk(s) from {client_id} for round {round_num}")
                        if declared_total_bytes > self._max_upload_bytes:
                            raise _StreamLimitExceeded(
                                f"declared upload size {declared_total_bytes} bytes exceeds the "
                                f"{self._max_upload_bytes}-byte cap (FEDLEARN_MAX_UPLOAD_BYTES)")
                    else:
                        chunk_codec = str(getattr(chunk, "codec", "") or "")
                        chunk_sha = str(getattr(chunk, "sha256", "") or "")
                        chunk_total_bytes = int(getattr(chunk, "total_bytes", 0) or 0)
                        if chunk_codec and declared_codec and chunk_codec != declared_codec:
                            raise ValueError("inconsistent codec across upload stream chunks")
                        if chunk_sha:
                            if declared_sha256 and chunk_sha != declared_sha256:
                                raise ValueError("inconsistent sha256 across upload stream chunks")
                            declared_sha256 = chunk_sha
                        if chunk_total_bytes > 0 and declared_total_bytes > 0 and chunk_total_bytes != declared_total_bytes:
                            raise ValueError("inconsistent total_bytes across upload stream chunks")

                    # SE-18: bound the wall-clock time spent streaming this upload.
                    if self._max_upload_seconds > 0 and time.monotonic() > deadline:
                        raise _StreamLimitExceeded(
                            f"streamed upload exceeded the {self._max_upload_seconds:.0f}s deadline "
                            f"(FEDLEARN_MAX_UPLOAD_SECONDS)", code=grpc.StatusCode.DEADLINE_EXCEEDED)

                    chunk_len = len(chunk.chunk_data)
                    if total_bytes + chunk_len > self._max_upload_bytes:
                        raise _StreamLimitExceeded(
                            f"streamed upload exceeded the {self._max_upload_bytes}-byte cap "
                            f"(FEDLEARN_MAX_UPLOAD_BYTES)")
                    if chunks_received + 1 > self._max_upload_chunks:
                        raise _StreamLimitExceeded(
                            f"streamed upload exceeded the {self._max_upload_chunks}-chunk cap "
                            f"(FEDLEARN_MAX_UPLOAD_CHUNKS)")

                    buffer.write(chunk.chunk_data)
                    hasher.update(chunk.chunk_data)
                    total_bytes += chunk_len
                    chunks_received += 1

                    if not private_run:
                        if total_chunks > 0:
                            progress = chunks_received / total_chunks * 100
                            logging.info(f"[Server] Received chunk {chunks_received}/{total_chunks} ({progress:.1f}%)")
                        else:
                            logging.info(f"[Server] Received chunk {chunks_received} (total_chunks unset)")

                    if chunk.is_final_chunk:
                        saw_final_chunk = True
                        num_examples = chunk.num_examples
                        break

                if not saw_final_chunk:
                    buffer.close()
                    raise ValueError("streamed upload ended without is_final_chunk")
                if declared_total_bytes > 0 and total_bytes != declared_total_bytes:
                    buffer.close()
                    raise ValueError(
                        f"streamed upload byte count mismatch: declared {declared_total_bytes}, received {total_bytes}"
                    )
                if declared_sha256:
                    actual_sha256 = hasher.hexdigest()
                    if actual_sha256 != declared_sha256:
                        buffer.close()
                        raise ValueError(
                            f"streamed upload sha256 integrity mismatch: expected {declared_sha256}, got {actual_sha256}"
                        )

                if not private_run:
                    logging.info(f"[Server] Received all {chunks_received} chunk(s) from {client_id}")

                buffer.seek(0)
                full_data = buffer.read()
                buffer.close()
                if not private_run:
                    logging.info(f"[Server] Reconstructing model from {len(full_data) / (1024 ** 2):.2f} MB of data...")

                is_compressed = bool(declared_compressed or declared_codec.startswith("lz4"))
                t_dec_start = time.perf_counter()
                parameters, num_examples = chunks_to_parameters(full_data, compressed=is_compressed)
                wire_decode_s = time.perf_counter() - t_dec_start

                if not private_run:
                    logging.info(f"[Server] Model reconstructed successfully in {wire_decode_s:.4f}s. Submitting to coordinator...")

                client_metrics = (
                    dict(last_chunk.client_metrics)
                    if (not private_run and last_chunk and last_chunk.client_metrics)
                    else None
                )

                admitted = self.coordinator.submit_client_update(
                    client_id, parameters, num_examples, round_num,
                    client_metrics=client_metrics, wire_decode_s=(None if private_run else wire_decode_s)
                )
                if not admitted and not private_run:
                    logging.info(f"[Server] Streamed update from {client_id} for round {round_num} was not counted "
                                 f"(the run ended, another round is current, or it already reported)")

                fixed_cohort = getattr_static(self.coordinator, '_allowed_client_order', None) is not None
                return fedlearn_pb2.SubmitModelUpdateResponse(received=bool(admitted) if fixed_cohort else True)

            except _StreamLimitExceeded as e:
                logging.warning("[Server] Rejecting streamed upload: %s", e)
                context.abort(e.code, str(e))
            except ValueError as e:
                logging.info("[Server] Rejecting invalid streamed model update: %s", e)
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"invalid model update: {e}")
            except Exception:
                logging.error("RPC failed during streamed model update", exc_info=True)
                context.abort(grpc.StatusCode.INTERNAL, "An internal server error occurred.")
        finally:
            if stream_key is not None:
                with self._active_upload_lock:
                    self._active_upload_streams.discard(stream_key)

    def GetServerStatus(self, request: fedlearn_pb2.GetServerStatusRequest, context):
        status = self.coordinator.get_server_status()
        active = len(self.coordinator.get_active_clients())
        State = fedlearn_pb2.GetServerStatusResponse.ServerState
        training_complete = bool(status.get("training_complete"))
        stop_requested = (
            bool(status["stop_requested"])
            if "stop_requested" in status
            else (getattr(self.coordinator, "stop_requested", False) is True)
        )
        last_round_failed = (
            bool(status["last_round_failed"])
            if "last_round_failed" in status
            else (getattr(self.coordinator, "last_round_failed", False) is True)
        )
        if training_complete:
            server_state = State.TRAINING_COMPLETE
        elif stop_requested or (last_round_failed and stop_requested):
            server_state = State.FAILED
        elif active < status["required_clients_for_round"]:
            server_state = State.WAITING_FOR_CLIENTS
        else:
            server_state = State.TRAINING

        received_raw = status["received_updates_this_round"]
        received_proto = -1 if received_raw is None else int(received_raw)
        round_deadline_unix_ms = self.coordinator.round_deadline_unix_ms()
        return fedlearn_pb2.GetServerStatusResponse(
            server_state=server_state,
            current_round=status["current_round"],
            required_clients_for_round=status["required_clients_for_round"],
            received_updates_this_round=received_proto,
            active_clients=active,
            round_deadline_unix_ms=round_deadline_unix_ms,
        )

    def Heartbeat(self, request: fedlearn_pb2.HeartbeatRequest, context):
        """
        Handle heartbeat from client.
        This is a FAST call that doesn't block.
        """
        client_id = request.client_id
        self._enforce_client_identity(client_id, context)  # SE-15 (before the try: abort must reach gRPC)
        try:
            run_id = request.run_id  # v2 field 2 — the run this heartbeat belongs to
            status = request.status
            current_step = request.current_step
            total_steps = request.total_steps
            current_round = request.current_round

            acknowledged, should_stop, message = self.coordinator.update_client_heartbeat(
                client_id, status, current_step, total_steps, current_round
            )

            return fedlearn_pb2.HeartbeatResponse(
                acknowledged=acknowledged,
                should_stop=should_stop,
                message=message
            )

        except Exception:
            if self._is_private_run():
                logging.error("RPC failed for Heartbeat", exc_info=True)
            else:
                logging.error(f"RPC failed for client {request.client_id}", exc_info=True)
            return fedlearn_pb2.HeartbeatResponse(
                acknowledged=False,
                should_stop=False,
                message="An internal server error occurred."
            )

    def GetDeComFLConfig(self, request: fedlearn_pb2.GetDeComFLConfigRequest, context):
        """
        Handle DeComFL-specific configuration request.
        Returns seeds and rebuild history for the client.
        """
        try:
            client_id = request.client_id

            # FR-6: typed dispatch (DeComFL is imported at module level — no circular import).
            if not isinstance(self.coordinator.strategy, DeComFL):
                error_msg = "Server is not configured for DeComFL."
                logging.info(f"[Server] ERROR: {error_msg}")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(error_msg)
                return fedlearn_pb2.GetDeComFLConfigResponse()

            strategy = self.coordinator.strategy
            current_round = self.coordinator.current_round

            # The run is over once stopped, and also as soon as its last round has aggregated: the server loop
            # marks completion a moment later, and a client asking in between used to get a round that never ran.
            if self.coordinator.run_is_over():
                return fedlearn_pb2.GetDeComFLConfigResponse(current_round=-1)

            if self._is_private_run():
                logging.info(f"[Server] DeComFL config request for round {current_round}")
            else:
                logging.info(f"[Server] DeComFL config request from {client_id} for round {current_round}")

            # Get the seeds for this round — generated ONCE and shared by every client
            # (audit #28: previously regenerated + list-appended per client RPC, which gave each
            # client a different perturbation direction and corrupted seed_history indexing).
            seeds = strategy.get_or_create_seeds(current_round)

            # Get rebuild history for missed rounds
            rebuild_history = strategy.get_rebuild_history(client_id, current_round)

            # Convert to proto format
            current_seeds_proto = self._seeds_to_proto(seeds)
            rebuild_history_proto = self._rebuild_history_to_proto(rebuild_history)

            # Configuration
            config = {
                'learning_rate': str(strategy.eta),
                'smoothing_param': str(strategy.mu),
                'num_local_steps': str(strategy.K),
                'num_perturbations': str(strategy.P),
                # MO-19/FR-14: advertise the server's trainable flat dimension so every client (python
                # or mobile) can fail loud at the handshake if its own trainable dim differs — instead
                # of training on a misaligned shared-seed perturbation and diverging silently.
                'model_dim': str(strategy.model_dim),
                # P2-2: a client cannot invent these. The threshold must match what the server
                # decodes against, and the cohort size sizes the Shamir sharing -- both are the
                # server's to choose, so they travel with the round's other knobs.
                'secure_aggregation': '1' if self.secure_aggregation else '0',
                'secagg_threshold': str(self.secure_agg_threshold),
                'secagg_cohort_size': str(self.coordinator.clients_per_round),
            }

            logging.info(f"[Server] Sending {len(seeds)} local steps, {len(rebuild_history)} missed rounds")

            return fedlearn_pb2.GetDeComFLConfigResponse(
                current_round=current_round,
                current_seeds=current_seeds_proto,
                rebuild_history=rebuild_history_proto,
                config=config,
                # v2 determinism contract. The mobile core is RNG-version-independent (RandnEngine byte-
                # matches torch.randn regardless of torch build), so torch_version is advisory; the client
                # does not gate on it. grad_estimate_method mirrors the strategy (forward-difference).
                # golden_vector_sha256 is an optional RNG-parity fixture (empty ⇒ the client skips the check).
                torch_version=torch.__version__,
                grad_estimate_method=getattr(strategy, "grad_estimate_method", "forward"),
                golden_vector_sha256="",
            )

        except Exception:
            if self._is_private_run():
                logging.error("RPC failed for GetDeComFLConfig", exc_info=True)
            else:
                logging.error(f"RPC failed for client {request.client_id}", exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details("An internal server error occurred.")
            return fedlearn_pb2.GetDeComFLConfigResponse()

    def _submit_masked_gradients(self, request, context, trained_on_round):
        """P2-2 phase 3a: record one client's masked scalars and name the surviving set.

        The plaintext path is not merely skipped here, it is unreachable: a masked submission
        carries no ``gradients``, so there is nothing for the coordinator to aggregate and no way
        for an individual contribution to leak into the strategy. Recovery happens later, once
        enough summed shares have arrived, and yields only the SUM.

        Three things are checked before the value is accepted, all of which would otherwise
        decode to plausible-looking noise rather than fail:

        * the caller's identity is the SE-15 verified partition, not the wire ``client_id``;
        * the modulus matches the field the server will decode in -- a client that quantised
          under slice 1's power-of-two modulus is not interoperable with the Shamir path's prime;
        * ``K`` and ``P`` match the strategy, so ``elements`` is the length the decode assumes.
        """
        # Imported here, matching _secure_session: the security modules are only needed on the
        # secure path and the servicer is imported by every deployment, secure or not.
        from fedlearn.security.lightsecagg import PRIME as LIGHTSECAGG_PRIME

        partition = self._require_partition(context)
        if partition is None:
            return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

        masked = request.masked_gradients
        strategy = self.coordinator.strategy

        if masked.modulus != LIGHTSECAGG_PRIME:
            msg = (
                f"masked submission uses modulus {masked.modulus}, but this server decodes over "
                f"{LIGHTSECAGG_PRIME}; the values would dequantize to noise"
            )
            logging.warning("[Server] Rejecting masked gradients from partition %s: %s",
                            partition, msg)
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(msg)
            return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

        if (masked.num_local_steps, masked.num_perturbations) != (strategy.K, strategy.P):
            msg = (
                f"masked submission declares K={masked.num_local_steps}, "
                f"P={masked.num_perturbations}; this round is K={strategy.K}, P={strategy.P}"
            )
            logging.warning("[Server] Rejecting masked gradients from partition %s: %s",
                            partition, msg)
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(msg)
            return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

        session = self._secure_session(trained_on_round)

        # A client learns the surviving set is final by re-submitting, so a repeat from a client
        # ALREADY counted is a poll, not a late arrival. Answer it from the frozen set instead of
        # routing it into submit_masked, which would (correctly) reject it as too late.
        if session.is_closed and partition in session.survivors:
            return fedlearn_pb2.SubmitGradientScalarsResponse(
                received=True,
                surviving_partitions=session.survivors,
                submissions_closed=True,
            )

        try:
            survivors = session.submit_masked(
                partition=partition, elements=list(masked.elements)
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

        # Close as soon as the EXPECTED cohort has submitted -- the all-present fast path.
        #
        # Expected means clients_per_round, NOT the number of keys published so far. Counting
        # published keys makes the trigger race the cohort: a client that publishes and submits
        # before its peers have even published sees a cohort of one, satisfies the count, and
        # freezes the round on itself -- every slower client is then refused as a late arrival and
        # a 3-client federation silently aggregates one.
        #
        # A dropout never reaches this count either, so a deployment must also close on a
        # deadline; close_submissions() is idempotent precisely so both triggers can fire.
        expected = getattr(self.coordinator, "clients_per_round", 0) or 0
        if expected and len(survivors) >= expected:
            session.close_submissions()

        # One snapshot of the round for both the log and the response. `survivors` above was read when this
        # request's submission was recorded, and another request can close the set before this point. Pairing that
        # earlier list with a later is_closed told a holder the round was frozen on a partial set; a holder sums its
        # shares over exactly the set it is handed, so the recovery decoded to a wrong aggregate.
        closed, survivors = session.submission_state()
        logging.info(
            "[Server] Masked gradients accepted from partition %s for round %s; %d/%d "
            "survivor(s), closed=%s",
            partition, trained_on_round, len(survivors), expected, closed,
        )
        return fedlearn_pb2.SubmitGradientScalarsResponse(
            received=True,
            surviving_partitions=survivors,
            submissions_closed=closed,
        )

    def SubmitGradientScalars(self, request: fedlearn_pb2.SubmitGradientScalarsRequest, context):
        """
        Handle submission of gradient scalars from DeComFL client.
        """
        client_id = request.client_id
        self._enforce_client_identity(client_id, context)  # SE-15 (before the try: abort must reach gRPC)
        try:
            trained_on_round = request.trained_on_round
            num_examples = request.num_examples

            # Logged below, after the masked branch. A single line here would describe every
            # masked submission as "receiving gradient scalars", and an operator auditing a
            # secure deployment would read that as plaintext crossing the wire.

            # FR-6: typed dispatch (DeComFL is imported at module level — no circular import).
            if not isinstance(self.coordinator.strategy, DeComFL):
                error_msg = "Server is not configured for DeComFL."
                logging.info(f"[Server] ERROR: {error_msg}")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(error_msg)
                # FR-6: return THIS RPC's response type, not GetDeComFLConfigResponse.
                return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

            # P2-2: a masked submission takes the secure path and never touches the plaintext
            # aggregation. Checked before _proto_to_gradients so a client cannot send both and
            # have the plaintext half silently win.
            if request.HasField("masked_gradients"):
                return self._submit_masked_gradients(request, context, trained_on_round)

            # Downgrade protection. A secure deployment must not accept plaintext scalars just
            # because a client chose to send them -- the server would learn that client's
            # individual contribution while the deployment believed everyone was masked. Refused
            # here rather than merely ignored, so the client learns its round did not count.
            if self.secure_aggregation:
                msg = (
                    "this server runs secure aggregation; plaintext gradient scalars are refused. "
                    "Send masked_gradients (the round config advertises secure_aggregation=1)."
                )
                logging.warning("[Server] Refusing plaintext submission: %s", msg)
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(msg)
                return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

            private_run = self._is_private_run()
            if private_run:
                logging.info("[Server] Receiving gradient scalars for round %s", trained_on_round)
            else:
                logging.info(
                    "[Server] Receiving PLAINTEXT gradient scalars from %s for round %s",
                    client_id, trained_on_round,
                )

            # Convert proto gradients to nested list format
            gradient_scalars = self._proto_to_gradients(request.gradients)

            # v2: the DeComFL client echoes the server-issued seeds in perturbation_seeds. The server
            # reconstructs z from its own shared seed_history (get_or_create_seeds), so the echo is
            # advisory here (observability / a future integrity cross-check); it is NOT re-derived from.
            echoed_steps = len(request.perturbation_seeds.local_steps) if request.HasField("perturbation_seeds") else 0

            logging.info(f"[Server] Received {len(gradient_scalars)} local steps, "
                  f"{len(gradient_scalars[0]) if gradient_scalars else 0} perturbations per step "
                  f"(echoed seed steps: {echoed_steps})")

            metrics_raw = None if private_run else getattr(request, "client_metrics", None)
            client_metrics = dict(metrics_raw) if metrics_raw else None
            self.coordinator.submit_decomfl_update(
                client_id,
                gradient_scalars,
                num_examples,
                trained_on_round,
                client_metrics=client_metrics,
            )

            if not private_run:
                logging.info(f"[Server] Successfully received gradient scalars from {client_id}")

            return fedlearn_pb2.SubmitGradientScalarsResponse(received=True)

        except MalformedDeComFLSubmission as e:
            # FR-5: a wrong-shaped grid is the client's fault, not a server error — surface it as
            # INVALID_ARGUMENT so the client can correct the payload, rather than an opaque INTERNAL.
            if self._is_private_run():
                logging.info(f"[Server] Rejecting malformed DeComFL submit: {e}")
            else:
                logging.info(f"[Server] Rejecting malformed DeComFL submit from {request.client_id}: {e}")
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(e))
            return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

        except Exception:
            if self._is_private_run():
                logging.error("RPC failed for SubmitGradientScalars", exc_info=True)
            else:
                logging.error(f"RPC failed for client {request.client_id}", exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details("An internal server error occurred.")
            return fedlearn_pb2.SubmitGradientScalarsResponse(received=False)

    # ==========================================================================================
    # SECURE AGGREGATION (P2-2) — three RPCs, one per protocol phase
    #
    # These are thin adapters over SecureAggregationSession. What they own is the part the session
    # cannot see: the gRPC context, and therefore the SE-15 verified partition.
    # ==========================================================================================
    def _verified_partition(self, context):
        """The SE-15 partition for this call, or ``None`` when identity binding is unavailable."""
        if self._partition_extractor is None:
            return None
        return self._partition_extractor(context)

    def secure_session_if_present(self, round_index: int):
        """The secure session for a round, or None -- WITHOUT creating one."""
        if not self.secure_aggregation:
            return None
        return self._secure_sessions.get(round_index)

    def _require_secure_aggregation(self, context) -> bool:
        """Fail closed on SecAgg RPCs whenever secure_aggregation is disabled."""
        if self.secure_aggregation:
            return True
        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
        context.set_details("Secure aggregation is disabled on this server.")
        return False

    def _secure_session(self, round_index: int):
        """The session for ``round_index``, created on first use."""
        if not self.secure_aggregation:
            raise RuntimeError("Secure aggregation is disabled on this server.")
        from fedlearn.server.secure_agg_session import SecureAggregationSession
        if round_index < 0:
            raise ValueError(f"Invalid negative round_index: {round_index}")
        curr = getattr(self.coordinator, "current_round", 0)
        if round_index > curr + 2:
            raise ValueError(f"Cannot allocate future session for round {round_index} (current: {curr})")
        if round_index not in self._secure_sessions:
            strategy = self.coordinator.strategy
            num_scalars = (strategy.K * strategy.P) if isinstance(strategy, DeComFL) else 1
            self._secure_sessions[round_index] = SecureAggregationSession(
                round_index=round_index,
                threshold=self.secure_agg_threshold,
                num_scalars=num_scalars,
            )
        return self._secure_sessions[round_index]

    def _require_partition(self, context):
        """Resolve the verified partition or FAIL CLOSED.

        Secure aggregation is keyed on the partition. With identity binding unavailable there is
        no verified partition, and falling back to the wire ``client_id`` — which the proto marks
        untrusted — would let any client publish keys and relay shares as any other. That is the
        precise attack the binding exists to stop, so the RPC is refused instead. A privacy
        feature that silently degrades to no privacy is worth being loud about.
        """
        partition = self._verified_partition(context)
        if partition is None:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            context.set_details(
                "Secure aggregation requires verified client identity (SE-15). Enable client "
                "auth so calls carry a connection token; the untrusted wire client_id is not a "
                "substitute."
            )
        return partition

    def PublishPublicKey(self, request: fedlearn_pb2.PublishPublicKeyRequest, context):
        """Phase 1 — record this client's X25519 key, return the cohort's."""
        if not self._require_secure_aggregation(context):
            return fedlearn_pb2.PublishPublicKeyResponse(
                accepted=False,
                rejection_reason="Secure aggregation is disabled on this server.",
            )
        from fedlearn.security.public_key_registry import PublicKeyConflict

        partition = self._require_partition(context)
        if partition is None:
            return fedlearn_pb2.PublishPublicKeyResponse(accepted=False)

        session = self._secure_session(request.round)
        try:
            cohort = session.publish_key(partition=partition, public_key=request.public_key)
        except PublicKeyConflict as exc:
            # Not an error condition for the SERVER — a refusal with a reason the client can act
            # on, so the round continues for everyone else.
            return fedlearn_pb2.PublishPublicKeyResponse(
                accepted=False, rejection_reason=str(exc),
                cohort_public_keys=session.cohort_keys(),
                cohort_closed=session.is_cohort_closed,
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return fedlearn_pb2.PublishPublicKeyResponse(accepted=False, rejection_reason=str(exc))

        # Close registration once the expected cohort has published -- the all-present fast path,
        # symmetric with the survivor freeze. A client that never joins never trips this, so the
        # round deadline closes it instead; close_cohort() is idempotent so both can fire.
        expected = getattr(self.coordinator, "clients_per_round", 0) or 0
        if expected and len(cohort) >= expected:
            cohort = session.close_cohort()

        return fedlearn_pb2.PublishPublicKeyResponse(
            accepted=True,
            cohort_public_keys=cohort,
            cohort_closed=session.is_cohort_closed,
        )

    def SubmitSecureShares(self, request: fedlearn_pb2.SubmitSecureSharesRequest, context):
        """Phase 2 — accept sealed shares for peers, return those addressed to this caller."""
        if not self._require_secure_aggregation(context):
            return fedlearn_pb2.SubmitSecureSharesResponse(accepted=False)
        partition = self._require_partition(context)
        if partition is None:
            return fedlearn_pb2.SubmitSecureSharesResponse(accepted=False)

        session = self._secure_session(request.round)
        try:
            if request.shares:
                session.relay_shares(
                    sender=partition,
                    shares={s.recipient_partition: s.ciphertext for s in request.shares},
                )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return fedlearn_pb2.SubmitSecureSharesResponse(accepted=False)

        return fedlearn_pb2.SubmitSecureSharesResponse(
            accepted=True, inbound_ciphertexts=session.inbound_for(partition),
        )

    def SubmitAggregatedShare(self, request: fedlearn_pb2.SubmitAggregatedShareRequest, context):
        """Phase 3b — one summed share vector per holder, whatever the dropout count."""
        if not self._require_secure_aggregation(context):
            return fedlearn_pb2.SubmitAggregatedShareResponse(received=False)
        partition = self._require_partition(context)
        if partition is None:
            return fedlearn_pb2.SubmitAggregatedShareResponse(received=False)

        session = self._secure_session(request.round)
        # The x-coordinate this share is filed under comes from the VERIFIED partition, never from
        # the request. A caller-chosen holder_index is a write into another holder's slot: the
        # victim's share is overwritten and the round decodes a well-formed wrong aggregate, with
        # nothing in the log naming the client that did it.
        try:
            holder_index = session.holder_index_for(partition)
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return fedlearn_pb2.SubmitAggregatedShareResponse(received=False)

        if request.holder_index != holder_index:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(
                f"holder_index {request.holder_index} is not partition {partition}'s position in "
                f"the cohort ({holder_index}); the share is refused rather than filed under the "
                f"claimed index"
            )
            return fedlearn_pb2.SubmitAggregatedShareResponse(received=False)

        try:
            remaining = session.submit_summed_share(
                holder_index=holder_index, share=list(request.summed_share),
            )
        except ValueError as exc:
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details(str(exc))
            return fedlearn_pb2.SubmitAggregatedShareResponse(received=False)

        # The threshold-th summed share is what makes the round recoverable -- masked values
        # alone are not enough, because holders cannot sum until the set is frozen. Completion is
        # idempotent on the coordinator, so a race between holders cannot aggregate twice.
        if session.ready():
            try:
                self.coordinator.complete_secure_decomfl_round(session)
            except Exception:
                # A failure here must not be reported to the holder as a rejected share: the share
                # WAS accepted, and retrying it would not help. Surfaced in the server log and via
                # the round staying incomplete.
                logging.exception(
                    "[Server] Secure round %s failed to complete after the threshold share",
                    request.round,
                )

        return fedlearn_pb2.SubmitAggregatedShareResponse(
            received=True, shares_still_needed=remaining,
        )

    def ReportClientMetrics(self, request: fedlearn_pb2.ReportClientMetricsRequest, context):
        """v2 telemetry (§6.4): accept a client's per-round loss/accuracy/compute and record it on the
        coordinator for the dashboard. Best-effort — a telemetry failure never fails the round."""
        try:
            if request.round < 0:
                logging.warning(f"Rejected telemetry with negative round: {request.round}")
                return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=False)

            if self._is_private_run():
                logging.debug("Suppressing unnoised per-client telemetry under DP/SecAgg.")
                return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=False)

            partition = self._verified_partition(context)
            effective_client_id = request.client_id
            if partition is not None:
                p2c = getattr(self.coordinator, "_partition_to_client", None)
                bound_cid = p2c.get(partition) if isinstance(p2c, dict) else None
                if bound_cid is not None:
                    if request.client_id and request.client_id != bound_cid:
                        logging.warning(
                            "Telemetry client_id mismatch: claimed %s, bound partition %s -> %s",
                            request.client_id, partition, bound_cid,
                        )
                        return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=False)
                    if not effective_client_id:
                        effective_client_id = bound_cid
                elif request.client_id:
                    if isinstance(p2c, dict) and hasattr(self.coordinator, "bind_or_check_identity"):
                        if not self.coordinator.bind_or_check_identity(partition, request.client_id):
                            logging.warning(
                                "Telemetry client_id mismatch: claimed %s, verified partition %s",
                                request.client_id, partition,
                            )
                            return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=False)
                    else:
                        expected_cids = {f"client-{partition}", str(partition)}
                        if (request.client_id not in expected_cids
                                and not request.client_id.endswith(f"_client_{partition}")):
                            logging.warning(
                                "Telemetry client_id mismatch: claimed %s, verified partition %s",
                                request.client_id, partition,
                            )
                            return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=False)

            timing_metrics = (
                {str(k): float(v) for k, v in request.timing_metrics.items()}
                if getattr(request, "timing_metrics", None)
                else {}
            )
            self.coordinator.record_client_metrics({
                "client_id": effective_client_id,
                "run_id": request.run_id,
                "round": request.round,
                "loss": request.loss,
                "accuracy": request.accuracy,
                "current_step": request.current_step,
                "total_steps": request.total_steps,
                "client_type": request.client_type,
                "compute_ms": request.compute_ms,
                "timing_metrics": timing_metrics,
            })
            if not self._is_private_run():
                logging.info(
                    f"[Server] Metrics from {request.client_id} round {request.round}: "
                    f"loss={request.loss:.4f} acc={request.accuracy:.4f} ({request.compute_ms}ms)"
                )
            return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=True)
        except Exception:
            if self._is_private_run():
                logging.error("ReportClientMetrics failed", exc_info=True)
            else:
                logging.error(f"ReportClientMetrics failed for client {request.client_id}", exc_info=True)
            return fedlearn_pb2.ReportClientMetricsResponse(acknowledged=False)

    # Helper methods for proto conversion
    def _seeds_to_proto(self, seeds: List[List[int]]) -> fedlearn_pb2.PerturbationSeeds:
        """Convert nested list of seeds to proto format."""
        local_steps = []
        for k_seeds in seeds:
            local_step_seeds = fedlearn_pb2.LocalStepSeeds(seeds=k_seeds)
            local_steps.append(local_step_seeds)
        return fedlearn_pb2.PerturbationSeeds(local_steps=local_steps)

    def _rebuild_history_to_proto(self, history: List[Dict]) -> fedlearn_pb2.RebuildHistory:
        """Convert rebuild history to proto format."""
        rounds = []
        for round_data in history:
            seeds_proto = self._seeds_to_proto(round_data['seeds'])
            gradients_proto = self._gradients_to_proto(round_data['gradients'])

            round_history = fedlearn_pb2.RoundHistory(
                round_number=round_data['round_number'],
                seeds=seeds_proto,
                average_gradients=gradients_proto
            )
            rounds.append(round_history)

        return fedlearn_pb2.RebuildHistory(rounds=rounds)

    def _gradients_to_proto(self, gradients: List[List[float]]) -> fedlearn_pb2.GradientScalars:
        """Convert nested list of gradient scalars to proto format."""
        local_steps = []
        for k_grads in gradients:
            local_step_grads = fedlearn_pb2.LocalStepGradients(scalars=k_grads)
            local_steps.append(local_step_grads)
        return fedlearn_pb2.GradientScalars(local_steps=local_steps)

    def _proto_to_gradients(self, proto: fedlearn_pb2.GradientScalars) -> List[List[float]]:
        """Convert proto gradient scalars to nested list format."""
        gradients = []
        for local_step in proto.local_steps:
            gradients.append(list(local_step.scalars))
        return gradients
