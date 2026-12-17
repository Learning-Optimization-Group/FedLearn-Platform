"""Standalone FoT gRPC server + N-round loop.

Serves ``fedlearn.fot.v1.FoTService`` with optional TLS (``FEDLEARN_GRPC_USE_TLS`` +
``FEDLEARN_REQUIRE_TLS``) and ``ConnectionTokenInterceptor`` verification
(``FEDLEARN_REQUIRE_CLIENT_AUTH``), and emits one machine-readable JSON event per stdout
line so the control plane can stream progress. Torch-free.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
import time
from concurrent import futures
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import grpc

from fedlearn.communication.generated import fot_pb2_grpc
from fedlearn.communication.health import (
    KEEPALIVE_SERVER_OPTIONS,
    attach_health_servicer,
    mark_not_serving,
)
from fedlearn.fot.backend import get_backend
from fedlearn.fot.distiller import TraceDistiller
from fedlearn.fot.fot_servicer import FotServicer
from fedlearn.fot.model import InsightLibrary
from fedlearn.fot.text_dp import TextDPMechanism
from fedlearn.security.interceptor import ConnectionTokenInterceptor, interceptor_from_env
from fedlearn.security.tls import (
    SERVER_CERT_ENV,
    SERVER_KEY_ENV,
    check_server_tls_policy,
)

log = logging.getLogger(__name__)

FOT_PROTECTED_METHODS = frozenset({"SubmitReasoningTrace", "GetInsightLibrary", "Watch"})


def emit(event: str, **fields: Any) -> None:
    """Write one JSON event line to stdout (consumed line-by-line by the control plane)."""
    sys.stdout.write(json.dumps({"event": event, **fields}, sort_keys=True) + "\n")
    sys.stdout.flush()


def fot_interceptor_from_env(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[ConnectionTokenInterceptor]:
    """Build ConnectionTokenInterceptor scoped to FoTService RPCs, or None if auth is off."""
    base = interceptor_from_env(env)
    if base is None:
        return None
    return ConnectionTokenInterceptor(
        base._secret,
        audience=base._audience,
        protected_methods=FOT_PROTECTED_METHODS,
        expected_run_id=base._expected_run_id,
    )


def _load_server_tls_credentials(env: Mapping[str, str]) -> grpc.ServerCredentials:
    server_key_path = env.get(SERVER_KEY_ENV)
    server_cert_path = env.get(SERVER_CERT_ENV)
    if not server_key_path or not server_cert_path:
        raise RuntimeError(
            f"TLS enabled for FoT server but {SERVER_KEY_ENV} or {SERVER_CERT_ENV} is unset."
        )
    root_cert_path = env.get("FEDLEARN_GRPC_ROOT_CERT")
    require_client_auth = env.get("FEDLEARN_GRPC_REQUIRE_CLIENT_AUTH", "0") == "1"

    with open(server_key_path, "rb") as fh:
        server_key = fh.read()
    with open(server_cert_path, "rb") as fh:
        server_cert = fh.read()
    root_cert = None
    if root_cert_path:
        with open(root_cert_path, "rb") as fh:
            root_cert = fh.read()

    return grpc.ssl_server_credentials(
        [(server_key, server_cert)],
        root_certificates=root_cert,
        require_client_auth=require_client_auth,
    )


def build_server(
    servicer: FotServicer,
    address: str,
    *,
    max_workers: int = 8,
    interceptors: Optional[Sequence[grpc.ServerInterceptor]] = None,
    use_tls: Optional[bool] = None,
    env: Optional[Mapping[str, str]] = None,
) -> grpc.Server:
    """Create and bind the FoTService gRPC server with optional auth and TLS."""
    effective_env = os.environ if env is None else env
    if interceptors is None:
        auth_interceptor = fot_interceptor_from_env(effective_env)
        server_interceptors = [auth_interceptor] if auth_interceptor is not None else []
    else:
        server_interceptors = list(interceptors)

    options = [
        ("grpc.max_send_message_length", 100 * 1024 * 1024),
        ("grpc.max_receive_message_length", 100 * 1024 * 1024),
        *KEEPALIVE_SERVER_OPTIONS,
    ]
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        interceptors=server_interceptors,
        options=options,
    )
    fot_pb2_grpc.add_FoTServiceServicer_to_server(servicer, server)
    health_servicer, _ = attach_health_servicer(server, ("fedlearn.fot.v1.FoTService",))
    try:
        server._health_servicer = health_servicer
    except AttributeError:
        pass

    tls_enabled = check_server_tls_policy(effective_env) if use_tls is None else bool(use_tls)
    if tls_enabled:
        credentials = _load_server_tls_credentials(effective_env)
        bound_port = server.add_secure_port(address, credentials)
    else:
        bound_port = server.add_insecure_port(address)

    if bound_port == 0:
        raise RuntimeError(f"Could not bind FoT server to {address}. Port may already be in use.")
    return server


RoundCallback = Callable[[int, InsightLibrary, int, float], None]


def _wait_round_window(
    round_seconds: float,
    sleep: Callable[[float], None],
    stop_event: Optional[threading.Event],
) -> bool:
    """Wait for round_seconds, returning True if stop_event fires early."""
    if round_seconds <= 0:
        return bool(stop_event is not None and stop_event.is_set())
    if stop_event is None or sleep is not time.sleep:
        sleep(round_seconds)
        return bool(stop_event is not None and stop_event.is_set())
    deadline = time.monotonic() + round_seconds
    while not stop_event.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        # Slice waits to <=0.25s so main-thread Python signal handlers run promptly even if
        # the OS delivers SIGTERM to a background gRPC thread.
        if stop_event.wait(min(remaining, 0.25)):
            return True
    return True


def run_rounds(
    servicer: FotServicer,
    *,
    num_rounds: int,
    round_seconds: float = 0.0,
    sleep=time.sleep,
    on_round_complete: Optional[RoundCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> bool:
    """Run the N-round distill loop, emitting JSON events. Clients submit traces between rounds."""
    for r in range(num_rounds):
        if stop_event is not None and stop_event.is_set():
            emit(
                "run_stopped",
                round=r,
                version=servicer.library.version,
                num_insights=len(servicer.library),
            )
            return False
        emit("round_started", round=r)
        if _wait_round_window(round_seconds, sleep, stop_event):
            emit(
                "run_stopped",
                round=r,
                version=servicer.library.version,
                num_insights=len(servicer.library),
            )
            return False
        collected = servicer.pending_count()
        emit("traces_collected", round=r, count=collected)
        t0 = time.monotonic()
        lib = servicer.distill_round()
        elapsed_s = time.monotonic() - t0
        emit("insights_extracted", round=r, version=lib.version, num_insights=len(lib))
        if on_round_complete is not None:
            on_round_complete(r, lib, collected, elapsed_s)
    if stop_event is not None and stop_event.is_set():
        emit(
            "run_stopped",
            round=num_rounds,
            version=servicer.library.version,
            num_insights=len(servicer.library),
        )
        return False
    emit(
        "run_complete",
        rounds=num_rounds,
        version=servicer.library.version,
        num_insights=len(servicer.library),
    )
    return True


def start_fot_server(
    address: str,
    *,
    num_rounds: int,
    round_seconds: float = 5.0,
    backend_name: str = "stub",
    backend_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    quorum: Optional[int] = None,
    mode: Optional[str] = None,
    max_insights: int = 37,
    text_dp: Optional[TextDPMechanism] = None,
    on_round_complete: Optional[RoundCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> Optional[InsightLibrary]:
    """Build + serve the FoT server and run the round loop. Used by the spawn entrypoint."""
    backend_kwargs: Dict[str, Any] = {}
    if backend_url:
        backend_kwargs["base_url"] = backend_url
    if model:
        backend_kwargs["model"] = model
    if api_key:
        backend_kwargs["api_key"] = api_key

    backend = get_backend(backend_name, **backend_kwargs)
    distiller = TraceDistiller(
        backend,
        quorum=quorum,
        mode=mode,
        max_insights=max_insights,
        text_dp=text_dp,
    )
    servicer = FotServicer(distiller)
    effective_stop = stop_event if stop_event is not None else threading.Event()
    installed_sigterm = False
    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            effective_stop.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    server = None
    health_servicer = None
    try:
        server = build_server(servicer, address)
        health_servicer = getattr(server, "_health_servicer", None)
        server.start()
        emit(
            "server_started",
            address=address,
            num_rounds=num_rounds,
            backend=backend_name,
            mode=distiller.mode,
        )
        completed = run_rounds(
            servicer,
            num_rounds=num_rounds,
            round_seconds=round_seconds,
            on_round_complete=on_round_complete,
            stop_event=effective_stop,
        )
        if not completed or effective_stop.is_set():
            return None
        return servicer.library
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm if previous_sigterm is not None else signal.SIG_DFL)
        if server is not None:
            mark_not_serving(health_servicer)
            grace = 0.5 if effective_stop.is_set() else 2.0
            stop_ev = server.stop(grace=grace)
            if stop_ev is not None:
                stop_ev.wait(timeout=grace + 0.5)
