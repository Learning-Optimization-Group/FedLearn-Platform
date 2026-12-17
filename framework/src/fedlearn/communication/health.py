"""Shared gRPC health-check servicer and keepalive options (torch-free)."""
from __future__ import annotations

import logging
from typing import Any

import grpc

log = logging.getLogger(__name__)

KEEPALIVE_SERVER_OPTIONS: tuple[tuple[str, Any], ...] = (
    ("grpc.keepalive_time_ms", 45000),
    ("grpc.keepalive_timeout_ms", 15000),
    ("grpc.keepalive_permit_without_calls", True),
    ("grpc.http2.max_pings_without_data", 0),
    ("grpc.http2.min_ping_interval_without_data_ms", 20000),
    ("grpc.http2.max_ping_strikes", 0),
)


def attach_health_servicer(
    server: grpc.Server,
    service_names: tuple[str, ...] = (),
) -> tuple[Any, Any]:
    """Attach standard unary Health.Check servicer while rejecting streaming Health.Watch.

    Imports ``grpc_health.v1`` lazily so minimal/PyInstaller ``--no-deps`` distributions
    continue serving when ``grpcio-health-checking`` is absent.
    """
    try:
        from grpc_health.v1 import health, health_pb2, health_pb2_grpc
    except ImportError as exc:
        log.warning(
            "grpc_health.v1 is unavailable (%s); continuing without gRPC Health service.",
            exc,
        )
        return None, None

    class _NoWatchHealthServicer(health.HealthServicer):
        """Health servicer that disables Watch streams to avoid long-lived watch threads."""

        def Watch(self, request: Any, context: Any, send_response_callback: Any = None) -> Any:
            context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "Health.Watch stream is disabled; use unary Health.Check",
            )

    servicer = _NoWatchHealthServicer(experimental_non_blocking=True)
    health_pb2_grpc.add_HealthServicer_to_server(servicer, server)
    serving = health_pb2.HealthCheckResponse.SERVING
    servicer.set("", serving)
    for name in service_names:
        if name:
            servicer.set(name, serving)
    return servicer, health_pb2


def mark_not_serving(health_servicer: Any) -> None:
    """Mark all registered gRPC health statuses NOT_SERVING for graceful shutdown."""
    if health_servicer is None:
        return
    try:
        health_servicer.enter_graceful_shutdown()
    except Exception as exc:
        log.debug("Ignoring error while transitioning health servicer to NOT_SERVING: %s", exc)
