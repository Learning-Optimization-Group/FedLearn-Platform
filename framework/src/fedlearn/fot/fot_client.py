"""gRPC client for the standalone Federation over Text (FoTService) service.

Supports optional TLS (``FEDLEARN_GRPC_USE_TLS=1`` + root/client cert/key env vars or
explicit paths) and ``x-connection-token`` metadata authentication via
``fedlearn.security.client_interceptor``. Torch-free.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, TypeVar

import grpc

from fedlearn.communication.generated import fot_pb2, fot_pb2_grpc
from fedlearn.fot.model import InsightLibrary, ReasoningTrace
from fedlearn.security.client_interceptor import maybe_wrap_channel
from fedlearn.security.tls import USE_TLS_ENV

log = logging.getLogger(__name__)

_RETRYABLE_CODES = frozenset({
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
    grpc.StatusCode.ABORTED,
})

_DEFAULT_GRPC_OPTIONS: Tuple[Tuple[str, int], ...] = (
    ("grpc.max_send_message_length", 100 * 1024 * 1024),
    ("grpc.max_receive_message_length", 100 * 1024 * 1024),
    ("grpc.keepalive_time_ms", 60000),
    ("grpc.keepalive_timeout_ms", 20000),
    ("grpc.keepalive_permit_without_calls", 1),
)

T = TypeVar("T")


class FotClientError(RuntimeError):
    """Raised when an FoT gRPC call or payload fails."""

    def __init__(
        self,
        message: str,
        *,
        code: Optional[grpc.StatusCode] = None,
        details: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details
        if cause is not None:
            self.__cause__ = cause


@dataclass(frozen=True)
class SubmitTraceResult:
    """Typed result of ``FoTService.SubmitReasoningTrace``."""

    accepted: bool
    reason: str = ""


@dataclass(frozen=True)
class LibraryFetchResult:
    """Typed result of ``FoTService.GetInsightLibrary``."""

    unchanged: bool
    version: int
    library: Optional[InsightLibrary] = None


def _read_optional_bytes(path: Optional[str]) -> Optional[bytes]:
    if not path:
        return None
    with open(path, "rb") as fh:
        return fh.read()


def build_fot_channel(
    server_address: str,
    *,
    use_tls: Optional[bool] = None,
    root_cert_path: Optional[str] = None,
    client_cert_path: Optional[str] = None,
    client_key_path: Optional[str] = None,
    ssl_target_name_override: Optional[str] = None,
    grpc_options: Optional[Tuple[Tuple[str, object], ...]] = None,
) -> grpc.Channel:
    """Create a raw gRPC channel for FoTService matching framework TLS conventions."""
    tls_enabled = (
        (os.environ.get(USE_TLS_ENV, "0") == "1")
        if use_tls is None
        else bool(use_tls)
    )
    options = list(grpc_options if grpc_options is not None else _DEFAULT_GRPC_OPTIONS)
    if ssl_target_name_override:
        options.append(("grpc.ssl_target_name_override", ssl_target_name_override))

    if not tls_enabled:
        return grpc.insecure_channel(server_address, options=options)

    ca_path = root_cert_path if root_cert_path is not None else os.environ.get("FEDLEARN_GRPC_ROOT_CERT")
    cert_path = (
        client_cert_path
        if client_cert_path is not None
        else os.environ.get("FEDLEARN_GRPC_CLIENT_CERT")
    )
    key_path = (
        client_key_path
        if client_key_path is not None
        else os.environ.get("FEDLEARN_GRPC_CLIENT_KEY")
    )
    if bool(cert_path) != bool(key_path):
        raise ValueError(
            "Both client_cert_path and client_key_path must be set together for mTLS"
        )

    credentials = grpc.ssl_channel_credentials(
        root_certificates=_read_optional_bytes(ca_path),
        private_key=_read_optional_bytes(key_path),
        certificate_chain=_read_optional_bytes(cert_path),
    )
    return grpc.secure_channel(server_address, credentials, options=options)


class FotGrpcClient:
    """Client wrapper around ``fedlearn.fot.v1.FoTServiceStub``."""

    def __init__(
        self,
        client_id: str,
        server_address: str,
        *,
        connection_token: Optional[str] = None,
        use_tls: Optional[bool] = None,
        root_cert_path: Optional[str] = None,
        client_cert_path: Optional[str] = None,
        client_key_path: Optional[str] = None,
        ssl_target_name_override: Optional[str] = None,
        timeout: float = 30.0,
        max_attempts: int = 3,
        base_delay: float = 0.25,
        max_delay: float = 4.0,
        channel: Optional[grpc.Channel] = None,
    ) -> None:
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id must be a non-empty string")
        self.client_id = client_id.strip()
        self.server_address = server_address
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self.base_delay = float(base_delay)
        self.max_delay = float(max_delay)

        if channel is not None:
            self._owns_channel = False
            self._raw_channel = channel
        else:
            self._owns_channel = True
            self._raw_channel = build_fot_channel(
                server_address,
                use_tls=use_tls,
                root_cert_path=root_cert_path,
                client_cert_path=client_cert_path,
                client_key_path=client_key_path,
                ssl_target_name_override=ssl_target_name_override,
            )

        self.channel = maybe_wrap_channel(self._raw_channel, token=connection_token)
        self.stub = fot_pb2_grpc.FoTServiceStub(self.channel)

    def _call_with_retry(self, fn: Callable[[], T], *, op_name: str) -> T:
        attempt = 0
        while True:
            try:
                return fn()
            except grpc.RpcError as exc:
                code = exc.code() if hasattr(exc, "code") else None
                details = exc.details() if hasattr(exc, "details") else str(exc)
                attempt += 1
                if code not in _RETRYABLE_CODES or attempt >= self.max_attempts:
                    raise FotClientError(
                        f"{op_name} RPC failed ({code}): {details}",
                        code=code,
                        details=details,
                        cause=exc,
                    ) from exc
                delay = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                log.warning(
                    "%s transient gRPC failure (code=%s, attempt=%d/%d); retrying in %.2fs",
                    op_name,
                    code,
                    attempt,
                    self.max_attempts,
                    delay,
                )
                time.sleep(delay)

    def submit_reasoning_trace(
        self,
        trace: ReasoningTrace,
        *,
        round_index: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> SubmitTraceResult:
        """Upload one abstracted ReasoningTrace to the FoT server."""
        effective_timeout = self.timeout if timeout is None else float(timeout)
        effective_round = trace.round if round_index is None else int(round_index)
        request = fot_pb2.SubmitReasoningTraceRequest(
            client_id=self.client_id,
            round=effective_round,
            trace_json=trace.to_json(),
        )
        response = self._call_with_retry(
            lambda: self.stub.SubmitReasoningTrace(request, timeout=effective_timeout),
            op_name="SubmitReasoningTrace",
        )
        return SubmitTraceResult(accepted=bool(response.accepted), reason=str(response.reason))

    def fetch_insight_library(
        self,
        *,
        known_version: int = 0,
        timeout: Optional[float] = None,
    ) -> LibraryFetchResult:
        """Fetch the server's InsightLibrary with ``unchanged`` short-circuit support."""
        effective_timeout = self.timeout if timeout is None else float(timeout)
        request = fot_pb2.GetInsightLibraryRequest(
            client_id=self.client_id,
            known_version=int(known_version),
        )
        response = self._call_with_retry(
            lambda: self.stub.GetInsightLibrary(request, timeout=effective_timeout),
            op_name="GetInsightLibrary",
        )
        if response.unchanged:
            return LibraryFetchResult(
                unchanged=True,
                version=int(response.version),
                library=None,
            )
        if not response.library_json:
            raise FotClientError(
                "GetInsightLibrary returned unchanged=False with empty library_json"
            )
        try:
            library = InsightLibrary.from_json(response.library_json)
        except (ValueError, KeyError, TypeError) as exc:
            raise FotClientError(
                f"Failed to parse InsightLibrary JSON from server: {exc}",
                cause=exc,
            ) from exc
        return LibraryFetchResult(
            unchanged=False,
            version=int(response.version),
            library=library,
        )

    def get_insight_library(
        self,
        *,
        known_version: int = 0,
        current: Optional[InsightLibrary] = None,
        timeout: Optional[float] = None,
    ) -> Optional[InsightLibrary]:
        """Return an updated InsightLibrary or ``current`` if the server reports unchanged."""
        result = self.fetch_insight_library(known_version=known_version, timeout=timeout)
        if result.unchanged:
            return current
        return result.library

    def close(self) -> None:
        if self._owns_channel:
            self._raw_channel.close()

    def __enter__(self) -> "FotGrpcClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
