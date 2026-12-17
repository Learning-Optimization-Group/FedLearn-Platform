#!/usr/bin/env python3
"""Spawn entrypoint for the standalone FoT (Federation over Text) server.

The Spring control plane spawns this via run_fot_server.sh, streaming stdout JSON event lines
to the dashboard and receiving per-round / completion callbacks over /api/internal/results/**.
FoT is a separate, local-LLM-only, torch-free text-federation mode orthogonal to DeComFL/FedAvg.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import logging
import os
import signal
import sys
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, Mapping, Optional

# Make sibling runtime helpers (and, if not installed, the framework) importable when spawned
# from the backend working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _ensure_framework_on_path() -> None:
    if importlib.util.find_spec("fedlearn") is not None:
        return
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        candidate = os.path.join(cur, "framework", "src")
        if os.path.isdir(os.path.join(candidate, "fedlearn")):
            sys.path.insert(0, candidate)
            return
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent


_ensure_framework_on_path()

from fedlearn.fot.fot_server import start_fot_server  # noqa: E402
from fedlearn.fot.model import InsightLibrary  # noqa: E402
from fedlearn.fot.text_dp import TextDPConfig, TextDPMechanism  # noqa: E402
from server_binding import grpc_bind_host  # noqa: E402

log = logging.getLogger("fl_fot_server")


def resolve_backend_url(env: Optional[Mapping[str, str]] = None) -> str:
    """Resolve the Spring backend base URL, matching fl_server.py conventions."""
    effective = os.environ if env is None else env
    explicit = (
        effective.get("FEDLEARN_BACKEND_URL")
        or effective.get("BACKEND_URL")
        or ""
    ).strip()
    if explicit:
        return explicit.rstrip("/")
    host = (
        effective.get("SERVER_HOST")
        or effective.get("AWS_HOST")
        or "localhost"
    ).strip()
    return f"http://{host}:8081"


def build_internal_headers(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Build headers for /api/internal/** callbacks; raises if no shared secret is set."""
    effective = os.environ if env is None else env
    api_key = (
        effective.get("FEDLEARN_INTERNAL_API_KEY")
        or effective.get("APP_INTERNAL_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise RuntimeError(
            "FEDLEARN_INTERNAL_API_KEY (or APP_INTERNAL_API_KEY) is not set; refusing to call "
            "backend /api/internal/** without a shared secret."
        )
    headers: Dict[str, str] = {
        "X-Internal-Key": api_key,
        "Content-Type": "application/json",
    }
    run_token = (effective.get("FEDLEARN_INTERNAL_RUN_TOKEN") or "").strip()
    if run_token:
        headers["X-Internal-Run-Token"] = run_token
    return headers


def _post_internal_json(
    url: str,
    headers: Dict[str, str],
    payload: Optional[Dict[str, Any]] = None,
    *,
    timeout: float = 30.0,
) -> int:
    data = b"" if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def _sample_gpu_utilization() -> float:
    """Sample GPU utilization percentage safely without importing torch."""
    for pattern in (
        "/sys/devices/gpu.0/load",
        "/sys/devices/*/load",
        "/sys/devices/platform/*/load",
        "/sys/devices/platform/*/*/load",
    ):
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    raw = fh.read().strip()
                if raw.isdigit():
                    return round(float(raw) / 10.0, 2)
            except OSError:
                continue
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return float(rates.gpu)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return 0.0


def _report_round_result(
    backend_url: str,
    project_id: str,
    headers: Dict[str, str],
    round_index: int,
    elapsed_s: float,
    library: InsightLibrary,
    collected_count: int,
) -> None:
    results_url = f"{backend_url}/api/internal/results/{project_id}"
    payload = {
        "serverRound": round_index + 1,
        "loss": 0.0,
        "accuracy": None,
        "gpuUtilization": _sample_gpu_utilization(),
        "timeAggregationS": round(float(elapsed_s), 6),
    }
    try:
        status = _post_internal_json(results_url, headers, payload, timeout=30.0)
        log.info(
            "Reported FoT round %d (status=%d, version=%d, insights=%d, traces=%d)",
            round_index + 1,
            status,
            library.version,
            len(library),
            collected_count,
        )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        log.error(
            "Failed to report FoT round %d to %s (HTTP %d): %s",
            round_index + 1,
            results_url,
            exc.code,
            body[:400],
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log.error(
            "Failed to report FoT round %d to %s: %s",
            round_index + 1,
            results_url,
            exc,
        )


def _report_project_finished(
    backend_url: str,
    project_id: str,
    headers: Dict[str, str],
) -> None:
    finished_url = f"{backend_url}/api/internal/results/{project_id}/finished"
    try:
        status = _post_internal_json(finished_url, headers, None, timeout=30.0)
        log.info("Marked FoT project %s as finished (status=%d)", project_id, status)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        log.error(
            "Failed to mark FoT project %s finished at %s (HTTP %d): %s",
            project_id,
            finished_url,
            exc.code,
            body[:400],
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log.error(
            "Failed to mark FoT project %s finished at %s: %s",
            project_id,
            finished_url,
            exc,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FoT (Federation over Text) text-federation server")
    parser.add_argument("--project-id", default="", help="Project UUID for backend /api/internal callbacks")
    parser.add_argument("--port", type=int, required=True, help="gRPC listen port")
    parser.add_argument("--num-rounds", type=int, default=5, help="Number of FoT distillation rounds")
    parser.add_argument("--round-seconds", type=float, default=5.0, help="Seconds to collect traces per round")
    parser.add_argument(
        "--quorum",
        type=int,
        default=None,
        help="Distinct client quorum required to promote insights (defaults to 2 in consensus mode, 1 in cross-domain mode)",
    )
    parser.add_argument(
        "--mode",
        choices=("consensus", "cross-domain"),
        default=None,
        help="Distillation mode ('consensus' or 'cross-domain')",
    )
    parser.add_argument(
        "--dp-epsilon",
        type=float,
        default=None,
        help="Per-round differential-privacy epsilon for Exponential Mechanism insight selection",
    )
    parser.add_argument(
        "--dp-total-epsilon",
        type=float,
        default=None,
        help="Cumulative differential-privacy epsilon budget across the run",
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "ollama", "vllm", "local-http"),
        default="stub",
        help="AgentBackend implementation ('stub', 'ollama', 'vllm', or 'local-http')",
    )
    parser.add_argument(
        "--backend-url",
        default=None,
        help="Base URL for local OpenAI-compatible LLM runtime (overrides FEDLEARN_FOT_BACKEND_URL)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier for local LLM backend (overrides FEDLEARN_FOT_MODEL)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional bearer API key for local OpenAI-compatible endpoint",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.num_rounds < 1:
        parser.error("--num-rounds must be >= 1")
    if args.round_seconds < 0:
        parser.error("--round-seconds must be >= 0")
    if args.quorum is not None and args.quorum < 1:
        parser.error("--quorum must be >= 1")

    text_dp: Optional[TextDPMechanism] = None
    if args.dp_epsilon is not None or args.dp_total_epsilon is not None:
        eps_per_round = (
            args.dp_epsilon
            if args.dp_epsilon is not None
            else args.dp_total_epsilon / float(args.num_rounds)
        )
        total_eps = (
            args.dp_total_epsilon
            if args.dp_total_epsilon is not None
            else args.dp_epsilon * float(args.num_rounds)
        )
        try:
            dp_cfg = TextDPConfig(
                total_epsilon=total_eps,
                epsilon_per_round=eps_per_round,
            )
        except ValueError as exc:
            parser.error(str(exc))
        text_dp = TextDPMechanism(dp_cfg)

    bind_host = grpc_bind_host(os.environ.get("FEDLEARN_GRPC_BIND_ADDRESS"))
    listen_address = f"{bind_host}:{args.port}"

    project_id = (args.project_id or "").strip()
    backend_url = resolve_backend_url()
    callback_headers: Optional[Dict[str, str]] = None
    if project_id:
        try:
            callback_headers = build_internal_headers()
            log.info("FoT backend callbacks targeting %s for project %s", backend_url, project_id)
        except RuntimeError as exc:
            log.error("Backend callbacks disabled for project %s: %s", project_id, exc)

    def _on_round(round_idx: int, lib: InsightLibrary, collected_count: int, elapsed_s: float) -> None:
        if project_id and callback_headers is not None:
            _report_round_result(
                backend_url,
                project_id,
                callback_headers,
                round_idx,
                elapsed_s,
                lib,
                collected_count,
            )

    stop_event = threading.Event()
    installed_sigterm = False
    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    library: Optional[InsightLibrary] = None
    try:
        try:
            library = start_fot_server(
                listen_address,
                num_rounds=args.num_rounds,
                round_seconds=args.round_seconds,
                backend_name=args.backend,
                backend_url=args.backend_url,
                model=args.model,
                api_key=args.api_key,
                quorum=args.quorum,
                mode=args.mode,
                text_dp=text_dp,
                on_round_complete=_on_round if (project_id and callback_headers is not None) else None,
                stop_event=stop_event,
            )
        except ValueError as exc:
            parser.error(str(exc))
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm if previous_sigterm is not None else signal.SIG_DFL)

    if library is not None and not stop_event.is_set():
        if project_id and callback_headers is not None:
            _report_project_finished(backend_url, project_id, callback_headers)
        return 0
    return 143


if __name__ == "__main__":
    raise SystemExit(main())
