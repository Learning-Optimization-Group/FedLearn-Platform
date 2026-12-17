"""Persistent multi-host worker daemon for fl-runtime.

Eliminates per-round process startup and PyTorch model reloading overhead by retaining
models and data loaders in memory across rounds. Enforces strict project/run state fencing
to guarantee that cross-project or cross-run state contamination cannot occur.

Preserves full backward compatibility with one-shot execution.
"""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import logging
import os
import platform
import resource
import signal
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import psutil
import torch
import torch.nn as nn
from safetensors.torch import load as safetensors_load, save as safetensors_save
from torch.utils.data import DataLoader, TensorDataset

# Ensure local imports resolve
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
_FRAMEWORK_SRC = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "framework", "src"))
if os.path.isdir(_FRAMEWORK_SRC) and _FRAMEWORK_SRC not in sys.path:
    sys.path.insert(0, _FRAMEWORK_SRC)

import recipes  # noqa: E402

logger = logging.getLogger("worker_daemon")

_AUTH_ENV_KEYS = ("FEDLEARN_DAEMON_TOKEN", "FEDLEARN_WORKER_SECRET", "FEDLEARN_INTERNAL_API_KEY")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _resolve_auth_token(auth_token: Optional[str] = None) -> Optional[str]:
    if auth_token is not None:
        tok = auth_token.strip()
        return tok or None
    for env_key in _AUTH_ENV_KEYS:
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def serialize_state_dict(state_dict: Dict[str, torch.Tensor]) -> str:
    """Serializes a PyTorch state dict into base64-encoded safetensors bytes."""
    cpu_dict = {str(k): v.detach().cpu().contiguous().clone() for k, v in state_dict.items()}
    raw = safetensors_save(cpu_dict)
    return base64.b64encode(raw).decode("ascii")


def deserialize_state_dict(b64_str: str) -> Dict[str, torch.Tensor]:
    """Deserializes base64-encoded safetensors bytes back into a PyTorch state dict."""
    raw = base64.b64decode(b64_str.encode("ascii"))
    if len(raw) >= 2 and (raw[:2] == b"PK" or raw[0] == 0x80):
        raise ValueError("Legacy pickle/torch.save payload rejected; safetensors format required")
    return safetensors_load(raw)


def _maybe_empty_cache(profile: Optional[Any] = None, threshold: float = 0.80) -> bool:
    """Release accelerator cache only under memory pressure via fedlearn.hardware when available."""
    try:
        from fedlearn.hardware.memory_guard import maybe_empty_cache
        return bool(maybe_empty_cache(profile, threshold=threshold))
    except ImportError:
        pass
    try:
        if torch.cuda.is_available():
            total = float(torch.cuda.get_device_properties(0).total_memory)
            if total > 0 and (torch.cuda.memory_reserved(0) / total) >= threshold:
                torch.cuda.empty_cache()
                return True
        elif hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            rec = float(torch.mps.recommended_max_memory()) if hasattr(torch.mps, "recommended_max_memory") else 0.0
            cur = float(torch.mps.current_allocated_memory()) if hasattr(torch.mps, "current_allocated_memory") else 0.0
            if rec > 0 and (cur / rec) >= threshold:
                torch.mps.empty_cache()
                return True
    except Exception:
        pass
    return False


class DaemonState:
    """Encapsulates persistent worker memory and run isolation state."""

    def __init__(self, device: str = "cpu"):
        self.lock = threading.Lock()
        self.device = torch.device(device)
        self.status = "IDLE"  # IDLE, READY, BUSY, ERROR
        self._hardware_profile: Optional[Any] = None
        self._hardware_profile_checked: bool = False

        # Project and Run fencing
        self.active_project_id: Optional[str] = None
        self.active_run_id: Optional[str] = None
        self.model_type: Optional[str] = None
        self.training_arm: Optional[str] = None
        self.dataset_name: Optional[str] = None
        self.partition_id: Optional[int] = None

        # Cached in-memory objects
        self.model: Optional[nn.Module] = None
        self.trainloader: Optional[DataLoader] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None

        # Observability and Telemetry
        self.process_startup_count: int = 1
        self.model_load_count: int = 0
        self.worker_reuse_count: int = 0
        self.failure_count: int = 0
        self.restart_count: int = 0
        self.model_load_ms: float = 0.0
        self.last_round_latency_ms: float = 0.0
        self.cumulative_compute_ms: float = 0.0
        self.completed_rounds: int = 0
        self.last_error: Optional[str] = None

    def get_memory_info(self) -> Dict[str, Any]:
        """Returns current process and GPU memory utilization."""
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = int(rss if platform.system() == "Darwin" else rss * 1024)
        mem = psutil.virtual_memory()

        info: Dict[str, Any] = {
            "process_rss_bytes": rss_bytes,
            "system_available_bytes": mem.available,
            "cuda_allocated_bytes": 0,
            "cuda_reserved_bytes": 0,
        }
        if torch.cuda.is_available() and self.device.type == "cuda":
            info["cuda_allocated_bytes"] = torch.cuda.memory_allocated(self.device)
            info["cuda_reserved_bytes"] = torch.cuda.memory_reserved(self.device)
        return info

    def _get_hardware_profile(self) -> Optional[Any]:
        if not self._hardware_profile_checked:
            self._hardware_profile_checked = True
            try:
                from fedlearn.hardware.device_profiler import detect_hardware
                self._hardware_profile = detect_hardware()
            except Exception:
                self._hardware_profile = None
        return self._hardware_profile

    def prometheus_metrics(self) -> str:
        """Snapshot counters, gauges, and memory stats under self.lock in Prometheus 0.0.4 text format."""
        with self.lock:
            status = self.status
            model_loaded = 1 if self.model is not None else 0
            counters_and_gauges = (
                ("fedlearn_worker_daemon_process_startup_total", "counter", "Total worker daemon process startups.", self.process_startup_count),
                ("fedlearn_worker_daemon_model_loads_total", "counter", "Total model initializations.", self.model_load_count),
                ("fedlearn_worker_daemon_worker_reuses_total", "counter", "Total cached worker model reuses.", self.worker_reuse_count),
                ("fedlearn_worker_daemon_failures_total", "counter", "Total worker daemon request or execution failures.", self.failure_count),
                ("fedlearn_worker_daemon_restarts_total", "counter", "Total worker state resets.", self.restart_count),
                ("fedlearn_worker_daemon_completed_rounds_total", "counter", "Total training rounds completed.", self.completed_rounds),
                ("fedlearn_worker_daemon_cumulative_compute_ms_total", "counter", "Cumulative round compute duration in milliseconds.", self.cumulative_compute_ms),
                ("fedlearn_worker_daemon_model_loaded", "gauge", "Whether a model is currently cached in memory (1 or 0).", model_loaded),
                ("fedlearn_worker_daemon_ready", "gauge", "Whether the worker daemon is READY (1 or 0).", 1 if status == "READY" else 0),
                ("fedlearn_worker_daemon_busy", "gauge", "Whether the worker daemon is BUSY (1 or 0).", 1 if status == "BUSY" else 0),
                ("fedlearn_worker_daemon_error", "gauge", "Whether the worker daemon is in ERROR state (1 or 0).", 1 if status == "ERROR" else 0),
                ("fedlearn_worker_daemon_model_load_ms", "gauge", "Duration of the most recent model initialization in milliseconds.", self.model_load_ms),
                ("fedlearn_worker_daemon_last_round_latency_ms", "gauge", "Duration of the most recent completed round in milliseconds.", self.last_round_latency_ms),
            )
            mem = self.get_memory_info()
        mem_metrics = (
            ("fedlearn_worker_daemon_process_rss_bytes", "gauge", "Process peak RSS in bytes.", mem["process_rss_bytes"]),
            ("fedlearn_worker_daemon_system_available_bytes", "gauge", "System available memory in bytes.", mem["system_available_bytes"]),
            ("fedlearn_worker_daemon_cuda_allocated_bytes", "gauge", "CUDA allocated memory in bytes.", mem["cuda_allocated_bytes"]),
            ("fedlearn_worker_daemon_cuda_reserved_bytes", "gauge", "CUDA reserved memory in bytes.", mem["cuda_reserved_bytes"]),
        )
        lines = []
        for name, kind, help_text, value in (*counters_and_gauges, *mem_metrics):
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {kind}")
            lines.append(f"{name} {value}")
        return "\n".join(lines) + "\n"

    def reset(self):
        """Clears all cached models, datasets, and project/run fences."""
        with self.lock:
            self.restart_count += 1
            self.model = None
            self.trainloader = None
            self.optimizer = None
            self.active_project_id = None
            self.active_run_id = None
            self.model_type = None
            self.training_arm = None
            self.dataset_name = None
            self.partition_id = None
            self.status = "IDLE"
            self.last_error = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

    def init_model(
        self,
        project_id: str,
        run_id: str,
        model_type: str,
        training_arm: str = "FULL",
        dataset_name: str = "cifar10",
        partition_id: int = 0,
        num_clients: int = 2,
        force_reset: bool = False,
    ) -> Dict[str, Any]:
        """Initializes and caches model and data in memory with strict fencing."""
        with self.lock:
            # Check fencing: reject state mixing if already bound to another run
            if self.active_project_id is not None and not force_reset:
                if self.active_project_id != project_id or self.active_run_id != run_id:
                    raise ValueError(
                        f"Project/Run state conflict: worker is currently bound to "
                        f"project '{self.active_project_id}', run '{self.active_run_id}'. "
                        f"Cannot initialize project '{project_id}', run '{run_id}' without force_reset."
                    )
                # If already initialized for the exact same project, run, model, and partition, reuse cached model
                mt_check = model_type.upper()
                if (
                    self.model is not None
                    and self.model_type == mt_check
                    and self.partition_id == partition_id
                    and self.training_arm == training_arm
                    and self.dataset_name == dataset_name
                ):
                    self.worker_reuse_count += 1
                    self.status = "READY"
                    self.last_error = None
                    return {
                        "status": "REUSED",
                        "project_id": self.active_project_id,
                        "run_id": self.active_run_id,
                        "model_type": self.model_type,
                        "model_load_ms": 0.0,
                        "worker_reuse_count": self.worker_reuse_count,
                        "param_count": sum(p.numel() for p in self.model.parameters()),
                    }

            start_t = time.perf_counter()
            self.status = "BUSY"

            mt = model_type.upper()
            recipe = recipes.get_recipe(mt)
            model = recipe.build_model(self.device)
            resolved_arm = recipes.validate_arm(mt, training_arm)
            prefixes = recipes.trainable_prefixes(mt, resolved_arm)
            if prefixes is not None:
                recipes.apply_arm(model, resolved_arm, prefixes)
            self.model_load_count += 1

            # Load or generate partition data
            if dataset_name == "synthetic":
                x = torch.randn(32, 3, 32, 32)
                y = torch.randint(0, 10, (32,))
                ds = TensorDataset(x, y)
                trainloader = DataLoader(ds, batch_size=8)
            else:
                try:
                    trainloader, _ = recipe.load_client_data(
                        partition_id=partition_id,
                        num_clients=num_clients,
                        dataset_path=None,
                    )
                except Exception as e:
                    # If disk dataset not present, build a synthetic contract loader for qualification
                    logger.warning(f"Could not load disk dataset for {mt}: {e}. Creating synthetic loader.")
                    x = torch.randn(16, 3, 32, 32)
                    y = torch.randint(0, 10, (16,))
                    ds = TensorDataset(x, y)
                    trainloader = DataLoader(ds, batch_size=8)

            load_ms = (time.perf_counter() - start_t) * 1000.0

            # Commit to state
            self.model = model
            self.trainloader = trainloader
            self.active_project_id = project_id
            self.active_run_id = run_id
            self.model_type = mt
            self.training_arm = resolved_arm
            self.dataset_name = dataset_name
            self.partition_id = partition_id
            self.model_load_ms = load_ms
            self.status = "READY"

            return {
                "status": "INITIALIZED",
                "project_id": project_id,
                "run_id": run_id,
                "model_type": mt,
                "training_arm": resolved_arm,
                "model_load_ms": load_ms,
                "param_count": sum(p.numel() for p in model.parameters()),
            }

    def execute_round(
        self,
        project_id: str,
        run_id: str,
        round_number: int,
        weights_b64: Optional[str] = None,
        learning_rate: float = 0.01,
        local_epochs: int = 1,
        batch_size: Optional[int] = None,
        proximal_mu: float = 0.0,
    ) -> Dict[str, Any]:
        """Executes one training round using the retained in-memory model."""
        with self.lock:
            if self.model is None or self.trainloader is None:
                raise RuntimeError("Worker daemon has no model initialized. Call /init_model first.")

            # Validate fence
            if self.active_project_id != project_id or self.active_run_id != run_id:
                raise ValueError(
                    f"Fencing violation: active run is '{self.active_run_id}', but round was requested for '{run_id}'."
                )

            self.status = "BUSY"
            try:
                start_t = time.perf_counter()

                # Apply global weights if sent
                if weights_b64:
                    global_state = deserialize_state_dict(weights_b64)
                    self.model.load_state_dict(global_state, strict=False)

                mu = float(proximal_mu or 0.0)
                global_anchor = (
                    [p.detach().clone() for p in self.model.parameters()] if mu > 0.0 else None
                )

                self.model.train()
                arm_prefixes = (
                    recipes.trainable_prefixes(self.model_type, self.training_arm)
                    if self.model_type and self.training_arm
                    else None
                )
                if arm_prefixes is not None:
                    recipes.freeze_untrained_modules(self.model, arm_prefixes)

                trainable_params = [p for p in self.model.parameters() if p.requires_grad]
                optimizer = torch.optim.SGD(trainable_params or list(self.model.parameters()), lr=learning_rate)
                objective = (
                    recipes.arm_objective(self.model_type, self.training_arm)
                    if self.model_type and self.training_arm
                    else "cross_entropy"
                )
                criterion = recipes.build_criterion(objective)

                total_loss = 0.0
                total_samples = 0
                correct = 0

                for _ in range(local_epochs):
                    for batch in self.trainloader:
                        optimizer.zero_grad()
                        if isinstance(batch, dict) and "input_ids" in batch:
                            moved = {k: v.to(self.device) for k, v in batch.items()}
                            outputs = self.model(**moved)
                            loss = outputs.loss
                            logits = outputs.logits
                            target = moved["labels"]
                            batch_sz = target.size(0)
                        else:
                            if isinstance(batch, (list, tuple)):
                                data, target = batch[0], batch[1]
                            elif isinstance(batch, dict):
                                data = batch.get("img") if "img" in batch else batch.get("data")
                                target = batch.get("label") if "label" in batch else batch.get("target")
                            else:
                                continue

                            data = data.to(self.device)
                            target = target.to(self.device)
                            logits = self.model(data)
                            loss = criterion(logits, target)
                            batch_sz = data.size(0)

                        loss.backward()
                        if mu > 0.0 and global_anchor is not None:
                            p_det = []
                            grads = []
                            w0s = []
                            for p, w0 in zip(self.model.parameters(), global_anchor):
                                if p.grad is not None:
                                    p_det.append(p.detach())
                                    grads.append(p.grad)
                                    w0s.append(w0)
                            if grads:
                                diffs = torch._foreach_sub(p_det, w0s)
                                torch._foreach_add_(grads, diffs, alpha=mu)
                        optimizer.step()

                        total_loss += loss.item() * batch_sz
                        total_samples += batch_sz
                        pred = logits.argmax(dim=-1, keepdim=True)
                        correct += pred.eq(target.view_as(pred)).sum().item()

                compute_ms = (time.perf_counter() - start_t) * 1000.0
                self.cumulative_compute_ms += compute_ms
                self.completed_rounds += 1
                self.last_round_latency_ms = compute_ms
                self.status = "READY"

                avg_loss = total_loss / max(total_samples, 1)
                accuracy = correct / max(total_samples, 1)

                from fedlearn.estimators.params import federable_state, trainable_state
                if (self.model_type and self.training_arm
                        and recipes.federates_trainable_subset(self.model_type, self.training_arm)):
                    export_state = trainable_state(self.model)
                else:
                    export_state = federable_state(self.model.state_dict())
                updated_weights_b64 = serialize_state_dict(export_state)

                return {
                    "status": "COMPLETED",
                    "project_id": project_id,
                    "run_id": run_id,
                    "round_number": round_number,
                    "loss": float(avg_loss),
                    "accuracy": float(accuracy),
                    "samples": total_samples,
                    "num_examples": total_samples,
                    "compute_ms": compute_ms,
                    "timings": {"time_forward_backward_s": round(compute_ms / 1000.0, 6)},
                    "cumulative_compute_ms": self.cumulative_compute_ms,
                    "weights_b64": updated_weights_b64,
                    "memory": self.get_memory_info(),
                }
            except Exception as e:
                self.status = "ERROR"
                self.last_error = str(e)
                raise
            finally:
                # Clear gradients to prevent stale tensor retention across rounds
                if self.model is not None:
                    self.model.zero_grad(set_to_none=True)
                # Reclaim accelerator cache only when memory pressure warrants it
                _maybe_empty_cache(self._get_hardware_profile())


class DaemonRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler implementing the persistent worker protocol."""

    daemon_state: DaemonState
    server_instance: ThreadingHTTPServer
    auth_token: Optional[str] = None

    def _is_authorized(self) -> bool:
        expected = self.auth_token
        if not expected:
            return True
        auth_header = (self.headers.get("Authorization") or "").strip()
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        internal = (self.headers.get("X-Internal-Key") or "").strip()
        supplied = bearer or internal
        if supplied and hmac.compare_digest(supplied, expected):
            return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
        return False

    def _send_bytes(self, status_code: int, body: bytes, content_type: str):
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            logger.debug("Client disconnected before response could be sent.")

    def _send_json(self, status_code: int, data: Dict[str, Any]):
        body = json.dumps(data, sort_keys=True).encode("utf-8")
        self._send_bytes(status_code, body, "application/json")

    def _send_text(self, status_code: int, text: str, content_type: str):
        self._send_bytes(status_code, text.encode("utf-8"), content_type)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self):
        if not self._is_authorized():
            return
        path = urlparse(self.path).path
        if path == "/metrics":
            self._send_text(
                HTTPStatus.OK,
                self.daemon_state.prometheus_metrics(),
                "text/plain; version=0.0.4; charset=utf-8",
            )
        elif path in ("/health", "/readiness", "/status"):
            state = self.daemon_state
            resp = {
                "status": state.status,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "device": str(state.device),
                "active_project_id": state.active_project_id,
                "active_run_id": state.active_run_id,
                "model_type": state.model_type,
                "model_loaded": state.model is not None,
                "completed_rounds": state.completed_rounds,
                "cumulative_compute_ms": state.cumulative_compute_ms,
                "process_startup_count": state.process_startup_count,
                "model_load_count": state.model_load_count,
                "worker_reuse_count": state.worker_reuse_count,
                "failure_count": state.failure_count,
                "restart_count": state.restart_count,
                "last_round_latency_ms": state.last_round_latency_ms,
                "memory": state.get_memory_info(),
            }
            self._send_json(HTTPStatus.OK, resp)
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Endpoint {path} not found."})

    def do_POST(self):
        if not self._is_authorized():
            return
        path = urlparse(self.path).path
        try:
            req = self._read_json()
        except Exception as e:
            self.daemon_state.failure_count += 1
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON: {e}"})
            return

        try:
            if path == "/init_model":
                res = self.daemon_state.init_model(
                    project_id=req["project_id"],
                    run_id=req["run_id"],
                    model_type=req["model_type"],
                    training_arm=req.get("training_arm", "FULL"),
                    dataset_name=req.get("dataset_name", "cifar10"),
                    partition_id=req.get("partition_id", 0),
                    num_clients=req.get("num_clients", 2),
                    force_reset=req.get("force_reset", False),
                )
                self._send_json(HTTPStatus.OK, res)

            elif path == "/execute_round":
                res = self.daemon_state.execute_round(
                    project_id=req["project_id"],
                    run_id=req["run_id"],
                    round_number=req["round_number"],
                    weights_b64=req.get("weights_b64"),
                    learning_rate=req.get("learning_rate", 0.01),
                    local_epochs=req.get("local_epochs", 1),
                    batch_size=req.get("batch_size"),
                    proximal_mu=req.get("proximal_mu", 0.0),
                )
                self._send_json(HTTPStatus.OK, res)

            elif path == "/reset_state":
                self.daemon_state.reset()
                self._send_json(HTTPStatus.OK, {"status": "IDLE", "message": "State reset successfully."})

            elif path == "/shutdown":
                self._send_json(HTTPStatus.OK, {"status": "SHUTTING_DOWN"})
                threading.Thread(target=self.server_instance.shutdown).start()

            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Endpoint {path} not found."})

        except ValueError as ve:
            self.daemon_state.failure_count += 1
            self._send_json(HTTPStatus.CONFLICT, {"error": str(ve), "type": "FencingConflict"})
        except Exception as ex:
            self.daemon_state.failure_count += 1
            logger.exception("Error processing request")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(ex), "type": type(ex).__name__})

    def log_message(self, format, *args):
        # Silence default stderr logging during normal operation
        return


class WorkerDaemonServer:
    """Manages the lifecycle of the persistent worker daemon server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8089,
        device: str = "cpu",
        auth_token: Optional[str] = None,
        require_auth: Optional[bool] = None,
    ):
        resolved_token = _resolve_auth_token(auth_token)
        if require_auth and not resolved_token:
            raise ValueError(
                "require_auth=True requires auth_token or FEDLEARN_DAEMON_TOKEN / FEDLEARN_INTERNAL_API_KEY"
            )
        if host not in _LOOPBACK_HOSTS and not resolved_token:
            raise ValueError(
                f"Refusing to bind worker daemon to non-loopback host {host!r} without auth_token or "
                "FEDLEARN_DAEMON_TOKEN / FEDLEARN_INTERNAL_API_KEY"
            )

        self.host = host
        self.port = port
        self.auth_token = resolved_token
        self.state = DaemonState(device=device)

        class Handler(DaemonRequestHandler):
            daemon_state = self.state
            server_instance = None  # set below
            auth_token = resolved_token

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        Handler.server_instance = self.server
        self._thread: Optional[threading.Thread] = None

    def start_background(self):
        """Starts the daemon HTTP server in a background thread."""
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        logger.info(f"Worker daemon listening in background at http://{self.host}:{self.port}")

    def run_forever(self):
        """Runs the server on the calling thread."""
        logger.info(f"Worker daemon running at http://{self.host}:{self.port}")
        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Worker daemon interrupted, shutting down...")
        finally:
            self.server.server_close()

    def shutdown(self):
        """Stops the daemon HTTP server."""
        self.server.shutdown()
        self.server.server_close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)


class WorkerDaemonClient:
    """Client for communicating with the persistent worker daemon."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8089",
        timeout: float = 30.0,
        auth_token: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.auth_token = _resolve_auth_token(auth_token)

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        import urllib.request
        import urllib.error

        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers: Dict[str, str] = {}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
            headers["X-Internal-Key"] = self.auth_token

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8")
            try:
                err_data = json.loads(raw)
                err_msg = err_data.get("error", raw)
            except Exception:
                err_msg = raw
            raise RuntimeError(f"Daemon request failed ({e.code}): {err_msg}") from e

    def ping(self) -> bool:
        """Returns True if the worker daemon is reachable and responding."""
        try:
            res = self._request("GET", "/health")
            return res.get("status") in ("IDLE", "READY", "BUSY")
        except Exception:
            return False

    def get_status(self) -> Dict[str, Any]:
        """Queries daemon readiness, active project/run, and memory stats."""
        return self._request("GET", "/health")

    def init_model(
        self,
        project_id: str,
        run_id: str,
        model_type: str,
        training_arm: str = "FULL",
        dataset_name: str = "cifar10",
        partition_id: int = 0,
        num_clients: int = 2,
        force_reset: bool = False,
    ) -> Dict[str, Any]:
        """Initializes model in persistent daemon memory."""
        payload = {
            "project_id": project_id,
            "run_id": run_id,
            "model_type": model_type,
            "training_arm": training_arm,
            "dataset_name": dataset_name,
            "partition_id": partition_id,
            "num_clients": num_clients,
            "force_reset": force_reset,
        }
        return self._request("POST", "/init_model", payload)

    def execute_round(
        self,
        project_id: str,
        run_id: str,
        round_number: int,
        weights_b64: Optional[str] = None,
        learning_rate: float = 0.01,
        local_epochs: int = 1,
        batch_size: Optional[int] = None,
        proximal_mu: float = 0.0,
    ) -> Dict[str, Any]:
        """Dispatches one training round to the persistent daemon."""
        payload = {
            "project_id": project_id,
            "run_id": run_id,
            "round_number": round_number,
            "weights_b64": weights_b64,
            "learning_rate": learning_rate,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "proximal_mu": proximal_mu,
        }
        return self._request("POST", "/execute_round", payload)

    def reset_state(self) -> Dict[str, Any]:
        """Resets daemon state and clears cached weights/datasets."""
        return self._request("POST", "/reset_state", {})

    def shutdown(self) -> Dict[str, Any]:
        """Gracefully shuts down the persistent worker daemon."""
        return self._request("POST", "/shutdown", {})


def main():
    parser = argparse.ArgumentParser(description="FedLearn Persistent Multi-Host Worker Daemon")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind daemon to")
    parser.add_argument("--port", type=int, default=8089, help="Port to listen on (default: 8089)")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device ('cpu', 'cuda', or 'mps')")
    parser.add_argument("--pid-file", type=str, default=None, help="Optional path to write daemon PID file")
    parser.add_argument("--auth-token", type=str, default=None,
                        help="Shared bearer/internal secret (or set FEDLEARN_DAEMON_TOKEN / FEDLEARN_INTERNAL_API_KEY)")

    args = parser.parse_args()

    server = WorkerDaemonServer(host=args.host, port=args.port, device=args.device, auth_token=args.auth_token)

    def _sigterm_handler(signum, frame):
        raise KeyboardInterrupt("Received SIGTERM signal for graceful shutdown")

    signal.signal(signal.SIGTERM, _sigterm_handler)

    if args.pid_file:
        with open(args.pid_file, "w") as f:
            f.write(f"{os.getpid()}\n")

    try:
        server.run_forever()
    finally:
        if args.pid_file and os.path.exists(args.pid_file):
            try:
                with open(args.pid_file, "r") as f:
                    content = f.read().strip()
                if content == str(os.getpid()):
                    os.remove(args.pid_file)
            except OSError:
                pass


if __name__ == "__main__":
    main()
