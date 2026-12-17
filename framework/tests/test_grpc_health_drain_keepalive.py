"""Tests for D5: gRPC Health servicer, Watch/Check auth, keepalive options, and SIGTERM drain."""
from __future__ import annotations

import base64
from concurrent import futures
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import redirect_stdout

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from fedlearn.communication.health import (
    KEEPALIVE_SERVER_OPTIONS,
    attach_health_servicer,
    mark_not_serving,
)
from fedlearn.fot import fot_server
from fedlearn.fot.backend import DeterministicStubBackend
from fedlearn.fot.distiller import TraceDistiller
from fedlearn.fot.fot_servicer import FotServicer
from fedlearn.security.interceptor import (
    METADATA_KEY,
    PROTECTED_METHODS,
    ConnectionTokenInterceptor,
)

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK_SRC = ROOT / "framework" / "src"
RUNTIME_DIR = ROOT / "fl-runtime"
_GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden_connection_token.json").read_text())

EXPECTED_KEEPALIVE = {
    "grpc.keepalive_time_ms": 45000,
    "grpc.keepalive_timeout_ms": 15000,
    "grpc.keepalive_permit_without_calls": True,
    "grpc.http2.max_pings_without_data": 0,
    "grpc.http2.min_ping_interval_without_data_ms": 20000,
    "grpc.http2.max_ping_strikes": 0,
}


def _fot_servicer() -> FotServicer:
    return FotServicer(TraceDistiller(DeterministicStubBackend(default="{}"), quorum=1))


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(RUNTIME_DIR), str(FRAMEWORK_SRC)]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def test_health_check_serving_to_not_serving_and_watch_unimplemented():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    servicer, pb2 = attach_health_servicer(server, ("fedlearn.test.v1.Service",))
    assert servicer is not None and pb2 is not None
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = health_pb2_grpc.HealthStub(channel)
            assert stub.Check(health_pb2.HealthCheckRequest(service="")).status == health_pb2.HealthCheckResponse.SERVING
            assert (
                stub.Check(health_pb2.HealthCheckRequest(service="fedlearn.test.v1.Service")).status
                == health_pb2.HealthCheckResponse.SERVING
            )
            with pytest.raises(grpc.RpcError) as exc_info:
                list(stub.Watch(health_pb2.HealthCheckRequest(service="")))
            assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
            assert "Health.Watch stream is disabled" in exc_info.value.details()

            mark_not_serving(servicer)
            mark_not_serving(None)

            assert (
                stub.Check(health_pb2.HealthCheckRequest(service="")).status
                == health_pb2.HealthCheckResponse.NOT_SERVING
            )
            assert (
                stub.Check(health_pb2.HealthCheckRequest(service="fedlearn.test.v1.Service")).status
                == health_pb2.HealthCheckResponse.NOT_SERVING
            )
    finally:
        server.stop(grace=0).wait()


def test_health_auth_exempts_check_and_protects_watch_end_to_end():
    assert "Watch" in PROTECTED_METHODS
    assert "Check" not in PROTECTED_METHODS
    assert "Watch" in fot_server.FOT_PROTECTED_METHODS
    assert "Check" not in fot_server.FOT_PROTECTED_METHODS

    itc = ConnectionTokenInterceptor(_GOLDEN["secret_base64"])
    assert itc.deny_reason("Check", []) is None
    denial = itc.deny_reason("Watch", [])
    assert denial is not None and denial[0] == grpc.StatusCode.UNAUTHENTICATED

    fot_itc = fot_server.fot_interceptor_from_env(
        {
            "FEDLEARN_REQUIRE_CLIENT_AUTH": "1",
            "FEDLEARN_FL_TOKEN_SECRET": _GOLDEN["secret_base64"],
        }
    )
    assert fot_itc is not None
    assert fot_itc.deny_reason("Check", []) is None
    assert fot_itc.deny_reason("Watch", [])[0] == grpc.StatusCode.UNAUTHENTICATED

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    authed_server = fot_server.build_server(
        _fot_servicer(),
        f"127.0.0.1:{port}",
        interceptors=[fot_itc],
        use_tls=False,
    )
    authed_server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = health_pb2_grpc.HealthStub(channel)
            resp = stub.Check(health_pb2.HealthCheckRequest(service="fedlearn.fot.v1.FoTService"))
            assert resp.status == health_pb2.HealthCheckResponse.SERVING

            with pytest.raises(grpc.RpcError) as unauth_watch:
                list(stub.Watch(health_pb2.HealthCheckRequest(service="")))
            assert unauth_watch.value.code() == grpc.StatusCode.UNAUTHENTICATED

            with pytest.raises(grpc.RpcError) as auth_watch:
                list(
                    stub.Watch(
                        health_pb2.HealthCheckRequest(service=""),
                        metadata=[(METADATA_KEY, _GOLDEN["token"])],
                    )
                )
            assert auth_watch.value.code() == grpc.StatusCode.UNIMPLEMENTED
    finally:
        authed_server.stop(grace=0).wait()


def test_attach_health_servicer_import_error_fallback(monkeypatch, caplog):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    try:
        monkeypatch.setitem(sys.modules, "grpc_health", None)
        monkeypatch.setitem(sys.modules, "grpc_health.v1", None)
        with caplog.at_level("WARNING"):
            servicer, pb2 = attach_health_servicer(server, ("fedlearn.test.v1.Service",))
        assert (servicer, pb2) == (None, None)
        assert any("grpc_health" in rec.message for rec in caplog.records)
    finally:
        server.stop(grace=0).wait()


@pytest.mark.parametrize(
    "module_name",
    [
        "fedlearn.communication.health",
        "fedlearn.fot.fot_server",
        "fedlearn.security.interceptor",
        "fedlearn.tree.coordinator",
    ],
)
def test_control_plane_and_health_modules_are_torch_free(module_name: str):
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(FRAMEWORK_SRC), existing_pp]) if existing_pp else str(FRAMEWORK_SRC)
    proc = subprocess.run(
        [sys.executable, "-c", f"import sys, {module_name}; assert 'torch' not in sys.modules"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"{module_name} imported torch: {proc.stderr}"


def test_fot_run_rounds_stops_early_on_stop_event():
    stop_event = threading.Event()

    def _trigger_after_first_round(r, _lib, _collected, _elapsed):
        if r == 0:
            stop_event.set()

    buf = io.StringIO()
    with redirect_stdout(buf):
        completed = fot_server.run_rounds(
            _fot_servicer(),
            num_rounds=5,
            round_seconds=0.0,
            on_round_complete=_trigger_after_first_round,
            stop_event=stop_event,
        )
    assert completed is False
    events = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    assert events[-1]["event"] == "run_stopped"
    assert all(e["event"] != "run_complete" for e in events)


def test_fot_server_sigterm_drains_fast_without_run_complete():
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(FRAMEWORK_SRC), existing_pp]) if existing_pp else str(FRAMEWORK_SRC)
    script = (
        "from fedlearn.fot.fot_server import start_fot_server\n"
        "lib = start_fot_server('127.0.0.1:0', num_rounds=5, round_seconds=30.0, backend_name='stub')\n"
        "assert lib is None, f'expected None on SIGTERM, got {lib!r}'\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        started_line = ""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if line:
                started_line += line
                if '"server_started"' in line:
                    break
        assert '"server_started"' in started_line, f"stderr={proc.stderr.read()}"
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=3.0)
        elapsed = time.monotonic() - t0
        rest_out, err = proc.communicate(timeout=2.0)
        assert rc == 0, f"unexpected rc={rc}, stderr={err}"
        assert elapsed < 3.0, f"SIGTERM exit took {elapsed:.2f}s"
        events = [json.loads(l) for l in (started_line + rest_out).splitlines() if l.strip()]
        names = [e["event"] for e in events]
        assert "run_stopped" in names
        assert "run_complete" not in names
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_tree_runtime_sigterm_exits_quickly_without_publishing(tmp_path: Path):
    # Run tree_runtime in a torch-free subprocess (also avoids macOS torch/xgboost libomp collision).
    init_path = tmp_path / "initial.ubj"
    model_path = tmp_path / "final.ubj"
    part_path = model_path.with_suffix(".ubj.part")
    callback_log = tmp_path / "callbacks.log"

    driver = f"""
import base64, hashlib, json, os, sys, uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import tree_runtime
from fedlearn.communication.generated import execution_contract_pb2 as c
from fedlearn.tree.model import initial_model, load_model

class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        Path({str(callback_log)!r}).write_text(self.path + '\\n')
        self.send_response(200)
        self.end_headers()
    def log_message(self, *args):
        return

http_srv = HTTPServer(('127.0.0.1', 0), _Handler)
threading.Thread(target=http_srv.serve_forever, daemon=True).start()

initial = bytes(load_model(initial_model()).save_raw(raw_format='ubj'))
Path({str(init_path)!r}).write_bytes(initial)
Path({str(part_path)!r}).write_bytes(b'stale-part')

contract = c.ExecutionContract(
    contract_version=2, min_client_protocol_version=3,
    run_id=str(uuid.uuid4()), project_id=str(uuid.uuid4()),
    recipe=c.RECIPE_XGBOOST, strategy=c.STRATEGY_XGB_BAGGING,
    num_rounds=2, clients_per_round=2, partitioning=c.PARTITIONING_LOCAL, seed=42,
    round=c.RoundPolicy(timeout_ms=60000, one_accepted_update_per_round=True, max_transient_retries=3, retry_backoff_ms=100),
    security=c.SecurityPolicy(transport=c.TRANSPORT_PLAINTEXT_DEV, client_auth=c.CLIENT_AUTH_DISABLED_DEV, secure_aggregation=c.SECAGG_NONE),
    tree_training=c.TreeTraining(
        xgboost_version='3.4.1', objective='binary:logistic', booster='gbtree',
        feature_names=['f0', 'f1', 'f2', 'f3'], classes=['0', '1'],
        base_score=0.5, learning_rate=0.3, max_depth=3, local_boost_rounds=1, tree_method='hist',
        initial_model_sha256=hashlib.sha256(initial).hexdigest(),
        input_dtype='float32', missing_policy='reject', contribution_codec='xgboost-json-v1',
        data_source=c.DATA_SOURCE_LOCAL_SNAPSHOT,
    ),
)
for k in ('FEDLEARN_REQUIRE_TLS', 'FEDLEARN_GRPC_USE_TLS', 'FEDLEARN_REQUIRE_CLIENT_AUTH', 'FEDLEARN_CONNECTION_TOKEN_SECRET'):
    os.environ.pop(k, None)
os.environ['FEDLEARN_INTERNAL_API_KEY'] = 'test-key'
os.environ['FEDLEARN_INTERNAL_RUN_TOKEN'] = 'test-scoped-token'
os.environ['FEDLEARN_BACKEND_URL'] = f'http://127.0.0.1:{{http_srv.server_port}}'
os.environ['FEDLEARN_TREE_CONTRACT_B64'] = base64.b64encode(contract.SerializeToString()).decode()
sys.argv = [
    'tree_runtime', '--model-type', 'XGBOOST', '--model-name', 'xgboost_binary',
    '--project-id', contract.project_id,
    '--init-model-path', {str(init_path)!r},
    '--model-path', {str(model_path)!r},
    '--port', '0', '--strategy', 'XgbBagging', '--num-rounds', '2', '--min-clients', '2',
]
rc = tree_runtime.server_main()
assert 'torch' not in sys.modules
raise SystemExit(rc)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", driver],
        env=_subproc_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = ""
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            chunk = proc.stdout.readline()
            if chunk:
                line += chunk
                if "XGBoost tree server listening" in chunk:
                    break
        assert "XGBoost tree server listening" in line, f"stderr={proc.stderr.read()}"
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=3.0)
        elapsed = time.monotonic() - t0
        _, err = proc.communicate(timeout=2.0)
        assert rc == 143, f"expected rc=143, got {rc}, stderr={err}"
        assert elapsed < 3.0, f"tree_runtime SIGTERM took {elapsed:.2f}s"
        assert not model_path.exists()
        assert not part_path.exists()
        assert not callback_log.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_keepalive_options_aligned_on_fot_and_tree_servers(tmp_path: Path, monkeypatch):
    assert dict(KEEPALIVE_SERVER_OPTIONS) == EXPECTED_KEEPALIVE

    captured_fot: list[list[tuple[str, object]]] = []
    real_grpc_server = grpc.server

    def _capturing_fot_server(*args, **kwargs):
        captured_fot.append(list(kwargs.get("options") or ()))
        return real_grpc_server(*args, **kwargs)

    monkeypatch.setattr(fot_server.grpc, "server", _capturing_fot_server)
    srv = fot_server.build_server(_fot_servicer(), "127.0.0.1:0", use_tls=False)
    srv.stop(grace=0)
    assert len(captured_fot) == 1
    fot_opts = dict(captured_fot[0])
    for key, expected in EXPECTED_KEEPALIVE.items():
        assert fot_opts[key] == expected

    init_path = tmp_path / "init.ubj"
    model_path = tmp_path / "final.ubj"
    opts_json = tmp_path / "tree_opts.json"
    probe = f"""
import base64, hashlib, json, os, signal, sys, threading, uuid
from pathlib import Path
import grpc
import tree_runtime
from fedlearn.communication.generated import execution_contract_pb2 as c
from fedlearn.tree.model import initial_model, load_model

initial = bytes(load_model(initial_model()).save_raw(raw_format='ubj'))
Path({str(init_path)!r}).write_bytes(initial)
contract = c.ExecutionContract(
    contract_version=2, min_client_protocol_version=3,
    run_id=str(uuid.uuid4()), project_id=str(uuid.uuid4()),
    recipe=c.RECIPE_XGBOOST, strategy=c.STRATEGY_XGB_BAGGING,
    num_rounds=2, clients_per_round=2, partitioning=c.PARTITIONING_LOCAL, seed=42,
    round=c.RoundPolicy(timeout_ms=60000, one_accepted_update_per_round=True, max_transient_retries=3, retry_backoff_ms=100),
    security=c.SecurityPolicy(transport=c.TRANSPORT_PLAINTEXT_DEV, client_auth=c.CLIENT_AUTH_DISABLED_DEV, secure_aggregation=c.SECAGG_NONE),
    tree_training=c.TreeTraining(
        xgboost_version='3.4.1', objective='binary:logistic', booster='gbtree',
        feature_names=['f0', 'f1', 'f2', 'f3'], classes=['0', '1'],
        base_score=0.5, learning_rate=0.3, max_depth=3, local_boost_rounds=1, tree_method='hist',
        initial_model_sha256=hashlib.sha256(initial).hexdigest(),
        input_dtype='float32', missing_policy='reject', contribution_codec='xgboost-json-v1',
        data_source=c.DATA_SOURCE_LOCAL_SNAPSHOT,
    ),
)
real_server = grpc.server
captured = []
def _cap(*args, **kwargs):
    captured.append(list(kwargs.get('options') or ()))
    return real_server(*args, **kwargs)
tree_runtime.grpc.server = _cap
for k in ('FEDLEARN_REQUIRE_TLS', 'FEDLEARN_GRPC_USE_TLS', 'FEDLEARN_REQUIRE_CLIENT_AUTH', 'FEDLEARN_CONNECTION_TOKEN_SECRET'):
    os.environ.pop(k, None)
os.environ['FEDLEARN_INTERNAL_API_KEY'] = 'test-key'
os.environ['FEDLEARN_INTERNAL_RUN_TOKEN'] = 'test-scoped-token'
os.environ['FEDLEARN_BACKEND_URL'] = 'http://127.0.0.1:1'
os.environ['FEDLEARN_TREE_CONTRACT_B64'] = base64.b64encode(contract.SerializeToString()).decode()
sys.argv = [
    'tree_runtime', '--model-type', 'XGBOOST', '--model-name', 'xgboost_binary',
    '--project-id', contract.project_id,
    '--init-model-path', {str(init_path)!r},
    '--model-path', {str(model_path)!r},
    '--port', '0', '--strategy', 'XgbBagging', '--num-rounds', '2', '--min-clients', '2',
]
t = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGTERM))
t.start()
rc = tree_runtime.server_main()
t.cancel()
Path({str(opts_json)!r}).write_text(json.dumps({{'rc': rc, 'options': captured[0]}}))
"""
    res = subprocess.run(
        [sys.executable, "-c", probe],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(opts_json.read_text())
    assert payload["rc"] == 143
    tree_opts = dict(payload["options"])
    for key, expected in EXPECTED_KEEPALIVE.items():
        assert tree_opts[key] == expected


def test_server_py_health_serving_to_not_serving_watch_rejected_and_keepalive_options(monkeypatch):
    from collections import OrderedDict
    import socket
    import torch
    import fedlearn.server.server as server_mod
    from fedlearn.communication.generated import fedlearn_pb2 as pb, fedlearn_pb2_grpc as rpc
    from fedlearn.communication.serializer import parameters_to_proto
    from fedlearn.server.strategy import FedAvg

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    address = f"127.0.0.1:{port}"
    captured_options: list[list[tuple[str, object]]] = []
    observed_not_serving: list[int] = []
    real_grpc_server = grpc.server

    def _wrapped_grpc_server(*args, **kwargs):
        captured_options.append(list(kwargs.get("options") or ()))
        srv = real_grpc_server(*args, **kwargs)
        real_stop = srv.stop

        def _spy_stop(*stop_args, **stop_kwargs):
            with grpc.insecure_channel(address) as ch:
                h_stub = health_pb2_grpc.HealthStub(ch)
                observed_not_serving.append(
                    h_stub.Check(health_pb2.HealthCheckRequest(service=""), timeout=2).status
                )
                observed_not_serving.append(
                    h_stub.Check(
                        health_pb2.HealthCheckRequest(service="fedlearn.v2.FederatedLearningService"),
                        timeout=2,
                    ).status
                )
            return real_stop(*stop_args, **stop_kwargs)

        srv.stop = _spy_stop  # type: ignore[method-assign]
        return srv

    monkeypatch.setattr(server_mod.grpc, "server", _wrapped_grpc_server)
    monkeypatch.setenv("FEDLEARN_GRPC_USE_TLS", "0")
    monkeypatch.setenv("FEDLEARN_REQUIRE_TLS", "0")
    monkeypatch.setenv("FEDLEARN_REQUIRE_CLIENT_AUTH", "0")
    monkeypatch.setenv("FEDLEARN_COMPLETION_DRAIN_SECONDS", "0")
    monkeypatch.delenv("FEDLEARN_RECORD_CLIENT_UPDATES", raising=False)

    client_errors: list[BaseException] = []
    serving_statuses: list[int] = []
    watch_codes: list[grpc.StatusCode] = []

    def _drive_one_round():
        try:
            with grpc.insecure_channel(address) as ch:
                grpc.channel_ready_future(ch).result(timeout=10)
                h_stub = health_pb2_grpc.HealthStub(ch)
                serving_statuses.append(
                    h_stub.Check(health_pb2.HealthCheckRequest(service=""), timeout=2).status
                )
                serving_statuses.append(
                    h_stub.Check(
                        health_pb2.HealthCheckRequest(service="fedlearn.v2.FederatedLearningService"),
                        timeout=2,
                    ).status
                )
                try:
                    list(h_stub.Watch(health_pb2.HealthCheckRequest(service=""), timeout=2))
                except grpc.RpcError as exc:
                    watch_codes.append(exc.code())

                fl_stub = rpc.FederatedLearningServiceStub(ch)
                reg = fl_stub.RegisterClient(pb.RegisterClientRequest(client_id="c0", protocol_version=2), timeout=3)
                assert reg.status == pb.RegisterClientResponse.ACCEPTED
                model = fl_stub.GetGlobalModel(pb.GetGlobalModelRequest(client_id="c0"), timeout=3)
                assert model.current_round == 1
                update = OrderedDict([("w", torch.tensor([1.0, 2.0], dtype=torch.float32))])
                sub = fl_stub.SubmitModelUpdate(
                    pb.SubmitModelUpdateRequest(
                        client_id="c0",
                        trained_on_round=1,
                        parameters=parameters_to_proto(update, 4),
                    ),
                    timeout=3,
                )
                assert sub.received is True
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            client_errors.append(exc)

    driver = threading.Thread(target=_drive_one_round, daemon=True)
    driver.start()
    strategy = FedAvg(
        OrderedDict([("w", torch.zeros(2, dtype=torch.float32))]),
        evaluate_fn=lambda rnd, params: (float(params["w"].square().mean()), {"accuracy": 100.0}),
        min_fit_clients=1,
        clients_per_round=1,
    )
    history, final = server_mod.start_server(address, server_mod.ServerConfig(num_rounds=1), strategy)
    driver.join(timeout=5)

    assert not client_errors, client_errors
    assert len(history) == 1
    assert torch.allclose(final["w"], torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert serving_statuses == [health_pb2.HealthCheckResponse.SERVING, health_pb2.HealthCheckResponse.SERVING]
    assert watch_codes == [grpc.StatusCode.UNIMPLEMENTED]
    assert observed_not_serving == [
        health_pb2.HealthCheckResponse.NOT_SERVING,
        health_pb2.HealthCheckResponse.NOT_SERVING,
    ]
    assert len(captured_options) == 1
    opts = dict(captured_options[0])
    assert "grpc.http2.min_time_between_pings_ms" not in opts
    for key, expected in EXPECTED_KEEPALIVE.items():
        assert opts[key] == expected


def test_server_py_health_import_error_fallback(monkeypatch, capsys):
    from collections import OrderedDict
    import logging
    import torch
    import fedlearn.server.server as server_mod
    from fedlearn.server.strategy import FedAvg

    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    monkeypatch.setitem(sys.modules, "grpc_health", None)
    monkeypatch.setitem(sys.modules, "grpc_health.v1", None)
    monkeypatch.setattr(server_mod.FLCoordinator, "wait_for_round_to_complete", lambda self: None)
    monkeypatch.setenv("FEDLEARN_GRPC_USE_TLS", "0")
    monkeypatch.setenv("FEDLEARN_REQUIRE_TLS", "0")
    monkeypatch.setenv("FEDLEARN_REQUIRE_CLIENT_AUTH", "0")
    monkeypatch.setenv("FEDLEARN_COMPLETION_DRAIN_SECONDS", "0")
    monkeypatch.delenv("FEDLEARN_RECORD_CLIENT_UPDATES", raising=False)

    strategy = FedAvg(OrderedDict([("w", torch.zeros(2, dtype=torch.float32))]), min_fit_clients=1, clients_per_round=1)
    try:
        history, final = server_mod.start_server("127.0.0.1:0", server_mod.ServerConfig(num_rounds=1), strategy)
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)
    assert history == []
    assert "w" in final
    out = capsys.readouterr().out
    assert "grpc_health" in out


def test_server_py_sigterm_during_drain_aborts_publication_and_chains_prior_handler(monkeypatch):
    from collections import OrderedDict
    import logging
    from unittest.mock import MagicMock
    import torch
    import fedlearn.server.server as server_mod
    from fedlearn.server.strategy import FedAvg

    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    monkeypatch.setattr(server_mod.grpc, "server", lambda *a, **k: MagicMock())
    monkeypatch.setattr(server_mod.FLCoordinator, "wait_for_round_to_complete", lambda self: None)
    monkeypatch.setenv("FEDLEARN_GRPC_USE_TLS", "0")
    monkeypatch.setenv("FEDLEARN_REQUIRE_TLS", "0")
    monkeypatch.setenv("FEDLEARN_REQUIRE_CLIENT_AUTH", "0")
    monkeypatch.setenv("FEDLEARN_COMPLETION_DRAIN_SECONDS", "4.0")
    monkeypatch.delenv("FEDLEARN_RECORD_CLIENT_UPDATES", raising=False)

    prior_calls: list[int] = []
    prev_handler = signal.getsignal(signal.SIGTERM)

    def _prior_handler(signum, _frame):
        prior_calls.append(signum)

    signal.signal(signal.SIGTERM, _prior_handler)
    timer = threading.Timer(0.15, lambda: os.kill(os.getpid(), signal.SIGTERM))
    timer.start()
    t0 = time.monotonic()
    try:
        strategy = FedAvg(
            OrderedDict([("w", torch.zeros(2, dtype=torch.float32))]),
            min_fit_clients=1,
            clients_per_round=1,
        )
        history, final = server_mod.start_server(
            "127.0.0.1:0",
            server_mod.ServerConfig(num_rounds=1),
            strategy,
        )
        elapsed = time.monotonic() - t0
        assert signal.getsignal(signal.SIGTERM) is _prior_handler
    finally:
        timer.cancel()
        signal.signal(signal.SIGTERM, prev_handler)
        root.handlers = saved_handlers
        root.setLevel(saved_level)

    assert history == []
    assert final == {}
    assert elapsed < 1.5
    assert prior_calls == [signal.SIGTERM]


def test_server_py_sigterm_subproc_finishes_inflight_checkpoint_durably_under_3s(tmp_path: Path):
    import socket
    from fedlearn.communication.generated import fedlearn_pb2 as pb, fedlearn_pb2_grpc as rpc
    from fedlearn.communication.serializer import parameters_to_proto
    from fedlearn.server.checkpoint import CheckpointIdentity, RoundCheckpointStore
    from collections import OrderedDict
    import torch

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    address = f"127.0.0.1:{port}"
    ckpt_dir = tmp_path / "ckpt"
    result_json = tmp_path / "result.json"
    cfg_digest = hashlib.sha256(b"sigterm-ckpt-cfg").hexdigest()

    driver = f"""
from collections import OrderedDict
import json
from pathlib import Path
import time
import torch
from fedlearn.server.checkpoint import CheckpointIdentity, RoundCheckpointStore
from fedlearn.server.server import ServerConfig, start_server
from fedlearn.server.strategy import FedAvg

real_save = RoundCheckpointStore.save
def delayed_save(self, snapshot):
    print("SAVE_ENTERED", flush=True)
    time.sleep(0.35)
    out = real_save(self, snapshot)
    print("SAVE_DONE", flush=True)
    return out
RoundCheckpointStore.save = delayed_save

strategy = FedAvg(
    OrderedDict([("w", torch.zeros(2, dtype=torch.float32))]),
    evaluate_fn=lambda rnd, params: (float(params["w"].square().mean()), {{"round": rnd}}),
    min_fit_clients=1,
    clients_per_round=1,
)
config = ServerConfig(
    num_rounds=2,
    checkpoint_directory={str(ckpt_dir)!r},
    checkpoint_identity=CheckpointIdentity("sigterm-run", {cfg_digest!r}),
)
history, final = start_server({address!r}, config, strategy)
Path({str(result_json)!r}).write_text(json.dumps({{"history_len": len(history), "final_empty": final == {{}}}}))
"""
    env = _subproc_env()
    env.update(
        FEDLEARN_GRPC_USE_TLS="0",
        FEDLEARN_REQUIRE_TLS="0",
        FEDLEARN_REQUIRE_CLIENT_AUTH="0",
        FEDLEARN_COMPLETION_DRAIN_SECONDS="0",
    )
    env.pop("FEDLEARN_RECORD_CLIENT_UPDATES", None)

    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", driver],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout_lines: list[str] = []
        deadline = time.monotonic() + 10.0
        listening = False
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if line:
                stdout_lines.append(line)
                if "gRPC server started and listening" in line:
                    listening = True
                    break
        assert listening, f"server did not listen; stdout={''.join(stdout_lines)} stderr={proc.stderr.read()}"

        with grpc.insecure_channel(address) as ch:
            grpc.channel_ready_future(ch).result(timeout=10)
            h_stub = health_pb2_grpc.HealthStub(ch)
            assert h_stub.Check(health_pb2.HealthCheckRequest(service=""), timeout=2).status == health_pb2.HealthCheckResponse.SERVING
            fl_stub = rpc.FederatedLearningServiceStub(ch)
            reg = fl_stub.RegisterClient(pb.RegisterClientRequest(client_id="c0", protocol_version=2), timeout=3)
            assert reg.status == pb.RegisterClientResponse.ACCEPTED
            update = OrderedDict([("w", torch.tensor([3.0, 4.0], dtype=torch.float32))])
            sub = fl_stub.SubmitModelUpdate(
                pb.SubmitModelUpdateRequest(
                    client_id="c0",
                    trained_on_round=1,
                    parameters=parameters_to_proto(update, 5),
                ),
                timeout=3,
            )
            assert sub.received is True

        entered = False
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if line:
                stdout_lines.append(line)
                if "SAVE_ENTERED" in line:
                    entered = True
                    break
        assert entered, f"checkpoint save never entered; stdout={''.join(stdout_lines)} stderr={proc.stderr.read()}"

        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=3.0)
        elapsed = time.monotonic() - t0
        rest_out, err = proc.communicate(timeout=2.0)
        all_out = "".join(stdout_lines) + rest_out

        assert rc == 0, f"unexpected rc={rc}, stderr={err}"
        assert elapsed < 3.0, f"SIGTERM teardown took {elapsed:.2f}s"
        assert "SAVE_DONE" in all_out, f"delayed save did not complete; out={all_out}"
        res = json.loads(result_json.read_text())
        assert res["final_empty"] is True
        store = RoundCheckpointStore(ckpt_dir, CheckpointIdentity("sigterm-run", cfg_digest))
        latest = store.load_latest()
        assert latest is not None
        assert latest.completed_round == 1
        assert torch.allclose(latest.parameters["w"], torch.tensor([3.0, 4.0], dtype=torch.float32))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
