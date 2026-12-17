"""Tests for runtime lifecycle SIGTERM handling, GPU fallback, Jetson pin_memory, and device ImportError."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from argparse import Namespace
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest
import torch

RUNTIME_DIR = Path(__file__).resolve().parents[1]
FRAMEWORK_SRC = RUNTIME_DIR.parent / "framework" / "src"


def _runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(RUNTIME_DIR), str(FRAMEWORK_SRC)]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def test_fl_fot_server_sigterm_exits_143_without_finished_callback(monkeypatch):
    import socket
    import fl_fot_server

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]

    finished_calls = []
    monkeypatch.setattr(
        fl_fot_server,
        "_report_project_finished",
        lambda *args, **kwargs: finished_calls.append((args, kwargs)),
    )
    monkeypatch.setenv("FEDLEARN_INTERNAL_API_KEY", "test-internal-key")
    monkeypatch.setenv("FEDLEARN_INTERNAL_RUN_TOKEN", "test-run-token")
    monkeypatch.setenv("FEDLEARN_BACKEND_URL", "http://127.0.0.1:1")

    prev_handler = signal.getsignal(signal.SIGTERM)
    timer = threading.Timer(0.25, lambda: os.kill(os.getpid(), signal.SIGTERM))
    timer.start()
    t0 = time.monotonic()
    try:
        rc = fl_fot_server.main(
            [
                "--project-id",
                "proj-fot-sigterm",
                "--port",
                str(free_port),
                "--num-rounds",
                "5",
                "--round-seconds",
                "30.0",
                "--backend",
                "stub",
            ]
        )
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0

    assert rc == 143
    assert elapsed < 3.0
    assert finished_calls == []
    assert signal.getsignal(signal.SIGTERM) is prev_handler


def test_fl_fot_server_normal_completion_reports_finished(monkeypatch):
    import fl_fot_server
    from fedlearn.fot.model import InsightLibrary

    finished_calls = []
    monkeypatch.setattr(
        fl_fot_server,
        "start_fot_server",
        lambda *args, **kwargs: InsightLibrary(),
    )
    monkeypatch.setattr(
        fl_fot_server,
        "_report_project_finished",
        lambda *args, **kwargs: finished_calls.append((args, kwargs)),
    )
    monkeypatch.setenv("FEDLEARN_INTERNAL_API_KEY", "test-internal-key")
    monkeypatch.setenv("FEDLEARN_BACKEND_URL", "http://127.0.0.1:1")

    rc = fl_fot_server.main(
        [
            "--project-id",
            "proj-fot-done",
            "--port",
            "50055",
            "--num-rounds",
            "1",
            "--round-seconds",
            "0",
        ]
    )
    assert rc == 0
    assert len(finished_calls) == 1


def test_fl_fot_server_is_torch_free_and_samples_gpu_utilization_safely(tmp_path: Path, monkeypatch):
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, fl_fot_server; assert 'torch' not in sys.modules"],
        cwd=RUNTIME_DIR,
        env=_runtime_env(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr

    import fl_fot_server

    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setattr(fl_fot_server.glob, "glob", lambda _pat: [])
    assert fl_fot_server._sample_gpu_utilization() == 0.0

    load_file = tmp_path / "load"
    load_file.write_text("425\n")
    monkeypatch.setattr(
        fl_fot_server.glob,
        "glob",
        lambda pat: [str(load_file)] if pat == "/sys/devices/gpu.0/load" else [],
    )
    assert fl_fot_server._sample_gpu_utilization() == 42.5


def test_recipes_jetson_disables_pin_memory_and_describe_is_torch_free(monkeypatch):
    import fedlearn.hardware.device_profiler as dp
    import recipes

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dp, "is_jetson_host", lambda: True)
    kw_jetson = recipes._dataloader_kwargs(device="cuda")
    assert kw_jetson["pin_memory"] is False
    assert kw_jetson["num_workers"] == 0

    monkeypatch.setattr(dp, "is_jetson_host", lambda: False)
    kw_cuda = recipes._dataloader_kwargs(device="cuda")
    assert kw_cuda["pin_memory"] is True

    probe = (
        "import runpy, sys\n"
        f"sys.argv = [{str(RUNTIME_DIR / 'recipes.py')!r}, '--describe']\n"
        f"rc = runpy.run_path({str(RUNTIME_DIR / 'recipes.py')!r}, run_name='__main__')\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=RUNTIME_DIR,
        env=_runtime_env(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"key": "CNN"' in proc.stdout or '"CNN"' in proc.stdout


def test_device_import_error_and_configure_runtime_exception_fallback(monkeypatch):
    import device

    monkeypatch.setitem(sys.modules, "fedlearn.hardware", None)
    assert device._import_configure_runtime() is None

    def _boom(**_kwargs):
        raise RuntimeError("broken profiler")

    monkeypatch.setattr(device, "_import_configure_runtime", lambda: _boom)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert device.resolve_device("auto", trainable_params=100) == "cpu"
    assert device.resolve_device("cuda") == "cpu"


def _tinynet_checkpoint(path: Path) -> bytes:
    import numpy as np
    import recipes

    model = recipes.get_recipe("TINYNET_GOLDEN").build_model("cpu")
    np.savez(path, **{k.replace(".", "__DOT__"): v.numpy() for k, v in model.state_dict().items()})
    return path.read_bytes()


def test_fl_server_sigterm_exits_143_without_saving_or_finished_callback(tmp_path: Path, monkeypatch):
    import fl_server

    checkpoint = tmp_path / "model.npz"
    original = _tinynet_checkpoint(checkpoint)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fl_server.py",
            "--model-path",
            str(checkpoint),
            "--project-id",
            "9b1e6d3a-2c47-4f85-a0d9-3e7c1b5a8f64",
            "--model-type",
            "TINYNET_GOLDEN",
            "--model-name",
            "tinynet_golden",
            "--strategy",
            "FedAvg",
            "--num-rounds",
            "1",
            "--seed",
            "42",
        ],
    )
    monkeypatch.setattr(fl_server, "INTERNAL_API_KEY", "test-key")
    monkeypatch.setattr(fl_server, "INTERNAL_RUN_TOKEN", "test-run-token")
    posts = MagicMock()
    monkeypatch.setattr(fl_server.requests, "post", posts)

    def _sigterm_during_start(**kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return [(1, {"loss": 0.1, "accuracy": 95.0})], kwargs["strategy"].initial_parameters

    monkeypatch.setattr(fl_server.fl.server, "start_server", _sigterm_during_start)
    prev_handler = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exc_info:
        fl_server.main()

    assert exc_info.value.code == 143
    assert signal.getsignal(signal.SIGTERM) is prev_handler
    assert checkpoint.read_bytes() == original
    posts.assert_not_called()

    # Pre-start SIGTERM guard before run_training skips start_server altogether.
    start_calls = []
    monkeypatch.setattr(fl_server.fl.server, "start_server", lambda **kw: start_calls.append(kw))
    monkeypatch.setattr(fl_server, "resolve_run_seed", lambda _args: os.kill(os.getpid(), signal.SIGTERM) or 42)
    with pytest.raises(SystemExit) as pre_exc:
        fl_server.main()
    assert pre_exc.value.code == 143
    assert start_calls == []
    posts.assert_not_called()


def test_fl_server_fedsvd_dp_clip_norm_zero_fails_closed():
    import fl_server

    init_params = OrderedDict(
        [
            ("layer.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_A.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_B.weight", torch.zeros(2, 2)),
        ]
    )
    for extra in (["--dp-clip-norm", "0.0"], []):
        args = fl_server.build_arg_parser().parse_args(
            [
                "--model-path",
                "/tmp/m.npz",
                "--project-id",
                "p1",
                "--model-type",
                "CNN",
                "--model-name",
                "cnn",
                "--strategy",
                "fedsvd",
                "--dp-enabled",
                "--dp-noise-multiplier",
                "1.0",
                *extra,
            ]
        )
        with pytest.raises(ValueError, match="dp-clip-norm"):
            fl_server.select_strategy(args, init_params, None)


def test_fl_server_fedsvd_forwards_clients_per_round_subspace_seed_and_freeze_lora_a():
    import fl_server
    from fedlearn.server.fedlora_advanced import FedSVDStrategy

    init_params = OrderedDict(
        [
            ("base_model.model.layer.lora_A.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_B.weight", torch.zeros(2, 2)),
        ]
    )
    args = fl_server.build_arg_parser().parse_args(
        [
            "--model-path",
            "/tmp/m.npz",
            "--project-id",
            "p1",
            "--model-type",
            "LLM_LORA",
            "--model-name",
            "qwen",
            "--aggregation",
            "FFA_LORA",
            "--strategy",
            "fedsvd",
            "--min-clients",
            "3",
            "--dp-enabled",
            "--dp-clip-norm",
            "1.5",
            "--dp-noise-multiplier",
            "1.0",
            "--subspace-seed",
            "0",
        ]
    )
    strat = fl_server.select_strategy(args, init_params, None)
    assert isinstance(strat, FedSVDStrategy)
    assert strat.clients_per_round == 3
    assert strat._explicit_clients_per_round is True
    assert strat.subspace_seed == 0
    assert strat.freeze_lora_A is True

    args_fedit = fl_server.build_arg_parser().parse_args(
        [
            "--model-path",
            "/tmp/m.npz",
            "--project-id",
            "p1",
            "--model-type",
            "LLM_LORA",
            "--model-name",
            "qwen",
            "--aggregation",
            "FEDIT",
            "--strategy",
            "fedsvd",
        ]
    )
    strat_fedit = fl_server.select_strategy(args_fedit, init_params, None)
    assert strat_fedit.freeze_lora_A is False
    assert strat_fedit.subspace_seed == 42


def test_fl_server_robust_dp_forwards_sample_rate_and_validates_client_selector():
    import fl_server
    from fedlearn.selection import BRFLThompsonSelector, OortSelector
    from fedlearn.server.composed_strategy import ComposedStrategy

    init_params = OrderedDict([("w", torch.zeros(4))])
    base_argv = [
        "--model-path",
        "/tmp/m.npz",
        "--project-id",
        "p1",
        "--model-type",
        "CNN",
        "--model-name",
        "cnn",
        "--strategy",
        "Robust",
        "--robust-method",
        "centered_clip",
        "--min-clients",
        "4",
        "--num-rounds",
        "5",
        "--dp-enabled",
        "--dp-clip-norm",
        "0.5",
        "--dp-target-epsilon",
        "5.0",
        "--dp-delta",
        "1e-5",
        "--dp-rounds",
        "5",
        "--dp-adjacency",
        "add-remove",
        "--dp-sampling-rate",
        "0.5",
        "--dp-allow-sampled-opt-in",
    ]
    args_ok = fl_server.build_arg_parser().parse_args(base_argv)
    strat = fl_server.select_strategy(args_ok, init_params, None)
    assert isinstance(strat, ComposedStrategy)
    assert strat.sample_rate == pytest.approx(0.5)

    args_oort = fl_server.build_arg_parser().parse_args(base_argv)
    args_oort.client_selector = OortSelector()
    with pytest.raises(ValueError, match="OortSelector"):
        fl_server.select_strategy(args_oort, init_params, None)

    args_brfl = fl_server.build_arg_parser().parse_args(base_argv)
    args_brfl.client_selector = BRFLThompsonSelector()
    with pytest.raises(ValueError, match="Subsampled DP"):
        fl_server.select_strategy(args_brfl, init_params, None)


def test_fl_server_eval_card_and_run_training_transcript_and_checkpoint_sha256(tmp_path: Path, monkeypatch):
    import fl_server
    from fedlearn.server.server import ServerConfig, build_coordinator

    args = Namespace(model_type="TINYNET_GOLDEN", strategy="FedAvg", num_rounds=1, seed=7)
    base_card = json.loads(fl_server.build_eval_card(args, [(1, {"loss": 0.2, "accuracy": 80.0})], None))
    assert "transcript_sha256" not in base_card
    assert "checkpoint_sha256" not in base_card

    empty_card = json.loads(
        fl_server.build_eval_card(
            args,
            [(1, {"loss": 0.2, "accuracy": 80.0})],
            None,
            transcript_sha256="",
            checkpoint_sha256="   ",
        )
    )
    assert "transcript_sha256" not in empty_card
    assert "checkpoint_sha256" not in empty_card

    t_hex = "a" * 64
    c_hex = "b" * 64
    with_hashes = json.loads(
        fl_server.build_eval_card(
            args,
            [(1, {"loss": 0.2, "accuracy": 80.0})],
            None,
            transcript_sha256=t_hex,
            checkpoint_sha256=c_hex,
        )
    )
    assert with_hashes["transcript_sha256"] == t_hex
    assert with_hashes["checkpoint_sha256"] == c_hex

    # End-to-end main() extraction from FEDLEARN_RECORD_ROUND_TRANSCRIPT + RoundCheckpointStore
    checkpoint = tmp_path / "model.npz"
    _tinynet_checkpoint(checkpoint)
    ckpt_dir = tmp_path / "private"
    transcript_path = tmp_path / "transcript.jsonl"

    monkeypatch.setenv("FEDLEARN_RUN_ID", "85456344-c974-4aba-9f4f-9ba3683b98fc")
    monkeypatch.setenv("FEDLEARN_RECORD_ROUND_TRANSCRIPT", str(transcript_path))
    monkeypatch.delenv("FEDLEARN_RECORD_CLIENT_UPDATES", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(fl_server, "INTERNAL_API_KEY", "test-key")
    monkeypatch.setattr(fl_server, "INTERNAL_RUN_TOKEN", "test-run-token")
    posts = MagicMock()
    monkeypatch.setattr(fl_server.requests, "post", posts)

    captured_tip: list[str] = []

    def _run_one_round(**kwargs):
        config: ServerConfig = kwargs["config"]
        strategy = kwargs["strategy"]
        coord = build_coordinator(strategy, config)
        assert coord.transcript_recorder is not None
        coord.set_initial_parameters(strategy.initial_parameters)
        upd = OrderedDict((k, v.clone() + 0.1) for k, v in strategy.initial_parameters.items())
        assert coord.submit_client_update("c0", upd, 4, 1)
        coord._aggregation_worker.join(3)
        assert not coord._aggregation_worker.is_alive()
        captured_tip.append(coord.transcript_recorder.latest_transcript_sha256())
        return [(1, {"loss": 0.1, "accuracy": 90.0})], coord.get_global_model_params()

    monkeypatch.setattr(fl_server.fl.server, "start_server", _run_one_round)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fl_server.py",
            "--model-path",
            str(checkpoint),
            "--project-id",
            "9b1e6d3a-2c47-4f85-a0d9-3e7c1b5a8f64",
            "--model-type",
            "TINYNET_GOLDEN",
            "--model-name",
            "tinynet_golden",
            "--strategy",
            "FedAvg",
            "--num-rounds",
            "1",
            "--min-clients",
            "1",
            "--seed",
            "42",
            "--checkpoint-directory",
            str(ckpt_dir),
        ],
    )
    fl_server.main()

    artifact_calls = [c for c in posts.call_args_list if "/artifacts" in c.args[0]]
    assert len(artifact_calls) == 1
    posted_card = json.loads(artifact_calls[0].kwargs["data"]["evalCard"])
    assert posted_card["transcript_sha256"] == captured_tip[0]
    ckpt_files = sorted(ckpt_dir.glob("round-*.ckpt"))
    assert len(ckpt_files) == 1
    expected_ckpt_sha = hashlib.sha256(ckpt_files[0].read_bytes()).hexdigest()
    assert posted_card["checkpoint_sha256"] == expected_ckpt_sha


def test_fl_server_sample_server_gpu_utilization_fallback_and_nvml(tmp_path: Path, monkeypatch):
    import types
    import fl_server

    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setattr(fl_server.glob, "glob", lambda _pat: [])
    res_empty = fl_server._sample_server_gpu_utilization()
    assert isinstance(res_empty, float) and res_empty == 0.0

    load_file = tmp_path / "load"
    load_file.write_text("425\n")
    monkeypatch.setattr(
        fl_server.glob,
        "glob",
        lambda pat: [str(load_file)] if pat == "/sys/devices/gpu.0/load" else [],
    )
    assert fl_server._sample_server_gpu_utilization() == 42.5

    monkeypatch.setattr(fl_server.glob, "glob", lambda _pat: [])
    shutdown_calls: list[bool] = []
    fake_nvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda idx: f"dev-{idx}",
        nvmlDeviceGetUtilizationRates=lambda _h: types.SimpleNamespace(gpu=73),
        nvmlShutdown=lambda: shutdown_calls.append(True),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    assert fl_server._sample_server_gpu_utilization() == 73.0
    assert shutdown_calls == [True]


def test_fl_server_eval_gates_cache_clear_via_maybe_empty_cache(tmp_path: Path, monkeypatch):
    import importlib
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    import fl_server

    mg = importlib.import_module("fedlearn.hardware.memory_guard")
    net = nn.Linear(4, 2)
    checkpoint = tmp_path / "cnn_init.npz"
    import numpy as np

    np.savez(checkpoint, **{k.replace(".", "__DOT__"): v.detach().numpy() for k, v in net.state_dict().items()})

    monkeypatch.setattr(fl_server, "get_model", lambda *_a, **_kw: net)
    loader = DataLoader(TensorDataset(torch.ones(2, 4), torch.tensor([0, 1])), batch_size=2)
    monkeypatch.setattr(fl_server, "load_evaluation_data", lambda *_a, **_kw: loader)
    monkeypatch.setattr(fl_server, "INTERNAL_API_KEY", "")

    maybe_calls: list[bool] = []
    direct_empty_calls: list[str] = []
    monkeypatch.setattr(mg, "maybe_empty_cache", lambda *a, **kw: maybe_calls.append(True) or False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: direct_empty_calls.append("cuda"))

    def _run_eval(**kwargs):
        strat = kwargs["strategy"]
        loss, metrics = strat.evaluate(1, strat.initial_parameters)
        return [(1, {"loss": loss, **metrics})], strat.initial_parameters

    monkeypatch.setattr(fl_server.fl.server, "start_server", _run_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fl_server.py",
            "--model-path",
            str(checkpoint),
            "--project-id",
            "p-eval-cache",
            "--model-type",
            "CNN",
            "--model-name",
            "cnn",
            "--device",
            "cpu",
            "--num-rounds",
            "1",
            "--seed",
            "42",
        ],
    )
    fl_server.main()

    assert len(maybe_calls) == 2  # pre-eval and post-eval in server_side_evaluate
    assert direct_empty_calls == []
