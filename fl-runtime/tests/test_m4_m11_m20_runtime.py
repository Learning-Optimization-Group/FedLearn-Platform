"""Integration and contract tests for M4, M5, M8, M11, M12, M20, SE-11, and worker daemon IPC."""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

import fl_server
from data_loaders import ecg_loader
from device import resolve_device
from fedlearn.estimators.hiso_strategy import HiSoStrategy
from fedlearn.hardware.device_profiler import HardwareProfile
from fedlearn.personalization.ditto import DittoStrategy
from fedlearn.personalization.feddrift import FedDriftStrategy
from fedlearn.personalization.fedrep import FedRepStrategy
from fedlearn.personalization.fedtta import FedCTTAStrategy
from fedlearn.personalization.pfedgraph import PFedGraphStrategy
from fedlearn.server import (
    DeComFL,
    FedAvg,
    FedLoRA,
    FedOpt,
    FedProx,
    RobustAggregator,
)
from fedlearn.server.ad_fedadam import ADFedAdam
from fedlearn.server.composed_strategy import ComposedStrategy
from fedlearn.server.fedbuff import FedBuff
from fedlearn.server.fedlora_advanced import FedSVDStrategy, FlexLoRAStrategy, FLoRAStrategy
from fedlearn.server.fednova import FedNova
from fedlearn.server.scaffold import SCAFFOLD
from worker_daemon import (
    WorkerDaemonClient,
    WorkerDaemonServer,
    deserialize_state_dict,
    serialize_state_dict,
)

RUNTIME_DIR = Path(__file__).resolve().parents[1]
FRAMEWORK_SRC = RUNTIME_DIR.parent / "framework" / "src"

BASE_SERVER_ARGV = [
    "--model-path", "/tmp/model.npz",
    "--project-id", "proj-m4-m20",
    "--model-type", "CNN",
    "--model-name", "cnn",
]


def _parse_server(*extra: str):
    return fl_server.build_arg_parser().parse_args([*BASE_SERVER_ARGV, *extra])


def _sample_parameters() -> "OrderedDict[str, torch.Tensor]":
    return OrderedDict(
        [
            ("layer.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_A.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_B.weight", torch.zeros(2, 2)),
        ]
    )


def _runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(RUNTIME_DIR), str(FRAMEWORK_SRC)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    return env


def _fake_profile(*, has_cuda: bool = False, is_mps: bool = False, is_jetson: bool = False) -> HardwareProfile:
    return HardwareProfile(
        arch="arm64",
        os_name="linux" if has_cuda else "darwin",
        is_gh200=False,
        is_jetson=is_jetson,
        is_mps=is_mps,
        usable_cores=4,
        slurm_job_id=None,
        local_scratch_dir="/tmp",
        avail_ram_mb=4096.0,
        gpu_name="Orin" if is_jetson else ("MockGPU" if has_cuda else None),
        gpu_cc=(8, 7) if has_cuda else None,
        gpu_mem_mb=8192.0 if has_cuda else 0.0,
        cuda_mps_active=False,
        shm_free_mb=1024.0,
        unified_memory=is_jetson or is_mps,
        has_cuda=has_cuda,
    )


# ---------------------------------------------------------------------------
# 1. M4 + M5 + M8 + M12 CLI contract parity & build_eval_card traces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strategy_name, expected_cls",
    [
        ("FedAvg", FedAvg),
        ("FedProx", FedProx),
        ("FedOpt", FedOpt),
        ("ADFedAdam", ADFedAdam),
        ("FedLoRA", FedLoRA),
        ("DeComFL", DeComFL),
        ("Robust", RobustAggregator),
        ("FedBuff", FedBuff),
        ("SCAFFOLD", SCAFFOLD),
        ("FedNova", FedNova),
        ("hiso", HiSoStrategy),
        ("flora", FLoRAStrategy),
        ("flexlora", FlexLoRAStrategy),
        ("fedsvd", FedSVDStrategy),
        ("ditto", DittoStrategy),
        ("fedrep", FedRepStrategy),
        ("pfedgraph", PFedGraphStrategy),
        ("feddrift", FedDriftStrategy),
        ("fedctta", FedCTTAStrategy),
    ],
)
def test_server_cli_parses_all_supported_strategies_and_selects_expected_class(
    strategy_name: str, expected_cls: type
):
    """Every declared --strategy choice parses cleanly and builds its Strategy instance."""
    args = _parse_server("--strategy", strategy_name, "--min-clients", "2")
    strategy = fl_server.select_strategy(args, _sample_parameters(), None)
    assert isinstance(strategy, expected_cls)


def test_server_cli_threads_proximal_mu_server_lr_and_fedbuff_knobs():
    """--proximal-mu, --server-learning-rate, --buffer-size, and --staleness-alpha propagate."""
    prox_args = _parse_server("--strategy", "FedProx", "--proximal-mu", "0.35")
    assert prox_args.proximal_mu == pytest.approx(0.35)
    prox = fl_server.select_strategy(prox_args, _sample_parameters(), None)
    assert prox.mu == pytest.approx(0.35)
    assert float(prox.get_client_config()["proximal_mu"]) == pytest.approx(0.35)

    prox_zero = fl_server.select_strategy(
        _parse_server("--strategy", "FedProx", "--proximal-mu", "0.0"),
        _sample_parameters(),
        None,
    )
    assert prox_zero.mu == 0.0

    for name, attr in (
        ("ADFedAdam", "eta_g"),
        ("FedBuff", "server_learning_rate"),
        ("SCAFFOLD", "server_learning_rate"),
        ("FedNova", "server_learning_rate"),
    ):
        args = _parse_server("--strategy", name, "--server-learning-rate", "0.25")
        assert args.server_learning_rate == pytest.approx(0.25)
        strat = fl_server.select_strategy(args, _sample_parameters(), None)
        assert getattr(strat, attr) == pytest.approx(0.25)

    buff_args = _parse_server(
        "--strategy", "FedBuff", "--min-clients", "2", "--buffer-size", "3", "--staleness-alpha", "0.25"
    )
    buff = fl_server.select_strategy(buff_args, _sample_parameters(), None)
    assert buff.buffer_size == 3
    assert buff.staleness_alpha == pytest.approx(0.25)


@pytest.mark.parametrize(
    "raw_adj, normalized",
    [
        ("add-remove", "add_remove"),
        ("add_remove", "add_remove"),
        ("replace-one", "replace_one"),
        ("replace_one", "replace_one"),
    ],
)
def test_server_cli_parses_all_dp_adjacency_spellings(raw_adj: str, normalized: str):
    args = _parse_server("--dp-adjacency", raw_adj)
    assert args.dp_adjacency == raw_adj
    assert fl_server.dp_adjacency_arg(args) == normalized


def test_server_cli_parses_strict_dp_ledger_and_sampling_opt_in_flags():
    default_args = _parse_server()
    assert default_args.strict_dp_ledger is None
    assert default_args.dp_sampling_rate is None
    assert default_args.dp_allow_sampled_opt_in is False

    enabled_args = _parse_server(
        "--strict-dp-ledger",
        "--dp-sampling-rate", "0.25",
        "--dp-allow-sampled-opt-in",
    )
    assert enabled_args.strict_dp_ledger is True
    assert enabled_args.dp_sampling_rate == pytest.approx(0.25)
    assert enabled_args.dp_allow_sampled_opt_in is True

    disabled_args = _parse_server("--no-strict-dp-ledger")
    assert disabled_args.strict_dp_ledger is False


@pytest.mark.parametrize("bad_rate", ["0.0", "-0.1", "1.2", "nan"])
def test_robust_dp_rejects_invalid_dp_sampling_rate(bad_rate: str):
    args = _parse_server(
        "--strategy", "Robust",
        "--robust-method", "centered_clip",
        "--dp-enabled",
        "--dp-clip-norm", "1.0",
        "--dp-noise-multiplier", "1.0",
        "--dp-adjacency", "add-remove",
        "--dp-sampling-rate", bad_rate,
        "--dp-allow-sampled-opt-in",
    )
    with pytest.raises(ValueError, match="dp-sampling-rate"):
        fl_server.select_strategy(args, _sample_parameters(), None)


@pytest.mark.parametrize(
    "strategy_name",
    [
        "FedProx", "FedOpt", "ADFedAdam", "DeComFL", "FedBuff",
        "SCAFFOLD", "FedNova", "hiso", "flora", "flexlora",
        "ditto", "fedrep", "pfedgraph", "feddrift", "fedctta",
    ],
)
def test_non_dp_strategies_reject_dp_enabled(strategy_name: str):
    args = _parse_server("--strategy", strategy_name, "--dp-enabled")
    with pytest.raises(ValueError, match="central differential privacy"):
        fl_server.select_strategy(args, _sample_parameters(), None)


def test_fedsvd_with_dp_enabled_commits_dp_eval_card_trace():
    args = _parse_server(
        "--strategy", "fedsvd",
        "--min-clients", "4",
        "--num-rounds", "5",
        "--seed", "77",
        "--dp-enabled",
        "--dp-clip-norm", "1.0",
        "--dp-target-epsilon", "6.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "5",
        "--dp-adjacency", "replace-one",
    )
    strat = fl_server.select_strategy(args, _sample_parameters(), None)
    assert isinstance(strat, FedSVDStrategy)
    assert strat.dp_enabled is True
    assert 0 < strat.dp_accounted_epsilon <= 6.0 + 1e-6

    card = json.loads(fl_server.build_eval_card(args, [(5, {"loss": 0.4, "accuracy": 82.0})], strat))
    assert card["dp"]["enabled"] is True
    assert card["dp"]["accounted_epsilon"] == strat.dp_accounted_epsilon
    assert card["dp"]["adjacency"] == "replace_one"
    assert card["dp"]["rounds"] == 5


def test_derivation_flags_in_server_parser_eval_card_and_init_model(tmp_path: Path):
    """--init-from-pretrained, --base-ref-sha256, and --derivation-spec work end-to-end."""
    bare = _parse_server()
    assert bare.init_from_pretrained is False
    assert bare.base_ref_sha256 is None
    assert bare.derivation_spec is None
    bare_card = json.loads(fl_server.build_eval_card(bare, [], None))
    assert "derivation" not in bare_card

    digest = "a" * 64
    spec = '{"method":"lora","rank":8}'
    args = _parse_server(
        "--strategy", "FedLoRA",
        "--min-clients", "2",
        "--num-rounds", "3",
        "--seed", "11",
        "--init-from-pretrained",
        "--base-ref-sha256", digest,
        "--derivation-spec", spec,
        "--dp-enabled",
        "--dp-clip-norm", "0.5",
        "--dp-target-epsilon", "6.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "3",
    )
    strat = fl_server.select_strategy(args, _sample_parameters(), None)
    card = json.loads(fl_server.build_eval_card(args, [(3, {"loss": 0.25, "accuracy": 90.0})], strat))

    assert card["derivation"] == {
        "init_from_pretrained": True,
        "base_ref_sha256": digest,
        "derivation_spec": spec,
    }
    assert card["dp"]["enabled"] is True
    assert card["dp"]["accounted_epsilon"] == strat.dp_accounted_epsilon
    assert card["dp"]["rounds"] == 3

    out_npz = tmp_path / "derived_init.npz"
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNTIME_DIR / "init_model.py"),
            "--model-type", "TINYNET_GOLDEN",
            "--model-name", "tinynet_golden",
            "--optimizer", "SGD",
            "--out", str(out_npz),
            "--init-from-pretrained",
            "--base-ref-sha256", digest,
            "--derivation-spec", spec,
        ],
        cwd=RUNTIME_DIR,
        env=_runtime_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert f"pretrained=True base_ref_sha256={digest} derivation_spec={spec}" in proc.stdout
    assert out_npz.is_file()
    with np.load(out_npz, allow_pickle=False) as loaded:
        assert len(loaded.files) > 0


# ---------------------------------------------------------------------------
# 2. SE-11 Robust + DP fail-closed CLI gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        (),
        ("--dp-sampling-rate", "0.5", "--dp-allow-sampled-opt-in"),
    ],
)
@pytest.mark.parametrize("adj", ["add-remove", "add_remove"])
def test_se11_robust_dp_rejects_trimmed_mean_with_add_remove(adj: str, extra: tuple[str, ...]):
    args = _parse_server(
        "--strategy", "Robust",
        "--robust-method", "trimmed_mean",
        "--min-clients", "4",
        "--num-rounds", "5",
        "--dp-enabled",
        "--dp-clip-norm", "1.0",
        "--dp-target-epsilon", "5.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "5",
        "--dp-adjacency", adj,
        *extra,
    )
    with pytest.raises(ValueError):
        fl_server.select_strategy(args, _sample_parameters(), None)


@pytest.mark.parametrize("method", ["median", "krum", "multi_krum", "bulyan"])
def test_se11_robust_dp_rejects_median_krum_and_unsupported_rules(method: str):
    args = _parse_server(
        "--strategy", "Robust",
        "--robust-method", method,
        "--min-clients", "4",
        "--num-rounds", "5",
        "--dp-enabled",
        "--dp-clip-norm", "1.0",
        "--dp-target-epsilon", "5.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "5",
        "--dp-adjacency", "replace-one",
    )
    with pytest.raises(ValueError, match="trimmed_mean.*centered_clip"):
        fl_server.select_strategy(args, _sample_parameters(), None)


@pytest.mark.parametrize(
    "extra",
    [
        (),
        ("--dp-sampling-rate", "0.5"),
        ("--dp-allow-sampled-opt-in",),
    ],
)
def test_se11_robust_dp_rejects_centered_clip_add_remove_without_both_opt_ins(extra: tuple[str, ...]):
    args = _parse_server(
        "--strategy", "Robust",
        "--robust-method", "centered_clip",
        "--min-clients", "4",
        "--num-rounds", "5",
        "--dp-enabled",
        "--dp-clip-norm", "1.0",
        "--dp-target-epsilon", "5.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "5",
        "--dp-adjacency", "add-remove",
        *extra,
    )
    with pytest.raises(ValueError, match="dp-allow-sampled-opt-in"):
        fl_server.select_strategy(args, _sample_parameters(), None)


def test_se11_robust_dp_valid_combinations_construct_composed_strategy():
    """Valid Robust+DP combinations build ComposedStrategy and preserve ledger/eval-card traces."""
    tm_args = _parse_server(
        "--strategy", "Robust",
        "--robust-method", "trimmed_mean",
        "--robust-trim-ratio", "0.2",
        "--min-clients", "4",
        "--num-rounds", "5",
        "--seed", "9",
        "--dp-enabled",
        "--dp-clip-norm", "0.5",
        "--dp-target-epsilon", "5.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "5",
        "--dp-adjacency", "replace-one",
    )
    tm_strat = fl_server.select_strategy(tm_args, _sample_parameters(), None)
    assert isinstance(tm_strat, ComposedStrategy)
    assert tm_strat.rule == "trimmed_mean"
    assert tm_strat.adjacency == "replace_one"
    assert tm_strat.strict_dp_ledger is True
    assert tm_strat.dp_enabled is True
    assert 0 < tm_strat.dp_accounted_epsilon <= 5.0 + 1e-6

    tm_card = json.loads(fl_server.build_eval_card(tm_args, [(5, {"loss": 0.3, "accuracy": 85.0})], tm_strat))
    assert tm_card["dp"]["accounted_epsilon"] == tm_strat.dp_accounted_epsilon
    assert tm_card["dp"]["adjacency"] == "replace_one"

    no_strict = fl_server.select_strategy(
        _parse_server(
            "--strategy", "Robust",
            "--robust-method", "centered_clip",
            "--centered-clip-tau", "0.75",
            "--min-clients", "4",
            "--num-rounds", "5",
            "--dp-enabled",
            "--dp-clip-norm", "0.5",
            "--dp-target-epsilon", "5.0",
            "--dp-delta", "1e-5",
            "--dp-rounds", "5",
            "--dp-adjacency", "replace-one",
            "--no-strict-dp-ledger",
        ),
        _sample_parameters(),
        None,
    )
    assert isinstance(no_strict, ComposedStrategy)
    assert no_strict.rule == "centered_clip"
    assert no_strict.strict_dp_ledger is False

    sampled_cc = fl_server.select_strategy(
        _parse_server(
            "--strategy", "Robust",
            "--robust-method", "centered_clip",
            "--min-clients", "4",
            "--num-rounds", "5",
            "--dp-enabled",
            "--dp-clip-norm", "0.5",
            "--dp-target-epsilon", "5.0",
            "--dp-delta", "1e-5",
            "--dp-rounds", "5",
            "--dp-adjacency", "add-remove",
            "--dp-sampling-rate", "0.5",
            "--dp-allow-sampled-opt-in",
        ),
        _sample_parameters(),
        None,
    )
    assert isinstance(sampled_cc, ComposedStrategy)
    assert sampled_cc.rule == "centered_clip"
    assert sampled_cc.adjacency == "add_remove"
    assert sampled_cc.dp_q == pytest.approx(0.5)
    assert sampled_cc.fixed_denominator == pytest.approx(4.0)


def test_se11_robust_dp_rejects_gdp_with_subsampling_below_1():
    args = _parse_server(
        "--strategy", "Robust",
        "--robust-method", "centered_clip",
        "--min-clients", "4",
        "--num-rounds", "5",
        "--dp-enabled",
        "--dp-clip-norm", "0.5",
        "--dp-target-epsilon", "5.0",
        "--dp-delta", "1e-5",
        "--dp-rounds", "5",
        "--dp-adjacency", "add-remove",
        "--dp-sampling-rate", "0.5",
        "--dp-allow-sampled-opt-in",
        "--dp-accountant", "gdp",
    )
    with pytest.raises(ValueError, match="gdp requires q=1.0"):
        fl_server.select_strategy(args, _sample_parameters(), None)


# ---------------------------------------------------------------------------
# 3. M11 device.py & ecg_loader.py
# ---------------------------------------------------------------------------


def test_device_routes_small_models_under_16384_params_to_cpu(monkeypatch):
    """Both framework-planned and fallback paths route 0 < trainable_params < 16_384 to CPU."""
    import fedlearn.hardware.accelerator as accel

    monkeypatch.setattr(accel, "detect_hardware", lambda: _fake_profile(has_cuda=True))
    assert resolve_device("auto", trainable_params=1) == "cpu"
    assert resolve_device("auto", trainable_params=25) == "cpu"
    assert resolve_device("auto", trainable_params=16_383) == "cpu"
    assert resolve_device("auto", trainable_params=16_384) == "cuda"
    assert resolve_device("auto", trainable_params=0) == "cuda"
    assert resolve_device("cuda", trainable_params=25) == "cuda"

    monkeypatch.setattr(accel, "detect_hardware", lambda: _fake_profile(has_cuda=False, is_mps=True))
    assert resolve_device("auto", trainable_params=16_383) == "cpu"
    assert resolve_device("auto", trainable_params=16_384) == "mps"

    # Also verify device.py's standalone fallback when fedlearn.hardware is absent.
    import device as device_mod

    monkeypatch.setattr(device_mod, "_import_configure_runtime", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert device_mod.resolve_device("auto", trainable_params=16_383) == "cpu"
    assert device_mod.resolve_device("auto", trainable_params=16_384) == "cuda"


def test_ecg_loader_atomic_npz_cache_roundtrip_without_pickle(tmp_path: Path, monkeypatch):
    """get_or_create_split persists numeric-only .npz atomically and hits cache without pickle."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(123)
    x = rng.normal(size=(80, 140)).astype(np.float32)
    y = np.array([0, 1] * 40, dtype=np.int64)

    split_1 = ecg_loader.get_or_create_split(x, y, num_clients=3, alpha=0.5, data_fraction=1.0, seed=42)
    cache_dir = tmp_path / "data_splits"
    expected_npz = cache_dir / "ecg_clients3_alpha0.5_frac1.0_seed42.npz"
    assert expected_npz.is_file()
    assert list(cache_dir.glob("*.pkl")) == []
    assert list(cache_dir.glob("*.tmp")) == []

    with np.load(expected_npz, allow_pickle=False) as cached:
        assert set(cached.files) == {
            "X_train",
            "X_test",
            "y_train",
            "y_test",
            "client_indices_flat",
            "client_indices_lengths",
        }

    # Ensure second call loads from .npz cache rather than recomputing train_test_split.
    monkeypatch.setattr(
        ecg_loader,
        "train_test_split",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("expected .npz cache hit")),
    )
    split_2 = ecg_loader.get_or_create_split(x, y, num_clients=3, alpha=0.5, data_fraction=1.0, seed=42)

    for arr1, arr2 in zip(split_1[:4], split_2[:4]):
        np.testing.assert_array_equal(arr1, arr2)
    assert split_1[4] == split_2[4]


def test_ecg_loader_jetson_disables_pin_memory(tmp_path: Path, monkeypatch):
    """Jetson unified memory disables pin_memory even when CUDA reports available."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, 140)).astype(np.float32)
    y = np.array([0, 1] * 30, dtype=np.int64)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ecg_loader, "_is_jetson_unified_memory", lambda: True)
    assert ecg_loader._should_pin_memory() is False

    train_loader, test_loader, _ = ecg_loader.get_ecg_loaders(x, y, client_id=0, num_clients=2, num_workers=0)
    srv_loader, _ = ecg_loader.get_test_loader(x, y, num_clients=2, num_workers=0)
    assert train_loader.pin_memory is False
    assert test_loader.pin_memory is False
    assert srv_loader.pin_memory is False

    monkeypatch.setattr(ecg_loader, "_is_jetson_unified_memory", lambda: False)
    assert ecg_loader._should_pin_memory() is True
    train_non_jetson, _, _ = ecg_loader.get_ecg_loaders(x, y, client_id=0, num_clients=2, num_workers=0)
    assert train_non_jetson.pin_memory is True

    monkeypatch.undo()
    import fedlearn.hardware.device_profiler as dp

    monkeypatch.setattr(dp, "is_jetson_host", lambda: True)
    assert ecg_loader._is_jetson_unified_memory() is True


# ---------------------------------------------------------------------------
# 4. M20 lazy-import startup latency
# ---------------------------------------------------------------------------


def test_m20_modules_never_eagerly_import_torch():
    """Importing data, benchmarks, infer, and init_model must not import torch or sklearn."""
    code = (
        "import sys\n"
        "import data, benchmarks, infer, init_model\n"
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'\n"
        "assert 'sklearn' not in sys.modules, 'sklearn was imported eagerly!'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=RUNTIME_DIR,
        env=_runtime_env(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


@pytest.mark.parametrize("script_name", ["benchmarks.py", "infer.py", "init_model.py"])
def test_m20_cli_help_avoids_torch_import_and_starts_fast(script_name: str):
    """--help on lazy-import entrypoints skips torch import and completes promptly."""
    script_path = RUNTIME_DIR / script_name
    probe = (
        "import runpy, sys\n"
        f"sys.argv = [{str(script_path)!r}, '--help']\n"
        "try:\n"
        f"    runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code in (0, None)\n"
        "assert 'torch' not in sys.modules, f'torch imported during --help of {script_name}'\n"
    )
    env = _runtime_env()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=RUNTIME_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    elapsed_s = time.perf_counter() - t0
    assert proc.returncode == 0, f"{script_name} failed: {proc.stderr}"
    assert elapsed_s < 5.0, f"{script_name} --help took {elapsed_s:.2f}s (expected fast lazy startup)"


# ---------------------------------------------------------------------------
# 5. worker_daemon.py safetensors IPC & token authentication
# ---------------------------------------------------------------------------


def test_worker_daemon_safetensors_ipc_roundtrip_and_rejects_pickle():
    """serialize_state_dict uses safetensors across dtypes and rejects pickle/torch.save payloads."""
    original = {
        "weight_f32": torch.randn(3, 4, dtype=torch.float32),
        "weight_f16": torch.randn(2, 2, dtype=torch.float16),
        "counter_i64": torch.tensor([1, 2, 3], dtype=torch.int64),
    }
    b64 = serialize_state_dict(original)
    recovered = deserialize_state_dict(b64)
    assert set(recovered) == set(original)
    for k, tensor in original.items():
        assert recovered[k].dtype == tensor.dtype
        assert torch.equal(recovered[k], tensor)

    import base64

    pickle_b64 = base64.b64encode(pickle.dumps({"malicious": 1})).decode("ascii")
    zip_torch_b64 = base64.b64encode(b"PK\x03\x04dummy-torch-zip").decode("ascii")
    for bad_payload in (pickle_b64, zip_torch_b64):
        with pytest.raises(ValueError, match="safetensors format required"):
            deserialize_state_dict(bad_payload)


def test_worker_daemon_refuses_insecure_bind_configurations():
    with pytest.raises(ValueError, match="non-loopback"):
        WorkerDaemonServer(host="0.0.0.0", port=0, auth_token=None)
    with pytest.raises(ValueError, match="require_auth=True"):
        WorkerDaemonServer(host="127.0.0.1", port=0, auth_token=None, require_auth=True)


def test_worker_daemon_token_authentication_enforced_and_roundtrips():
    """Authenticated daemon rejects missing/wrong tokens with 401 and completes safetensors rounds."""
    import urllib.error
    import urllib.request

    secret = "daemon-secret-token-m4"
    server = WorkerDaemonServer(host="127.0.0.1", port=0, device="cpu", auth_token=secret, require_auth=True)
    port = server.server.server_port
    server.start_background()
    try:
        base_url = f"http://127.0.0.1:{port}"

        unauth_client = WorkerDaemonClient(base_url=base_url, auth_token=None)
        wrong_client = WorkerDaemonClient(base_url=base_url, auth_token="wrong-token")

        assert unauth_client.ping() is False
        assert wrong_client.ping() is False

        for bad_client in (unauth_client, wrong_client):
            with pytest.raises(RuntimeError, match="401"):
                bad_client.get_status()
            with pytest.raises(RuntimeError, match="401"):
                bad_client.init_model("p1", "r1", "CNN", dataset_name="synthetic")
            with pytest.raises(RuntimeError, match="401"):
                bad_client.execute_round("p1", "r1", round_number=1)

        # Verify single-header auth works for both Authorization Bearer and X-Internal-Key.
        for header_name, header_val in (
            ("Authorization", f"Bearer {secret}"),
            ("X-Internal-Key", secret),
        ):
            req = urllib.request.Request(f"{base_url}/health", headers={header_name: header_val}, method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                assert resp.status == 200
                assert json.loads(resp.read().decode("utf-8"))["status"] == "IDLE"

        # Verify raw bad header returns HTTP 401 directly.
        bad_req = urllib.request.Request(
            f"{base_url}/health",
            headers={"Authorization": "Bearer nope"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(bad_req, timeout=5.0)
        assert http_err.value.code == 401

        auth_client = WorkerDaemonClient(base_url=base_url, auth_token=secret)
        assert auth_client.ping() is True
        init_res = auth_client.init_model("p1", "r1", "CNN", dataset_name="synthetic")
        assert init_res["status"] == "INITIALIZED"

        r1 = auth_client.execute_round("p1", "r1", round_number=1, learning_rate=0.01, local_epochs=1)
        assert r1["status"] == "COMPLETED"
        r1_state = deserialize_state_dict(r1["weights_b64"])
        assert len(r1_state) > 0

        r2 = auth_client.execute_round(
            "p1", "r1", round_number=2, weights_b64=serialize_state_dict(r1_state), learning_rate=0.01
        )
        assert r2["status"] == "COMPLETED"
        r2_state = deserialize_state_dict(r2["weights_b64"])
        assert set(r2_state) == set(r1_state)

        reset_res = auth_client.reset_state()
        assert reset_res["status"] == "IDLE"
    finally:
        server.shutdown()
