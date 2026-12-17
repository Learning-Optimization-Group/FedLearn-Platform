if __name__ == "__main__":
    from workload_dispatch import dispatch_tree_cli
    dispatch_tree_cli("server")

import sys
import io
import os

# Force UTF-8 encoding for stdout/stderr
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Import the benchmark suite (and therefore scikit-learn) BEFORE torch — mirrors
# client.py's ARM64/Jetson static-TLS workaround where sklearn must load ahead of
# torch/libgomp. benchmarks.py is the metric-computation core of the suite.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmarks  # noqa: E402
import recipes      # noqa: E402  (class labels per recipe, for per-class metrics)
from model_output import save_final_model
from server_binding import grpc_bind_host

import torch
import glob
import hashlib
import json
import logging
import math
import random
import secrets
import signal
import threading
import time
import argparse
from pathlib import Path
from typing import Optional
import numpy as np
from collections import OrderedDict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import fedlearn as fl  # noqa: E402
from fedlearn.hardware import memory_guard_mod  # noqa: E402
from fedlearn.server import DeComFL, DPFedAvg, FedLoRA, FedProx, FedOpt, RobustAggregator  # noqa: E402
from fedlearn.server.composed_strategy import ComposedStrategy, validate_client_selector  # noqa: E402
from fedlearn.server.fedbuff import FedBuff  # noqa: E402
from fedlearn.server.fednova import FedNova  # noqa: E402
from fedlearn.server.scaffold import SCAFFOLD  # noqa: E402
from fedlearn.server.strategy import is_strategy_privacy_protected  # noqa: E402
from fedlearn.server.update_recorder import transcript_recorder_from_env, update_recorder_from_env  # noqa: E402
import strategy_client_settings  # noqa: E402
from init_model import get_model  # noqa: E402
from device import resolve_device  # noqa: E402
import requests  # noqa: E402
from config import ECG_NUM_CLIENTS, get_dataset_config, get_decomfl_config  # noqa: E402
from data import load_server_test_data  # noqa: E402

target_ip = os.environ.get('SERVER_HOST') or os.environ.get('AWS_HOST') or 'localhost'
base_url = target_ip  # Preserved to ensure downstream REST logs don't break
bind_address = grpc_bind_host(os.environ.get('FEDLEARN_GRPC_BIND_ADDRESS'))

# Backend URL used for service-to-service callbacks (round results, project-finished
# notifications). Prefer FEDLEARN_BACKEND_URL when set — e.g. the internal ALB or
# service-discovery DNS inside the VPC. Falls back to http://<base_url>:8081 for
# local dev where everything runs on the same host.
BACKEND_URL = os.environ.get('FEDLEARN_BACKEND_URL', f"http://{base_url}:8081").rstrip('/')

# Shared secret that gates /api/internal/** on the backend. Set by the orchestrator
# (FlServerManager propagates it into the Fargate task env, or the dev runner
# exports it). We deliberately do NOT default this — missing key means no callback
# will succeed, and the task should surface that loudly.
INTERNAL_API_KEY = os.environ.get('FEDLEARN_INTERNAL_API_KEY', '').strip()

# SE-7: a scoped, random per-run token minted by the backend at spawn and bound to THIS run's
# project. Sent alongside the shared key on every /api/internal/** callback so the backend can
# reject any call whose target project isn't ours — a leaked run token can mutate only its project.
INTERNAL_RUN_TOKEN = os.environ.get('FEDLEARN_INTERNAL_RUN_TOKEN', '').strip()

_stop_event = threading.Event()


def _internal_headers() -> dict:
    """Headers for /api/internal/** callbacks. Raises if no key is configured."""
    if not INTERNAL_API_KEY:
        raise RuntimeError(
            "FEDLEARN_INTERNAL_API_KEY is not set; refusing to call backend /api/internal/** "
            "without a shared secret."
        )
    return {
        "X-Internal-Key": INTERNAL_API_KEY,
        "X-Internal-Run-Token": INTERNAL_RUN_TOKEN,
        "Content-Type": "application/json",
    }


def _register_model_artifact(project_id: str, model_type: str, model_path: str,
                             base_model_ref: str = None, eval_card: str = None) -> None:
    """Register a run's final model as a versioned, content-addressed artifact (DA-2/DA-3:
    write-new-not-overwrite). Additive to the legacy projects.model_path write and non-fatal — a
    registry outage must never abort a real federated run. Posts the model bytes as multipart
    (X-Internal-Key only; requests sets the multipart Content-Type itself)."""
    if not INTERNAL_API_KEY:
        logging.warning("FEDLEARN_INTERNAL_API_KEY not set; skipping artifact registration.")
        return
    kind = "LORA_ADAPTER" if model_type == "LLM_LORA" else "FULL_CHECKPOINT"
    data = {"kind": kind, "recipeKey": model_type}
    if kind == "LORA_ADAPTER":
        # The frozen Apache-2.0 base the adapter was trained over — required so the backend can
        # link an ADAPTER_OF lineage edge (DA-3). Callers pass the run's actual base (args.model_name);
        # the "qwen2.5-0.5b" fallback only applies if a caller omits it.
        data["baseModelRef"] = base_model_ref or "qwen2.5-0.5b"
        data["licenseTag"] = "Apache-2.0"
    if eval_card:
        data["evalCard"] = eval_card
    url = f"{BACKEND_URL}/api/internal/projects/{project_id}/artifacts"
    try:
        with open(model_path, "rb") as fh:
            resp = requests.post(
                url,
                files={"model": (os.path.basename(model_path), fh, "application/octet-stream")},
                data=data,
                headers={"X-Internal-Key": INTERNAL_API_KEY,
                         "X-Internal-Run-Token": INTERNAL_RUN_TOKEN},
                timeout=120,
            )
        resp.raise_for_status()
        logging.info("Registered model artifact for project %s (kind=%s): %s",
                     project_id, kind, resp.text)
    except Exception as e:
        logging.error("Failed to register model artifact (non-fatal): %s", e)


def _emit_and_register_lora_bundle(project_id, model_type, model_name, final_parameters, save_path, eval_card=None):
    """DA-9: emit a real fedlearn.bundle for a LoRA run -- the ADAPTER as safetensors + a manifest
    whose artifact_sha256 is the content hash of exactly those bytes -- and register THOSE bytes, so
    the manifest's artifact_sha256 resolves to the content-addressed registry row (not the legacy
    full .npz). Non-fatal: a bundle/registry problem must never abort a real federated run; on failure
    it falls back to registering the .npz so the run is still recorded."""
    try:
        from fedlearn.bundle.manifest import adapter_to_safetensors, build_manifest, sha256_hex
        blob = adapter_to_safetensors(final_parameters)
        artifact_sha256 = sha256_hex(blob)
        lora_cfg = recipes.get_recipe(model_type).lora
        adapter_path = save_path + ".adapter.safetensors"
        with open(adapter_path, "wb") as fh:
            fh.write(blob)   # byte-exact: the registered bytes are exactly what artifact_sha256 hashes
        manifest = build_manifest(
            artifact_sha256=artifact_sha256, kind="LORA_ADAPTER", recipe_key=model_type,
            base_model_ref=model_name, license_tag="Apache-2.0", lora=lora_cfg, eval_card_ref=None,
            files=[{"name": os.path.basename(adapter_path), "sha256": artifact_sha256}])
        with open(save_path + ".bundle.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        logging.info("Emitted adapter bundle for project %s (artifact_sha256=%s)", project_id, artifact_sha256)
    except Exception as e:
        logging.error("Failed to emit adapter bundle (non-fatal); registering the .npz instead: %s", e)
        _register_model_artifact(project_id, model_type, save_path, base_model_ref=model_name, eval_card=eval_card)
        return
    _register_model_artifact(project_id, model_type, adapter_path, base_model_ref=model_name, eval_card=eval_card)


def _sample_server_gpu_utilization() -> float:
    """Sample GPU utilization percentage via Jetson sysfs or NVML, falling back to 0.0."""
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
            val = float(rates.gpu)
            return val if math.isfinite(val) else 0.0
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        return 0.0


def _digest_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_provenance_digests(recovery, *, private_run: bool) -> tuple[Optional[str], Optional[str]]:
    """Extract tail round-transcript and checkpoint SHA-256 digests when active on disk."""
    transcript_sha256: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    try:
        t_rec = transcript_recorder_from_env()
        if t_rec is not None:
            t_rec.rebuild_index_from_disk()
            if t_rec.list_transcripts():
                transcript_sha256 = t_rec.latest_transcript_sha256()

        if recovery is not None:
            store = getattr(recovery, "store", None)
            if store is not None:
                generations = store._generations() if callable(getattr(store, "_generations", None)) else []
                if generations:
                    checkpoint_sha256 = _digest_file_sha256(Path(generations[-1][1]))

        if not private_run:
            u_rec = update_recorder_from_env(secure_aggregation=False, dp_enabled=False)
            if u_rec is not None:
                u_rec.rebuild_index_from_disk()
                if transcript_sha256 is None and u_rec.list_transcripts():
                    transcript_sha256 = u_rec.latest_transcript_sha256()
                if checkpoint_sha256 is None:
                    ckpts = u_rec.list_checkpoints()
                    if ckpts:
                        checkpoint_sha256 = ckpts[-1].sha256
    except Exception as exc:
        logging.warning("Could not extract transcript/checkpoint provenance (non-fatal): %s", exc)
    return transcript_sha256, checkpoint_sha256


def build_eval_card(
    args,
    history,
    strategy=None,
    *,
    transcript_sha256: Optional[str] = None,
    checkpoint_sha256: Optional[str] = None,
) -> str:
    """Build the eval-card JSON attached to the registered model artifact (DA-2/DA-3).

    SE-11: when the run's strategy carried differential privacy (``strategy.dp_enabled``), the
    card gains a ``dp`` object holding the accounted-(ε, δ) trace. Every value is read verbatim
    from the strategy — ``accounted_epsilon`` in particular is the strategy's committed value,
    NEVER recomputed or rounded here (the strategy's RDP accountant is the single source of
    truth for the privacy claim). When DP is off there is NO ``dp`` key at all: the backend
    upload gate treats absence as "non-DP artifact", and a DP claim without a full trace as 400.

    Note: on the raw-z path (no δ/rounds supplied) ``accounted_epsilon`` is null; the backend
    gate rejects that upload by design — the platform refuses unaccounted DP claims.
    """
    final = history[-1][1] if history else {}
    _arm = recipes.validate_arm(args.model_type, getattr(args, "training_arm", None))
    _pre = recipes.trainable_prefixes(args.model_type, _arm)
    _prefixes = list(_pre) if _pre is not None else None
    card = {
        "recipe_key": args.model_type,
        "strategy": args.strategy,
        "rounds": args.num_rounds,
        "final_loss": final.get("loss"),
        "final_accuracy": final.get("accuracy"),
        "torch_version": torch.__version__,
        "seed": getattr(args, "seed", None),
        "framework": "fedlearn",
        # P1-3: the arm rides on the card, not only on the project row. A card is attached to a
        # registered model artifact and travels independently of the project, so a reader must be
        # able to answer "which arm produced this?" from the card alone. FULL is recorded
        # EXPLICITLY rather than by absence: otherwise a reader cannot distinguish a full
        # fine-tune from a card written before the arm existed.
        "training_arm": _arm,
        # The prefixes, not just the name — two runs can share an arm name while freezing
        # different modules, and the name alone is not a checkable provenance claim.
        "trainable_prefixes": _prefixes,
        # How the initial global head was set: "default" (the model's own init) or "zero"
        # (--head-init zero zeroed the output layer of the federated head).
        "head_init": getattr(args, "head_init", None) or "default",
    }
    if getattr(args, "init_from_pretrained", False) or getattr(args, "base_ref_sha256", None) or getattr(args, "derivation_spec", None):
        card["derivation"] = {
            "init_from_pretrained": bool(getattr(args, "init_from_pretrained", False)),
            "base_ref_sha256": getattr(args, "base_ref_sha256", None),
            "derivation_spec": getattr(args, "derivation_spec", None),
        }
    if args.model_type == "NIH_PNEUMONIA_CNN":
        from nih_dataset import CLASSES
        card["nih"] = {"classes": CLASSES, "evaluation": getattr(args, "nih_evaluation_provenance", None),
            "metrics": {k: final[k] for k in ("balanced_accuracy", "auroc", "average_precision", "majority_accuracy",
                "true_positive", "true_negative", "false_positive", "false_negative", "positive_images",
                "negative_images", "record_count") if k in final}}
    if strategy is not None and getattr(strategy, "dp_enabled", False):
        card["dp"] = {
            "enabled": True,
            "accounted_epsilon": getattr(strategy, "dp_accounted_epsilon", None),
            "delta": getattr(strategy, "dp_delta", None),
            "clip_norm": getattr(strategy, "dp_clip_norm", None),
            "noise_multiplier": getattr(strategy, "dp_noise_multiplier", None),
            "q": getattr(strategy, "dp_q", None),
            "rounds": getattr(strategy, "dp_rounds", None),
            "target_epsilon": getattr(strategy, "dp_target_epsilon", None),
            # Which neighbouring client sets the epsilon distinguishes: "add_remove" (a client's
            # update vs. none, over the fixed public cohort) or "replace_one" (vs. any other client's).
            "adjacency": getattr(strategy, "dp_adjacency", None),
            # "rdp" (upper bound) or "gdp" (exact composition at q=1): how z and accounted_epsilon relate.
            "accountant": getattr(strategy, "dp_accountant", None),
        }
    if isinstance(transcript_sha256, str) and transcript_sha256.strip():
        card["transcript_sha256"] = transcript_sha256.strip()
    if isinstance(checkpoint_sha256, str) and checkpoint_sha256.strip():
        card["checkpoint_sha256"] = checkpoint_sha256.strip()
    return json.dumps(card)


if os.environ.get('AWS_HOST'):
    logging.info(f"[NETWORK] Cloud deployment detected. Clients should target AWS Elastic IP: {target_ip}")
elif os.environ.get('SERVER_HOST'):
    logging.info(f"[NETWORK] LAN deployment detected. Clients should target LAN IP: {target_ip}")
else:
    logging.info(f"[NETWORK] Local environment detected. Clients should target: {target_ip}")

logging.info(f"[NETWORK] gRPC Server universally binding to: {bind_address}")
logging.info(f"[NETWORK] Backend callbacks will target: {BACKEND_URL}")


# ==============================================================================
# Helper Functions
# ==============================================================================
# ECG CSV loading + test-split now live in the recipe registry
# (recipes._read_ecg_csv / load_ecg_server_test_data); the server delegates via
# recipes.get_recipe("MLP").load_server_test_data() in the test-data block below.


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ECG_DATASET_PATH = os.path.join(SCRIPT_DIR, "ecg_data", "ecg.csv")
ECG_DATASET_NAME = "ecg"


def apply_ecg_run_settings(args):
    """The MLP recipe's ECG dataset settings: (dataset path, client count), with ``args.dataset`` set to ECG.

    Only the dataset is the recipe's. The strategy stays the run's. Other recipes get
    (None, None) and are left untouched.
    """
    if (getattr(args, "model_type", None) or "").upper() != "MLP":
        return None, None
    args.dataset = ECG_DATASET_NAME
    return ECG_DATASET_PATH, ECG_NUM_CLIENTS


def perplexity_from_loss(avg_loss):
    """exp(mean LM loss); overflow-guarded so a diverged round reports inf rather than raising."""
    return math.exp(avg_loss) if avg_loss < 30 else float("inf")


def merge_non_federated(final_parameters, full_initial_parameters):
    """Restore the parameters a subset arm withheld from federation, for saving.

    Under FROZEN_HEAD the global model IS the head, so writing it straight to ``--model-path``
    replaced the only full copy of the model with a 2-key file: the artifact was unusable for
    inference, and the frozen backbone it was trained against was destroyed in place. A live run on
    2026-08-13 did exactly that.

    P1-2 already stated this contract on the load side -- "the .npz deliberately keeps the FULL
    model -- the frozen backbone has to stay recoverable" -- but nothing implemented it on the save
    side. This is that half.

    The backbone merged back is the one the run ACTUALLY used, not a fresh init: the head was
    trained against those exact frozen weights, so any other pairing describes a model that never
    existed. Key order follows the original state_dict, because ordering is load-bearing for the
    safetensors wire and for the sha256 an artifact is addressed by.

    Never raises: losing a trained head to protect a backbone would be worse than the bug.
    """
    if not full_initial_parameters:
        return final_parameters
    merged = OrderedDict()
    for key, value in full_initial_parameters.items():
        merged[key] = final_parameters.get(key, value)
    for key, value in final_parameters.items():        # defensive: keys the original lacked
        if key not in merged:
            merged[key] = value
    return merged


def evaluation_load_is_strict(model_type, training_arm, withheld=0):
    """Should server-side evaluation load the global model with ``strict=True``?

    No whenever the run federates a SUBSET of the model: the global state_dict then legitimately
    lacks the non-federated keys, and a strict load raises on them. Derived from the arm rather
    than from a list of recipe names, so a recipe that gains FROZEN_HEAD support later is covered
    without another special case.

    This was previously ``model_type.upper() != 'TINYNET_GOLDEN'`` — correct while that was the
    only subset-federating recipe, and wrong the moment any recipe could run FROZEN_HEAD. It let a
    completed frozen round fail evaluation with "Missing key(s) in state_dict: conv1.weight, ...".

    Strictness is kept for the FULL arm on purpose: there it is a real guard against a malformed
    payload, and relaxing it globally to accommodate the frozen arm would discard that.
    """
    if withheld:
        # The wire withheld non-float32 tensors (BatchNorm's int64 num_batches_tracked), so the
        # global model legitimately lacks them even under the FULL arm. Without this, unblocking
        # BatchNorm models for FULL would immediately fail evaluation on the very keys the wire
        # was told not to carry.
        return False
    try:
        # One definition shared with the client (recipes.federates_trainable_subset). It covers both
        # a subset ARM and a recipe frozen by construction -- TINYNET_GOLDEN syncs only its 25
        # trainable fc1 params, and the frozen fc2 exists only in the fresh net.
        return not recipes.federates_trainable_subset(model_type, training_arm)
    except (ValueError, KeyError):
        return True        # unknown recipe/arm: keep the stricter behaviour


def load_evaluation_data(args, *, is_llm, num_clients, dataset_path):
    """Load the run's evaluation data; the golden TinyNet has no evaluation dataset."""
    if args.model_type.upper() == 'TINYNET_GOLDEN':
        logging.info('TinyNet golden run skips dataset loading and server-side evaluation')
        return None
    if args.model_type == 'LLM_LORA':
        return recipes.get_recipe('LLM_LORA').load_server_test_data(
            model_name=args.model_name, task_type=args.task_type)
    if args.model_type in ('PNEUMONIA_CNN', 'NIH_PNEUMONIA_CNN'):
        return recipes.get_recipe(args.model_type).load_server_test_data(batch_size=32)
    if args.model_type == 'MLP' and args.dataset == 'ecg':
        return recipes.get_recipe('MLP').load_server_test_data(
            num_clients=num_clients, dataset_path=dataset_path)
    if args.model_type == 'CIFAR_RESNET18':
        return recipes.get_recipe('CIFAR_RESNET18').load_server_test_data()
    return load_server_test_data(is_llm, args.dataset if is_llm else None)


def benchmark_accuracy_target(args):
    """NIH's imbalanced binary labels have no generic dataset accuracy target."""
    if args.model_type == "NIH_PNEUMONIA_CNN":
        return None
    return {"cb": 0.75, "sst2": 0.85, "ecg": 0.80}.get(getattr(args, "dataset", None))


def nih_benchmark_metrics(metrics):
    names = {"average_precision": "averagePrecision", "majority_accuracy": "majorityAccuracy",
             "true_positive": "truePositive", "false_negative": "falseNegative",
             "true_negative": "trueNegative", "false_positive": "falsePositive",
             "positive_images": "positiveImages", "negative_images": "negativeImages"}
    return {target: metrics[source] for source, target in names.items()}


def resolve_fedopt_settings(args):
    defaults = dict(variant="adam", server_learning_rate=1., beta1=.9, beta2=.99, tau=.001)
    supplied = {name: getattr(args, "fedopt_" + name, None) for name in defaults}
    strategy_lower = args.strategy.lower()
    if strategy_lower in ("adfedadam", "ad_fedadam"):
        # ADFedAdam accepts --server-learning-rate and optionally --fedopt-server-learning-rate.
        disallowed = {k: v for k, v in supplied.items() if k != "server_learning_rate" and v is not None}
        if disallowed:
            raise ValueError("FedOpt settings apply only to FedOpt")
        supplied = {k: None for k in defaults}
    elif strategy_lower != "fedopt" and any(value is not None for value in supplied.values()):
        raise ValueError("FedOpt settings apply only to FedOpt")
    settings = {name: defaults[name] if value is None else value for name, value in supplied.items()}
    if (settings['variant'] not in ('adam', 'yogi')
            or any(not np.isfinite(settings[name]) for name in ('server_learning_rate', 'beta1', 'beta2', 'tau'))
            or not 0 < settings['server_learning_rate'] <= 10
            or not 0 <= settings['beta1'] < 1 or not 0 <= settings['beta2'] < 1
            or not 0 < settings['tau'] <= 1):
        raise ValueError("invalid FedOpt server settings")
    return settings


def dp_adjacency_arg(args):
    """The --dp-adjacency choice in the framework's spelling ("add_remove" / "replace_one")."""
    return (getattr(args, "dp_adjacency", None) or "add-remove").replace("-", "_")


HEAD_INIT_ARMS = ("FROZEN_HEAD", "OVA_LP")


def zero_output_layer(params, training_arm, init_model_path=None):
    """Zero the output layer of a subset arm's federated initial head; returns (params, zeroed keys).

    The output layer is the last 2-D ``.weight`` in the federated set plus its ``.bias``. Only that
    layer is zeroed: zeroing a multi-layer head's hidden layers would leave its units identical and
    unable to separate. The change is data-independent, so it costs no privacy. Under a binding DP
    clip a randomly initialised head barely moves, and its random direction caps AUROC; the capstone
    measured +0.019 AUROC at eps 4 and +0.15 to +0.20 at 5 rounds (A17).

    Raises ValueError for a FULL arm (not measured), a continued run (it would erase trained weights),
    or a federated set without a 2-D weight.
    """
    if training_arm not in HEAD_INIT_ARMS:
        raise ValueError(f"--head-init zero applies to the {list(HEAD_INIT_ARMS)} arms, not {training_arm}.")
    if init_model_path:
        raise ValueError("--head-init zero would erase the trained head of a continued run (--init-model-path).")
    weights = [k for k, v in params.items() if k.endswith(".weight") and v.dim() == 2]
    if not weights:
        raise ValueError("--head-init zero found no 2-D output weight in the federated set.")
    weight = weights[-1]
    keys = [weight] + ([weight[: -len("weight")] + "bias"] if weight[: -len("weight")] + "bias" in params else [])
    out = OrderedDict((k, torch.zeros_like(v) if k in keys else v) for k, v in params.items())
    return out, keys


def apply_head_init(args, federated, full):
    """Apply ``--head-init`` to the federated initial state; returns it. With ``zero``, the zeroed
    output layer is also written into ``full`` (in place), so the saved model's frozen-arm merge pairs
    the backbone with the head the run actually started from."""
    if getattr(args, "head_init", None) != "zero":
        return federated
    federated, zeroed = zero_output_layer(federated, args.training_arm, getattr(args, "init_model_path", None))
    for k in zeroed:
        full[k] = federated[k]
    logging.info(f"--head-init zero: zeroed the initial output layer {zeroed}.")
    return federated


def require_live_dp_accounting(args, clients_per_round):
    """Refuse DP settings whose accounted epsilon would not describe the live run (FR-24/FR-25).

    Shared by every DP strategy fl_server spawns (FedLoRA, DPFedAvg) so their privacy claims cannot drift.
    """
    dp_num_clients = getattr(args, "dp_num_clients", None)
    dp_rounds = getattr(args, "dp_rounds", None)
    # FR-24: this orchestrator aggregates whichever clients submit (deterministic
    # participation) — it performs NO Poisson client subsampling. So a subsampling rate
    # q<1 (dp_num_clients > the cohort) would let the accountant claim a privacy
    # amplification the live run never realizes, stamping a falsely-low ε on the eval
    # card. Refuse it on the live path: dp_num_clients must equal the cohort (q=1) or be
    # omitted. (The framework accountant/FedLoRA can still be driven at q<1 directly for
    # offline analysis — this guards only live runs spawned through fl_server.)
    if clients_per_round is not None and clients_per_round != args.min_clients:
        raise ValueError(
            f"--clients-per-round={clients_per_round} differs from --min-clients={args.min_clients} "
            f"on a DP run. The accountant's sampling rate is clients_per_round / dp_num_clients for a "
            f"fixed cohort, while a round here may finish with anywhere between the two, so the "
            f"accounted ε would not describe the run. Keep them equal."
        )
    cohort = args.min_clients
    if dp_num_clients is not None and dp_num_clients != cohort:
        raise ValueError(
            f"--dp-num-clients={dp_num_clients} implies a subsampling rate "
            f"q={cohort}/{dp_num_clients} != 1, but the orchestrator performs no Poisson "
            f"client subsampling — the accounted ε would not reflect this live run's true "
            f"privacy loss. Omit --dp-num-clients (q=1) or set it equal to the cohort "
            f"(--min-clients={cohort})."
        )
    # FR-25: the accounted ε is composed over dp_rounds, but the server executes
    # num_rounds (one noised release each). If the budget covers FEWER rounds than run,
    # the eval card understates the true privacy loss. Refuse dp_rounds < num_rounds
    # (dp_rounds >= num_rounds is conservative and allowed).
    num_rounds = getattr(args, "num_rounds", None)
    if dp_rounds is not None and num_rounds is not None and dp_rounds < num_rounds:
        raise ValueError(
            f"--dp-rounds={dp_rounds} is fewer than --num-rounds={num_rounds}: the "
            f"accounted ε is composed over {dp_rounds} releases but the server will emit "
            f"{num_rounds}, so the eval card would understate the true privacy loss. Set "
            f"--dp-rounds >= --num-rounds."
        )


def select_strategy(args, initial_parameters, evaluate_fn):
    """Map ``--strategy`` to a constructed framework Strategy instance.

    Pure dispatch extracted from ``main()`` so it is unit-testable without spinning up a gRPC
    server. Every branch wires the same core (``initial_parameters`` + ``evaluate_fn`` +
    ``min_fit_clients``); each strategy adds its own hyperparameters.

    The DeComFL / FedLoRA / FedAvg branches are preserved verbatim (FedAvg remains the fallback
    for both the explicit ``fedavg`` name and any unrecognized strategy). FedProx / FedOpt /
    RobustAggregator (FR-11/FR-12) are constructed here with SENSIBLE DEFAULTS for their extra
    hyperparameters — full plumbing of those values from the run config / project UI is a
    separate follow-up.
    """
    if getattr(args, "model_type", None) == "NIH_PNEUMONIA_CNN" and (
            args.strategy.lower() not in ("fedavg", "robust")
            or getattr(args, "dp_enabled", False) or getattr(args, "secure_aggregation", False)):
        raise ValueError("NIH pneumonia requires FedAvg or Robust without DP or secure aggregation")
    # SE-11 fail-closed: privacy flags must reach a strategy that implements them. Otherwise the run
    # trains in the clear, the eval card carries no dp section, and the upload gate accepts the artifact
    # as non-DP -- a project that asked for privacy would silently receive a non-private model.
    if getattr(args, "dp_enabled", False) and args.strategy.lower() not in ("fedlora", "fedsvd", "fedavg", "robust"):
        raise ValueError(
            f"--dp-enabled: central differential privacy is implemented only by FedLoRA, FedSVD, FedAvg, "
            f"and Robust (trimmed_mean/centered_clip), not {args.strategy}; refusing to train without requested privacy.")
    if getattr(args, "secure_aggregation", False) and args.strategy.lower() != "decomfl":
        raise ValueError(
            f"--secure-aggregation: secure aggregation masks only DeComFL gradient scalars, not "
            f"{args.strategy} updates; refusing to send them in plaintext.")
    # --clients-per-round: a round completes as soon as this many updates arrive, and the deadline still resolves it
    # with min_clients. Omitted, every strategy falls back to min_clients as before. getattr keeps hand-built
    # namespaces that predate the flag working.
    clients_per_round = getattr(args, "clients_per_round", None)
    if clients_per_round is not None and clients_per_round < args.min_clients:
        raise ValueError(
            f"--clients-per-round={clients_per_round} is below --min-clients={args.min_clients}: a round completes "
            f"as soon as clients_per_round updates arrive, so it would finish short of the minimum."
        )
    if args.strategy.lower() == 'decomfl':
        logging.info("Using DeComFL strategy from framework")

        # Get DeComFL config (use 'ecg' config for ECG dataset, otherwise 'default')
        decomfl_config = get_decomfl_config('ecg' if args.dataset == 'ecg' else 'default')

        strategy = DeComFL(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            num_local_steps=decomfl_config.num_local_steps,
            num_perturbations=decomfl_config.num_perturbations,
            learning_rate=decomfl_config.learning_rate,
            smoothing_param=decomfl_config.smoothing_param,
            seed=decomfl_config.seed
        )

        logging.info(f"DeComFL initialized with: K={decomfl_config.num_local_steps}, "
                     f"P={decomfl_config.num_perturbations}, "
                     f"η={decomfl_config.learning_rate}, "
                     f"μ={decomfl_config.smoothing_param}")
    elif args.strategy.lower() == 'fedlora':
        # FR-13: optional central differential privacy. Default OFF (dp_enabled=False) => byte-for-
        # byte the historical weighted-average + frozen-A path. When --dp-enabled, the strategy
        # clips each client's adapter delta to S, uniform-averages, and adds Gaussian noise z*S/N on
        # the aggregatable keys only (the frozen A is carried through bit-identical). getattr guards
        # keep select_strategy callable from tests that build a bare args without the dp_* fields.
        dp_enabled = bool(getattr(args, "dp_enabled", False))
        dp_clip_norm = getattr(args, "dp_clip_norm", None)
        dp_noise_multiplier = getattr(args, "dp_noise_multiplier", None)
        dp_seed = getattr(args, "dp_seed", None)
        # SE-11: ε-budget passthrough. FedLoRA owns all DP validation and the ε→z solve (RDP
        # accountant, fedlearn.privacy.dp_accountant) — exactly one of z / target-ε is accepted,
        # enforced there; nothing is validated or recomputed here.
        dp_target_epsilon = getattr(args, "dp_target_epsilon", None)
        dp_delta = getattr(args, "dp_delta", None)
        dp_num_clients = getattr(args, "dp_num_clients", None)
        dp_rounds = getattr(args, "dp_rounds", None)
        if dp_enabled:
            logging.info(
                "Using FedLoRA strategy (aggregation=%s) with DIFFERENTIAL PRIVACY "
                "(clip_norm=%s, noise_multiplier=%s, target_epsilon=%s, delta=%s, "
                "num_clients=%s, rounds=%s, seed=%s)",
                args.aggregation, dp_clip_norm, dp_noise_multiplier, dp_target_epsilon,
                dp_delta, dp_num_clients, dp_rounds, dp_seed,
            )
        else:
            logging.info(f"Using FedLoRA strategy (aggregation={args.aggregation})")
        try:
            if dp_enabled:
                require_live_dp_accounting(args, clients_per_round)
            raw_subspace_seed = getattr(args, "subspace_seed", None)
            subspace_seed = 42 if raw_subspace_seed is None else raw_subspace_seed
            strategy = FedLoRA(
                initial_parameters=initial_parameters,
                evaluate_fn=evaluate_fn,
                min_fit_clients=args.min_clients,
                clients_per_round=clients_per_round,
                aggregation=args.aggregation,
                dp_enabled=dp_enabled,
                dp_clip_norm=dp_clip_norm,
                dp_noise_multiplier=dp_noise_multiplier,
                dp_seed=dp_seed,
                dp_target_epsilon=dp_target_epsilon,
                dp_delta=dp_delta,
                dp_num_clients=dp_num_clients,
                dp_rounds=dp_rounds,
                dp_adjacency=dp_adjacency_arg(args),
                dp_accountant=getattr(args, "dp_accountant", None) or "rdp",
                subspace_dim=getattr(args, "subspace_dim", None),
                subspace_seed=subspace_seed,
            )
        except ValueError as e:
            # A bad DP config must fail loudly AT SPAWN — the backend's 3-second exit window
            # surfaces this captured output — never silently mid-run with a broken privacy claim.
            logging.error("FedLoRA configuration rejected: %s", e)
            sys.exit(1)
    elif args.strategy.lower() == 'fedprox':
        raw_mu = getattr(args, "proximal_mu", None)
        proximal_mu = strategy_client_settings.FEDPROX_CLIENT_PROXIMAL_MU if raw_mu is None else float(raw_mu)
        logging.info(f"Using FedProx strategy (proximal μ={proximal_mu})")
        strategy = FedProx(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            proximal_mu=proximal_mu,
            learning_rate=strategy_client_settings.client_learning_rate('FedProx', getattr(args, 'model_type', None)),
            local_epochs=strategy_client_settings.FEDPROX_CLIENT_LOCAL_EPOCHS,
        )
    elif args.strategy.lower() in ('adfedadam', 'ad_fedadam'):
        from fedlearn.server.ad_fedadam import ADFedAdam
        tau = getattr(args, "centered_clip_tau", 0.5) or 0.5
        server_lr = getattr(args, "server_learning_rate", None) or getattr(args, "fedopt_server_learning_rate", None) or 0.1
        buffer_names = (
            tuple(k for k in initial_parameters if k.endswith(('.running_mean', '.running_var', 'num_batches_tracked')))
            if getattr(args, 'model_type', '').upper() == 'CIFAR_RESNET18' else ()
        )
        logging.info(f"Using ADFedAdam strategy (tau={tau}, server_lr={server_lr}, buffers={len(buffer_names)})")
        strategy = ADFedAdam(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            server_learning_rate=server_lr,
            tau=tau,
            buffer_names=buffer_names,
        )
    elif args.strategy.lower() == 'fedopt':
        # FR-25: Centered clipping directly fed into Adam collapses under non-IID drift.
        if (getattr(args, "robust_method", None) or "").lower() == "centered_clip":
            raise ValueError(
                "Dangerous composition detected: Centered clipping with naive FedOpt induces "
                "catastrophic optimizer drag (FR-25). Use strategy 'ADFedAdam' instead."
            )
        # FR-11: server-side adaptive optimisation (FedAdam by default). Standard FedAdam
        # hyperparameters (Reddi et al. 2021); moments persist across rounds inside the strategy.
        settings = resolve_fedopt_settings(args)
        fedopt_variant = settings['variant']
        server_learning_rate = settings['server_learning_rate']
        beta1, beta2, tau = settings['beta1'], settings['beta2'], settings['tau']
        logging.info(f"Using FedOpt strategy (variant={fedopt_variant}, "
                     f"server_lr={server_learning_rate}, β1={beta1}, β2={beta2}, τ={tau})")
        strategy = FedOpt(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            server_learning_rate=server_learning_rate,
            beta1=beta1,
            beta2=beta2,
            tau=tau,
            variant=fedopt_variant,
            # The client training the execution contract publishes for FedOpt runs; one source for both.
            learning_rate=strategy_client_settings.client_learning_rate('FedOpt', getattr(args, 'model_type', None)),
            local_epochs=strategy_client_settings.FEDOPT_CLIENT_LOCAL_EPOCHS,
            # ResNet's floating BatchNorm statistics travel with model state but are not parameters.
            buffer_names=(tuple(k for k in initial_parameters
                                if k.endswith(('.running_mean', '.running_var')))
                          if getattr(args, 'model_type', '').upper() == 'CIFAR_RESNET18' else ()),
        )
    elif args.strategy.lower() == 'robust':
        robust_method = getattr(args, "robust_method", None) or "median"
        robust_trim_ratio = getattr(args, "robust_trim_ratio", None)
        robust_trim_ratio = 0.1 if robust_trim_ratio is None else robust_trim_ratio
        robust_clip_norm = getattr(args, "robust_clip_norm", None)
        robust_byzantine_fraction = getattr(args, "robust_byzantine_fraction", None) or 0.0
        centered_clip_tau = getattr(args, "centered_clip_tau", None) or 1.0

        if getattr(args, "dp_enabled", False):
            if robust_method not in ("trimmed_mean", "centered_clip"):
                raise ValueError(
                    f"--strategy robust with differential privacy (--dp-enabled) supports only "
                    f"--robust-method 'trimmed_mean' or 'centered_clip', got {robust_method!r}; "
                    f"refusing to train without valid sensitivity guarantees."
                )

            adjacency = dp_adjacency_arg(args)
            dp_sampling_rate = getattr(args, "dp_sampling_rate", None)
            dp_allow_sampled_opt_in = bool(getattr(args, "dp_allow_sampled_opt_in", False))
            if dp_sampling_rate is not None:
                dp_sampling_rate = float(dp_sampling_rate)
                if not np.isfinite(dp_sampling_rate) or not (0.0 < dp_sampling_rate <= 1.0):
                    raise ValueError(f"--dp-sampling-rate must be finite and in (0, 1], got {dp_sampling_rate}")

            if adjacency == "add_remove":
                if dp_sampling_rate is None or not dp_allow_sampled_opt_in:
                    raise ValueError(
                        "--strategy robust --dp-enabled with --dp-adjacency add-remove requires BOTH "
                        "--dp-sampling-rate and --dp-allow-sampled-opt-in; use --dp-adjacency replace-one "
                        "or pass both opt-in flags."
                    )
                if robust_method == "trimmed_mean":
                    raise ValueError(
                        "--robust-method trimmed_mean with --dp-enabled only supports --dp-adjacency replace-one; "
                        "('trimmed_mean', 'add_remove') has no registered DP sensitivity bound."
                    )

            dp_clip_norm = getattr(args, "dp_clip_norm", None)
            if dp_clip_norm is None or not np.isfinite(dp_clip_norm) or float(dp_clip_norm) <= 0:
                raise ValueError("--strategy robust --dp-enabled requires --dp-clip-norm > 0.")
            dp_clip_norm = float(dp_clip_norm)

            dp_target_epsilon = getattr(args, "dp_target_epsilon", None)
            dp_noise_multiplier = getattr(args, "dp_noise_multiplier", None)
            dp_delta = getattr(args, "dp_delta", None)
            dp_num_clients = getattr(args, "dp_num_clients", None)
            dp_rounds = getattr(args, "dp_rounds", None)
            num_rounds = getattr(args, "num_rounds", None)
            dp_accountant = getattr(args, "dp_accountant", None) or "rdp"
            if dp_accountant not in ("rdp", "gdp"):
                raise ValueError(f"--dp-accountant must be 'rdp' or 'gdp', got {dp_accountant!r}.")

            cohort = clients_per_round if clients_per_round is not None else args.min_clients
            if dp_sampling_rate is None:
                if dp_num_clients is not None and dp_num_clients != cohort:
                    raise ValueError(
                        f"--dp-num-clients={dp_num_clients} differs from cohort={cohort} without --dp-sampling-rate"
                    )
                if clients_per_round is not None and clients_per_round != args.min_clients:
                    raise ValueError(
                        f"--clients-per-round={clients_per_round} differs from --min-clients={args.min_clients} "
                        "on a non-subsampled DP run."
                    )
                effective_q = 1.0
            else:
                effective_q = dp_sampling_rate

            if dp_accountant == "gdp" and effective_q != 1.0:
                raise ValueError(f"--dp-accountant gdp requires q=1.0, got q={effective_q}; use rdp.")
            if dp_rounds is not None and num_rounds is not None and dp_rounds < num_rounds:
                raise ValueError(
                    f"--dp-rounds={dp_rounds} is fewer than --num-rounds={num_rounds}"
                )

            from fedlearn.privacy.dp_accountant import compute_rdp, get_epsilon, required_noise_multiplier
            from fedlearn.privacy.gdp_accountant import gdp_epsilon, gdp_required_noise_multiplier

            accounted_epsilon = None
            if dp_target_epsilon is not None:
                if dp_noise_multiplier is not None:
                    raise ValueError("Give either --dp-noise-multiplier OR --dp-target-epsilon, not both.")
                if dp_delta is None or dp_rounds is None:
                    raise ValueError("--dp-target-epsilon requires --dp-delta and --dp-rounds.")
                if dp_accountant == "gdp":
                    z_val = float(gdp_required_noise_multiplier(float(dp_target_epsilon), int(dp_rounds), float(dp_delta)))
                else:
                    z_val = float(required_noise_multiplier(float(dp_target_epsilon), effective_q, int(dp_rounds), float(dp_delta)))
            elif dp_noise_multiplier is not None:
                z_val = float(dp_noise_multiplier)
            else:
                raise ValueError("DP requires exactly one of --dp-noise-multiplier or --dp-target-epsilon.")

            if not np.isfinite(z_val) or z_val <= 0.0:
                raise ValueError(f"DP noise multiplier z must be positive and finite, got {z_val}")

            if dp_delta is not None and dp_rounds is not None:
                if dp_accountant == "gdp":
                    accounted_epsilon = float(gdp_epsilon(z_val, int(dp_rounds), float(dp_delta)))
                else:
                    accounted_epsilon = float(get_epsilon(
                        compute_rdp(effective_q, z_val, int(dp_rounds)), float(dp_delta))[0])

            raw_strict = getattr(args, "strict_dp_ledger", None)
            strict_dp_ledger = True if raw_strict is None else bool(raw_strict)
            rule_params = (
                {"trim_ratio": float(robust_trim_ratio)}
                if robust_method == "trimmed_mean"
                else {"tau": float(centered_clip_tau), "iterations": 1}
            )
            public_cohort = int(dp_num_clients or cohort) if adjacency == "replace_one" else None
            fixed_denom = float(dp_num_clients or cohort) if adjacency == "add_remove" else None

            client_selector = getattr(args, "client_selector", None)
            if client_selector is not None:
                validate_client_selector(
                    client_selector,
                    sampling_rate=effective_q,
                    is_private=True,
                    strict_dp_ledger=strict_dp_ledger,
                )
            raw_subspace_seed = getattr(args, "subspace_seed", None)
            subspace_seed = 42 if raw_subspace_seed is None else raw_subspace_seed

            logging.info(
                "Using ComposedStrategy (rule=%s, clip_norm=%s, z=%.4f, adjacency=%s, accountant=%s, strict=%s)",
                robust_method, dp_clip_norm, z_val, adjacency, dp_accountant, strict_dp_ledger,
            )
            strategy = ComposedStrategy(
                initial_parameters=initial_parameters,
                rule=robust_method,
                clip_norm=dp_clip_norm,
                rule_params=rule_params,
                central_noise_multiplier=z_val,
                noise_seed=getattr(args, "dp_seed", None),
                evaluate_fn=evaluate_fn,
                min_fit_clients=args.min_clients,
                clients_per_round=clients_per_round,
                subspace_dim=getattr(args, "subspace_dim", None),
                subspace_seed=subspace_seed,
                adjacency=adjacency,
                public_cohort=public_cohort,
                fixed_denominator=fixed_denom,
                strict_dp_ledger=strict_dp_ledger,
                sample_rate=effective_q,
                client_selector=client_selector,
            )
            strategy.dp_clip_norm = dp_clip_norm
            strategy.dp_noise_multiplier = z_val
            strategy.dp_target_epsilon = None if dp_target_epsilon is None else float(dp_target_epsilon)
            strategy.dp_delta = None if dp_delta is None else float(dp_delta)
            strategy.dp_num_clients = dp_num_clients
            strategy.dp_rounds = dp_rounds
            strategy.dp_q = effective_q
            strategy.dp_adjacency = adjacency
            strategy.dp_accountant = dp_accountant
            strategy.dp_accounted_epsilon = accounted_epsilon
            return strategy

        if robust_method in ("krum", "multi_krum", "bulyan") and robust_byzantine_fraction == 0.0:
            logging.warning(
                "RobustAggregator method=%s selected with byzantine_fraction=0.0, so f=0 and the "
                "rule assumes no attacker. Pass --robust-byzantine-fraction to size f.",
                robust_method,
            )

        logging.info(f"Using RobustAggregator strategy (method={robust_method}, "
                     f"trim_ratio={robust_trim_ratio}, clip_norm={robust_clip_norm}, "
                     f"byzantine_fraction={robust_byzantine_fraction}, "
                     f"centered_clip_tau={centered_clip_tau})")
        strategy = RobustAggregator(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            method=robust_method,
            trim_ratio=robust_trim_ratio,
            clip_norm=robust_clip_norm,
            byzantine_fraction=robust_byzantine_fraction,
            centered_clip_tau=centered_clip_tau,
        )
    elif args.strategy.lower() == 'fedbuff':
        buffer_size = getattr(args, "buffer_size", None)
        staleness_alpha = getattr(args, "staleness_alpha", 0.5)
        server_lr = getattr(args, "server_learning_rate", None) or 1.0
        strategy = FedBuff(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            buffer_size=buffer_size,
            staleness_alpha=staleness_alpha,
            server_learning_rate=server_lr,
        )
        logging.info("Using FedBuff strategy (buffer_size=%d, alpha=%g, server_lr=%g)",
                     strategy.buffer_size, strategy.staleness_alpha, strategy.server_learning_rate)
    elif args.strategy.lower() == 'scaffold':
        server_lr = getattr(args, "server_learning_rate", None) or 1.0
        strategy = SCAFFOLD(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            server_learning_rate=server_lr,
        )
        logging.info("Using SCAFFOLD strategy (server_lr=%g)", strategy.server_learning_rate)
    elif args.strategy.lower() == 'fednova':
        server_lr = getattr(args, "server_learning_rate", None) or 1.0
        strategy = FedNova(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
            server_learning_rate=server_lr,
        )
        logging.info("Using FedNova strategy (server_lr=%g)", strategy.server_learning_rate)
    elif args.strategy.lower() in ("hiso", "flora", "flexlora", "ditto", "fedrep", "pfedgraph", "feddrift", "fedctta", "fedtta"):
        from fedlearn.server.strategy_factory import create_strategy
        strategy = create_strategy(
            args.strategy,
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round,
        )
        logging.info("Using strategy %s from factory", type(strategy).__name__)
    elif args.strategy.lower() == "fedsvd":
        from fedlearn.server.strategy_factory import create_strategy
        dp_enabled = bool(getattr(args, "dp_enabled", False))
        raw_subspace_seed = getattr(args, "subspace_seed", None)
        subspace_seed = 42 if raw_subspace_seed is None else raw_subspace_seed
        freeze_lora_a = (
            (getattr(args, "model_type", None) or "").upper() == "LLM_LORA"
            and (getattr(args, "aggregation", None) or "").upper() == "FFA_LORA"
        )
        effective_clients_per_round = (
            (clients_per_round if clients_per_round is not None else args.min_clients)
            if dp_enabled
            else clients_per_round
        )
        dp_kwargs: dict = {
            "subspace_seed": subspace_seed,
            "freeze_lora_A": freeze_lora_a,
        }
        if dp_enabled:
            require_live_dp_accounting(args, clients_per_round)
            dp_clip_norm = getattr(args, "dp_clip_norm", None)
            if (
                dp_clip_norm is None
                or isinstance(dp_clip_norm, bool)
                or not math.isfinite(float(dp_clip_norm))
                or float(dp_clip_norm) <= 0.0
            ):
                raise ValueError("FedSVDStrategy --dp-enabled requires --dp-clip-norm > 0.")
            dp_kwargs.update({
                "dp_enabled": True,
                "dp_clip_norm": float(dp_clip_norm),
                "dp_noise_multiplier": getattr(args, "dp_noise_multiplier", None),
                "dp_seed": getattr(args, "dp_seed", None),
                "dp_target_epsilon": getattr(args, "dp_target_epsilon", None),
                "dp_delta": getattr(args, "dp_delta", None),
                "dp_num_clients": getattr(args, "dp_num_clients", None),
                "dp_rounds": getattr(args, "dp_rounds", None),
                "dp_adjacency": dp_adjacency_arg(args),
                "dp_accountant": getattr(args, "dp_accountant", None) or "rdp",
            })
        else:
            dp_kwargs["dp_enabled"] = False
        strategy = create_strategy(
            "fedsvd",
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=effective_clients_per_round,
            **dp_kwargs,
        )
        logging.info("Using FedSVDStrategy (dp_enabled=%s)", dp_enabled)
    else:
        if args.strategy.lower() != 'fedavg':
            raise ValueError(
                f"Unrecognized --strategy '{args.strategy}'. Supported: fedavg, decomfl, hiso, "
                f"fedlora, flora, flexlora, fedsvd, fedprox, fedopt, adfedadam, robust, "
                f"fedbuff, scaffold, fednova, ditto, fedrep, pfedgraph, feddrift, fedctta "
                f"(FoT runs via a separate server)."
            )

        if getattr(args, "dp_enabled", False):
            # SE-11: central DP for FedAvg with FedLoRA's exact mechanism and accountant (joint clip S,
            # uniform mean, N(0,(z*S/N)^2)). Example weighting is dropped: it would make sensitivity
            # data-dependent. Same live-accounting refusals as FedLoRA.
            require_live_dp_accounting(args, clients_per_round)
            raw_subspace_seed = getattr(args, "subspace_seed", None)
            subspace_seed = 42 if raw_subspace_seed is None else raw_subspace_seed
            strategy = DPFedAvg(
                initial_parameters=initial_parameters,
                evaluate_fn=evaluate_fn,
                min_fit_clients=args.min_clients,
                clients_per_round=clients_per_round,
                dp_clip_norm=getattr(args, "dp_clip_norm", None),
                dp_noise_multiplier=getattr(args, "dp_noise_multiplier", None),
                dp_seed=getattr(args, "dp_seed", None),
                dp_target_epsilon=getattr(args, "dp_target_epsilon", None),
                dp_delta=getattr(args, "dp_delta", None),
                dp_num_clients=getattr(args, "dp_num_clients", None),
                dp_rounds=getattr(args, "dp_rounds", None),
                dp_adjacency=dp_adjacency_arg(args),
                dp_accountant=getattr(args, "dp_accountant", None) or "rdp",
                subspace_dim=getattr(args, "subspace_dim", None),
                subspace_seed=subspace_seed,
            )
            logging.info("Using FedAvg strategy with CENTRAL DIFFERENTIAL PRIVACY (clip_norm=%s, z=%.4f, "
                         "accounted_epsilon=%s, delta=%s, rounds=%s)", strategy.dp_clip_norm,
                         strategy.dp_noise_multiplier, strategy.dp_accounted_epsilon, strategy.dp_delta,
                         strategy.dp_rounds)
            return strategy

        strategy = fl.FedAvg(
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            min_fit_clients=args.min_clients,
            clients_per_round=clients_per_round
        )

        logging.info("Using FedAvg strategy")

    return strategy


# ==============================================================================
# Main Execution Block
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    """CLI contract of the FL server entrypoint. Extracted from main() so the flag surface —
    pinned against the backend spawner (FlServerManager builds exactly these flags) — is
    unit-testable without booting a server."""
    parser = argparse.ArgumentParser(description="FedLearn gRPC Server with Heartbeat for a Project")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to the run's .npz — the WRITE target for the aggregated result, and the "
                             "init-weights source unless --init-model-path is given")
    parser.add_argument("--init-model-path", type=str, default=None,
                        help="BA-11: read INITIAL global weights from here (the content-addressed registry "
                             "head, resolved by the backend) instead of --model-path. --model-path stays "
                             "the write target, so the immutable registry blob is never overwritten.")
    parser.add_argument("--project-id", type=str, required=True, help="Project ID")
    parser.add_argument("--num-rounds", type=int, default=5, help="Number of FL rounds")
    parser.add_argument("--min-clients", type=int, default=1, help="Minimum clients per round")
    parser.add_argument("--clients-per-round", type=int, default=None,
                        help="Clients a round waits for; it still completes with --min-clients at the deadline. "
                             "Defaults to --min-clients.")
    parser.add_argument("--model-type", type=str.upper, required=True, choices=recipes.catalog_keys(), help="Model type (recipe catalog key; data-driven — DA-14 Ph3.1)")
    parser.add_argument("--model-name", type=str, required=True, help="Model name")
    parser.add_argument("--port", type=int, default=50051, help="gRPC server port")
    parser.add_argument("--checkpoint-directory", default=None,
                        help="Private per-run completed-round state directory; opt-in CPU recovery")
    parser.add_argument("--resume-from-checkpoint", action="store_true",
                        help="Resume the same run/configuration from its latest committed round")
    parser.add_argument("--strategy", type=str, default="FedAvg", help="Aggregation strategy")
    # P2-2 (LightSecAgg). Orthogonal to --strategy: secure aggregation masks the DeComFL
    # gradient scalars in transit, it does not change which rule aggregates them.
    parser.add_argument("--secure-aggregation", action="store_true",
                        help="Run DeComFL rounds under LightSecAgg: clients submit masked "
                             "scalars and the server recovers only the SUM. Changes the wire "
                             "format -- plaintext gradient scalars are then REFUSED, so every "
                             "client in the federation must support it. Off by default.")
    parser.add_argument("--secure-agg-threshold", type=int, default=2,
                        help="Shamir reconstruction threshold: how many surviving holders must "
                             "return a summed share. Must be >= 2 (a threshold of 1 admits a "
                             "single-survivor round, whose aggregate IS that client's own "
                             "contribution) and <= the cohort. Default: 2")
    parser.add_argument("--fedopt-variant", choices=['adam', 'yogi'], default=None)
    for field in ('server-learning-rate', 'beta1', 'beta2', 'tau'):
        parser.add_argument('--fedopt-' + field, type=float, default=None)
    parser.add_argument("--server-learning-rate", type=float, default=None,
                        help="Server learning rate for ADFedAdam / FedBuff / SCAFFOLD / FedNova")
    parser.add_argument("--proximal-mu", type=float, default=None,
                        help="FedProx proximal penalty coefficient mu (default: 0.1)")
    parser.add_argument("--buffer-size", type=int, default=None,
                        help="FedBuff async buffer trigger size K")
    parser.add_argument("--staleness-alpha", type=float, default=0.5,
                        help="FedBuff staleness decay exponent alpha (default: 0.5)")
    parser.add_argument("--device", default=os.environ.get("FEDLEARN_DEVICE", "auto"),
                        choices=["auto", "cpu", "cuda", "mps"],
                        help="Compute device (default: auto — cuda>mps>cpu)")
    parser.add_argument("--robust-method", type=str, default=None,
                        choices=["median", "trimmed_mean", "krum", "multi_krum", "bulyan",
                                 "centered_clip"],
                        help="RobustAggregator rule (--strategy robust). median/trimmed_mean are "
                             "coordinate-wise; krum/multi_krum/bulyan/centered_clip score or clip "
                             "the whole update. Default: median")
    parser.add_argument("--robust-trim-ratio", type=float, default=None,
                        help="beta for trimmed_mean, in [0, 0.5). Default: 0.1")
    parser.add_argument("--robust-clip-norm", type=float, default=None,
                        help="L2 bound on each client's delta before aggregation. Default: off")
    parser.add_argument("--robust-byzantine-fraction", type=float, default=None,
                        help="Estimated malicious client fraction. Sizes f for krum/multi_krum/"
                             "bulyan, and arms the breakdown-point guard. Default: 0.0")
    parser.add_argument("--centered-clip-tau", type=float, default=None,
                        help="Clipping radius for centered_clip; must be comparable to a typical "
                             "honest update norm. Default: 1.0")
    parser.add_argument("--training-arm", type=str, default=None,
                        help="Training arm: FULL (default) or FROZEN_HEAD. Must be declared in the "
                             "recipe's supported_arms. Omitted resolves to FULL, so existing "
                             "invocations are unchanged.")
    parser.add_argument("--seed", type=int, default=None, help="Global run seed for torch/numpy/random; omitted => a fresh seed is generated at startup and recorded on the eval card")
    parser.add_argument("--aggregation", type=str, default="FFA_LORA", choices=["FFA_LORA", "FEDIT"], help="LoRA aggregation sub-mode (LLM_LORA only)")
    # FR-13 + SE-11: central differential privacy for FedLoRA (default OFF). Noise is calibrated
    # from EITHER a raw noise multiplier z (--dp-noise-multiplier) OR an ε budget
    # (--dp-target-epsilon + --dp-delta + --dp-rounds, solved to z inside FedLoRA via the RDP
    # accountant). Exactly one of the two — FedLoRA enforces it.
    parser.add_argument("--dp-enabled", action="store_true", help="Enable central differential privacy on FedLoRA aggregation (FedLoRA only)")
    parser.add_argument("--dp-clip-norm", type=float, default=None, help="DP L2 clip bound S applied to each client's adapter delta (required with --dp-enabled)")
    parser.add_argument("--dp-noise-multiplier", type=float, default=None, help="DP Gaussian noise multiplier z; per-coordinate std is z*S/N (mutually exclusive with --dp-target-epsilon)")
    parser.add_argument("--dp-seed", type=int, default=None, help="DP noise RNG seed for reproducibility/testing; omit in production for fresh entropy")
    parser.add_argument("--dp-target-epsilon", type=float, default=None, help="DP privacy budget ε; FedLoRA solves the noise multiplier z from it via the RDP accountant (requires --dp-delta and --dp-rounds; mutually exclusive with --dp-noise-multiplier)")
    parser.add_argument("--dp-delta", type=float, default=None, help="DP δ for the accountant (required with --dp-target-epsilon)")
    parser.add_argument("--dp-num-clients", type=int, default=None, help="Enrolled client population N for the accountant's subsampling rate q = cohort/N (omit => q=1, conservative no-amplification assumption)")
    parser.add_argument("--dp-rounds", type=int, default=None, help="Round count T the ε budget is accounted over (required with --dp-target-epsilon)")
    parser.add_argument("--dp-adjacency", choices=["add-remove", "replace-one", "add_remove", "replace_one"], default="add-remove",
                        help="Neighbour relation the accounted ε refers to: add-remove (a client's update vs. none, "
                             "the DP-FedAvg convention) or replace-one (vs. any other client's update; doubles the noise)")
    parser.add_argument("--dp-sampling-rate", type=float, default=None,
                        help="Poisson client subsampling rate q in (0, 1] for DP accounting")
    parser.add_argument("--dp-allow-sampled-opt-in", action="store_true",
                        help="Explicit opt-in required with --dp-sampling-rate when using --strategy robust --dp-enabled --dp-adjacency add-remove")
    parser.add_argument("--strict-dp-ledger", action=argparse.BooleanOptionalAction, default=None,
                        help="Censor un-noised per-round statistics under central DP (default: True under robust+DP)")
    parser.add_argument("--head-init", choices=["default", "zero"], default="default",
                        help="Initial global head: default (the model's own init) or zero (zero the output layer "
                             "of a FROZEN_HEAD/OVA_LP head; data-independent, recommended under DP)")
    parser.add_argument("--dp-accountant", choices=["rdp", "gdp"], default="rdp",
                        help="How the noise multiplier and ε relate: rdp (Rényi DP, an upper bound) or gdp (exact "
                             "Gaussian-DP composition; needs q=1, which live runs always have, and less noise)")
    parser.add_argument("--subspace-dim", type=int, default=None,
                        help="Intrinsic subspace dimension k for Subspace Differential Privacy (k << d)")
    parser.add_argument("--subspace-seed", type=int, default=42,
                        help="Base seed for deterministic round-synchronized subspace orthonormal basis generation")
    parser.add_argument("--task-type", type=str, default="SEQ_CLASSIFICATION", choices=["SEQ_CLASSIFICATION", "CAUSAL_LM"], help="LLM_LORA task type (generative vs classification)")
    parser.add_argument("--init-from-pretrained", action="store_true",
                        help="Record pretrained-foundation initialization provenance (V20)")
    parser.add_argument("--base-ref-sha256", type=str, default=None,
                        help="Optional SHA-256 digest of the base registry model reference")
    parser.add_argument("--derivation-spec", type=str, default=None,
                        help="Optional JSON/string derivation specification for artifact lineage")
    parser.add_argument("--dataset", type=str, default="cb", choices=["cb", "sst2", "ecg"], help="Dataset")
    return parser


def resolve_run_seed(args) -> int:
    """DA-3: pin the run to a concrete seed and seed every RNG the trainer touches.

    ``--seed`` is optional on the CLI; when the caller omits it a fresh seed is drawn from the
    OS CSPRNG instead of leaving it None — the eval card must always record the exact integer
    the run was seeded with, or the run isn't reproducible. The resolved value is written back
    onto ``args.seed`` so build_eval_card commits the seed that actually seeded the RNGs.

    Deliberately independent of ``--dp-seed``: that knob seeds only the DP noise RNG inside
    FedLoRA (fresh entropy in production by design); this one governs the global
    random/numpy/torch state.
    """
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = secrets.randbelow(2**31)
    args.seed = seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logging.info("Run seed resolved to %d (random/numpy/torch seeded; pass --seed %d to reproduce)", seed, seed)
    return seed


def main():
    args = build_arg_parser().parse_args()
    resolve_fedopt_settings(args)
    resolved_device = resolve_device(getattr(args, "device", "auto"))
    _stop_event.clear()
    installed_sigterm = False
    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(_signum, _frame):
            _stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True
    try:
        from recovery import runtime_recovery
        with runtime_recovery(args) as recovery:
            resolve_run_seed(args)  # Restore the original seed before any model/data initialization.
            if recovery is not None:
                args.init_model_path = str(recovery.initial_model)
            if _stop_event.is_set():
                logging.info("SIGTERM received before training start; exiting cleanly.")
                raise SystemExit(143)
            return run_training(args, recovery, resolved_device=resolved_device, stop_event=_stop_event)
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm if previous_sigterm is not None else signal.SIG_DFL)
        _stop_event.clear()


def run_training(args, recovery=None, resolved_device=None, stop_event=None):
    active_stop = _stop_event if stop_event is None else stop_event
    is_mlp = args.model_type == 'MLP'
    dataset_path, num_clients = apply_ecg_run_settings(args)

    if is_mlp:
        print(f"\n{'='*60}")
        print("MLP MODEL DETECTED - Using Hardcoded ECG Configuration")
        print(f"{'='*60}")
        print(f"  Dataset: {args.dataset}")
        print(f"  Dataset path: {dataset_path}")
        print(f"  Strategy: {args.strategy}")
        print(f"  Num clients: {num_clients}")
        print(f"{'='*60}\n")

    logging.info(f"--- Starting gRPC FedLearn Server for Project: {args.project_id} ---")

    DEVICE = resolved_device if resolved_device is not None else resolve_device(getattr(args, "device", "auto"))
    logging.info(f"Server is configured to use device: {DEVICE}")

    # Determine if LLM or MLP
    is_llm = args.model_type == 'TRANSFORMER'
    is_mlp = args.model_type == 'MLP'

    # Get dataset configuration
    if is_llm or is_mlp:
        config = get_dataset_config(args.dataset)
        print(f"\n{'='*60}")
        print(f"Federated Learning Server - {args.dataset.upper()} Dataset")
        print(f"{'='*60}")
        print("Configuration:")
        print(f"  Dataset: {args.dataset}")
        print(f"  Strategy: {args.strategy}")
        print(f"  Num rounds: {args.num_rounds}")

        if is_mlp:
            print(f"  Input dim: {config.input_dim}")
            print(f"  Hidden dim: {config.hidden_dim}")
            print(f"  Num classes: {config.num_classes}")
            print(f"  Batch size: {config.batch_size_train}")
        else:
            print(f"  Learning rate: {config.learning_rate}")
            print(f"  Num classes: {config.num_classes}")

        print(f"  Local epochs (K): {config.local_epochs}")
        print(f"  Min clients: {args.min_clients}")
        print(f"  Model: {args.model_name}")
        print(f"{'='*60}\n")

    # Load model architecture. LLM_LORA builds its peft eval model lazily once and caches it.
    net = None if args.model_type.upper() == "LLM_LORA" else get_model(args.model_type, args.model_name, DEVICE)

    # Load initial parameters.
    # BA-11: read INITIAL global weights from the registry head when the backend resolved one
    # (--init-model-path, a continued run); otherwise from --model-path (a first run / LoRA). --model-path
    # stays the WRITE target either way, so the immutable content-addressed registry blob is never clobbered.
    init_path = args.init_model_path if args.init_model_path else args.model_path
    initial_parameters = OrderedDict()
    _n_withheld = 0          # bound before the try: the eval closure reads it on every path
    # Bound before the try so the save-time merge can never hit an unbound local on an early-exit
    # or exception path. merge_non_federated treats None as "nothing withheld" and is the identity.
    full_initial_parameters = None
    try:
        if not os.path.exists(init_path):
            logging.error(f"Init model path not found: {init_path}")
            exit(1)

        with np.load(init_path, allow_pickle=False) as npzfile:
            for key in npzfile.files:
                value = npzfile[key]
                if isinstance(value, np.ndarray):
                    original_key = key.replace('__DOT__', '.')
                    initial_parameters[original_key] = torch.from_numpy(value)
                else:
                    logging.warning(f"Skipping invalid key {key} of type {type(value)}")

        if not initial_parameters:
            logging.error(f"No valid model parameters found in {init_path}")
            exit(1)

        logging.info(f"Initial model parameters loaded from {init_path}.")

        # P1: restrict the FEDERATED set to the arm's trainable subset.
        #
        # The .npz deliberately keeps the FULL model -- the frozen backbone has to stay recoverable
        # -- so the arm is applied here rather than at save time. The server must federate exactly
        # what the clients send: client.py returns trainable_state(net) for a subset arm, so a
        # server holding the full state_dict would have d_server > d_client and, for DeComFL, the
        # shared-seed perturbation z would silently misalign (see estimators.params.trainable_state).
        # Clients load the aggregated subset non-strict onto their local full model, which is what
        # keeps the frozen backbone local and off the wire.
        # Drop what the wire cannot carry, BEFORE the arm filter, so the server's federated set
        # matches the client's exactly. Same helper on both sides -- two filters would drift, and
        # a server/client disagreement about which tensors are federated is this codebase's most
        # repeated failure. The withheld tensors stay in full_initial_parameters and are merged
        # back at save time, so the saved model is still complete.
        from fedlearn.estimators.params import federable_state, non_federable_names
        _withheld = non_federable_names(initial_parameters)
        _n_withheld = len(_withheld)
        if _withheld:
            logging.info(
                f"Withholding {len(_withheld)} non-float32 tensor(s) from the federated set "
                f"(kept local, restored at save): {_withheld[:4]}"
                f"{' ...' if len(_withheld) > 4 else ''}")

        args.training_arm = recipes.validate_arm(args.model_type, args.training_arm)
        # Keep the FULL set so the non-federated parameters can be merged back at save time.
        # Without this the frozen backbone exists nowhere after the filter, and writing the global
        # model to --model-path destroys the only copy (see merge_non_federated).
        full_initial_parameters = OrderedDict(initial_parameters)
        initial_parameters = federable_state(initial_parameters)
        _prefixes = recipes.trainable_prefixes(args.model_type, args.training_arm)
        if _prefixes is not None:
            _pre = tuple(_prefixes)
            _kept = OrderedDict((k, v) for k, v in initial_parameters.items()
                                if k.startswith(_pre))
            if not _kept:
                logging.error(
                    f"Training arm {args.training_arm} with prefixes {list(_pre)} matched NO key in "
                    f"{init_path}; the federated set would be empty. Keys: "
                    f"{list(initial_parameters)[:8]}")
                exit(1)
            logging.info(
                f"Arm {args.training_arm}: federating {len(_kept)}/{len(initial_parameters)} keys "
                f"(prefixes={list(_pre)}); the rest stays local as the frozen backbone.")
            initial_parameters = _kept

        try:
            initial_parameters = apply_head_init(args, initial_parameters, full_initial_parameters)
        except ValueError as e:
            logging.error("Head initialisation rejected: %s", e)
            sys.exit(1)

        logging.info(f"\n{'='*60}")
        logging.info("LOADED PARAMETERS FROM .NPZ FILE")
        logging.info(f"{'='*60}")
        logging.info(f"Total parameters loaded: {len(initial_parameters)}")


        if args.model_type.upper() == "TRANSFORMER":
            if 'score.weight' in initial_parameters:
                logging.info(f"score.weight found: shape {initial_parameters['score.weight'].shape}")
                if initial_parameters['score.weight'].shape[0] != 3:
                    logging.warning(f"Unexpected score.weight classes: {initial_parameters['score.weight'].shape[0]} (expected 3)")
            else:
                logging.warning("score.weight not present in TRANSFORMER parameters")

            if 'score.bias' in initial_parameters:
                logging.info(f"score.bias found: shape {initial_parameters['score.bias'].shape}")

        logging.info("\nFirst 10 parameter keys:")
        for i, key in enumerate(list(initial_parameters.keys())[:10]):
            logging.info(f"  {i+1}. {key}: {initial_parameters[key].shape}")

        logging.info("\nLast 5 parameter keys:")
        for i, key in enumerate(list(initial_parameters.keys())[-5:]):
            logging.info(f"  {i+1}. {key}: {initial_parameters[key].shape}")

        logging.info(f"{'='*60}\n")

    except Exception as e:
        logging.error(f"Failed to load model parameters from {args.model_path}. Reason: {e}", exc_info=True)
        exit(1)

    # Load test data for server-side evaluation
    is_llm_lora = args.model_type == 'LLM_LORA'
    is_causal = is_llm_lora and args.task_type.upper() == "CAUSAL_LM"
    test_loader = load_evaluation_data(args, is_llm=is_llm,
                                       num_clients=config.num_clients if is_mlp else num_clients,
                                       dataset_path=dataset_path)

    # --- Benchmark suite: per-round rich-metric capture. Additive side-channel;
    # the existing RoundResult flow (loss/accuracy POST) is left untouched. The
    # records collected here are POSTed to /api/internal/benchmarks/{projectId}. ---
    benchmark_records: list = []
    round_clock = {"last": time.time()}
    try:
        _bench_classes = (recipes.get_recipe(args.model_type).classes
                          if recipes.is_recipe(args.model_type) else None)
    except Exception:
        _bench_classes = None
    _bench_num_classes = len(_bench_classes) if _bench_classes else None
    # Per-recipe accuracy target → time-to-target-accuracy (TTA) in the run
    # summary. Mirrors the dataset targets used in the training summary below.
    _bench_target = benchmark_accuracy_target(args)
    _llm_lora_eval_cache: dict = {"net": None}

    # Define server-side evaluation function
    def server_side_evaluate(server_round: int, parameters: OrderedDict[str, torch.Tensor]) -> tuple[float, dict]:
        """
        Evaluate the aggregated model on the server's test dataset.
        """
        if args.model_type.upper() == 'TINYNET_GOLDEN':
            return 0.0, {"accuracy": 0.0, "note": "eval skipped (no golden eval dataset)"}

        print(f"\n{'='*60}")
        print(f"Round {server_round} - Server-side Evaluation")
        print(f"{'='*60}")

        eval_start = time.time()
        all_preds: list = []
        all_labels: list = []
        all_scores: list = []
        causal_correct = 0
        causal_total = 0

        memory_guard_mod.maybe_empty_cache()

        if is_llm_lora:
            import recipes as _recipes
            from peft import set_peft_model_state_dict
            if _llm_lora_eval_cache["net"] is None:
                _llm_lora_eval_cache["net"] = _recipes.get_recipe("LLM_LORA").build_model(
                    DEVICE, model_name=args.model_name, aggregation=args.aggregation, task_type=args.task_type)
            eval_net = _llm_lora_eval_cache["net"]
            set_peft_model_state_dict(eval_net, OrderedDict((k, v.clone()) for k, v in parameters.items()))
            eval_net.to(DEVICE)
            eval_net.eval()
        else:
            _strict = evaluation_load_is_strict(args.model_type,
                                                getattr(args, "training_arm", None),
                                                withheld=_n_withheld)
            net.load_state_dict(parameters, strict=_strict)
            net.to(DEVICE)
            net.eval()
            eval_net = net

        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0
        criterion = torch.nn.CrossEntropyLoss()

        with torch.inference_mode():
            for batch_idx, batch in enumerate(test_loader):
                if batch_idx == 0:
                    logging.info("[EVAL DEBUG] First test batch: type=%s keys=%s",
                                 type(batch), list(batch.keys()) if hasattr(batch, 'keys') else 'N/A')
                if hasattr(batch, 'data'):  # BatchEncoding has a .data attribute
                    batch = dict(batch)
                try:
                    if is_llm or is_llm_lora:
                        if isinstance(batch, dict):
                            if 'labels' not in batch:
                                raise KeyError(f"LLM batch is dict but missing 'labels' key. Available keys: {list(batch.keys())}")
                            batch = {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}
                            outputs = eval_net(**batch)
                            loss = outputs.loss
                            logits = outputs.logits
                            labels = batch["labels"]
                        elif isinstance(batch, (tuple, list)) and len(batch) == 2:
                            inputs, labels = batch
                            if isinstance(inputs, dict):
                                inputs = {k: v.to(DEVICE, non_blocking=True) for k, v in inputs.items()}
                                labels = labels.to(DEVICE, non_blocking=True)
                                outputs = eval_net(**inputs, labels=labels)
                                loss = outputs.loss
                                logits = outputs.logits
                            else:
                                raise ValueError(f"Expected LLM inputs to be dict, got {type(inputs)}")
                        else:
                            raise ValueError(f"Unexpected LLM batch format: {type(batch)}")
                    elif is_mlp:
                        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
                            raise ValueError(f"Expected MLP batch to be (features, labels) tuple, got {type(batch)}")
                        features, labels = batch
                        features = features.to(DEVICE, non_blocking=True)
                        labels = labels.to(DEVICE, non_blocking=True)
                        outputs = eval_net(features)
                        loss = criterion(outputs, labels)
                        logits = outputs
                    else:
                        if isinstance(batch, dict):
                            if 'img' not in batch or 'label' not in batch:
                                raise KeyError(f"CNN batch missing keys. Available: {list(batch.keys())}")
                            images = batch["img"].to(DEVICE, non_blocking=True)
                            labels = batch["label"].to(DEVICE, non_blocking=True)
                        elif isinstance(batch, (tuple, list)) and len(batch) == 2:
                            images, labels = batch
                            images = images.to(DEVICE, non_blocking=True)
                            labels = labels.to(DEVICE, non_blocking=True)
                        else:
                            raise ValueError(f"Unexpected CNN batch format: {type(batch)}")
                        outputs = eval_net(images)
                        loss = criterion(outputs, labels)
                        logits = outputs

                    total_loss += loss.item()
                    num_batches += 1

                    # Causal-LM token accuracy: shifted next-token match over the
                    # non-padding (label != -100) targets.
                    if is_causal and hasattr(logits, "dim") and logits.dim() == 3:
                        shift_pred = logits[..., :-1, :].argmax(dim=-1)
                        shift_labels = labels[..., 1:]
                        tok_mask = shift_labels != -100
                        causal_correct += int((shift_pred[tok_mask] == shift_labels[tok_mask]).sum().item())
                        causal_total += int(tok_mask.sum().item())

                    if not is_causal:
                        # Calculate accuracy
                        predictions = torch.argmax(logits, dim=-1)
                        correct += (predictions == labels).sum().item()
                        total += labels.size(0)
                        # Accumulate for the rich classification benchmark.
                        all_preds.extend(predictions.detach().cpu().tolist())
                        all_labels.extend(labels.detach().cpu().tolist())
                        try:
                            all_scores.append(torch.softmax(logits.detach().float(), dim=-1).cpu().numpy())
                        except Exception:
                            pass

                        if batch_idx == 0 and (is_llm or is_llm_lora):
                            logging.info(f"  Logits shape: {logits.shape}")
                            logging.info(f"  Predictions: {predictions[:5]}")
                            logging.info(f"  True labels: {labels[:5]}")
                            logging.info(f"  Batch correct: {(predictions == labels).sum().item()}/{labels.size(0)}")

                except Exception as e:
                    logging.error(f"Error processing batch {batch_idx}: {e}")
                    logging.error(f"Batch type: {type(batch)}")
                    if isinstance(batch, dict):
                        logging.error(f"Batch keys: {list(batch.keys())}")
                    raise

        # Average loss per batch (not per sample)
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        if is_causal:
            ppl = perplexity_from_loss(avg_loss)
            print("Results:")
            print(f"  Loss: {avg_loss:.4f}")
            print(f"  Perplexity: {ppl:.2f}")
            logging.info(f"CAUSAL_LM eval round={server_round} loss={avg_loss:.4f} ppl={ppl:.2f}")
            print(f"{'='*60}\n")
            memory_guard_mod.maybe_empty_cache()
            # Rich benchmark record (generative).
            _bq = benchmarks.generative_metrics(
                avg_loss,
                correct_tokens=(causal_correct if causal_total else None),
                total_tokens=(causal_total or None),
            )
            _bs = benchmarks.model_size(parameters)
            _now = time.time()
            benchmark_records.append(benchmarks.build_round_record(
                server_round, model_type=args.model_type, task_type=args.task_type,
                quality=_bq, loss=avg_loss,
                round_duration_ms=int((_now - round_clock["last"]) * 1000),
                eval_duration_ms=int((time.time() - eval_start) * 1000),
                param_count=_bs["paramCount"], model_size_mb=_bs["modelSizeMb"],
                client_count=getattr(args, "min_clients", None),
            ))
            round_clock["last"] = _now
            return avg_loss, {"perplexity": ppl}
        accuracy = 100.0 * correct / total if total > 0 else 0.0

        print("Results:")
        print(f"  Loss: {avg_loss:.4f}")
        print(f"  Accuracy: {accuracy:.2f}% ({correct}/{total})")

        # Emit JSON structure for frontend LogViewer.tsx telemetry over WebSocket
        print(json.dumps({
            "level": "INFO",
            "serverRound": server_round,
            "loss": avg_loss,
            "accuracy": accuracy / 100.0,
            "message": f"[Telemetry] Round {server_round} Aggregation Complete: Loss {avg_loss:.4f}, Acc {accuracy/100.0:.4f}"
        }))

        # Compare to target for different datasets
        if is_llm:
            if args.dataset == "cb":
                target = 75.0
                status = "✓ ACHIEVED" if accuracy >= target else "✗ Below target"
                print(f"  Target (DeComFL): {target:.2f}% {status}")
            elif args.dataset == "sst2":
                target = 85.0
                status = "✓ ACHIEVED" if accuracy >= target else "✗ Below target"
                print(f"  Target (DeComFL): {target:.2f}% {status}")
        elif is_mlp and args.dataset == "ecg":
            target = 80.0
            status = "✓ ACHIEVED" if accuracy >= target else "✗ Below target"
            print(f"  Target (DeComFL): {target:.2f}% {status}")

        print(f"{'='*60}\n")

        # Sample while this round's work is still on the device; reporting happens after training ends.
        round_gpu_utilization = _sample_server_gpu_utilization()

        # Clear GPU memory after evaluation
        memory_guard_mod.maybe_empty_cache()

        # Rich benchmark record (classification): precision/recall/F1 (macro/micro/
        # weighted), MCC, per-class table, confusion matrix, + system metrics.
        _bench_scores = None
        if all_scores:
            try:
                _bench_scores = np.vstack(all_scores)
            except Exception:
                _bench_scores = None
        _bq = benchmarks.classification_metrics(
            all_labels, all_preds, y_score=_bench_scores,
            num_classes=_bench_num_classes, class_names=_bench_classes,
        )
        nih_metrics = None
        if args.model_type == "NIH_PNEUMONIA_CNN":
            from nih_runtime import binary_metrics
            nih_metrics = binary_metrics(all_labels, _bench_scores[:, 1])
            _bq["balancedAccuracy"] = nih_metrics["balanced_accuracy"]
            _bq["rocAuc"] = nih_metrics["auroc"]
            args.nih_evaluation_provenance = test_loader.dataset.provenance
        _bq["loss"] = round(float(avg_loss), 6)
        _bs = benchmarks.model_size(parameters)
        _now = time.time()
        benchmark_records.append(benchmarks.build_round_record(
            server_round, model_type=args.model_type,
            task_type=(args.task_type if is_llm_lora else None),
            quality=_bq, loss=avg_loss,
            round_duration_ms=int((_now - round_clock["last"]) * 1000),
            eval_duration_ms=int((time.time() - eval_start) * 1000),
            param_count=_bs["paramCount"], model_size_mb=_bs["modelSizeMb"],
            client_count=getattr(args, "min_clients", None),
            target_accuracy=_bench_target,
            extra=nih_benchmark_metrics(nih_metrics) if nih_metrics is not None else None,
        ))
        round_clock["last"] = _now

        metrics = {"accuracy": accuracy, "gpu_utilization": round_gpu_utilization}
        if nih_metrics is not None:
            metrics.update({key: value for key, value in nih_metrics.items() if key != "accuracy"})
        return avg_loss, metrics

    # LLM_LORA does not support DeComFL — the zeroth-order path requires a flat
    # float-vector parameter space that is incompatible with adapter-only sync.
    if args.model_type.upper() == "LLM_LORA" and args.strategy.lower() == "decomfl":
        logging.error("LLM_LORA does not support the DeComFL strategy (use FedAvg/FedLoRA).")
        sys.exit(1)

    # Create strategy based on user selection (dispatch extracted to select_strategy for testability)
    strategy = select_strategy(args, initial_parameters, server_side_evaluate)

    # Start gRPC server
    server_address = f"{bind_address}:{args.port}"
    logging.info(f"Starting FedLearn gRPC server on {server_address}...")

    if recovery is not None:
        recovery.validate_inputs()

    if active_stop.is_set():
        logging.info("SIGTERM received before gRPC server start; exiting cleanly.")
        raise SystemExit(143)

    history, final_parameters = fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(
            num_rounds=args.num_rounds,
            secure_aggregation=getattr(args, "secure_aggregation", False),
            secure_agg_threshold=getattr(args, "secure_agg_threshold", 2),
            **(recovery.server_options() if recovery is not None else {}),
        ),
        strategy=strategy,
    )

    if active_stop.is_set():
        logging.info("SIGTERM received; exiting before model publication or completion callbacks.")
        raise SystemExit(143)

    if not final_parameters:
        raise RuntimeError('Federated training ended without a completed model; no artifact or completion callback will be emitted.')

    logging.info("--- Federated Learning session complete. ---")

    private_telemetry_redacted = is_strategy_privacy_protected(
        strategy,
        secure_aggregation=bool(getattr(args, "secure_aggregation", False)),
    )

    # Print training summary
    if history:
        print("\n" + "="*60)
        print(" " * 20 + "Training Summary")
        print("="*60)

        if history and history[0][1]:
            first_round_metrics = history[0][1]
            redacted_keys = {"timings", "orig_norms", "client_metrics"} if private_telemetry_redacted else set()
            metric_keys = [k for k in sorted(first_round_metrics.keys()) if k not in redacted_keys]

            # Print header
            header = f"| {'Round':<5} |"
            for key in metric_keys:
                header += f" {key.capitalize():<12} |"
            print(header)
            print(f"|{'-'*7}|" + f"{'-'*14}|" * len(metric_keys))

            # Print rows
            for r, metrics in history:
                row = f"| {r:<5} |"
                for key in metric_keys:
                    value = metrics.get(key, 'N/A')
                    if isinstance(value, float):
                        row += f" {value:<12.6f} |"
                    else:
                        row += f" {str(value):<12} |"
                print(row)

            print("="*60)

            # Print final results
            if history:
                final_round, final_metrics = history[-1]
                final_accuracy = final_metrics.get('accuracy', 0.0)
                print(f"\nFinal Results (Round {final_round}):")
                print(f"  Accuracy: {final_accuracy:.2f}%")

                if is_llm:
                    if args.dataset == "cb":
                        target = 75.0
                        status = "✓ TARGET ACHIEVED" if final_accuracy >= target else f"✗ {target - final_accuracy:.2f}% below target"
                        print(f"  Target: {target:.2f}% {status}")
                    elif args.dataset == "sst2":
                        target = 85.0
                        status = "✓ TARGET ACHIEVED" if final_accuracy >= target else f"✗ {target - final_accuracy:.2f}% below target"
                        print(f"  Target: {target:.2f}% {status}")
                elif is_mlp and args.dataset == "ecg":
                    target = 80.0
                    status = "✓ TARGET ACHIEVED" if final_accuracy >= target else f"✗ {target - final_accuracy:.2f}% below target"
                    print(f"  Target: {target:.2f}% {status}")

    # Save final model
    if final_parameters:
        logging.info("--- Saving final global model to .npz format... ---")
        save_path = args.model_path

        # Restore whatever the arm withheld from federation, so what lands on disk is a COMPLETE
        # model -- the aggregated head over the frozen backbone the run actually trained against.
        # A subset arm's global model is the head alone; saving that directly overwrote the only
        # full copy with a 2-key file and destroyed the backbone. Identity for the FULL arm.
        model_to_save = merge_non_federated(final_parameters, full_initial_parameters)
        if len(model_to_save) != len(final_parameters):
            logging.info(
                f"Arm {getattr(args, 'training_arm', 'FULL')}: merged "
                f"{len(model_to_save) - len(final_parameters)} non-federated parameter(s) back for "
                f"saving; the .npz keeps the complete model ({len(model_to_save)} keys).")

        params_to_save = {
            key.replace('.', '__DOT__'): tensor.cpu().numpy()
            for key, tensor in model_to_save.items()
        }

        save_final_model(save_path, params_to_save)
        logging.info(f"Final model weights successfully saved to: {save_path}")

        # DA-2/DA-3: register this run's final model as a versioned, content-addressed artifact
        # (write-new-not-overwrite) with an eval card built from the honest server-side evaluation
        # (final-round metrics + config; SE-11 adds the accounted-(ε, δ) DP trace when the strategy
        # ran with DP). Non-fatal; the legacy .npz write above is unchanged.
        eval_card = None
        try:
            transcript_sha256, checkpoint_sha256 = _collect_provenance_digests(
                recovery, private_run=private_telemetry_redacted
            )
            eval_card = build_eval_card(
                args,
                history,
                strategy,
                transcript_sha256=transcript_sha256,
                checkpoint_sha256=checkpoint_sha256,
            )
        except Exception as _e:
            logging.warning("Could not build eval card: %s", _e)
        if args.model_type == "LLM_LORA":
            _emit_and_register_lora_bundle(args.project_id, args.model_type, args.model_name,
                                           final_parameters, save_path, eval_card=eval_card)
        else:
            _register_model_artifact(args.project_id, args.model_type, save_path,
                                     base_model_ref=args.model_name, eval_card=eval_card)
    else:
        logging.warning("--- No final model parameters to save. ---")


    # Report results via the internal callback endpoint (guarded by X-Internal-Key).
    results_url = f"{BACKEND_URL}/api/internal/results/{args.project_id}"
    try:
        headers = _internal_headers()
    except RuntimeError as e:
        logging.error("Cannot report round results: %s", e)
        headers = None

    if history and headers is not None:
        for r, metrics in history:
            # The evaluate_fn returns accuracy as a percentage (e.g. 52.74)
            # The database / frontend expects a decimal for precision (e.g. 0.5274)
            decimal_accuracy = (float(metrics["accuracy"]) / 100.0
                                if metrics.get("accuracy") is not None else None)

            timings = {} if private_telemetry_redacted else (metrics.get("timings") or {})
            result_payload = {
                "serverRound": r,
                "loss": float(metrics.get("loss", 0.0)),
                "accuracy": decimal_accuracy,
                "gpuUtilization": float(metrics.get("gpu_utilization", 0.0)),
                "timeDataLoadingS": timings.get("time_data_loading_s"),
                "timeForwardBackwardS": timings.get("time_forward_backward_s"),
                "timeOptimizerStepS": timings.get("time_optimizer_step_s"),
                "timeWireEncodeS": timings.get("time_wire_encode_s"),
                "timeAggregationS": timings.get("time_aggregation_s"),
                "timeWireDecodeS": timings.get("time_wire_decode_s"),
                "timeEvalS": timings.get("time_eval_s"),
            }
            try:
                res = requests.post(results_url, json=result_payload, headers=headers, timeout=30)
                res.raise_for_status()
                logging.info(f"Successfully reported results for round {r}")
            except Exception as e:
                logging.error(f"Failed to report results for round {r}: {e}")

    # Report the rich per-round benchmark records to the benchmark ingest. This is
    # additive and independent of the RoundResult flow above; failures are non-fatal
    # so a benchmarking outage never aborts a real federated run.
    bench_url = f"{BACKEND_URL}/api/internal/benchmarks/{args.project_id}"
    if benchmark_records and headers is not None:
        history_timings = (
            {}
            if private_telemetry_redacted
            else {r: metrics.get("timings") for r, metrics in (history or []) if metrics.get("timings")}
        )
        ok = 0
        for rec in benchmark_records:
            round_num = rec.get("serverRound")
            if round_num in history_timings:
                extra = rec.get("extraMetrics") or {}
                extra["timings"] = history_timings[round_num]
                rec["extraMetrics"] = extra
            try:
                res = requests.post(bench_url, json=rec, headers=headers, timeout=30)
                res.raise_for_status()
                ok += 1
            except Exception as e:
                logging.error("Failed to report benchmark for round %s: %s", rec.get("serverRound"), e)
        logging.info("Reported %d/%d benchmark round record(s)", ok, len(benchmark_records))

    # Mark project as completed. Uses the internal endpoint
    # (POST /api/internal/results/{id}/finished) so the FL-server task does not
    # need a user JWT.
    project_complete_url = f"{BACKEND_URL}/api/internal/results/{args.project_id}/finished"
    if headers is not None:
        try:
            response = requests.post(project_complete_url, headers=headers, timeout=30)
            response.raise_for_status()
            logging.info("Project marked as finished (status=%s)", response.status_code)
        except requests.exceptions.RequestException as e:
            logging.error("Failed to mark project as finished: %s", e)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Server] Shutdown requested by user.")
    except Exception:
        logging.critical("An unhandled exception occurred in the main function.", exc_info=True)
        exit(1)
