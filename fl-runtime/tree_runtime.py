"""Platform entry points for the hardened CPU XGBoost workload."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import threading

import grpc
import numpy as np
import requests

from fedlearn.communication.generated import execution_contract_pb2 as c, tree_pb2 as p
from fedlearn.security.identity import partition_extractor_from_env
from fedlearn.security.interceptor import interceptor_from_env
from fedlearn.security.tls import check_server_tls_policy
from fedlearn.tree.contract import contract_task_spec, validate_contract
from fedlearn.tree.coordinator import TreeCoordinator
from fedlearn.tree.model import (
    MAX_TREE_DEPTH,
    _xgb,
    extract_model_metadata,
    initial_model,
    load_model,
    predict_model,
    validate_model,
)
from fedlearn.tree.schema import MODEL_SCHEMAS, STRATEGY_CODECS, SUPPORTED_OBJECTIVES, model_schema
from fedlearn.tree.transport import add_tree_services


class _InputError(ValueError):
    """Distinguishes caller input validation errors from internal checkpoint/runtime errors."""


def _base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-type", choices=["XGBOOST"], required=True)
    parser.add_argument("--model-name", choices=[*MODEL_SCHEMAS, "custom"], required=True)
    parser.add_argument("--feature-names", help="Comma-separated ordered feature names when --model-name=custom")
    return parser


def _resolve_feature_names(args, *, allow_from_model: bool = False, model_features=None):
    custom = [part.strip() for part in args.feature_names.split(",")] if getattr(args, "feature_names", None) else None
    if args.model_name == "custom":
        if custom is None and allow_from_model and model_features is not None:
            custom = list(model_features)
        return model_schema("custom", custom_features=custom)
    return model_schema(args.model_name)


def init_main() -> int:
    parser = _base_parser("Initialize the zero-tree XGBoost ensemble")
    parser.add_argument("--optimizer", choices=["TreeBoosting"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pretrain-epochs", type=int, choices=[0], default=0)
    parser.add_argument(
        "--task-type",
        choices=["SEQ_CLASSIFICATION", "VECTOR_CLASSIFICATION", "REGRESSION"],
        default="SEQ_CLASSIFICATION",
    )
    parser.add_argument("--objective", choices=list(SUPPORTED_OBJECTIVES), default="binary:logistic")
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--base-score", type=float, default=0.5)
    args = parser.parse_args()

    names = _resolve_feature_names(args)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    init_json = initial_model(
        feature_names=names,
        objective=args.objective,
        num_classes=args.num_classes,
        base_score=args.base_score,
    )
    path.write_bytes(bytes(load_model(init_json, max_depth=MAX_TREE_DEPTH).save_raw(raw_format="ubj")))
    print(f"Initialized XGBoost 3.4.1 model ({args.objective}) with zero trained trees", flush=True)
    return 0


def read_checkpoint(path, *, feature_names=None):
    raw = Path(path).read_bytes()
    if not 0 < len(raw) <= 16 * 1024 * 1024:
        raise ValueError("tree checkpoint exceeds byte limit")
    booster = _xgb().Booster(params={"device": "cpu", "nthread": 1})
    booster.load_model(bytearray(raw))
    validate_model(
        bytes(booster.save_raw(raw_format="json")),
        feature_names=feature_names,
        objective=None,
        num_classes=None,
        base_score=None,
        max_depth=MAX_TREE_DEPTH,
    )
    return booster


def _coerce_inference_vector(raw_values, expected_len: int, *, missing_policy: str) -> list[float]:
    if not isinstance(raw_values, list) or len(raw_values) != expected_len:
        raise _InputError(
            f"XGBoost input requires {expected_len} float32 values in the preset feature order"
        )
    f32_max = float(np.finfo(np.float32).max)
    parsed: list[float] = []
    for item in raw_values:
        if item is None and missing_policy == "allow":
            parsed.append(float("nan"))
            continue
        if isinstance(item, str) and missing_policy == "allow" and item.strip().lower() in ("nan", "na", "null", ""):
            parsed.append(float("nan"))
            continue
        if type(item) not in (float, int):
            raise _InputError(
                f"XGBoost input requires {expected_len} numeric float32 values in the preset feature order"
            )
        val = float(item)
        if math.isnan(val):
            if missing_policy != "allow":
                raise _InputError(
                    f"XGBoost input requires {expected_len} finite float32 values in the preset feature order"
                )
            parsed.append(val)
            continue
        if not math.isfinite(val) or abs(val) > f32_max:
            raise _InputError(
                f"XGBoost input requires {expected_len} finite float32 values in the preset feature order"
            )
        parsed.append(val)
    return parsed


def infer_main() -> int:
    parser = _base_parser("Infer from a registered XGBoost ensemble")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--in", dest="input_path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--task-type",
        choices=["SEQ_CLASSIFICATION", "VECTOR_CLASSIFICATION", "REGRESSION"],
        default="SEQ_CLASSIFICATION",
    )
    parser.add_argument("--missing-policy", choices=["reject", "allow"], default="reject")
    parser.add_argument("--classes", help="Comma-separated class labels for multiclass ensembles")
    args = parser.parse_args()

    out_path = Path(args.out)
    try:
        names = None if args.model_name == "custom" and not args.feature_names else _resolve_feature_names(args)
        booster = read_checkpoint(args.model_path, feature_names=names)
        meta = extract_model_metadata(bytes(booster.save_raw(raw_format="json")), max_depth=MAX_TREE_DEPTH)
        effective_names = meta["feature_names"]
        try:
            payload = json.loads(Path(args.input_path).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise _InputError(f"invalid inference input payload: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("kind") != "vector":
            raise _InputError("XGBoost input payload must have kind='vector'")

        values = _coerce_inference_vector(
            payload.get("values"),
            len(effective_names),
            missing_policy=args.missing_policy,
        )
        custom_classes = [c.strip() for c in args.classes.split(",")] if args.classes else None
        out = predict_model(
            booster,
            np.array([values], dtype="float32"),
            missing_policy=args.missing_policy,
            classes=custom_classes,
            max_depth=MAX_TREE_DEPTH,
        )
        if out["task_type"] == "binary":
            idx = int(out["predicted_indices"][0])
            probs = [float(v) for v in out["probabilities"][0]]
            margin = float(out["margins"][0])
            result = dict(
                ok=True,
                modelType="XGBOOST",
                predictedIndex=idx,
                predictedLabel=out["classes"][idx],
                classes=out["classes"],
                probabilities=probs,
                logits=[0, margin],
            )
        elif out["task_type"] == "multiclass":
            idx = int(out["predicted_indices"][0])
            result = dict(
                ok=True,
                modelType="XGBOOST",
                predictedIndex=idx,
                predictedLabel=out["classes"][idx],
                classes=out["classes"],
                probabilities=[float(v) for v in out["probabilities"][0]],
                logits=[float(v) for v in out["logits"][0]],
            )
        else:
            val = float(out["predictions"][0])
            result = dict(
                ok=True,
                modelType="XGBOOST",
                predictedValue=val,
                prediction=val,
            )
        out_path.write_text(json.dumps(result))
        return 0
    except _InputError as exc:
        out_path.write_text(json.dumps(dict(ok=False, errorKind="input", error=str(exc))))
        return 1
    except (ValueError, RuntimeError, OSError, TypeError) as exc:
        out_path.write_text(json.dumps(dict(ok=False, errorKind="internal", error=str(exc))))
        return 1


def _headers() -> dict[str, str]:
    key, token = os.environ.get("FEDLEARN_INTERNAL_API_KEY"), os.environ.get("FEDLEARN_INTERNAL_RUN_TOKEN")
    if not key or not token:
        raise ValueError("platform tree server requires scoped internal callback credentials")
    return {"X-Internal-Key": key, "X-Internal-Run-Token": token}


def server_main() -> int:
    parser = _base_parser("Run the platform's fixed-cohort XGBoost server")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--init-model-path")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--strategy", choices=["XgbBagging", "XgbCyclic", "XgbHist"], required=True)
    parser.add_argument("--num-rounds", type=int, required=True)
    parser.add_argument("--min-clients", type=int, required=True)
    parser.add_argument("--clients-per-round", type=int)
    parser.add_argument("--training-arm", choices=["FULL"], default="FULL")
    args = parser.parse_args()

    contract = c.ExecutionContract.FromString(
        base64.b64decode(os.environ["FEDLEARN_TREE_CONTRACT_B64"], validate=True)
    )
    validate_contract(contract, project_id=args.project_id, run_id=os.environ.get("FEDLEARN_RUN_ID"))
    task_spec = contract_task_spec(contract)

    if STRATEGY_CODECS[args.strategy] != task_spec.contribution_codec:
        raise ValueError(
            f"strategy {args.strategy!r} requires contribution_codec {STRATEGY_CODECS[args.strategy]!r}, "
            f"but contract specifies {task_spec.contribution_codec!r}"
        )
    if args.model_name == "custom":
        expected_names = _resolve_feature_names(args, allow_from_model=True, model_features=task_spec.feature_names)
    else:
        expected_names = model_schema(args.model_name)
    if task_spec.feature_names != expected_names:
        raise ValueError("tree launch model preset disagrees with the contract")
    if (
        args.num_rounds != contract.num_rounds
        or args.min_clients != contract.clients_per_round
        or (args.clients_per_round is not None and args.clients_per_round != contract.clients_per_round)
    ):
        raise ValueError("tree launch arguments disagree with the published contract")

    use_tls = check_server_tls_policy()
    if use_tls != (contract.security.transport == c.TRANSPORT_TLS_REQUIRED) or (
        os.environ.get("FEDLEARN_REQUIRE_CLIENT_AUTH") == "1"
    ) != (contract.security.client_auth == c.CLIENT_AUTH_CONNECTION_TOKEN):
        raise ValueError("tree transport/auth configuration disagrees with contract")

    from fedlearn.communication.health import (
        KEEPALIVE_SERVER_OPTIONS,
        attach_health_servicer,
        mark_not_serving,
    )

    callback_headers = _headers()
    backend = os.environ["FEDLEARN_BACKEND_URL"].rstrip("/")
    initial = Path(args.init_model_path or args.model_path).read_bytes()
    coordinator = TreeCoordinator(contract, initial)
    interceptor = interceptor_from_env()
    server = grpc.server(
        ThreadPoolExecutor(max_workers=contract.clients_per_round * 2 + 10),
        interceptors=[interceptor] if interceptor else [],
        options=[
            ("grpc.max_receive_message_length", 8 * 1024 * 1024),
            ("grpc.max_send_message_length", 32 * 1024 * 1024),
            *KEEPALIVE_SERVER_OPTIONS,
        ],
    )
    add_tree_services(server, coordinator, partition_extractor_from_env())
    health_servicer, _ = attach_health_servicer(server, ("fedlearn.tree.v1.FederatedTreeService",))
    address = f"0.0.0.0:{args.port}"
    if use_tls:
        root = os.environ.get("FEDLEARN_GRPC_ROOT_CERT")
        credentials = grpc.ssl_server_credentials(
            [
                (
                    Path(os.environ["FEDLEARN_GRPC_SERVER_KEY"]).read_bytes(),
                    Path(os.environ["FEDLEARN_GRPC_SERVER_CERT"]).read_bytes(),
                )
            ],
            root_certificates=Path(root).read_bytes() if root else None,
            require_client_auth=os.environ.get("FEDLEARN_GRPC_REQUIRE_CLIENT_AUTH") == "1",
        )
        port = server.add_secure_port(address, credentials)
    else:
        port = server.add_insecure_port(address)
    if port == 0:
        raise RuntimeError("tree server could not bind its port")

    stop_event = threading.Event()
    installed_sigterm = False
    previous_sigterm = None
    if threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(_signum, _frame) -> None:
            stop_event.set()

        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True

    path = Path(args.model_path)
    temporary = path.with_suffix(path.suffix + ".part")
    history = []
    started = False
    try:
        server.start()
        started = True
        print(f"XGBoost tree server listening on {address}; contract={coordinator.contract_id}", flush=True)
        while True:
            if stop_event.is_set():
                with coordinator.condition:
                    coordinator.state = p.TreeModel.FAILED
                    coordinator.condition.notify_all()
                mark_not_serving(health_servicer)
                return 143
            with coordinator.condition:
                coordinator.check_deadline()
                if coordinator.state == p.TreeModel.FAILED:
                    raise RuntimeError("tree run failed before finalization")
                while coordinator.completed_rounds:
                    round_number, model, updates = coordinator.completed_rounds.pop(0)
                    record = dict(
                        round=round_number,
                        model_sha256=hashlib.sha256(model).hexdigest(),
                        updates=updates,
                        trees=load_model(model, max_depth=MAX_TREE_DEPTH).num_boosted_rounds(),
                    )
                    history.append(record)
                    print(json.dumps(record), flush=True)
                if coordinator.state == p.TreeModel.FINALIZING:
                    break
                coordinator.condition.wait(0.25)

        if stop_event.is_set():
            with coordinator.condition:
                coordinator.state = p.TreeModel.FAILED
                coordinator.condition.notify_all()
            mark_not_serving(health_servicer)
            return 143

        model = load_model(coordinator.parent, max_depth=MAX_TREE_DEPTH)
        final = bytes(model.save_raw(raw_format="ubj"))
        temporary.write_bytes(final)
        temporary.replace(path)

        card = dict(
            recipe_key="XGBOOST",
            strategy=args.strategy,
            contribution_codec=task_spec.contribution_codec,
            rounds=contract.num_rounds,
            xgboost_version="3.4.1",
            feature_names=list(task_spec.feature_names),
            objective=task_spec.objective,
            missing_policy=task_spec.missing_policy,
            cohort_size=contract.clients_per_round,
            seed=str(contract.seed),
            accepted_updates=coordinator.accepted_count,
            history=history,
            evaluation="No server training or evaluation data; held-out evaluation is external",
        )
        if hasattr(coordinator, "dp_accountant") and coordinator.dp_accountant.steps:
            card["dp_privacy"] = dict(
                mechanism=coordinator.dp_accountant.mechanism,
                epsilon_spent=coordinator.dp_accountant.epsilon_spent,
                delta_spent=coordinator.dp_accountant.delta_spent,
            )
        if getattr(coordinator, "timberstrike_reports", None):
            card["timberstrike_audit"] = coordinator.timberstrike_reports[-1].to_dict()

        response = requests.post(
            f"{backend}/api/internal/projects/{args.project_id}/artifacts",
            files={"model": (path.name, final, "application/octet-stream")},
            data={"kind": "FULL_CHECKPOINT", "recipeKey": "XGBOOST", "evalCard": json.dumps(card)},
            headers=callback_headers,
            timeout=120,
        )
        response.raise_for_status()
        print("Registered tree checkpoint: " + response.text, flush=True)
        # Do not report fabricated accuracy/loss without a held-out evaluation set.
        response = requests.post(
            f"{backend}/api/internal/results/{args.project_id}/finished",
            headers=callback_headers,
            timeout=30,
        )
        response.raise_for_status()
        with coordinator.condition:
            coordinator.state = p.TreeModel.COMPLETE
            coordinator.condition.notify_all()
        stop_event.wait(2.0)
        return 0
    except Exception:
        with coordinator.condition:
            coordinator.state = p.TreeModel.FAILED
            coordinator.condition.notify_all()
        raise
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, previous_sigterm if previous_sigterm is not None else signal.SIG_DFL)
        mark_not_serving(health_servicer)
        temporary.unlink(missing_ok=True)
        if started:
            stop_ev = server.stop(1)
            if stop_ev is not None:
                stop_ev.wait()


def client_main() -> int:
    from fedlearn.tree.client import main

    return main()
