"""Tree client adapter supporting bagging, cyclic boosting, and federated histograms."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import grpc
import numpy as np

from fedlearn.communication.generated import execution_contract_pb2 as c, tree_pb2 as p, tree_pb2_grpc as rpc
from fedlearn.security.client_interceptor import maybe_wrap_channel
from .contract import contract_id, contract_task_spec, parse_contract
from .data import load_csv
from .histogram import (
    ClientHistogramBatch,
    assign_samples_to_partial_tree,
    build_feature_sketches,
    build_local_histograms,
    compute_gradients_hessians,
    encode_histogram_payload,
    encode_sketch_payload,
)
from .model import MAX_TREE_DEPTH, _xgb, canonical, load_model, train_delta, validate_model
from .schema import MODEL_SCHEMAS, STRATEGY_CODECS, model_schema

MAX_SEND_BYTES = 8 * 1024 * 1024
MAX_RECV_BYTES = 32 * 1024 * 1024


def _channel(address: str, contract):
    use_tls = os.environ.get("FEDLEARN_GRPC_USE_TLS") == "1"
    if use_tls != (contract.security.transport == c.TRANSPORT_TLS_REQUIRED):
        raise ValueError("tree client transport differs from the contract")
    if contract.security.client_auth == c.CLIENT_AUTH_CONNECTION_TOKEN and not os.environ.get("FEDLEARN_CONNECTION_TOKEN"):
        raise ValueError("tree run requires its enrollment connection token")
    options = [("grpc.max_send_message_length", MAX_SEND_BYTES), ("grpc.max_receive_message_length", MAX_RECV_BYTES)]
    if use_tls:
        def read(name: str):
            path = os.environ.get(name)
            return Path(path).read_bytes() if path else None

        credentials = grpc.ssl_channel_credentials(
            root_certificates=read("FEDLEARN_GRPC_ROOT_CERT"),
            private_key=read("FEDLEARN_GRPC_CLIENT_KEY"),
            certificate_chain=read("FEDLEARN_GRPC_CLIENT_CERT"),
        )
        channel = grpc.secure_channel(address, credentials, options=options)
    else:
        channel = grpc.insecure_channel(address, options=options)
    return channel, maybe_wrap_channel(channel)


def _call(method, request, policy):
    for attempt in range(policy.max_transient_retries + 1):
        try:
            return method(request, timeout=10)
        except grpc.RpcError as exc:
            if (
                exc.code() not in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
                or attempt == policy.max_transient_retries
            ):
                raise
            time.sleep(policy.retry_backoff_ms / 1000 * (2 ** attempt))


def _verify_initial_model(initial: bytes, contract, task_spec, first_wire_model: bytes) -> None:
    if hashlib.sha256(initial).hexdigest() != contract.tree_training.initial_model_sha256:
        raise ValueError("initial tree artifact is not the contracted model")
    booster = _xgb().Booster(params={"device": "cpu", "nthread": 1})
    booster.load_model(bytearray(initial))
    initial_json = canonical(
        validate_model(
            bytes(booster.save_raw(raw_format="json")),
            feature_names=task_spec.feature_names,
            objective=task_spec.objective,
            num_classes=task_spec.num_classes,
            base_score=task_spec.base_score,
            max_depth=task_spec.max_depth,
        )
    )
    if task_spec.contribution_codec == "xgboost-json-v1":
        if first_wire_model != initial_json:
            raise ValueError("first-round model differs from the contracted initial ensemble")
    else:
        envelope = json.loads(first_wire_model.decode("utf-8"))
        if canonical(envelope["model"]) != initial_json:
            raise ValueError("first-round envelope model differs from the contracted initial ensemble")


def run_client(args) -> int:
    contract = parse_contract(Path(args.execution_contract).read_text(), run_id=args.run_id, project_id=args.project_id)
    identifier = contract_id(contract)
    task_spec = contract_task_spec(contract)
    if args.strategy not in STRATEGY_CODECS or args.training_arm != "FULL" or args.device != "cpu":
        raise ValueError("XGBoost requires XgbBagging/XgbCyclic/XgbHist, FULL and cpu")
    if STRATEGY_CODECS[args.strategy] != task_spec.contribution_codec:
        raise ValueError(
            f"strategy {args.strategy!r} requires contribution_codec {STRATEGY_CODECS[args.strategy]!r}, "
            f"but contract specifies {task_spec.contribution_codec!r}"
        )

    names = task_spec.feature_names
    custom_features = [f.strip() for f in args.feature_names.split(",")] if getattr(args, "feature_names", None) else None
    if args.model_name == "custom":
        if custom_features is not None and tuple(custom_features) != names:
            raise ValueError("custom feature_names differ from the execution contract features/classes")
    elif names != model_schema(args.model_name):
        raise ValueError("tree model preset differs from the execution contract features/classes")

    features, labels, fingerprint = load_csv(
        args.dataset_path,
        feature_names=names,
        objective=task_spec.objective,
        classes=task_spec.classes if task_spec.task_type == "multiclass" else None,
        num_classes=task_spec.num_classes if task_spec.task_type == "multiclass" else None,
        missing_policy=task_spec.missing_policy,
    )
    client_id = f"project_{args.project_id}_client_{args.partition_id}"
    raw_channel, channel = _channel(args.server_address, contract)
    try:
        stub = rpc.FederatedTreeServiceStub(channel)
        registration = p.TreeRegistration(
            client_id=client_id,
            run_id=contract.run_id,
            contract_id=identifier,
            protocol_version=3,
            partition_id=args.partition_id,
        )
        ack = _call(stub.RegisterClient, registration, contract.round)
        if ack.protocol_version != 3:
            raise ValueError("server does not speak the tree protocol")
        print(
            json.dumps(
                dict(
                    client=client_id,
                    run=contract.run_id,
                    contract=identifier,
                    codec=task_spec.contribution_codec,
                    objective=task_spec.objective,
                    local_rows=len(features),
                    local_snapshot_sha256=fingerprint,
                )
            ),
            flush=True,
        )

        accepted_rounds: set[int] = set()
        submitted_steps: set[str] = set()
        highest_round = 0
        initial_verified = False
        finalization_started = None
        cached_gh_sha = None
        cached_g = None
        cached_h = None

        request = p.TreeModelRequest(client_id=client_id, run_id=contract.run_id, contract_id=identifier)
        while True:
            state = _call(stub.GetTreeModel, request, contract.round)
            if state.contract_id != identifier or not 1 <= state.server_round <= contract.num_rounds:
                raise ValueError("tree model response identity/round mismatch")
            if state.state == p.TreeModel.FAILED:
                raise RuntimeError("tree run failed")
            if state.state == p.TreeModel.COMPLETE:
                print(
                    json.dumps(
                        dict(
                            complete=True,
                            accepted_rounds=sorted(accepted_rounds),
                            final_model_sha256=state.parent_sha256,
                        )
                    ),
                    flush=True,
                )
                return 0
            if state.state == p.TreeModel.FINALIZING:
                if finalization_started is None:
                    finalization_started = time.monotonic()
                if time.monotonic() - finalization_started > 180:
                    raise TimeoutError("tree artifact finalization exceeded its callback deadline")
                time.sleep(0.25)
                continue
            if state.state not in (p.TreeModel.WAITING, p.TreeModel.TRAINING):
                raise ValueError("unknown tree server state")
            if state.deadline_unix_ms <= int(time.time() * 1000):
                raise TimeoutError("tree round deadline elapsed")
            if state.server_round < highest_round:
                raise ValueError("tree server moved backwards")
            highest_round = state.server_round

            if state.state == p.TreeModel.WAITING:
                time.sleep(0.25)
                continue

            wire_bytes = bytes(state.model_json)
            if hashlib.sha256(wire_bytes).hexdigest() != state.parent_sha256:
                raise ValueError("tree parent model digest mismatch")
            if not initial_verified:
                if state.server_round == 1:
                    _verify_initial_model(bytes(state.initial_model_ubj), contract, task_spec, wire_bytes)
                initial_verified = True

            codec = task_spec.contribution_codec
            if codec == "xgboost-json-v1":
                if state.server_round in accepted_rounds:
                    time.sleep(0.25)
                    continue
                validate_model(
                    wire_bytes,
                    feature_names=names,
                    objective=task_spec.objective,
                    num_classes=task_spec.num_classes,
                    base_score=task_spec.base_score,
                    max_depth=task_spec.max_depth,
                )
                started = time.monotonic()
                payload_bytes = train_delta(
                    wire_bytes,
                    features,
                    labels,
                    cohort_size=contract.clients_per_round,
                    seed=(contract.seed + state.server_round) % (2**64),
                    learning_rate=task_spec.learning_rate,
                    max_depth=task_spec.max_depth,
                    local_boost_rounds=task_spec.local_boost_rounds,
                    missing_policy=task_spec.missing_policy,
                    scale_eta_by_cohort=True,
                )
            elif codec == "xgboost-cyclic-v1":
                if state.server_round in accepted_rounds:
                    time.sleep(0.25)
                    continue
                envelope = json.loads(wire_bytes.decode("utf-8"))
                if envelope.get("codec") != "xgboost-cyclic-v1":
                    raise ValueError("unexpected cyclic envelope codec")
                if envelope.get("active_client") != client_id:
                    time.sleep(0.15)
                    continue
                parent = canonical(envelope["model"])
                if hashlib.sha256(parent).hexdigest() != envelope.get("model_sha256"):
                    raise ValueError("cyclic parent digest mismatch")
                started = time.monotonic()
                payload_bytes = train_delta(
                    parent,
                    features,
                    labels,
                    cohort_size=1,
                    seed=(contract.seed + state.server_round) % (2**64),
                    learning_rate=task_spec.learning_rate,
                    max_depth=task_spec.max_depth,
                    local_boost_rounds=task_spec.local_boost_rounds,
                    missing_policy=task_spec.missing_policy,
                    scale_eta_by_cohort=False,
                )
            elif codec == "histogram-json-v1":
                if state.parent_sha256 in submitted_steps:
                    time.sleep(0.1)
                    continue
                envelope = json.loads(wire_bytes.decode("utf-8"))
                if envelope.get("codec") != "histogram-json-v1":
                    raise ValueError("unexpected histogram envelope codec")
                started = time.monotonic()
                phase = envelope.get("phase")
                if phase == "sketch":
                    sketches = build_feature_sketches(features, missing_policy=task_spec.missing_policy)
                    payload_bytes = encode_sketch_payload(sketches)
                elif phase == "hist":
                    parent = canonical(envelope["model"])
                    model_sha = envelope["model_sha256"]
                    if hashlib.sha256(parent).hexdigest() != model_sha:
                        raise ValueError("histogram parent digest mismatch")
                    if cached_gh_sha != model_sha:
                        booster = load_model(
                            parent,
                            feature_names=names,
                            objective=task_spec.objective,
                            num_classes=task_spec.num_classes,
                            base_score=task_spec.base_score,
                            max_depth=MAX_TREE_DEPTH,
                        )
                        margins = booster.inplace_predict(features, predict_type="margin")
                        g, h = compute_gradients_hessians(
                            margins,
                            labels,
                            objective=task_spec.objective,
                            num_classes=task_spec.num_classes,
                        )
                        clip_norm = envelope.get("dp_clip_norm")
                        if clip_norm is not None:
                            g = np.clip(g, -float(clip_norm), float(clip_norm))
                            h = np.clip(h, 0.0, float(clip_norm))
                        cached_gh_sha = model_sha
                        cached_g, cached_h = g, h

                    bin_edges = envelope["bin_edges"]
                    per_output_nodes = {int(k): v for k, v in envelope["per_output_nodes"].items()}
                    frontier_by_output = {int(k): v for k, v in envelope["frontier_by_output"].items()}
                    node_hists = []
                    for out_idx, active_ids in sorted(frontier_by_output.items()):
                        if not active_ids:
                            continue
                        assigned = assign_samples_to_partial_tree(features, per_output_nodes[out_idx])
                        batch = build_local_histograms(
                            features,
                            cached_g,
                            cached_h,
                            bin_edges,
                            active_node_ids=active_ids,
                            sample_node_ids=assigned,
                            round_number=int(envelope["round"]),
                            depth=int(envelope["depth"]),
                            output_indices=[out_idx],
                            include_counts=(envelope.get("dp_clip_norm") is None),
                        )
                        node_hists.extend(batch.node_histograms)
                    full_batch = ClientHistogramBatch(
                        round_number=int(envelope["round"]),
                        depth=int(envelope["depth"]),
                        node_histograms=node_hists,
                        num_examples=len(features),
                    )
                    payload_bytes = encode_histogram_payload(full_batch)
                else:
                    raise ValueError(f"unsupported histogram phase {phase!r}")
            else:
                raise ValueError(f"unsupported contribution_codec {codec!r}")

            contribution = p.TreeContribution(
                client_id=client_id,
                run_id=contract.run_id,
                contract_id=identifier,
                server_round=state.server_round,
                parent_sha256=state.parent_sha256,
                delta_sha256=hashlib.sha256(payload_bytes).hexdigest(),
                new_trees_json=payload_bytes,
                num_examples=len(features),
            )
            response = _call(stub.SubmitTreeUpdate, contribution, contract.round)
            if response.result not in (p.TreeContributionAck.ACCEPTED, p.TreeContributionAck.ALREADY_ACCEPTED):
                raise ValueError("tree contribution was not accepted")
            submitted_steps.add(state.parent_sha256)
            accepted_rounds.add(state.server_round)
            print(
                json.dumps(
                    dict(
                        round=state.server_round,
                        result=p.TreeContributionAck.Result.Name(response.result),
                        parent_sha256=state.parent_sha256,
                        delta_sha256=contribution.delta_sha256,
                        uplink_bytes=contribution.ByteSize(),
                        downlink_bytes=state.ByteSize(),
                        compute_ms=round((time.monotonic() - started) * 1000, 3),
                    )
                ),
                flush=True,
            )
    finally:
        raw_channel.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train XGBoost on the participant's own numeric CSV")
    parser.add_argument("--model-type", choices=["XGBOOST"], required=True)
    parser.add_argument("--model-name", choices=[*MODEL_SCHEMAS, "custom"], default="xgboost_binary")
    parser.add_argument("--feature-names", help="Comma-separated ordered feature names for custom schemas")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--server-address", required=True)
    parser.add_argument("--partition-id", type=int, required=True)
    parser.add_argument("--execution-contract", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--strategy", choices=["XgbBagging", "XgbCyclic", "XgbHist"], default="XgbBagging")
    parser.add_argument("--training-arm", choices=["FULL"], default="FULL")
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    if not 0 <= args.partition_id <= 9999:
        parser.error("partition-id must be the nonnegative enrolled partition")
    return run_client(args)
