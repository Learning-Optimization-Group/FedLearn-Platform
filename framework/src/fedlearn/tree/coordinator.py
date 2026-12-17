"""Fixed-cohort tree coordinator supporting bagging, cyclic boosting, and federated histograms."""
from __future__ import annotations

import hashlib
import json
import threading
import time

import numpy as np

from fedlearn.communication.generated import tree_pb2 as p
from .contract import contract_dp_config, contract_id, contract_task_spec, validate_contract
from .histogram import (
    ClientHistogramBatch,
    DPPrivacyAccountant,
    advance_histogram_level,
    aggregate_histograms,
    build_xgb_tree_json,
    decode_histogram_payload,
    decode_sketch_payload,
    merge_sketches_to_bins,
    privatize_node_histogram,
)
from .model import MAX_TREE_DEPTH, _xgb, canonical, inject_trees, merge_trees, validate_model
from .timberstrike_audit import TimberStrikeAuditor, TimberStrikeReport


class TreeCoordinator:
    """Thread-safe coordinator for bagging, cyclic boosting, and federated histogram GBDT."""

    def __init__(
        self,
        contract,
        initial_ubj: bytes,
        *,
        clock=time.time,
        max_bins: int = 32,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        min_child_weight: float = 1.0,
        min_split_loss: float = 0.0,
    ) -> None:
        self.contract = validate_contract(contract)
        self.contract_id = contract_id(contract)
        self.task_spec = contract_task_spec(self.contract)
        self.dp_config = contract_dp_config(self.contract)
        self.dp_accountant = DPPrivacyAccountant(self.dp_config.mechanism)
        self.max_bins = max_bins
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.min_child_weight = min_child_weight
        self.min_split_loss = min_split_loss

        self.initial_ubj = initial_ubj
        if hashlib.sha256(initial_ubj).hexdigest() != contract.tree_training.initial_model_sha256:
            raise ValueError("initial tree artifact digest mismatch")
        booster = _xgb().Booster(params={"device": "cpu", "nthread": 1})
        booster.load_model(bytearray(initial_ubj))
        self.parent = canonical(
            validate_model(
                bytes(booster.save_raw(raw_format="json")),
                feature_names=self.task_spec.feature_names,
                objective=self.task_spec.objective,
                num_classes=self.task_spec.num_classes,
                base_score=self.task_spec.base_score,
                max_depth=self.task_spec.max_depth,
            )
        )
        self.server_round = 1
        self.state = p.TreeModel.WAITING
        self.clock = clock
        self.deadline = clock() + contract.round.timeout_ms / 1000
        self.condition = threading.Condition(threading.RLock())
        self.clients: dict[str, int] = {}
        self.partitions: dict[int, str] = {}
        self.pending: dict[str, bytes] = {}
        self.receipts: dict[tuple, str] = {}
        self.completed_rounds: list[tuple[int, bytes, dict[str, str]]] = []
        self.accepted_count = 0

        # Histogram & TimberStrike tracking state (active when contribution_codec == 'histogram-json-v1').
        self._hist_phase = "sketch"
        self._hist_depth = 0
        self.bin_edges: list[list[float]] | None = None
        self._hist_round_nodes: dict[int, list[dict]] = {}
        self._hist_frontier: dict[int, list[int]] = {}
        self._hist_rng = np.random.default_rng(int(contract.seed % (2**31)))
        self.timberstrike_reports: list[TimberStrikeReport] = []

    def _init_histogram_round(self) -> None:
        trees_per_round = 1 if self.task_spec.task_type != "multiclass" else self.task_spec.num_classes
        self._hist_round_nodes = {
            out_idx: [{"node_id": 0, "parent": 2147483647, "is_leaf": True, "g_sum": 0.0, "h_sum": 0.0}]
            for out_idx in range(trees_per_round)
        }
        self._hist_frontier = {out_idx: [0] for out_idx in range(trees_per_round)}
        self._hist_depth = 0

    def _active_cyclic_client(self) -> str:
        ordered = sorted(self.clients)
        if not ordered:
            raise ValueError("no clients registered for cyclic boosting")
        return ordered[(self.server_round - 1) % len(ordered)]

    def _wire_model_bytes(self) -> bytes:
        codec = self.task_spec.contribution_codec
        parent_sha = hashlib.sha256(self.parent).hexdigest()
        if codec == "xgboost-json-v1":
            return self.parent
        if codec == "xgboost-cyclic-v1":
            active = self._active_cyclic_client() if self.state == p.TreeModel.TRAINING else ""
            envelope = {
                "codec": "xgboost-cyclic-v1",
                "active_client": active,
                "model_sha256": parent_sha,
                "model": json.loads(self.parent.decode("utf-8")),
            }
            return canonical(envelope)
        if codec == "histogram-json-v1":
            envelope = {
                "codec": "histogram-json-v1",
                "phase": self._hist_phase,
                "round": self.server_round,
                "depth": self._hist_depth,
                "max_bins": self.max_bins,
                "bin_edges": self.bin_edges,
                "per_output_nodes": {str(k): v for k, v in self._hist_round_nodes.items()},
                "frontier_by_output": {str(k): v for k, v in self._hist_frontier.items()},
                "dp_clip_norm": self.dp_config.max_grad_abs if self.dp_config.mechanism != "none" else None,
                "model_sha256": parent_sha,
                "model": json.loads(self.parent.decode("utf-8")),
            }
            return canonical(envelope)
        raise ValueError(f"unsupported contribution_codec: {codec}")

    def check_deadline(self) -> None:
        with self.condition:
            if self.state in (p.TreeModel.WAITING, p.TreeModel.TRAINING) and self.clock() >= self.deadline:
                self.state = p.TreeModel.FAILED
                self.condition.notify_all()
                raise TimeoutError("fixed tree cohort did not finish before the deadline")

    def register(self, client_id: str, *, partition: int) -> None:
        with self.condition:
            self.check_deadline()
            if not client_id or len(client_id) > 128 or partition is None or type(partition) is not int or partition < 0:
                raise ValueError("invalid enrolled client identity")
            if client_id in self.clients:
                if self.clients[client_id] != partition:
                    raise ValueError("client identity changed")
                return
            if self.state != p.TreeModel.WAITING or len(self.clients) >= self.contract.clients_per_round:
                raise ValueError("tree cohort is fixed")
            if partition in self.partitions:
                raise ValueError("enrollment already bound to another client")
            self.clients[client_id] = partition
            self.partitions[partition] = client_id
            if len(self.clients) == self.contract.clients_per_round:
                self.state = p.TreeModel.TRAINING
                self.deadline = self.clock() + self.contract.round.timeout_ms / 1000
                if self.task_spec.contribution_codec == "histogram-json-v1":
                    self._hist_phase = "sketch" if self.bin_edges is None else "hist"
                    self._init_histogram_round()
            self.condition.notify_all()

    def check_identity(self, client_id: str, partition: int | None) -> None:
        if client_id not in self.clients or self.clients[client_id] != partition:
            raise ValueError("unregistered or mismatched enrolled identity")

    def _advance_round(self, merged: bytes, digests: dict[str, str]) -> None:
        self.completed_rounds.append((self.server_round, merged, digests))
        self.parent = merged
        self.pending.clear()
        if self.server_round == self.contract.num_rounds:
            self.state = p.TreeModel.FINALIZING
        else:
            self.server_round += 1
            self.deadline = self.clock() + self.contract.round.timeout_ms / 1000
            if self.task_spec.contribution_codec == "histogram-json-v1":
                self._hist_phase = "hist"
                self._init_histogram_round()

    def _submit_bagging(self, request, blob: bytes, fingerprint: str) -> int:
        key = (request.client_id, request.server_round)
        if key in self.receipts:
            if self.receipts[key] != fingerprint:
                raise ValueError("conflicting duplicate contribution")
            return p.TreeContributionAck.ALREADY_ACCEPTED
        self.check_deadline()
        if self.state != p.TreeModel.TRAINING or request.server_round != self.server_round:
            raise ValueError("stale or future tree round")
        if request.parent_sha256 != hashlib.sha256(self.parent).hexdigest():
            raise ValueError("tree parent mismatch")
        if not 1 <= request.num_examples <= 1_000_000:
            raise ValueError("invalid local example count")
        if hashlib.sha256(blob).hexdigest() != request.delta_sha256:
            raise ValueError("tree delta digest mismatch")
        validate_model(
            blob,
            expected_rounds=self.task_spec.local_boost_rounds,
            feature_names=self.task_spec.feature_names,
            objective=self.task_spec.objective,
            num_classes=self.task_spec.num_classes,
            base_score=self.task_spec.base_score,
            max_depth=self.task_spec.max_depth,
        )
        pending = {**self.pending, request.client_id: blob}
        merged = (
            merge_trees(self.parent, list(pending.items()), max_depth=self.task_spec.max_depth)
            if len(pending) == self.contract.clients_per_round
            else None
        )
        self.pending = pending
        self.receipts[key] = fingerprint
        self.accepted_count += 1
        if merged is not None:
            digests = {client: hashlib.sha256(delta).hexdigest() for client, delta in sorted(self.pending.items())}
            self._advance_round(merged, digests)
        self.condition.notify_all()
        return p.TreeContributionAck.ACCEPTED

    def _submit_cyclic(self, request, blob: bytes, fingerprint: str) -> int:
        key = (request.client_id, request.server_round)
        if key in self.receipts:
            if self.receipts[key] != fingerprint:
                raise ValueError("conflicting duplicate contribution")
            return p.TreeContributionAck.ALREADY_ACCEPTED
        self.check_deadline()
        if self.state != p.TreeModel.TRAINING or request.server_round != self.server_round:
            raise ValueError("stale or future tree round")
        expected_client = self._active_cyclic_client()
        if request.client_id != expected_client:
            raise ValueError(f"cyclic boosting expects {expected_client} in round {self.server_round}")
        valid_hashes = {
            hashlib.sha256(self.parent).hexdigest(),
            hashlib.sha256(self._wire_model_bytes()).hexdigest(),
        }
        if request.parent_sha256 not in valid_hashes:
            raise ValueError("tree parent mismatch")
        if not 1 <= request.num_examples <= 1_000_000:
            raise ValueError("invalid local example count")
        if hashlib.sha256(blob).hexdigest() != request.delta_sha256:
            raise ValueError("tree delta digest mismatch")
        validate_model(
            blob,
            expected_rounds=self.task_spec.local_boost_rounds,
            feature_names=self.task_spec.feature_names,
            objective=self.task_spec.objective,
            num_classes=self.task_spec.num_classes,
            base_score=self.task_spec.base_score,
            max_depth=self.task_spec.max_depth,
        )
        merged = merge_trees(
            self.parent,
            [(request.client_id, blob)],
            max_depth=self.task_spec.max_depth,
        )
        self.receipts[key] = fingerprint
        self.accepted_count += 1
        self._advance_round(merged, {request.client_id: hashlib.sha256(blob).hexdigest()})
        self.condition.notify_all()
        return p.TreeContributionAck.ACCEPTED

    def _submit_histogram(self, request, blob: bytes, fingerprint: str) -> int:
        wire_bytes = self._wire_model_bytes()
        wire_sha = hashlib.sha256(wire_bytes).hexdigest()
        key = (request.client_id, request.server_round, request.parent_sha256)
        if key in self.receipts:
            if self.receipts[key] != fingerprint:
                raise ValueError("conflicting duplicate contribution")
            return p.TreeContributionAck.ALREADY_ACCEPTED
        self.check_deadline()
        if self.state != p.TreeModel.TRAINING or request.server_round != self.server_round:
            raise ValueError("stale or future tree round")
        if request.parent_sha256 != wire_sha:
            raise ValueError("tree parent mismatch")
        if not 1 <= request.num_examples <= 1_000_000:
            raise ValueError("invalid local example count")
        if hashlib.sha256(blob).hexdigest() != request.delta_sha256:
            raise ValueError("tree delta digest mismatch")

        if self._hist_phase == "sketch":
            sketches = decode_sketch_payload(blob)
            if len(sketches) != len(self.task_spec.feature_names):
                raise ValueError("client quantile sketch feature count mismatch")
            pending = {**self.pending, request.client_id: blob}
            self.pending = pending
            self.receipts[key] = fingerprint
            self.accepted_count += 1
            if len(pending) == self.contract.clients_per_round:
                all_sketches = [decode_sketch_payload(b) for _, b in sorted(pending.items())]
                self.bin_edges = merge_sketches_to_bins(all_sketches, max_bins=self.max_bins)
                self.pending.clear()
                self._hist_phase = "hist"
                self._init_histogram_round()
                self.deadline = self.clock() + self.contract.round.timeout_ms / 1000
            self.condition.notify_all()
            return p.TreeContributionAck.ACCEPTED

        batch = decode_histogram_payload(blob)
        if batch.round_number != self.server_round or batch.depth != self._hist_depth:
            raise ValueError("histogram round or tree depth mismatch")
        pending = {**self.pending, request.client_id: blob}
        self.pending = pending
        self.receipts[key] = fingerprint
        self.accepted_count += 1

        if len(pending) == self.contract.clients_per_round:
            assert self.bin_edges is not None
            batches = [decode_histogram_payload(b) for _, b in sorted(pending.items())]
            aggregated = aggregate_histograms(batches)

            trees_per_round = len(self._hist_round_nodes)
            auditor = TimberStrikeAuditor()
            if self.dp_config.mechanism != "none":
                num_queries = len(self.task_spec.feature_names) * trees_per_round
                scale_g, scale_h, eps_step, delta_step = self.dp_accountant.allocate_step_noise(
                    self.dp_config, num_queries=max(1, num_queries)
                )
                noisy_aggregated = {
                    k_item: privatize_node_histogram(
                        nh,
                        mechanism=self.dp_config.mechanism,
                        scale_g=scale_g,
                        scale_h=scale_h,
                        rng=self._hist_rng,
                        clamp_hessian_nonneg=self.dp_config.clamp_hessian_nonneg,
                        strip_counts=True,
                    )
                    for k_item, nh in aggregated.items()
                }
                raw_agg_batch = ClientHistogramBatch(
                    round_number=self.server_round,
                    depth=self._hist_depth,
                    node_histograms=list(aggregated.values()),
                    num_examples=sum(b.num_examples for b in batches),
                    dp_applied=False,
                )
                dp_agg_batch = ClientHistogramBatch(
                    round_number=self.server_round,
                    depth=self._hist_depth,
                    node_histograms=list(noisy_aggregated.values()),
                    num_examples=sum(b.num_examples for b in batches),
                    dp_applied=True,
                    dp_epsilon_step=eps_step,
                    dp_delta_step=delta_step,
                )
                self.timberstrike_reports.append(
                    auditor.compare_raw_vs_dp(
                        [raw_agg_batch],
                        [dp_agg_batch],
                        self.bin_edges,
                        feature_names=self.task_spec.feature_names,
                        objective=self.task_spec.objective,
                        noise_std_g=scale_g,
                        noise_std_h=scale_h,
                        dp_epsilon=self.dp_accountant.epsilon_spent,
                        dp_delta=self.dp_accountant.delta_spent,
                    )
                )
                aggregated = noisy_aggregated
            else:
                self.timberstrike_reports.append(
                    auditor.audit(
                        batches,
                        self.bin_edges,
                        feature_names=self.task_spec.feature_names,
                        objective=self.task_spec.objective,
                    )
                )

            next_frontier = advance_histogram_level(
                self._hist_round_nodes,
                self._hist_frontier,
                aggregated,
                self.bin_edges,
                depth=self._hist_depth,
                max_depth=self.task_spec.max_depth,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                min_child_weight=self.min_child_weight,
                min_split_loss=self.min_split_loss,
            )

            self.pending.clear()
            has_next = any(next_frontier.values()) and self._hist_depth < self.task_spec.max_depth
            if has_next:
                self._hist_depth += 1
                self._hist_frontier = next_frontier
                self.deadline = self.clock() + self.contract.round.timeout_ms / 1000
            else:
                num_features = len(self.task_spec.feature_names)
                new_trees = [
                    build_xgb_tree_json(
                        self._hist_round_nodes[out_idx],
                        num_features=num_features,
                        learning_rate=self.task_spec.learning_rate,
                        reg_lambda=self.reg_lambda,
                        reg_alpha=self.reg_alpha,
                        tree_id=out_idx,
                    )
                    for out_idx in range(trees_per_round)
                ]
                merged = inject_trees(self.parent, new_trees, max_depth=MAX_TREE_DEPTH)
                digests = {client: hashlib.sha256(b).hexdigest() for client, b in sorted(pending.items())}
                self._advance_round(merged, digests)

        self.condition.notify_all()
        return p.TreeContributionAck.ACCEPTED

    def submit(self, request) -> int:
        with self.condition:
            if request.run_id != self.contract.run_id or request.contract_id != self.contract_id:
                raise ValueError("run or contract mismatch")
            if request.client_id not in self.clients:
                raise ValueError("unregistered client")
            fingerprint = hashlib.sha256(request.SerializeToString(deterministic=True)).hexdigest()
            blob = bytes(request.new_trees_json)
            codec = self.task_spec.contribution_codec
            if codec == "xgboost-json-v1":
                return self._submit_bagging(request, blob, fingerprint)
            if codec == "xgboost-cyclic-v1":
                return self._submit_cyclic(request, blob, fingerprint)
            if codec == "histogram-json-v1":
                return self._submit_histogram(request, blob, fingerprint)
            raise ValueError(f"unsupported contribution_codec: {codec}")

    def snapshot(self) -> p.TreeModel:
        with self.condition:
            self.check_deadline()
            wire_bytes = self._wire_model_bytes()
            return p.TreeModel(
                state=self.state,
                server_round=self.server_round,
                parent_sha256=hashlib.sha256(wire_bytes).hexdigest(),
                model_json=wire_bytes,
                contract_id=self.contract_id,
                deadline_unix_ms=int(self.deadline * 1000),
                initial_model_ubj=self.initial_ubj,
            )
