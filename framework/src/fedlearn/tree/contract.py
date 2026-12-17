"""Strict validation and parsing for CPU XGBoost execution contracts."""
from __future__ import annotations

import hashlib
import math
import re
import uuid

from google.protobuf.json_format import Parse

from fedlearn.communication.generated import execution_contract_pb2 as p
from .histogram import DPHistogramConfig
from .model import VERSION
from .schema import TreeTaskSpec, objective_task_type, require_schema


def validate_contract(contract, *, run_id=None, project_id=None):
    """Validate an ExecutionContract for binary, multiclass, regression, cyclic, or histogram XGBoost."""
    def require(condition: bool, detail: str) -> None:
        if not condition:
            raise ValueError("unsupported tree contract: " + detail)

    require(contract.contract_version == 2 and contract.min_client_protocol_version == 3, "version")
    require(contract.WhichOneof("workload") == "tree_training", "workload")
    for name, expected in (("run_id", run_id), ("project_id", project_id)):
        value = getattr(contract, name)
        try:
            require(str(uuid.UUID(value)) == value and (expected is None or value == expected), name)
        except (ValueError, AttributeError) as exc:
            raise ValueError("invalid tree contract identity") from exc
    require(contract.recipe == p.RECIPE_XGBOOST and contract.strategy == p.STRATEGY_XGB_BAGGING, "recipe/strategy")
    require(1 <= contract.num_rounds <= 1000 and 1 <= contract.clients_per_round <= 1000, "round sizes")
    require(contract.partitioning == p.PARTITIONING_LOCAL and contract.HasField("seed"), "partition/seed")

    policy = contract.round
    require(1 <= policy.timeout_ms <= 86_400_000 and policy.one_accepted_update_per_round, "round policy")
    require(
        policy.HasField("max_transient_retries")
        and policy.max_transient_retries <= 3
        and 1 <= policy.retry_backoff_ms <= 60_000,
        "retry policy",
    )

    tree = contract.tree_training
    require(tree.xgboost_version == VERSION and tree.booster == "gbtree" and tree.tree_method == "hist", "tree engine")

    security = contract.security
    require(security.transport in (p.TRANSPORT_TLS_REQUIRED, p.TRANSPORT_PLAINTEXT_DEV), "transport")
    require(security.client_auth in (p.CLIENT_AUTH_CONNECTION_TOKEN, p.CLIENT_AUTH_DISABLED_DEV), "client auth")
    require(security.secure_aggregation == p.SECAGG_NONE and not security.HasField("secure_agg_threshold"), "secure aggregation/DP")
    if security.HasField("central_dp"):
        require(tree.contribution_codec == "histogram-json-v1", "secure aggregation/DP")
        dp = security.central_dp
        require(
            math.isfinite(dp.target_epsilon)
            and dp.target_epsilon > 0.0
            and math.isfinite(dp.delta)
            and 0.0 <= dp.delta < 1.0
            and math.isfinite(dp.clip_norm)
            and dp.clip_norm > 0.0,
            "central DP bounds",
        )

    try:
        require_schema(tree.feature_names)
    except ValueError as exc:
        raise ValueError("unsupported tree contract: features/classes") from exc

    try:
        task_type = objective_task_type(tree.objective)
        if task_type == "binary" and list(tree.classes) != ["0", "1"]:
            raise ValueError("binary classes must be ['0', '1']")
        if task_type == "multiclass" and len(tree.classes) < 2:
            raise ValueError("multiclass objective requires at least 2 classes")
        if task_type == "regression" and len(tree.classes) != 0:
            raise ValueError("regression must not declare classes")
        TreeTaskSpec(
            feature_names=tree.feature_names,
            objective=tree.objective,
            classes=tuple(tree.classes),
            base_score=tree.base_score,
            learning_rate=tree.learning_rate,
            max_depth=int(tree.max_depth),
            local_boost_rounds=int(tree.local_boost_rounds),
            missing_policy=tree.missing_policy,
            contribution_codec=tree.contribution_codec,
        )
    except ValueError as exc:
        raise ValueError(f"unsupported tree contract: features/classes ({exc})") from exc

    require(
        tree.input_dtype == "float32" and tree.data_source == p.DATA_SOURCE_LOCAL_SNAPSHOT,
        "data/update protocol",
    )
    require(bool(re.fullmatch("[a-f0-9]{64}", tree.initial_model_sha256)), "initial digest")
    return contract


def contract_task_spec(contract) -> TreeTaskSpec:
    """Build a validated TreeTaskSpec from a validated ExecutionContract."""
    tree = contract.tree_training
    return TreeTaskSpec(
        feature_names=tree.feature_names,
        objective=tree.objective,
        classes=tuple(tree.classes),
        base_score=tree.base_score,
        learning_rate=tree.learning_rate,
        max_depth=int(tree.max_depth),
        local_boost_rounds=int(tree.local_boost_rounds),
        missing_policy=tree.missing_policy,
        contribution_codec=tree.contribution_codec,
    )


def contract_dp_config(contract) -> DPHistogramConfig:
    """Build a DPHistogramConfig from ExecutionContract.security.central_dp if enabled."""
    security = contract.security
    if not security.HasField("central_dp"):
        return DPHistogramConfig(mechanism="none")
    dp = security.central_dp
    mechanism = "gaussian" if dp.delta > 0.0 else "laplace"
    return DPHistogramConfig(
        mechanism=mechanism,
        epsilon=float(dp.target_epsilon),
        delta=float(dp.delta),
        max_grad_abs=float(dp.clip_norm),
        max_hess_abs=float(dp.clip_norm),
        seed=int(contract.seed % (2**31)),
    )


def parse_contract(text, **expected):
    """Parse a JSON-encoded ExecutionContract and enforce strict tree validation."""
    if len(text) > 64 * 1024:
        raise ValueError("tree contract is oversized")
    value = Parse(text, p.ExecutionContract())
    return validate_contract(value, **expected)


def contract_id(contract) -> str:
    """Compute the deterministic SHA-256 identity of a serialized ExecutionContract."""
    return hashlib.sha256(contract.SerializeToString(deterministic=True)).hexdigest()
