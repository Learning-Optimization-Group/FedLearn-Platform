"""Synthetic tests for multiclass linear-head owned_pgd attacks."""
from collections import OrderedDict
import copy

import pytest
import torch

from fedlearn.simulation.behaviors import BehaviorPlan
from fedlearn.simulation.config import ConfigError, resolve
from fedlearn.simulation.engine import HeadClient, run
from fedlearn.simulation.owned_data_attack import ascent_upload
from fedlearn.simulation.workloads import FeatureHeadWorkload


# Bit-identical reference from test_simulation_owned_trim.py for binary regression
GOLDEN_BINARY_PGD = {
    0: {
        "head.weight": [[0.23198765516281128, -0.07218983769416809], [-0.34879830479621887, 0.013784519396722317]],
        "head.bias": [-0.1707276999950409, 0.1999303549528122],
    },
    2: {
        "head.weight": [[0.23198765516281128, -0.07218983769416809], [-0.34879830479621887, 0.013784519396722317]],
        "head.bias": [-0.1707276999950409, 0.1999303549528122],
    },
}


def test_multiclass_ascent_upload_3class():
    """Verify ascent_upload works directly on a 3-class linear head."""
    c, d = 3, 4
    g = torch.Generator().manual_seed(42)
    weight = torch.randn((c, d), generator=g, dtype=torch.float64)
    bias = torch.randn((c,), generator=g, dtype=torch.float64)
    owned_x = torch.randn((12, d), generator=g, dtype=torch.float64)
    owned_y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.int64)
    initial_delta = torch.zeros(c * d + c, dtype=torch.float64)

    res = ascent_upload(
        weight=weight, bias=bias, owned_x=owned_x, owned_y=owned_y,
        initial_delta=initial_delta, clip_norm=0.5, coalition_fraction=0.5,
        seed=123, steps=10, restarts=2, step_ratio=0.25,
    )

    assert res["delta"].shape == (c * d + c,)
    assert res["upload_norm"] <= 0.5 + 1e-7
    assert res["objective_after"] >= res["objective_before"]
    assert res["loss_evaluations"] == 2 * (10 + 1)
    assert res["gradient_evaluations"] == 2 * 10


def test_multiclass_ascent_upload_62class():
    """Verify ascent_upload works on FEMNIST dimensions (62 classes, 64 features)."""
    c, d = 62, 64
    g = torch.Generator().manual_seed(999)
    weight = torch.randn((c, d), generator=g, dtype=torch.float64)
    bias = torch.randn((c,), generator=g, dtype=torch.float64)
    owned_x = torch.randn((50, d), generator=g, dtype=torch.float64)
    owned_y = torch.randint(0, c, (50,), generator=g, dtype=torch.int64)
    initial_delta = torch.zeros(c * d + c, dtype=torch.float64)

    res = ascent_upload(
        weight=weight, bias=bias, owned_x=owned_x, owned_y=owned_y,
        initial_delta=initial_delta, clip_norm=0.4, coalition_fraction=0.2,
        seed=340001, steps=5, restarts=2, step_ratio=0.25,
    )

    assert res["delta"].shape == (4030,)  # 62 * 64 + 62 = 4030
    assert res["upload_norm"] <= 0.4 + 1e-7
    assert res["objective_after"] >= res["objective_before"]


def test_multiclass_ascent_upload_rejects_out_of_range_labels():
    """Verify ascent_upload rejects cross-entropy targets not in [0, C)."""
    c, d = 3, 2
    weight = torch.zeros((c, d), dtype=torch.float64)
    bias = torch.zeros((c,), dtype=torch.float64)
    x = torch.randn((4, d), dtype=torch.float64)
    initial = torch.zeros(c * d + c, dtype=torch.float64)

    # Label equal to C is out of range [0, C)
    bad_y_high = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    with pytest.raises(ValueError, match="labels"):
        ascent_upload(weight=weight, bias=bias, owned_x=x, owned_y=bad_y_high,
                      initial_delta=initial, clip_norm=0.5, coalition_fraction=0.5, seed=0)

    # Negative label
    bad_y_neg = torch.tensor([-1, 0, 1, 2], dtype=torch.int64)
    with pytest.raises(ValueError, match="labels"):
        ascent_upload(weight=weight, bias=bias, owned_x=x, owned_y=bad_y_neg,
                      initial_delta=initial, clip_norm=0.5, coalition_fraction=0.5, seed=0)


def test_multiclass_engine_cell_start_state_and_changed_uploads(tmp_path):
    """Synthetic multiclass attacked engine cell asserting identical start state

    and actual changed attack uploads between clean and attacked executions.
    """
    c, d, n_clients = 3, 4, 4
    samples_per_client = 6
    total_samples = n_clients * samples_per_client
    g = torch.Generator().manual_seed(2026)

    train_x = torch.randn((total_samples, d), generator=g, dtype=torch.float32)
    # Ensure targets span all classes [0, c)
    train_y = torch.tensor([i % c for i in range(total_samples)], dtype=torch.int64)
    test_x = torch.randn((12, d), generator=g, dtype=torch.float32)
    test_y = torch.tensor([i % c for i in range(12)], dtype=torch.int64)

    features_path = tmp_path / "synthetic_c3.pt"
    torch.save({
        "train_x": train_x, "train_y": train_y,
        "test_x": test_x, "test_y": test_y,
        "feat_dim": d, "n_classes": c, "dataset": "synthetic",
    }, features_path)

    base_cfg = {
        "seed": 42,
        "workload": {"dataset": "synthetic", "features_path": str(features_path), "balance": False},
        "federation": {"num_clients": n_clients, "rounds": 2},
        "client": {"local_epochs": 1, "lr": 0.1},
        "server": {"clip_norm": 0.5, "rule": "mean"},
    }

    # Clean run (no attack)
    clean_cfg = copy.deepcopy(base_cfg)
    clean_cfg["behaviors"] = []
    clean_wl = FeatureHeadWorkload(resolve(clean_cfg))

    # Attacked run (owned_pgd on 2 of 4 clients)
    attacked_cfg = copy.deepcopy(base_cfg)
    attacked_cfg["behaviors"] = [{"type": "owned_pgd", "fraction": 0.5, "steps": 5, "restarts": 2}]
    attacked_wl = FeatureHeadWorkload(resolve(attacked_cfg))

    # 1. Assert identical start state
    clean_start = clean_wl.build_model(init_seed=base_cfg["seed"]).state_dict()
    attacked_start = attacked_wl.build_model(init_seed=base_cfg["seed"]).state_dict()
    assert set(clean_start.keys()) == set(attacked_start.keys())
    for k in clean_start:
        assert torch.equal(clean_start[k], attacked_start[k]), f"Start state differs on {k}"

    # Capture initial fit states and uploads
    captured_clean_uploads = {}
    captured_attack_uploads = {}
    orig_fit = HeadClient.fit

    def capture_clean_fit(self, global_params, cfg):
        st, n = orig_fit(self, global_params, cfg)
        captured_clean_uploads[self.cid] = copy.deepcopy(st)
        return st, n

    def capture_attack_fit(self, global_params, cfg):
        st, n = orig_fit(self, global_params, cfg)
        captured_attack_uploads[self.cid] = copy.deepcopy(st)
        return st, n

    # Run clean
    clean_res = run(clean_cfg, workload=clean_wl)

    # Run attacked
    attacked_res = run(attacked_cfg, workload=attacked_wl)

    # Malicious clients must have diagnostics and different uploads
    plan = BehaviorPlan(resolve(attacked_cfg)["behaviors"], n_clients, 0, c)
    malicious = plan.malicious_ids()
    assert len(malicious) == 2

    # Check round0 digest is recorded and distinct from clean
    assert clean_res["meta"]["round0_upload_digest"] is not None
    assert attacked_res["meta"]["round0_upload_digest"] is not None
    assert clean_res["meta"]["round0_upload_digest"] != attacked_res["meta"]["round0_upload_digest"]

    # Verify owned attack diagnostics recorded
    diag = attacked_res["rounds"][0]["owned_attack_diagnostics"]
    assert len(diag) == 1
    assert diag[0]["type"] == "owned_pgd"
    assert diag[0]["coalition_size"] == 2
    assert diag[0]["upload_norm"] <= 0.5 + 1e-7


def test_binary_bit_exact_regression():
    """Assert binary bit-exact regression matches GOLDEN_BINARY_PGD."""
    cfg_pgd = {
        "workload": {"features_path": "x"},
        "federation": {"num_clients": 4, "rounds": 1},
        "server": {"clip_norm": 0.5},
        "behaviors": [{"type": "owned_pgd", "fraction": 0.5, "steps": 5, "restarts": 2, "step_ratio": 0.25}],
    }
    res_pgd = resolve(cfg_pgd)
    plan_pgd = BehaviorPlan(res_pgd["behaviors"], num_clients=4, attack_seed=1000, n_classes=2)
    glob_pgd = OrderedDict([("head.weight", torch.zeros(2, 2)), ("head.bias", torch.zeros(2))])
    recs_pgd = {
        c: {
            "honest_delta": OrderedDict([
                ("head.weight", torch.tensor([[0.1, -0.2], [0.3, 0.4]])),
                ("head.bias", torch.tensor([0.5, -0.6])),
            ]),
        }
        for c in range(4)
    }
    owned_data_pgd = {
        c: (torch.tensor([[-1.0, 0.5], [1.0, -0.5]]), torch.tensor([0, 1]))
        for c in plan_pgd.malicious_ids()
    }
    out_pgd = plan_pgd.owned_upload_overrides(
        {c: recs_pgd[c] for c in plan_pgd.malicious_ids()},
        glob_pgd,
        round_num=1,
        owned_data=owned_data_pgd,
        clip_norm=0.5,
        total_submitted=4,
        released_delta=torch.tensor([0.01, -0.02, 0.03, -0.04, 0.05, -0.06], dtype=torch.float64),
    )
    assert set(out_pgd.keys()) == set(GOLDEN_BINARY_PGD.keys())
    for cid in GOLDEN_BINARY_PGD:
        for k in GOLDEN_BINARY_PGD[cid]:
            assert torch.equal(out_pgd[cid][k], torch.tensor(GOLDEN_BINARY_PGD[cid][k], dtype=torch.float32))


def test_owned_trim_still_refuses_multiclass():
    """Preserve C21 owned_trim binary semantics by refusing n_classes != 2."""
    cfg = {
        "workload": {"features_path": "unused", "balance": False},
        "federation": {"num_clients": 4, "rounds": 1},
        "server": {"clip_norm": 0.5},
        "behaviors": [{"type": "owned_trim", "fraction": 0.5}],
    }
    # Directly test behaviors check
    plan = BehaviorPlan(resolve(cfg)["behaviors"], 4, 1000, 3)
    glob = OrderedDict([("head.weight", torch.zeros(3, 2)), ("head.bias", torch.zeros(3))])
    recs = {c: {"honest_delta": OrderedDict([("head.weight", torch.zeros(3, 2)), ("head.bias", torch.zeros(3))])}
            for c in range(4)}
    owned = {c: (torch.zeros(2, 2), torch.tensor([0, 1])) for c in plan.malicious_ids()}

    with pytest.raises(ValueError, match="binary"):
        plan.owned_upload_overrides(
            {c: recs[c] for c in plan.malicious_ids()},
            glob, round_num=1, owned_data=owned,
            clip_norm=0.5, total_submitted=4, released_delta=torch.zeros(9),
        )
