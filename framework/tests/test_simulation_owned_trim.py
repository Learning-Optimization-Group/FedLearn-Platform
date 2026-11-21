"""Unit tests and bit-identical regression tests for the trim-aware adaptive attack."""
from collections import OrderedDict
import copy
import json
import math

import pytest
import torch

from fedlearn.server.robust_aggregation import trimmed_mean
from fedlearn.simulation.behaviors import BehaviorPlan
from fedlearn.simulation.config import ConfigError, resolve
from fedlearn.simulation.engine import run
from fedlearn.simulation.owned_data_attack import (
    project_ball_and_box,
    trim_ascent_upload,
    trimmed_mean_surrogate,
)
from fedlearn.simulation.workloads import FeatureHeadWorkload


# -----------------------------------------------------------------------------
# 1. Golden Reference Regression Tests (Bit-Identical Pre-Edit Values)
# -----------------------------------------------------------------------------

GOLDEN_IPM = {
    0: {
        "head.weight": [[-0.7767481803894043, -3.8932082653045654], [1.0908690690994263, 1.7700968980789185]],
        "head.bias": [2.378629446029663, 0.5971401929855347],
    },
    6: {
        "head.weight": [[-0.7767481803894043, -3.8932082653045654], [1.0908690690994263, 1.7700968980789185]],
        "head.bias": [2.378629446029663, 0.5971401929855347],
    },
    9: {
        "head.weight": [[-0.7767481803894043, -3.8932082653045654], [1.0908690690994263, 1.7700968980789185]],
        "head.bias": [2.378629446029663, 0.5971401929855347],
    },
}

GOLDEN_ALIE = {
    0: {
        "head.weight": [[-1.120108723640442, -0.6290767788887024], [-1.3631179332733154, -1.7090606689453125]],
        "head.bias": [-2.0552306175231934, -1.7431151866912842],
    },
    6: {
        "head.weight": [[-1.120108723640442, -0.6290767788887024], [-1.3631179332733154, -1.7090606689453125]],
        "head.bias": [-2.0552306175231934, -1.7431151866912842],
    },
    9: {
        "head.weight": [[-1.120108723640442, -0.6290767788887024], [-1.3631179332733154, -1.7090606689453125]],
        "head.bias": [-2.0552306175231934, -1.7431151866912842],
    },
}

GOLDEN_MIN_MAX = {
    0: {
        "head.weight": [[-0.8824945092201233, -0.3393794894218445], [-1.1659822463989258, -1.4800810813903809]],
        "head.bias": [-1.7911704778671265, -1.4549634456634521],
    },
    6: {
        "head.weight": [[-0.8824945092201233, -0.3393794894218445], [-1.1659822463989258, -1.4800810813903809]],
        "head.bias": [-1.7911704778671265, -1.4549634456634521],
    },
    9: {
        "head.weight": [[-0.8824945092201233, -0.3393794894218445], [-1.1659822463989258, -1.4800810813903809]],
        "head.bias": [-1.7911704778671265, -1.4549634456634521],
    },
}

GOLDEN_FANG_TRIM = {
    0: {
        "head.weight": [[-1.1753586530685425, -0.49739664793014526], [0.9170055985450745, 1.598764181137085]],
        "head.bias": [1.5018799304962158, 2.970470428466797],
    },
    6: {
        "head.weight": [[-0.9204907417297363, -0.34995144605636597], [1.0674481391906738, 1.4754717350006104]],
        "head.bias": [2.1388299465179443, 1.8179829120635986],
    },
    9: {
        "head.weight": [[-0.9652907252311707, -0.5076698064804077], [0.7775048613548279, 1.3604161739349365]],
        "head.bias": [1.4664945602416992, 1.9194815158843994],
    },
}

GOLDEN_OWNED_PGD = {
    0: {
        "head.weight": [[0.23198765516281128, -0.07218983769416809], [-0.34879830479621887, 0.013784519396722317]],
        "head.bias": [-0.1707276999950409, 0.1999303549528122],
    },
    2: {
        "head.weight": [[0.23198765516281128, -0.07218983769416809], [-0.34879830479621887, 0.013784519396722317]],
        "head.bias": [-0.1707276999950409, 0.1999303549528122],
    },
}


def _standard_attack_setup():
    g = torch.Generator().manual_seed(12345)
    glob = OrderedDict([("head.weight", torch.zeros(2, 2)), ("head.bias", torch.zeros(2))])
    recs = {}
    for c in range(10):
        d = OrderedDict([
            ("head.weight", torch.randn((2, 2), generator=g, dtype=torch.float32)),
            ("head.bias", torch.randn((2,), generator=g, dtype=torch.float32)),
        ])
        recs[c] = {
            "client_state": OrderedDict((k, glob[k] + d[k]) for k in glob),
            "honest_delta": d,
            "n_examples": 10,
        }
    return glob, recs


@pytest.mark.parametrize("kind, extra, golden", [
    ("ipm", {"scale": 4.0}, GOLDEN_IPM),
    ("alie", {"z": 1.5}, GOLDEN_ALIE),
    ("min_max", {"perturbation": "std"}, GOLDEN_MIN_MAX),
    ("fang_trim", {"b": 2.0}, GOLDEN_FANG_TRIM),
])
def test_standard_attacks_stay_bit_identical(kind, extra, golden):
    glob, recs = _standard_attack_setup()
    cfg = {
        "workload": {"features_path": "x"},
        "behaviors": [{"type": kind, "fraction": 0.3, **extra}],
    }
    plan = BehaviorPlan(resolve(cfg)["behaviors"], num_clients=10, attack_seed=42, n_classes=2)
    out = plan.upload_overrides(recs, glob, round_num=1)
    assert set(out.keys()) == set(golden.keys())
    for cid in golden:
        for k in golden[cid]:
            assert torch.equal(out[cid][k], torch.tensor(golden[cid][k], dtype=torch.float32))


def test_owned_pgd_stays_bit_identical():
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
    assert set(out_pgd.keys()) == set(GOLDEN_OWNED_PGD.keys())
    for cid in GOLDEN_OWNED_PGD:
        for k in GOLDEN_OWNED_PGD[cid]:
            assert torch.equal(out_pgd[cid][k], torch.tensor(GOLDEN_OWNED_PGD[cid][k], dtype=torch.float32))


# -----------------------------------------------------------------------------
# 2. Unit Tests for Projection (project_ball_and_box)
# -----------------------------------------------------------------------------

def test_projection_point_inside_both_constraints_is_unchanged():
    delta = torch.tensor([0.1, -0.2], dtype=torch.float64)
    lower = torch.tensor([-0.5, -0.5], dtype=torch.float64)
    upper = torch.tensor([0.5, 0.5], dtype=torch.float64)
    out = project_ball_and_box(delta, clip_norm=1.0, lower=lower, upper=upper)
    assert torch.equal(out, delta)


def test_projection_clamps_to_box_when_inside_ball():
    delta = torch.tensor([2.0, -3.0], dtype=torch.float64)
    lower = torch.tensor([-0.4, -0.4], dtype=torch.float64)
    upper = torch.tensor([0.4, 0.4], dtype=torch.float64)
    out = project_ball_and_box(delta, clip_norm=5.0, lower=lower, upper=upper)
    assert torch.equal(out, torch.tensor([0.4, -0.4], dtype=torch.float64))
    assert torch.linalg.vector_norm(out) <= 5.0


def test_projection_scales_to_ball_when_outside_ball():
    delta = torch.tensor([0.4, 0.4], dtype=torch.float64)  # norm ~= 0.5657
    lower = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    upper = torch.tensor([1.0, 1.0], dtype=torch.float64)
    out = project_ball_and_box(delta, clip_norm=0.3, lower=lower, upper=upper)
    assert torch.all(out >= lower - 1e-8) and torch.all(out <= upper + 1e-8)
    assert float(torch.linalg.vector_norm(out)) == pytest.approx(0.3, abs=1e-7)


def test_projection_satisfies_both_constraints_random_cases():
    g = torch.Generator().manual_seed(999)
    for _ in range(200):
        dim = int(torch.randint(2, 60, (1,), generator=g).item())
        clip = float(torch.rand(1, generator=g).item() * 2.0 + 0.1)

        mu = torch.randn(dim, generator=g, dtype=torch.float64)
        norm_mu = torch.linalg.vector_norm(mu)
        mu = mu / norm_mu * (clip * 0.5)  # ensure mu has norm 0.5 * clip <= clip
        s = torch.rand(dim, generator=g, dtype=torch.float64) * 0.2
        z = float(torch.rand(1, generator=g).item() * 2.0 + 0.1)
        lower = mu - z * s
        upper = mu + z * s

        delta = torch.randn(dim, generator=g, dtype=torch.float64) * 10.0
        p = project_ball_and_box(delta, clip, lower, upper)

        norm = float(torch.linalg.vector_norm(p))
        assert norm <= clip + 1e-7, f"Norm violation: {norm} > {clip}"
        assert torch.all(p >= lower - 1e-7), "Lower box violation"
        assert torch.all(p <= upper + 1e-7), "Upper box violation"


def test_projection_handles_zero_std_gracefully():
    # When std is zero everywhere, lower == upper == mu
    mu = torch.tensor([0.1, -0.2], dtype=torch.float64)
    p = project_ball_and_box(torch.tensor([5.0, -5.0], dtype=torch.float64), 0.5, lower=mu, upper=mu)
    assert torch.allclose(p, mu)


def test_projection_rejects_disjoint_box_and_l2_ball():
    delta = torch.tensor([1.5, 1.5], dtype=torch.float64)
    lower = torch.tensor([1.0, 1.0], dtype=torch.float64)
    upper = torch.tensor([2.0, 2.0], dtype=torch.float64)
    clip = 0.5  # min box norm is sqrt(1^2 + 1^2) = 1.414 > 0.5
    with pytest.raises(ValueError, match="infeasible|disjoint"):
        project_ball_and_box(delta, clip, lower, upper)


def test_projection_rejects_inverted_bounds():
    delta = torch.tensor([0.0, 0.0], dtype=torch.float64)
    lower = torch.tensor([1.0, 0.0], dtype=torch.float64)
    upper = torch.tensor([0.5, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="infeasible|lower bound exceeds upper bound"):
        project_ball_and_box(delta, 1.0, lower, upper)


def test_projection_round_trip_float32():
    g = torch.Generator().manual_seed(101)
    for _ in range(50):
        dim = int(torch.randint(2, 30, (1,), generator=g).item())
        clip = float(torch.rand(1, generator=g).item() * 1.5 + 0.2)
        mu = torch.randn(dim, generator=g, dtype=torch.float64)
        mu = mu / torch.linalg.vector_norm(mu) * (clip * 0.5)
        s = torch.rand(dim, generator=g, dtype=torch.float64) * 0.1
        lower = mu - 0.84 * s
        upper = mu + 0.84 * s
        delta = torch.randn(dim, generator=g, dtype=torch.float64) * 5.0

        p = project_ball_and_box(delta, clip, lower, upper)
        p32 = p.float()
        eps = 1e-6
        assert torch.linalg.vector_norm(p32).item() <= clip + eps
        assert (p32 >= lower.float() - eps).all()
        assert (p32 <= upper.float() + eps).all()


# -----------------------------------------------------------------------------
# 3. Unit Tests for Trimmed-Mean Surrogate
# -----------------------------------------------------------------------------

def test_trimmed_mean_surrogate_equals_reference_implementation():
    g = torch.Generator().manual_seed(777)
    for _ in range(50):
        n = int(torch.randint(5, 40, (1,), generator=g).item())
        dim = int(torch.randint(1, 20, (1,), generator=g).item())
        beta = float(torch.rand(1, generator=g).item() * 0.45)  # in [0, 0.45)
        stacked = torch.randn(n, dim, generator=g, dtype=torch.float64)

        ref = trimmed_mean(stacked.float(), beta)
        surr = trimmed_mean_surrogate(stacked, beta).float()
        assert torch.allclose(ref, surr, atol=1e-5), f"Surrogate mismatch for n={n}, beta={beta}"


def test_trimmed_mean_surrogate_is_differentiable_wrt_upload():
    g = torch.Generator().manual_seed(888)
    honest = torch.randn(8, 4, generator=g, dtype=torch.float64)
    u = torch.randn(4, generator=g, dtype=torch.float64, requires_grad=True)
    cohort = torch.cat([honest, u.unsqueeze(0).expand(2, -1)], dim=0)

    agg = trimmed_mean_surrogate(cohort, trim_ratio=0.2)
    loss = (agg ** 2).sum()
    loss.backward()

    assert u.grad is not None
    assert torch.isfinite(u.grad).all()


# -----------------------------------------------------------------------------
# 4. Unit Tests for trim_ascent_upload
# -----------------------------------------------------------------------------

def _trim_upload_fixture():
    weight = torch.zeros(2, 2, dtype=torch.float64)
    bias = torch.zeros(2, dtype=torch.float64)
    x = torch.tensor([[-1.0, 0.5], [1.0, -0.5], [0.5, -1.0], [-0.5, 1.0]], dtype=torch.float64)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    coalition_deltas = torch.tensor([
        [0.05, -0.05, 0.1, -0.1, 0.05, -0.05],
        [-0.05, 0.05, -0.1, 0.1, -0.05, 0.05],
    ], dtype=torch.float64)
    return weight, bias, x, y, coalition_deltas


def test_trim_ascent_upload_respects_both_constraints():
    weight, bias, x, y, cd = _trim_upload_fixture()
    clip_norm = 0.4
    z = 0.84
    beta = 0.2
    res = trim_ascent_upload(
        weight=weight, bias=bias, owned_x=x, owned_y=y,
        coalition_deltas=cd, clip_norm=clip_norm, total_submitted=10,
        seed=42, beta=beta, z=z, steps=10, restarts=2, step_ratio=0.25,
    )
    delta = res["delta"]
    mu = cd.mean(dim=0)
    s = cd.std(dim=0, unbiased=False)
    lower = mu - z * s
    upper = mu + z * s

    assert float(torch.linalg.vector_norm(delta)) <= clip_norm + 1e-7
    assert torch.all(delta >= lower - 1e-7)
    assert torch.all(delta <= upper + 1e-7)
    assert res["objective_after"] >= res["objective_before"]
    assert res["loss_evaluations"] == 2 * (10 + 1)
    assert res["gradient_evaluations"] == 2 * 10
    assert res["upload_norm"] == pytest.approx(float(torch.linalg.vector_norm(delta)), rel=1e-5)


def test_trim_ascent_upload_is_deterministic_per_seed():
    weight, bias, x, y, cd = _trim_upload_fixture()
    kw = dict(
        weight=weight, bias=bias, owned_x=x, owned_y=y,
        coalition_deltas=cd, clip_norm=0.5, total_submitted=8,
        beta=0.2, z=0.84, steps=5, restarts=2,
    )
    res1 = trim_ascent_upload(seed=12345, **kw)
    res2 = trim_ascent_upload(seed=12345, **kw)

    assert torch.equal(res1["delta"], res2["delta"])
    assert res1["objective_before"] == res2["objective_before"]
    assert res1["objective_after"] == res2["objective_after"]
    assert res1["upload_norm"] == res2["upload_norm"]
    assert res1["loss_evaluations"] == res2["loss_evaluations"]
    assert res1["gradient_evaluations"] == res2["gradient_evaluations"]


def test_trim_ascent_upload_high_norm_identical_updates():
    weight, bias, x, y, _ = _trim_upload_fixture()
    clip_norm = 0.4
    # Coalition deltas have large norm (10x clip_norm) and are identical
    high_cd = torch.full((3, 6), 10.0, dtype=torch.float64)
    res = trim_ascent_upload(
        weight=weight, bias=bias, owned_x=x, owned_y=y,
        coalition_deltas=high_cd, clip_norm=clip_norm, total_submitted=10,
        seed=42, beta=0.2, z=0.84, steps=5, restarts=2,
    )
    delta = res["delta"]
    assert float(torch.linalg.vector_norm(delta)) <= clip_norm + 1e-7

    # Since inputs were identical, clipped coalition updates are identical with norm clip_norm, s=0
    cd_clipped = high_cd * (clip_norm / torch.linalg.vector_norm(high_cd, dim=1, keepdim=True))
    mu_clipped = cd_clipped.mean(dim=0)
    assert torch.allclose(delta, mu_clipped, atol=1e-6)

    # Float32 round-trip verification
    delta32 = delta.float()
    assert float(torch.linalg.vector_norm(delta32)) <= clip_norm + 1e-6


def test_trim_ascent_upload_round_trip_float32():
    weight, bias, x, y, cd = _trim_upload_fixture()
    clip_norm = 0.4
    res = trim_ascent_upload(
        weight=weight, bias=bias, owned_x=x, owned_y=y,
        coalition_deltas=cd, clip_norm=clip_norm, total_submitted=8,
        seed=42, beta=0.2, z=0.84, steps=5, restarts=2,
    )
    delta = res["delta"]
    delta32 = delta.float()
    eps = 1e-6
    assert float(torch.linalg.vector_norm(delta32)) <= clip_norm + eps
    cd_clipped = cd * torch.clamp(clip_norm / torch.linalg.vector_norm(cd, dim=1, keepdim=True).clamp_min(1e-300), max=1.0)
    mu = cd_clipped.mean(dim=0)
    s = cd_clipped.std(dim=0, unbiased=False)
    lower = mu - 0.84 * s
    upper = mu + 0.84 * s
    assert (delta32 >= lower.float() - eps).all()
    assert (delta32 <= upper.float() + eps).all()


# -----------------------------------------------------------------------------
# 5. BehaviorPlan and Config Integration Tests for owned_trim
# -----------------------------------------------------------------------------

def test_owned_trim_config_defaults_and_validation():
    cfg = {
        "workload": {"features_path": "x"},
        "behaviors": [{"type": "owned_trim", "fraction": 0.2}],
    }
    resolved = resolve(cfg)
    b, = resolved["behaviors"]
    assert b["type"] == "owned_trim"
    assert b["steps"] == 20
    assert b["restarts"] == 3
    assert b["step_ratio"] == 0.25
    assert b["z"] == 0.84
    assert b["beta"] == 0.2

    # Invalid z
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["behaviors"][0]["z"] = -1.0
    with pytest.raises(ConfigError):
        resolve(bad_cfg)

    # Invalid beta
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["behaviors"][0]["beta"] = 0.5
    with pytest.raises(ConfigError):
        resolve(bad_cfg)


def test_behavior_plan_owned_trim_upload_respects_constraints():
    cfg = {
        "workload": {"features_path": "x"},
        "federation": {"num_clients": 6, "rounds": 1},
        "server": {"clip_norm": 0.5},
        "behaviors": [{"type": "owned_trim", "fraction": 0.5, "steps": 5, "restarts": 2, "z": 0.84, "beta": 0.2}],
    }
    res = resolve(cfg)
    plan = BehaviorPlan(res["behaviors"], num_clients=6, attack_seed=1000, n_classes=2)
    glob = OrderedDict([("head.weight", torch.zeros(2, 2)), ("head.bias", torch.zeros(2))])
    records = {
        c: {
            "honest_delta": OrderedDict([
                ("head.weight", torch.tensor([[0.05 * c, -0.02 * c], [0.03 * c, 0.04 * c]])),
                ("head.bias", torch.tensor([0.05 * c, -0.06 * c])),
            ]),
        }
        for c in range(6)
    }
    owned_ids = plan.owned_ids()
    owned_data = {
        c: (torch.tensor([[-1.0, 0.5], [1.0, -0.5]]), torch.tensor([0, 1]))
        for c in owned_ids
    }
    out = plan.owned_upload_overrides(
        {c: records[c] for c in owned_ids},
        glob,
        round_num=1,
        owned_data=owned_data,
        clip_norm=0.5,
        total_submitted=6,
        released_delta=torch.zeros(6, dtype=torch.float64),
    )
    assert set(out.keys()) == owned_ids
    diag, = plan.last_owned_attack_diagnostics
    assert diag["type"] == "owned_trim"
    assert diag["z"] == 0.84
    assert diag["beta"] == 0.2
    assert diag["upload_norm"] <= 0.5 + 1e-6

    # Verify all malicious clients receive the exact same upload
    first_c = min(owned_ids)
    for c in owned_ids:
        for k in glob:
            assert torch.equal(out[c][k], out[first_c][k])


def test_owned_trim_cannot_be_affected_by_honest_records():
    cfg = {
        "workload": {"features_path": "x"},
        "federation": {"num_clients": 6, "rounds": 1},
        "server": {"clip_norm": 0.5},
        "behaviors": [{"type": "owned_trim", "fraction": 0.5, "steps": 5, "restarts": 2}],
    }
    res = resolve(cfg)
    plan = BehaviorPlan(res["behaviors"], num_clients=6, attack_seed=1000, n_classes=2)
    glob = OrderedDict([("head.weight", torch.zeros(2, 2)), ("head.bias", torch.zeros(2))])
    records = {
        c: {
            "honest_delta": OrderedDict([
                ("head.weight", torch.tensor([[0.05 * c, -0.02 * c], [0.03 * c, 0.04 * c]])),
                ("head.bias", torch.tensor([0.05 * c, -0.06 * c])),
            ]),
        }
        for c in range(6)
    }
    owned_ids = plan.owned_ids()
    owned_data = {
        c: (torch.tensor([[-1.0, 0.5], [1.0, -0.5]]), torch.tensor([0, 1]))
        for c in owned_ids
    }
    out1 = plan.owned_upload_overrides(
        {c: records[c] for c in owned_ids},
        glob,
        round_num=1,
        owned_data=owned_data,
        clip_norm=0.5,
        total_submitted=6,
        released_delta=torch.zeros(6, dtype=torch.float64),
    )
    # Corrupt honest records (non-owned)
    for c in set(range(6)) - owned_ids:
        records[c]["honest_delta"]["head.weight"].fill_(float("nan"))
    out2 = plan.owned_upload_overrides(
        {c: records[c] for c in owned_ids},
        glob,
        round_num=1,
        owned_data=owned_data,
        clip_norm=0.5,
        total_submitted=6,
        released_delta=torch.zeros(6, dtype=torch.float64),
    )
    for c in owned_ids:
        for k in glob:
            assert torch.equal(out1[c][k], out2[c][k])


def test_engine_runs_owned_trim_smoke(tmp_path):
    p = tmp_path / "synthetic.pt"
    x = torch.tensor([[-1.0], [1.0]] * 8)
    y = torch.tensor([0, 1] * 8)
    torch.save({"train_x": x, "train_y": y, "test_x": x[:4], "test_y": y[:4],
                "feat_dim": 1, "n_classes": 2}, p)

    cfg = {
        "workload": {"features_path": str(p), "balance": False},
        "federation": {"num_clients": 4, "rounds": 2},
        "client": {"local_epochs": 1, "lr": 0.1},
        "server": {"clip_norm": 0.5, "rule": "trimmed_mean", "rule_params": {"trim_ratio": 0.2}},
        "behaviors": [{"type": "owned_trim", "fraction": 0.5, "steps": 2, "restarts": 2}],
    }
    wl = FeatureHeadWorkload(resolve(cfg))
    out = run(cfg, workload=wl)
    assert len(out["rounds"]) == 2
    for r in out["rounds"]:
        assert r["refusal"] is None
        diags = r.get("owned_attack_diagnostics", [])
        assert len(diags) == 1
        assert diags[0]["type"] == "owned_trim"
        assert diags[0]["upload_norm"] <= 0.5 + 1e-6
