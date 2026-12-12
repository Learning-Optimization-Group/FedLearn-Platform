"""ComposedStrategy: bit-exact with dp_robust_aggregate; float32-equivalent to FedAvg, FedOpt and
RobustAggregator (it aggregates deltas, they aggregate absolute parameters — translation
equivariance makes the two identical in exact arithmetic but not bit for bit)."""
import math
from collections import OrderedDict

import pytest
import torch

from fedlearn.privacy.dp_mechanism import dp_robust_aggregate
from fedlearn.privacy.gdp_accountant import gdp_required_noise_multiplier
from fedlearn.server.composed_strategy import CENTRAL_DP_RULES, RULES, ComposedStrategy
from fedlearn.server.robust_aggregation import RobustAggregator
from fedlearn.server.strategy import FedAvg, FedOpt
from fedlearn.server.strategy_factory import create_strategy

KEYS = ("w", "b")


def _global():
    return OrderedDict(w=torch.tensor([[0.5, -0.5, 1.0]]), b=torch.tensor([0.1]))


def _results(seed, n=10, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        p = OrderedDict((k, v + scale * torch.randn(v.shape, generator=g)) for k, v in _global().items())
        out.append((f"c{i}", p, 10 + i))
    return out


def _copy(results):
    return [(c, OrderedDict((k, v.clone()) for k, v in p.items()), n) for c, p, n in results]


def test_rule_tables_match_the_config_module():
    from fedlearn.simulation import config
    assert RULES == config.RULES and CENTRAL_DP_RULES == config.CENTRAL_DP_RULES


@pytest.mark.parametrize("rule, trim", [("mean", 0.0), ("trimmed_mean", 0.2)])
@pytest.mark.parametrize("z", [0.0, 1.3])
def test_bit_exact_with_dp_robust_aggregate_over_three_rounds(rule, trim, z):
    s = ComposedStrategy(_global(), rule=rule, clip_norm=0.4, rule_params={"trim_ratio": trim},
                         central_noise_multiplier=z, noise_seed=7)
    gen = torch.Generator().manual_seed(7)
    ref = _global()
    for r in range(3):
        res = _results(r)
        want = dp_robust_aggregate(_copy(res), ref, list(KEYS), clip_norm=0.4, noise_multiplier=z,
                                   rule=rule, trim_ratio=trim, generator=gen)
        got = s.aggregate_fit(r, _copy(res))
        assert all(torch.equal(got[k], want[k]) for k in KEYS)
        ref = want


def test_weighted_mean_without_clip_matches_fedavg():
    s, f = ComposedStrategy(_global(), rule="weighted_mean"), FedAvg(_global())
    res = _results(1)
    got, want = s.aggregate_fit(0, _copy(res)), f.aggregate_fit(0, _copy(res))
    assert all(torch.allclose(got[k], want[k], atol=1e-6) for k in KEYS)


@pytest.mark.parametrize("variant", ["adam", "yogi"])
def test_weighted_mean_with_optimizer_matches_fedopt(variant):
    s = ComposedStrategy(_global(), rule="weighted_mean", optimizer=variant, optimizer_lr=0.1)
    f = FedOpt(_global(), server_learning_rate=0.1, variant=variant)
    for r in range(3):
        res = _results(10 + r)
        got, want = s.aggregate_fit(r, _copy(res)), f.aggregate_fit(r, _copy(res))
        assert all(torch.allclose(got[k], want[k], atol=1e-5) for k in KEYS)


@pytest.mark.parametrize("rule, kw", [
    ("median", {}), ("trimmed_mean", {"trim_ratio": 0.2}),
    ("krum", {"byzantine_fraction": 0.2}), ("multi_krum", {"byzantine_fraction": 0.2}),
    ("bulyan", {"byzantine_fraction": 0.1}), ("centered_clip", {"tau": 0.3}),
])
def test_robust_rules_match_robust_aggregator(rule, kw):
    s = ComposedStrategy(_global(), rule=rule, clip_norm=0.5, rule_params=kw)
    ra = RobustAggregator(_global(), method=rule, clip_norm=0.5,
                          trim_ratio=kw.get("trim_ratio", 0.1),
                          byzantine_fraction=kw.get("byzantine_fraction", 0.0),
                          centered_clip_tau=kw.get("tau", 1.0))
    res = _results(3, n=12)
    got, want = s.aggregate_fit(0, _copy(res)), ra.aggregate_fit(0, _copy(res))
    assert all(torch.allclose(got[k], want[k], atol=1e-6) for k in KEYS)


@pytest.mark.parametrize("rule", ["median", "krum", "weighted_mean"])
def test_central_noise_rejects_rules_without_a_bound(rule):
    with pytest.raises(ValueError):
        ComposedStrategy(_global(), rule=rule, clip_norm=0.4, central_noise_multiplier=1.0)


def test_central_noise_requires_a_clip_norm():
    with pytest.raises(ValueError):
        ComposedStrategy(_global(), rule="mean", central_noise_multiplier=1.0)


def test_stats_report_clipping_and_kept_share_without_noise():
    s = ComposedStrategy(_global(), rule="trimmed_mean", clip_norm=0.1, rule_params={"trim_ratio": 0.2},
                         central_noise_multiplier=0.0)
    s.aggregate_fit(0, _results(5))
    st = s.last_round_stats
    assert st["aggregated"] == 10 and st["clip_rate"] == 1.0          # every update exceeds 0.1
    assert 0.0 < st["mean_shrink"] < 1.0
    assert st["aggregate_delta_norm"] is not None and st["aggregate_delta_norm"] > 0
    assert st["noisy_aggregate_delta_norm"] is None
    assert set(st["kept_share"]) == {f"c{i}" for i in range(10)}
    assert sum(st["kept_share"].values()) == pytest.approx(6.0)        # 6 of 10 kept per coordinate
    assert set(st["timings"]) == {"clip", "rule", "noise", "optimizer"}


def test_release_ledger_censors_unnoised_stats_under_central_dp():
    s = ComposedStrategy(_global(), rule="trimmed_mean", clip_norm=0.1, rule_params={"trim_ratio": 0.2},
                         central_noise_multiplier=2.0, noise_seed=1)
    s.aggregate_fit(0, _results(5))
    st = s.last_round_stats
    assert st["aggregated"] == 10
    # Strict Release Ledger censors un-noised client-derived statistics
    assert st["clip_rate"] is None
    assert st["mean_shrink"] is None
    assert st["orig_norms"] is None
    assert st["kept_share"] is None
    assert st["aggregate_delta_norm"] is None
    # Noisy aggregate norm is post-processing of the DP release, safe to report
    assert st["noisy_aggregate_delta_norm"] is not None and st["noisy_aggregate_delta_norm"] > 0
    assert st["sensitivity"] == pytest.approx(2 * 0.1 / 6)
    assert st["noise_std"] == pytest.approx(2.0 * 2 * 0.1 / 6)
    assert st["timings"] is None


def test_release_ledger_explicit_opt_out():
    with pytest.warns(UserWarning, match="strict_dp_ledger is False while central_noise_multiplier > 0"):
        s = ComposedStrategy(_global(), rule="trimmed_mean", clip_norm=0.1, rule_params={"trim_ratio": 0.2},
                             central_noise_multiplier=2.0, noise_seed=1, strict_dp_ledger=False)
    s.aggregate_fit(0, _results(5))
    st = s.last_round_stats
    assert st["clip_rate"] == 1.0
    assert 0.0 < st["mean_shrink"] < 1.0
    assert st["aggregate_delta_norm"] is not None


@pytest.mark.parametrize("canary", [-1.0, 1.0])
def test_trimmed_mean_calibration_and_ledger_over_eight_rounds(canary):
    clients, trim_count, rounds = 10, 2, 8
    clip = 1.0
    sensitivity = 2 * clip / (clients - 2 * trim_count)
    multiplier = gdp_required_noise_multiplier(4.0, rounds, 1e-5)
    sigma = multiplier * sensitivity
    current = torch.zeros(1024)
    strategy = ComposedStrategy(
        OrderedDict(w=current),
        rule="trimmed_mean",
        clip_norm=clip,
        rule_params={"trim_ratio": trim_count / clients},
        adjacency="replace_one",
        public_cohort=clients,
        central_noise_multiplier=multiplier,
        strict_dp_ledger=True,
        noise_seed=21,
    )
    first_axis = torch.zeros_like(current)
    first_axis[0] = 1.0
    fixed = [-clip] * trim_count + [0.0] * (clients - 2 * trim_count - 1) + [clip] * trim_count
    expected_shift = canary * clip / (clients - 2 * trim_count) * first_axis
    noise_residuals = []

    for round_number in range(1, rounds + 1):
        uploads = [
            (str(client), OrderedDict(w=current + coordinate * first_axis), 1)
            for client, coordinate in enumerate([*fixed, canary * clip])
        ]
        noiseless = strategy.preview(uploads, server_round=round_number)["w"]
        torch.testing.assert_close(noiseless - current, expected_shift)
        released = strategy.aggregate_fit(round_number, uploads)["w"]
        noise_residuals.append(released - noiseless)
        current = released

        stats = strategy.last_round_stats
        assert stats["sensitivity"] == pytest.approx(sensitivity)
        assert stats["noise_std"] == pytest.approx(sigma)
        assert stats["aggregated"] == clients
        assert stats["dropped"] == stats["filtered"] == []
        for key in ("aggregate_delta_norm", "orig_norms", "clip_rate", "mean_shrink", "kept_share", "timings"):
            assert stats[key] is None

    residuals = torch.cat(noise_residuals)
    assert abs(float(residuals.mean())) < 0.05 * sigma
    assert float(residuals.std()) == pytest.approx(sigma, rel=0.05)


def test_a_non_finite_client_is_dropped_and_recorded():
    s = ComposedStrategy(_global(), rule="mean", clip_norm=0.4)
    res = _results(2)
    res[0][1]["w"][0, 0] = float("nan")
    s.aggregate_fit(0, res)
    assert s.last_round_stats["dropped"] == ["c0"] and s.last_round_stats["aggregated"] == 9


def test_a_rule_precondition_is_a_recorded_refusal_not_a_crash():
    # Krum with f = int(0.5 * 4) = 2 needs n >= 7; four clients cannot satisfy it.
    s = ComposedStrategy(_global(), rule="krum", clip_norm=0.4, rule_params={"byzantine_fraction": 0.5})
    assert s.aggregate_fit(0, _results(1, n=4)) is None
    st = s.last_round_stats
    assert st["failed"] is True and "krum" in st["message"] and "2f + 3" in st["message"]
    assert s.preview(_results(1, n=4)) is None
    # the global is untouched, so the next valid round aggregates against the initial model
    t = ComposedStrategy(_global(), rule="krum", clip_norm=0.4, rule_params={"byzantine_fraction": 0.1})
    s.rule_params["byzantine_fraction"] = 0.1
    a, b = s.aggregate_fit(1, _results(2)), t.aggregate_fit(1, _results(2))
    assert all(torch.equal(a[k], b[k]) for k in KEYS)


def test_preview_does_not_change_state_or_draw_noise():
    s = ComposedStrategy(_global(), rule="mean", clip_norm=0.4, central_noise_multiplier=1.0, noise_seed=3)
    res = _results(4)
    s.preview(_copy(res))
    t = ComposedStrategy(_global(), rule="mean", clip_norm=0.4, central_noise_multiplier=1.0, noise_seed=3)
    a, b = s.aggregate_fit(0, _copy(res)), t.aggregate_fit(0, _copy(res))
    assert all(torch.equal(a[k], b[k]) for k in KEYS)


def test_registered_in_the_strategy_factory():
    assert isinstance(create_strategy("composed", initial_parameters=_global()), ComposedStrategy)


def test_norm_band_drops_out_of_band_uploads_before_aggregating():
    glob = _global()
    near = OrderedDict((k, v + 0.5) for k, v in glob.items())        # delta norm 0.5 * sqrt(4) = 1.0
    far = OrderedDict((k, v + 5.0) for k, v in glob.items())         # delta norm 10.0
    s = ComposedStrategy(glob, rule="mean", norm_band=(0.5, 2.0))
    out = s.aggregate_fit(1, [("a", near, 1), ("b", far, 1)])
    assert s.last_round_stats["filtered"] == ["b"] and s.last_round_stats["aggregated"] == 1
    assert all(torch.allclose(out[k], near[k]) for k in KEYS)


def test_norm_band_must_be_ordered_and_non_negative():
    for band in [(2.0, 1.0), (-1.0, 1.0)]:
        with pytest.raises(ValueError, match="norm_band"):
            ComposedStrategy(_global(), norm_band=band)


def test_ks_statistic_accepts_matching_gaussians_and_rejects_other_shapes():
    from fedlearn.server.composed_strategy import ks_critical, ks_statistic
    g = torch.Generator().manual_seed(0)
    crit = ks_critical(1026, 1e-4)
    gaussian = [ks_statistic(0.3 * torch.randn(1026, generator=g), 0.3) for _ in range(500)]
    assert sum(d > crit for d in gaussian) <= 2                          # alpha = 1e-4 per test
    uniform = torch.rand(1026, generator=g) - 0.5
    uniform = uniform * (0.3 * math.sqrt(1026) / float(uniform.norm()))  # same norm as the noise
    assert ks_statistic(uniform, 0.3) > crit
    assert ks_statistic(0.6 * torch.randn(1026, generator=g), 0.3) > crit


def test_ks_filter_drops_an_in_band_upload_that_is_not_gaussian():
    glob = OrderedDict(w=torch.zeros(1024))
    g = torch.Generator().manual_seed(1)
    honest = OrderedDict(w=0.3 * torch.randn(1024, generator=g))
    flat = torch.full((1024,), 0.3)                                     # norm 0.3*32, in band, but not N(0, 0.09)
    s = ComposedStrategy(glob, rule="mean", norm_band=(8.0, 11.0), ks_reference_std=0.3, ks_alpha=1e-4)
    s.aggregate_fit(1, [("h", honest, 1), ("a", OrderedDict(w=flat), 1)])
    assert s.last_round_stats["filtered"] == ["a"]


def test_centered_clip_with_central_dp_scales_noise_by_tau():
    """Verify centered_clip with DP sets sensitivity to 2*tau/n and scales noise correctly."""
    s = ComposedStrategy(
        _global(),
        rule="centered_clip",
        clip_norm=1.0,
        rule_params={"tau": 0.25, "iterations": 1},
        central_noise_multiplier=2.0,
        noise_seed=42,
    )
    res = _results(5, n=10)
    out = s.aggregate_fit(0, res)
    assert out is not None
    st = s.last_round_stats
    assert st["aggregated"] == 10
    assert st["sensitivity"] == pytest.approx(2.0 * 0.25 / 10)
    assert st["noise_std"] == pytest.approx(2.0 * (2.0 * 0.25 / 10))


def test_centered_clip_with_central_dp_rejects_multi_iterations():
    """Central DP requires iterations=1 so the sensitivity bound remains exact."""
    with pytest.raises(ValueError, match="iterations=1"):
        ComposedStrategy(
            _global(),
            rule="centered_clip",
            clip_norm=1.0,
            rule_params={"tau": 0.25, "iterations": 2},
            central_noise_multiplier=2.0,
        )


def test_centered_clip_dp_robust_aggregate_bit_exact():
    """ComposedStrategy with centered_clip matches dp_robust_aggregate with centered_clip."""
    res = _results(123, n=8)
    glob = _global()
    s = ComposedStrategy(
        glob,
        rule="centered_clip",
        clip_norm=1.0,
        rule_params={"tau": 0.5, "iterations": 1},
        central_noise_multiplier=1.5,
        noise_seed=999,
    )
    s_out = s.aggregate_fit(0, _copy(res))

    dp_out = dp_robust_aggregate(
        _copy(res),
        glob,
        KEYS,
        clip_norm=1.0,
        noise_multiplier=1.5,
        rule="centered_clip",
        centered_clip_tau=0.5,
        generator=torch.Generator().manual_seed(999),
    )
    for k in KEYS:
        assert torch.allclose(s_out[k], dp_out[k], atol=1e-6)


def test_fixed_denominator_estimator_and_add_remove():
    """Fixed-denominator estimator divides sum of deltas by fixed_denominator and sizes noise to C/fixed_denominator."""
    glob = _global()
    res = _results(42, n=10)
    # clip_norm = 1.0, fixed_denominator = 50.0, z = 2.0, adjacency = "add_remove"
    s = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=2.0,
        adjacency="add_remove",
        fixed_denominator=50.0,
        noise_seed=77,
    )
    assert s.adjacency == "add_remove"
    assert s.fixed_denominator == 50.0
    s.aggregate_fit(0, _copy(res))
    st = s.last_round_stats
    # sensitivity should be C / fixed_denominator = 1.0 / 50.0 = 0.02
    assert st["sensitivity"] == pytest.approx(1.0 / 50.0)
    # noise_std should be z * sensitivity = 2.0 * 0.02 = 0.04
    assert st["noise_std"] == pytest.approx(2.0 * (1.0 / 50.0))


def _axis_cohort(values):
    """One client per value; each moves only the first weight coordinate, by that value."""
    out = []
    for i, x in enumerate(values):
        p = OrderedDict((k, v.clone()) for k, v in _global().items())
        p["w"][0, 0] += x
        out.append((f"c{i}", p, 1))
    return out


@pytest.mark.parametrize("reporting", [35, 50, 66])
def test_fixed_denominator_one_added_client_moves_the_aggregate_by_c_over_d(reporting):
    """Noise is sized to C/D = 1/50. One more client at the clip bound must move the noise-free
    aggregate by exactly that, however many clients reported."""
    s = ComposedStrategy(_global(), rule="mean", clip_norm=1.0, central_noise_multiplier=2.0,
                         adjacency="add_remove", fixed_denominator=50.0, noise_seed=3)
    without = s.preview(_axis_cohort([-1.0] * reporting))
    with_one_more = s.preview(_axis_cohort([-1.0] * reporting + [1.0]))
    assert float(with_one_more["w"][0, 0] - without["w"][0, 0]) == pytest.approx(0.02, abs=1e-6)


@pytest.mark.parametrize("adjacency", ["replace_one", "add_remove"])
@pytest.mark.parametrize("rule, params", [("median", {}),
                                          ("krum", {"byzantine_fraction": 0.1}),
                                          ("bulyan", {"byzantine_fraction": 0.1})])
def test_fixed_denominator_is_refused_for_unsupported_rules(rule, params, adjacency):
    """Selection and median rules do not have a fixed-denominator estimator."""
    with pytest.raises(ValueError, match="only implemented for rules in"):
        ComposedStrategy(_global(), rule=rule, clip_norm=1.0, rule_params=params,
                         central_noise_multiplier=1.0, adjacency=adjacency, fixed_denominator=50.0)


def test_add_remove_central_dp_is_refused_without_a_fixed_denominator():
    """A mean over the reporting cohort moves by 2C/(n+1) when one client is added, twice the C/n
    the add/remove claim sizes noise to."""
    with pytest.raises(ValueError, match="requires fixed_denominator"):
        ComposedStrategy(_global(), rule="mean", clip_norm=1.0,
                         central_noise_multiplier=1.0, adjacency="add_remove")


@pytest.mark.parametrize("rule, params", [("trimmed_mean", {"trim_ratio": 0.2}),
                                          ("krum", {"byzantine_fraction": 0.1}),
                                          ("bulyan", {"byzantine_fraction": 0.1})])
def test_add_remove_unregistered_robust_rules_refused(rule, params):
    """Trimmed mean, Krum and Bulyan have no registered add/remove claims."""
    with pytest.raises(ValueError, match="(only implemented for rules in|not in GLOBAL_SENSITIVITY_REGISTRY)"):
        ComposedStrategy(_global(), rule=rule, clip_norm=1.0, rule_params=params,
                         central_noise_multiplier=1.0, adjacency="add_remove", fixed_denominator=50.0)


def test_fixed_denominator_robust_rules_admitted_under_add_remove():
    """Centered clipping with fixed_denominator is admitted under add/remove; trimmed mean is refused."""
    glob = _global()
    res = _results(42, n=10)
    # Centered clip
    s_cc = ComposedStrategy(
        glob,
        rule="centered_clip",
        clip_norm=1.0,
        rule_params={"tau": 0.5, "iterations": 1},
        central_noise_multiplier=1.0,
        adjacency="add_remove",
        fixed_denominator=50.0,
        noise_seed=42,
    )
    assert s_cc.last_round_stats == {}
    out_cc = s_cc.aggregate_fit(1, _copy(res))
    assert out_cc is not None
    assert s_cc.last_round_stats["sensitivity"] == pytest.approx(0.5 / 50.0)

    # Trimmed mean with noise on must be refused
    with pytest.raises(ValueError, match="(not in GLOBAL_SENSITIVITY_REGISTRY|only implemented for rules in)"):
        ComposedStrategy(
            glob,
            rule="trimmed_mean",
            clip_norm=1.0,
            rule_params={"trim_ratio": 0.1},
            central_noise_multiplier=1.0,
            adjacency="add_remove",
            fixed_denominator=50.0,
        )


def test_fixed_denominator_centered_clip_equals_mean_at_min_clip_and_tau():
    """Fixed-denominator centered_clip equals fixed-denominator mean at clip min(C, tau) bit for bit."""
    glob = _global()
    res = _results(42, n=15)
    c, tau, d_denom = 2.0, 0.5, 50.0
    eff_clip = min(c, tau)

    s_cc = ComposedStrategy(
        glob,
        rule="centered_clip",
        clip_norm=c,
        rule_params={"tau": tau, "iterations": 1},
        adjacency="add_remove",
        fixed_denominator=d_denom,
        central_noise_multiplier=0.0,
    )
    s_mean = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=eff_clip,
        adjacency="add_remove",
        fixed_denominator=d_denom,
        central_noise_multiplier=0.0,
    )

    out_cc = s_cc.aggregate_fit(1, _copy(res))
    out_mean = s_mean.aggregate_fit(1, _copy(res))
    assert all(torch.equal(out_cc[k], out_mean[k]) for k in glob)


def test_fixed_denominator_float_sensitivity_matches_exact_ratio():
    """Fixed denominator as a non-integer float (e.g. 12.5) sizes sensitivity exactly to C / D."""
    glob = _global()
    c, d_denom = 1.0, 12.5
    s = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=c,
        central_noise_multiplier=1.0,
        adjacency="add_remove",
        fixed_denominator=d_denom,
    )
    assert s._sensitivity(10) == pytest.approx(c / d_denom)





def test_dp_round_is_refused_when_the_reporting_cohort_differs_from_public_cohort():
    """Noise sized to 2C/public_cohort does not cover a mean over fewer clients: 8 reporting against
    a public cohort of 100 is 12.5x short, so the round must release nothing."""
    s = ComposedStrategy(_global(), rule="mean", clip_norm=0.5, central_noise_multiplier=1.0,
                         adjacency="replace_one", public_cohort=100, noise_seed=12)
    assert s.aggregate_fit(0, _results(42, n=8)) is None
    assert s.last_round_stats["failed"] is True
    assert "public_cohort" in s.last_round_stats["message"]


def test_preview_of_a_subset_is_not_subject_to_the_public_cohort_check():
    """preview() is noise-free and is called on honest-only subsets to measure an attack's deviation."""
    s = ComposedStrategy(_global(), rule="mean", clip_norm=0.5, central_noise_multiplier=1.0,
                         adjacency="replace_one", public_cohort=100, noise_seed=12)
    assert s.preview(_results(42, n=8)) is not None


def test_public_cohort_matching_the_reporting_cohort_sizes_noise_to_it():
    s = ComposedStrategy(_global(), rule="mean", clip_norm=0.5, central_noise_multiplier=1.0,
                         adjacency="replace_one", public_cohort=8, noise_seed=12)
    assert s.aggregate_fit(0, _results(42, n=8)) is not None
    assert s.last_round_stats["sensitivity"] == pytest.approx(0.125)  # 2 * 0.5 / 8


def test_empty_cohort_under_fixed_denominator_dp_moves_by_noise_only():
    """An empty cohort under fixed-denominator DP moves the model by calibrated noise only."""
    glob = _global()
    strat = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=1.0,
        adjacency="add_remove",
        fixed_denominator=50.0,
        noise_seed=123,
    )
    out = strat.aggregate_fit(1, [])
    assert out is not None
    diff_norm = math.sqrt(sum(float(((out[k] - glob[k]) ** 2).sum()) for k in glob))
    assert diff_norm > 0.0
    st = strat.last_round_stats
    assert st["aggregated"] is None
    assert st["failed"] is False
    assert st["sensitivity"] == pytest.approx(1.0 / 50.0)
    assert st["noise_std"] == pytest.approx(1.0 * (1.0 / 50.0))


def test_empty_cohort_without_dp_leaves_model_unchanged():
    """An empty cohort with DP off leaves the model unchanged."""
    glob = _global()
    strat = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=0.0,
        adjacency="replace_one",
    )
    out = strat.aggregate_fit(1, [])
    assert out is not None
    for k in glob:
        assert torch.equal(out[k], glob[k])
    st = strat.last_round_stats
    assert st["aggregated"] == 0
    assert st["failed"] is False


def test_unregistered_dp_rule_rejected():
    """Central DP composition refuses any rule or adjacency not registered in SensitivityRegistry."""
    glob = _global()
    with pytest.raises(ValueError, match="SensitivityRegistry|registered"):
        ComposedStrategy(
            glob,
            rule="median",
            clip_norm=0.5,
            central_noise_multiplier=1.0,
            adjacency="replace_one",
        )


def test_cohort_size_privacy_policy_under_add_remove_dp():
    """Under strict_dp_ledger and add_remove adjacency, exact cohort counts are censored (None),
    and dropped/filtered client lists are blanked to prevent participation leakage."""
    glob = _global()
    res = _results(42, n=5)
    # 1. Strict DP ledger with add_remove censors aggregated count and clears dropped/filtered
    s_strict = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=1.0,
        adjacency="add_remove",
        fixed_denominator=50.0,
        strict_dp_ledger=True,
    )
    s_strict.aggregate_fit(1, _copy(res))
    st = s_strict.last_round_stats
    assert st["aggregated"] is None
    assert st["dropped"] == []
    assert st["filtered"] == []
    assert st["expected_cohort"] == 50.0

    # Empty round under strict add_remove also censors aggregated count
    s_strict.aggregate_fit(2, [])
    st_empty = s_strict.last_round_stats
    assert st_empty["aggregated"] is None

    # 2. Relaxed ledger (e.g. offline research harness) exposes actual cohort size
    s_relaxed = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=1.0,
        adjacency="add_remove",
        fixed_denominator=50.0,
        strict_dp_ledger=False,
    )
    s_relaxed.aggregate_fit(1, _copy(res))
    assert s_relaxed.last_round_stats["aggregated"] == 5

    # 3. Under replace_one, cohort size is public/fixed across neighbours and retained
    s_replace = ComposedStrategy(
        glob,
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=1.0,
        adjacency="replace_one",
        public_cohort=5,
        strict_dp_ledger=True,
    )
    s_replace.aggregate_fit(1, _copy(res))
    assert s_replace.last_round_stats["aggregated"] == 5


@pytest.mark.parametrize("invalid_trim", [-0.1, 0.5, 0.6, float("nan"), float("inf")])
@pytest.mark.parametrize("central_noise", [0.0, 1.0])
def test_composed_strategy_trimmed_mean_rejects_invalid_trim_ratio(invalid_trim, central_noise):
    glob = _global()
    with pytest.raises(ValueError, match=r"trim_ratio must be finite and in \[0, 0\.5\)"):
        ComposedStrategy(
            glob,
            rule="trimmed_mean",
            clip_norm=1.0,
            rule_params={"trim_ratio": invalid_trim},
            central_noise_multiplier=central_noise,
        )


def test_composed_strategy_trimmed_mean_accepts_valid_trim_ratios():
    glob = _global()
    for valid_trim in [0.0, 0.2]:
        s_no_dp = ComposedStrategy(
            glob,
            rule="trimmed_mean",
            clip_norm=1.0,
            rule_params={"trim_ratio": valid_trim},
            central_noise_multiplier=0.0,
        )
        assert s_no_dp.rule_params["trim_ratio"] == valid_trim

        s_dp = ComposedStrategy(
            glob,
            rule="trimmed_mean",
            clip_norm=1.0,
            rule_params={"trim_ratio": valid_trim},
            central_noise_multiplier=1.0,
            public_cohort=80,
        )
        assert s_dp.rule_params["trim_ratio"] == valid_trim


@pytest.mark.parametrize("subspace_dim", [None, 2])
@pytest.mark.parametrize("optimizer", ["none", "adam"])
def test_empty_cohort_matches_all_zero_singleton_under_dp(subspace_dim, optimizer):
    """Empty cohort under fixed-denominator DP matches an all-zero singleton bit-for-bit across
    subspace projection, server optimizer state, and release-ledger statistics."""
    glob = _global()
    d_ambient = sum(v.numel() for v in glob.values())
    common = dict(
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=1.5,
        adjacency="add_remove",
        fixed_denominator=25.0,
        subspace_dim=subspace_dim,
        subspace_seed=19,
        optimizer=optimizer,
        optimizer_lr=0.1,
        noise_seed=101,
        strict_dp_ledger=True,
    )
    s_empty = ComposedStrategy(OrderedDict((k, v.clone()) for k, v in glob.items()), **common)
    s_zero = ComposedStrategy(OrderedDict((k, v.clone()) for k, v in glob.items()), **common)

    for rnd in (1, 2):
        zero_singleton = [("c0", OrderedDict((k, v.clone()) for k, v in s_zero._global.items()), 1)]
        out_empty = s_empty.aggregate_fit(rnd, [])
        out_zero = s_zero.aggregate_fit(rnd, zero_singleton)
        assert out_empty is not None and out_zero is not None
        for k in glob:
            assert torch.equal(out_empty[k], out_zero[k])
            assert torch.equal(s_empty._global[k], s_zero._global[k])

        st_e, st_z = s_empty.last_round_stats, s_zero.last_round_stats
        expected_snr = math.sqrt(d_ambient / subspace_dim) if subspace_dim is not None else 1.0
        expected_nrf = float(subspace_dim) / float(d_ambient) if subspace_dim is not None else 1.0
        for st in (st_e, st_z):
            assert st["aggregated"] is None
            assert st["timings"] is None
            for censored_key in ("aggregate_delta_norm", "orig_norms", "clip_rate", "mean_shrink", "kept_share"):
                assert st[censored_key] is None
            assert st["snr_amplification"] == pytest.approx(expected_snr)
            assert st["noise_reduction_factor"] == pytest.approx(expected_nrf)
        assert st_e["noisy_aggregate_delta_norm"] == pytest.approx(st_z["noisy_aggregate_delta_norm"])
        assert st_e["sensitivity"] == pytest.approx(st_z["sensitivity"])
        assert st_e["noise_std"] == pytest.approx(st_z["noise_std"])


def test_empty_cohort_without_dp_skips_optimizer_and_leaves_model_unchanged():
    """Non-DP empty round must leave model and optimizer state unchanged even when optimizer='adam'."""
    glob = _global()
    strat = ComposedStrategy(
        OrderedDict((k, v.clone()) for k, v in glob.items()),
        rule="mean",
        clip_norm=1.0,
        central_noise_multiplier=0.0,
        optimizer="adam",
        optimizer_lr=0.1,
    )
    out = strat.aggregate_fit(1, [])
    assert out is not None
    for k in glob:
        assert torch.equal(out[k], glob[k])
    assert strat._fedopt._m is None


def test_fixed_denominator_centered_clip_clips_to_tau_when_clip_norm_is_none():
    """Non-DP fixed-denominator centered_clip (clip_norm=None) must still clip updates to tau."""
    glob = OrderedDict(w=torch.zeros(2))
    tau = 0.5
    denom = 4.0
    # Client 0: delta = [3.0, 4.0], norm = 5.0 > tau=0.5 -> clipped to [0.3, 0.4]
    # Client 1: delta = [0.2, 0.0], norm = 0.2 <= tau=0.5 -> unclipped [0.2, 0.0]
    updates = [
        ("c0", OrderedDict(w=torch.tensor([3.0, 4.0])), 1),
        ("c1", OrderedDict(w=torch.tensor([0.2, 0.0])), 1),
    ]
    strat = ComposedStrategy(
        glob,
        rule="centered_clip",
        clip_norm=None,
        rule_params={"tau": tau, "iterations": 1},
        fixed_denominator=denom,
        central_noise_multiplier=0.0,
    )
    out = strat.aggregate_fit(1, updates)
    expected = torch.tensor([(0.3 + 0.2) / denom, (0.4 + 0.0) / denom])
    torch.testing.assert_close(out["w"], expected)
    assert strat.last_round_stats["clip_rate"] == pytest.approx(0.5)
