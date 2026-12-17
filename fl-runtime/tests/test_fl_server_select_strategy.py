import json
import os
import sys
from argparse import Namespace
from collections import OrderedDict

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fl_server  # noqa: E402

import fedlearn as fl  # noqa: E402
from fedlearn.server import (  # noqa: E402
    DeComFL,
    FedLoRA,
    FedProx,
    FedOpt,
    RobustAggregator,
)


def _args(strategy: str) -> Namespace:
    """Minimal args namespace carrying only the fields select_strategy reads."""
    return Namespace(
        strategy=strategy,
        min_clients=1,
        dataset="cb",          # non-ecg => decomfl uses the 'default' decomfl config
        aggregation="FFA_LORA",
    )


def _initial_parameters() -> "OrderedDict[str, torch.Tensor]":
    """A tiny state dict that also carries a lora_A key so FedLoRA's default FFA_LORA
    mode (which requires the frozen shared A) can be constructed."""
    return OrderedDict(
        [
            ("layer.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_A.weight", torch.zeros(2, 2)),
            ("base_model.model.layer.lora_B.weight", torch.zeros(2, 2)),
        ]
    )


def test_resnet_fedopt_averages_batchnorm_statistics_without_adaptive_steps():
    initial = OrderedDict([('bn.weight', torch.tensor([1.])),
                           ('bn.running_mean', torch.tensor([0.])),
                           ('bn.running_var', torch.tensor([.01]))])
    args = _args('FedOpt')
    args.model_type = 'CIFAR_RESNET18'
    strategy = fl_server.select_strategy(args, initial, None)
    bn = torch.nn.BatchNorm1d(1).eval()
    for round_ in (1, 2):
        values = []
        for weight, mean, variance, count in [(1.01, .1, .009, 1), (1.02, .2, .008, 3)]:
            values.append(('client-' + str(count), OrderedDict([
                ('bn.weight', torch.tensor([weight])),
                ('bn.running_mean', torch.tensor([mean])),
                ('bn.running_var', torch.tensor([variance]))]), count))
        expected = fl.FedAvg(initial).aggregate_fit(round_, [
            (identifier, OrderedDict((k, t.clone()) for k, t in state.items()), n)
            for identifier, state, n in values])
        result = strategy.aggregate_fit(round_, values)
        assert torch.equal(result['bn.running_var'], expected['bn.running_var'])
        assert torch.equal(result['bn.running_mean'], expected['bn.running_mean'])
        assert not torch.equal(result['bn.weight'], expected['bn.weight'])
        assert set(strategy._m) == {'bn.weight'}
        assert set(strategy._v) == {'bn.weight'}
        bn.running_var.copy_(result['bn.running_var'])
        bn.running_mean.copy_(result['bn.running_mean'])
        bn.weight.data.copy_(result['bn.weight'])
        assert torch.isfinite(bn(torch.ones(2, 1))).all()


@pytest.mark.parametrize(
    "strategy_name,expected_cls",
    [
        ("decomfl", DeComFL),
        ("fedlora", FedLoRA),
        ("fedprox", FedProx),
        ("fedopt", FedOpt),
        ("robust", RobustAggregator),
        ("fedavg", fl.FedAvg),
        ("FedAvg", fl.FedAvg),          # case-insensitive
        # FR-28: an unrecognized name no longer falls back to FedAvg — it fails loud. See
        # test_select_strategy_rejects_an_unknown_strategy_name.
    ],
)
def test_select_strategy_maps_name_to_class(strategy_name, expected_cls):
    strategy = fl_server.select_strategy(
        _args(strategy_name), _initial_parameters(), None
    )
    assert isinstance(strategy, expected_cls)


def test_select_strategy_passes_through_min_fit_clients():
    args = _args("fedprox")
    args.min_clients = 3
    strategy = fl_server.select_strategy(args, _initial_parameters(), None)
    assert strategy.min_fit_clients == 3


def test_select_strategy_wires_evaluate_fn():
    sentinel = object()
    strategy = fl_server.select_strategy(_args("robust"), _initial_parameters(), sentinel)
    assert strategy.evaluate_fn is sentinel


# --- SE-11: DP ε-budget passthrough ------------------------------------------------------------


def test_select_strategy_passes_dp_epsilon_budget_to_fedlora():
    """The four ε-budget fields reach FedLoRA, which solves z and commits the accounted trace.

    FR-24: on a live run the accounting must use q=1 (the orchestrator does not subsample), so
    dp_num_clients equals the cohort (min_clients). dp_rounds >= num_rounds is required (FR-25);
    here num_rounds is unset in the minimal args, so that cross-check is inert.
    """
    args = _args("fedlora")
    args.dp_enabled = True
    args.dp_clip_norm = 1.0
    args.dp_target_epsilon = 8.0
    args.dp_delta = 1e-5
    args.dp_num_clients = 1   # == cohort (min_clients=1) => q=1, the only honest live-run value
    args.dp_rounds = 5
    strategy = fl_server.select_strategy(args, _initial_parameters(), None)
    assert isinstance(strategy, FedLoRA)
    assert strategy.dp_enabled is True
    assert strategy.dp_target_epsilon == 8.0
    assert strategy.dp_delta == 1e-5
    assert strategy.dp_num_clients == 1
    assert strategy.dp_rounds == 5
    # FedLoRA owns the ε→z solve: z materialises even though --dp-noise-multiplier was not given,
    # and the accountant's committed ε trace is exposed for the eval card.
    assert strategy.dp_noise_multiplier is not None
    assert strategy.dp_noise_multiplier > 0
    assert strategy.dp_accounted_epsilon is not None
    # q = clients_per_round / N = 1 / 1 = 1 (no subsampling amplification on a live run).
    assert strategy.dp_q == pytest.approx(1.0)
    assert strategy.dp_adjacency == "add_remove"  # --dp-adjacency omitted


def test_select_strategy_passes_raw_noise_multiplier_unchanged():
    """The pre-SE-11 raw-z path still works: z taken verbatim, budget fields stay None."""
    args = _args("fedlora")
    args.dp_enabled = True
    args.dp_clip_norm = 0.5
    args.dp_noise_multiplier = 1.1
    strategy = fl_server.select_strategy(args, _initial_parameters(), None)
    assert strategy.dp_enabled is True
    assert strategy.dp_noise_multiplier == 1.1
    assert strategy.dp_target_epsilon is None
    assert strategy.dp_accounted_epsilon is None  # no δ/rounds => no accounted trace


def test_select_strategy_bare_namespace_still_constructs_fedlora_dp_off():
    """Tests build bare Namespaces without any dp_* fields — the getattr guards must hold."""
    strategy = fl_server.select_strategy(_args("fedlora"), _initial_parameters(), None)
    assert isinstance(strategy, FedLoRA)
    assert strategy.dp_enabled is False
    assert strategy.dp_target_epsilon is None
    assert strategy.dp_accounted_epsilon is None


@pytest.mark.parametrize(
    "bad_fields",
    [
        # target ε without δ/rounds — accountant cannot solve z
        {"dp_target_epsilon": 8.0},
        # both z and target ε — ambiguous budget
        {"dp_target_epsilon": 8.0, "dp_delta": 1e-5, "dp_rounds": 5, "dp_noise_multiplier": 1.0},
        # DP on with neither z nor target ε
        {},
    ],
)
def test_select_strategy_bad_dp_config_is_fatal_startup_error(bad_fields):
    """FedLoRA's ValueError surfaces as a fatal startup exit so the backend's 3-second
    spawn window catches a bad DP config instead of it detonating mid-run."""
    args = _args("fedlora")
    args.dp_enabled = True
    args.dp_clip_norm = 1.0
    for k, v in bad_fields.items():
        setattr(args, k, v)
    with pytest.raises(SystemExit) as excinfo:
        fl_server.select_strategy(args, _initial_parameters(), None)
    assert excinfo.value.code == 1


def test_select_strategy_rejects_subsampling_q_below_1_on_a_live_run():
    """FR-24: the orchestrator performs no Poisson client subsampling (it aggregates whichever
    clients submit), so a live run configured with dp_num_clients > the cohort (q<1) would claim a
    subsampling amplification it never realizes — stamping a falsely-low ε on the eval card. The
    live path must refuse it. (Offline analysis can still drive the framework accountant at q<1.)"""
    args = _args("fedlora")
    args.dp_enabled = True
    args.dp_clip_norm = 1.0
    args.dp_target_epsilon = 8.0
    args.dp_delta = 1e-5
    args.dp_num_clients = 100   # >> min_clients (1) => q = 1/100 << 1
    args.dp_rounds = 50
    with pytest.raises(SystemExit) as ei:
        fl_server.select_strategy(args, _initial_parameters(), None)
    assert ei.value.code == 1


def test_select_strategy_rejects_dp_rounds_below_num_rounds():
    """FR-25: the accounted ε is composed over dp_rounds, but the server executes num_rounds (one
    noised release each). If the budget covers FEWER rounds than run, the eval card understates the
    true privacy loss. The live path must refuse dp_rounds < num_rounds."""
    args = _args("fedlora")
    args.dp_enabled = True
    args.dp_clip_norm = 1.0
    args.dp_target_epsilon = 8.0
    args.dp_delta = 1e-5
    args.dp_rounds = 10
    args.num_rounds = 100   # server will run 100 releases but the budget covers only 10
    with pytest.raises(SystemExit) as ei:
        fl_server.select_strategy(args, _initial_parameters(), None)
    assert ei.value.code == 1


def test_select_strategy_rejects_an_unknown_strategy_name():
    """FR-28: an unrecognized --strategy must fail loud, not silently train a DIFFERENT algorithm.

    The old else-branch logged one warning and constructed FedAvg, so a typo (or a factory-style
    name like 'fed_lora') trained plain FedAvg while every strategy-specific flag was silently
    ignored — the opposite of the framework factory's fail-fast contract.
    """
    with pytest.raises(ValueError, match="[Uu]nrecognized|[Uu]nknown|[Ss]upported"):
        fl_server.select_strategy(_args("fed_lora"), _initial_parameters(), None)
    with pytest.raises(ValueError):
        fl_server.select_strategy(_args("does-not-exist"), _initial_parameters(), None)


def test_select_strategy_still_accepts_plain_fedavg():
    """Regression guard: the explicit FedAvg default path must keep working after FR-28."""
    for name in ("fedavg", "FedAvg"):
        strat = fl_server.select_strategy(_args(name), _initial_parameters(), None)
        assert isinstance(strat, fl.FedAvg)


# --------------------------------------------------------------------------------------------------
# FR-12 extension: the robust METHOD is selectable, not hardcoded to median
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["median", "trimmed_mean", "krum", "multi_krum",
                                    "bulyan", "centered_clip"])
def test_select_strategy_threads_the_robust_method_through(method):
    args = _args("robust")
    args.robust_method = method
    strategy = fl_server.select_strategy(args, _initial_parameters(), None)
    assert isinstance(strategy, RobustAggregator)
    assert strategy.method == method


def test_select_strategy_defaults_robust_method_to_median_when_absent():
    """A bare namespace (older callers, the backend's spawn path) must still construct."""
    strategy = fl_server.select_strategy(_args("robust"), _initial_parameters(), None)
    assert strategy.method == "median"


def test_select_strategy_threads_byzantine_fraction_so_krum_knows_f():
    # Krum and Bulyan derive f from this; without it they would always run at f=0, which is
    # the no-attacker assumption and defeats the point of selecting them.
    args = _args("robust")
    args.robust_method = "krum"
    args.robust_byzantine_fraction = 0.2
    strategy = fl_server.select_strategy(args, _initial_parameters(), None)
    assert strategy.byzantine_fraction == pytest.approx(0.2)


@pytest.mark.parametrize("strategy_name", ["FedProx", "FedOpt", "robust", "DeComFL"])
def test_select_strategy_refuses_dp_on_a_strategy_that_does_not_implement_it(strategy_name):
    """SE-11: --dp-enabled reaching a strategy without a DP mechanism used to train WITHOUT DP and
    register an artifact with no dp section, which the upload gate accepts as non-DP. A run that asked
    for privacy must fail before training, never silently produce a non-private model."""
    args = _args(strategy_name)
    args.dp_enabled = True
    with pytest.raises(ValueError, match="differential privacy"):
        fl_server.select_strategy(args, _initial_parameters(), None)


@pytest.mark.parametrize("strategy_name", ["FedAvg", "FedProx", "FedOpt", "robust", "FedLoRA"])
def test_select_strategy_refuses_secure_aggregation_off_decomfl(strategy_name):
    """Secure aggregation masks only DeComFL's gradient scalars. On any other strategy the server
    logged 'Secure aggregation ENABLED' while weight updates travelled in plaintext."""
    args = _args(strategy_name)
    args.secure_aggregation = True
    with pytest.raises(ValueError, match="[Ss]ecure aggregation"):
        fl_server.select_strategy(args, _initial_parameters(), None)


def test_select_strategy_still_accepts_secure_aggregation_on_decomfl():
    args = _args("DeComFL")
    args.secure_aggregation = True
    assert isinstance(fl_server.select_strategy(args, _initial_parameters(), None), DeComFL)


def _dp_fedavg_args(**overrides):
    args = _args("FedAvg")
    args.dp_enabled, args.dp_clip_norm, args.dp_target_epsilon = True, 0.05, 4.0
    args.dp_delta, args.dp_rounds, args.num_rounds, args.min_clients = 1e-5, 20, 20, 8
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_select_strategy_builds_central_dp_fedavg_with_the_eval_card_trace():
    from fedlearn.server import DPFedAvg
    strategy = fl_server.select_strategy(_dp_fedavg_args(), OrderedDict(head=torch.zeros(3)), None)
    assert isinstance(strategy, DPFedAvg)
    card = json.loads(fl_server.build_eval_card(Namespace(model_type="MLP", strategy="FedAvg", num_rounds=20,
                                                          seed=1, training_arm=None), [], strategy))
    assert card["dp"]["enabled"] is True
    assert 0 < card["dp"]["accounted_epsilon"] <= 4.0 + 1e-6
    assert (card["dp"]["clip_norm"], card["dp"]["delta"], card["dp"]["q"], card["dp"]["rounds"]) == (0.05, 1e-5, 1.0, 20)
    assert card["dp"]["adjacency"] == "add_remove"


def test_select_strategy_passes_replace_one_adjacency_to_dp_fedavg():
    strategy = fl_server.select_strategy(_dp_fedavg_args(dp_adjacency="replace-one"),
                                         OrderedDict(head=torch.zeros(3)), None)
    assert strategy.dp_adjacency == "replace_one"
    assert strategy.clients_per_round == 8  # the fixed public denominator dp_aggregate enforces


@pytest.mark.parametrize("overrides, message", [
    (dict(dp_num_clients=80), "subsampling"),
    (dict(dp_rounds=10), "dp-rounds"),
    (dict(clients_per_round=12), "clients-per-round"),
])
def test_dp_fedavg_refuses_the_same_live_accounting_mismatches_as_fedlora(overrides, message):
    with pytest.raises(ValueError, match=message):
        fl_server.select_strategy(_dp_fedavg_args(**overrides), OrderedDict(head=torch.zeros(3)), None)


def test_select_strategy_passes_the_exact_gdp_accountant_to_dp_fedavg():
    strategy = fl_server.select_strategy(_dp_fedavg_args(dp_accountant="gdp"), OrderedDict(head=torch.zeros(3)), None)
    assert strategy.dp_accountant == "gdp"
    assert strategy.dp_accounted_epsilon == pytest.approx(4.0, abs=1e-6)
    card = json.loads(fl_server.build_eval_card(Namespace(model_type="MLP", strategy="FedAvg", num_rounds=20,
                                                          seed=1, training_arm=None), [], strategy))
    assert card["dp"]["accountant"] == "gdp"


def test_select_strategy_passes_subspace_dim_to_dp_strategies():
    args_fedlora = _args("FedLoRA")
    args_fedlora.dp_enabled = True
    args_fedlora.dp_clip_norm = 0.05
    args_fedlora.dp_target_epsilon = 4.0
    args_fedlora.dp_delta = 1e-5
    args_fedlora.dp_rounds = 20
    args_fedlora.num_rounds = 20
    args_fedlora.min_clients = 8
    args_fedlora.subspace_dim = 32
    args_fedlora.subspace_seed = 999
    strategy_lora = fl_server.select_strategy(
        args_fedlora,
        _initial_parameters(),
        None,
    )
    assert strategy_lora.subspace_dim == 32
    assert strategy_lora.subspace_seed == 999

    args_dp_fedavg = _dp_fedavg_args(subspace_dim=16, subspace_seed=123)
    strategy_fedavg = fl_server.select_strategy(
        args_dp_fedavg,
        OrderedDict(head=torch.zeros(4)),
        None,
    )
    assert strategy_fedavg.subspace_dim == 16
    assert strategy_fedavg.subspace_seed == 123


def test_select_strategy_adfedadam_constructs_successfully():
    from fedlearn.server.ad_fedadam import ADFedAdam
    args = _args("ADFedAdam")
    args.centered_clip_tau = 0.5
    args.server_learning_rate = 0.05
    strategy = fl_server.select_strategy(
        args,
        OrderedDict(weight=torch.zeros(4)),
        None,
    )
    assert isinstance(strategy, ADFedAdam)
    assert strategy.tau == 0.5
    assert strategy.eta_g == 0.05


def test_select_strategy_rejects_dangerous_fedopt_centered_clip():
    args = _args("FedOpt")
    args.robust_method = "centered_clip"
    with pytest.raises(ValueError, match="Dangerous composition detected"):
        fl_server.select_strategy(
            args,
            OrderedDict(weight=torch.zeros(4)),
            None,
        )


def test_select_strategy_adfedadam_reads_fedopt_server_learning_rate():
    from fedlearn.server.ad_fedadam import ADFedAdam
    args = _args("ADFedAdam")
    args.fedopt_server_learning_rate = 0.02
    strategy = fl_server.select_strategy(
        args,
        OrderedDict(weight=torch.zeros(4)),
        None,
    )
    assert isinstance(strategy, ADFedAdam)
    assert strategy.eta_g == 0.02


def test_select_strategy_adfedadam_rejects_dp_enabled():
    args = _args("ADFedAdam")
    args.dp_enabled = True
    with pytest.raises(
        ValueError,
        match=r"central differential privacy is implemented only by FedLoRA, FedSVD, FedAvg, and Robust",
    ):
        fl_server.select_strategy(
            args,
            OrderedDict(weight=torch.zeros(4)),
            None,
        )


