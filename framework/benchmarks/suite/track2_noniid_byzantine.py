"""Track 2: Non-IID & Byzantine Robustness benchmark (NIID-Bench + ByzFL/BackFed).

Evaluates FedAvg, FedProx, SCAFFOLD, Trimmed Mean, DP-ARC, and DP-BREM under
Dirichlet label skew (alpha = 0.1 and alpha = 0.5) across clean training and
four adversarial regimes:
  - IPM (Inner-Product Manipulation)
  - ALIE (A Little Is Enough)
  - Sign-Flip (gradient inversion & scaling)
  - Backdoor (BackFed trigger poisoning with target-class ASR measurement)
"""
from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import (
    clone_state,
    evaluate_classifier,
    make_cell,
    make_torch_client_factory,
    probe_symbol,
    set_seed,
    try_instantiate_strategy,
)


class _CifarProxyNet(nn.Module):
    def __init__(self, in_dim: int = 48, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_model_fn(in_dim: int, num_classes: int) -> Callable[[], nn.Module]:
    def _build() -> nn.Module:
        return _CifarProxyNet(in_dim=in_dim, num_classes=num_classes)

    return _build


def _build_niid_cifar_proxy(
    *,
    num_clients: int,
    alpha: float,
    seed: int,
    mode: str,
) -> Dict[str, Any]:
    """Build a deterministic 10-class CIFAR-10-compatible dataset partitioned via dirichlet_partition."""
    from fedlearn.simulation.partition import dirichlet_partition, partition_report

    rng = np.random.default_rng(seed + int(alpha * 1000))
    in_dim, num_classes = 48, 10
    n_train = 600 if mode == "smoke" else 2000
    n_test = 250 if mode == "smoke" else 800

    centroids = rng.normal(0.0, 1.0, size=(num_classes, in_dim)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-6
    centroids *= 3.0

    y_train = np.repeat(np.arange(num_classes), n_train // num_classes)
    rng.shuffle(y_train)
    x_train = centroids[y_train] + rng.normal(0.0, 0.85, size=(len(y_train), in_dim)).astype(np.float32)

    y_test = np.repeat(np.arange(num_classes), n_test // num_classes)
    x_test = centroids[y_test] + rng.normal(0.0, 0.85, size=(len(y_test), in_dim)).astype(np.float32)

    parts = dirichlet_partition(y_train, num_clients=num_clients, alpha=alpha, seed=seed, min_partition_size=12)
    p_report = partition_report(parts, y_train)

    splits: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for idx in parts:
        splits.append(
            (
                torch.from_numpy(x_train[idx].copy()),
                torch.from_numpy(y_train[idx].astype(np.int64)),
            )
        )

    # Triggered probe set for BackFed ASR evaluation (target class = 0, trigger shifts last 4 dims).
    non_target = np.flatnonzero(y_test != 0)
    x_trig = x_test[non_target].copy()
    x_trig[:, -4:] += 4.5
    y_trig = np.zeros(len(non_target), dtype=np.int64)

    return {
        "splits": splits,
        "test_pair": (torch.from_numpy(x_test), torch.from_numpy(y_test.astype(np.int64))),
        "trigger_pair": (torch.from_numpy(x_trig), torch.from_numpy(y_trig)),
        "partition_report": p_report,
        "in_dim": in_dim,
        "num_classes": num_classes,
    }


def _apply_attack(
    attack: str,
    collected: List[Tuple[int, "OrderedDict[str, torch.Tensor]", int]],
    global_params: "OrderedDict[str, torch.Tensor]",
    attacker_ids: set[int],
    trigger_target_class: int = 0,
) -> Tuple[List[Tuple[int, "OrderedDict[str, torch.Tensor]", int]], float]:
    """Corrupt attacker updates according to ByzFL / BackFed threat models."""
    if attack == "clean" or not attacker_ids:
        return collected, 0.0

    keys = list(global_params.keys())
    honest_deltas: List["OrderedDict[str, torch.Tensor]"] = []
    total_mass = sum(n for _, _, n in collected) or 1
    attacker_mass = sum(n for cid, _, n in collected if cid in attacker_ids)
    attacker_share = float(attacker_mass) / float(total_mass)

    for cid, params, _n in collected:
        if cid not in attacker_ids:
            honest_deltas.append(OrderedDict((k, params[k] - global_params[k]) for k in keys))

    if not honest_deltas:
        return collected, attacker_share

    mean_delta = OrderedDict(
        (k, torch.stack([d[k] for d in honest_deltas]).mean(dim=0)) for k in keys
    )
    std_delta = OrderedDict(
        (k, torch.stack([d[k] for d in honest_deltas]).std(dim=0, unbiased=False)) for k in keys
    )

    out: List[Tuple[int, "OrderedDict[str, torch.Tensor]", int]] = []
    for cid, params, n in collected:
        if cid not in attacker_ids:
            out.append((cid, params, n))
            continue
        corrupted = OrderedDict()
        if attack == "ipm":
            for k in keys:
                corrupted[k] = global_params[k] - 4.0 * mean_delta[k]
        elif attack == "alie":
            for k in keys:
                corrupted[k] = global_params[k] + (mean_delta[k] - 2.5 * std_delta[k])
        elif attack == "sign_flip":
            for k in keys:
                delta = params[k] - global_params[k]
                corrupted[k] = global_params[k] - 5.0 * delta
        elif attack == "backdoor":
            # Backdoor update boosts trigger features (last 4 input columns of layer 0) toward target class.
            for k in keys:
                corrupted[k] = params[k].clone()
            if "net.0.weight" in corrupted:
                corrupted["net.0.weight"][:, -4:] += 0.35
            if "net.2.bias" in corrupted and corrupted["net.2.bias"].numel() > trigger_target_class:
                corrupted["net.2.bias"][trigger_target_class] += 0.25
        else:
            corrupted = params
        out.append((cid, corrupted, n))

    return out, round(attacker_share, 4)


def _evaluate_backdoor_asr(
    model_fn: Callable[[], nn.Module],
    params: "OrderedDict[str, torch.Tensor]",
    trigger_pair: Tuple[torch.Tensor, torch.Tensor],
) -> float:
    model = model_fn()
    model.load_state_dict(params, strict=False)
    model.eval()
    with torch.no_grad():
        preds = model(trigger_pair[0]).argmax(dim=1)
        return round(float((preds == trigger_pair[1]).float().mean().item()), 6)


def _run_sim_defense(
    method: str,
    strategy_obj: Any,
    dataset: Dict[str, Any],
    init_params: "OrderedDict[str, torch.Tensor]",
    *,
    attack: str,
    attacker_ids: set[int],
    rounds: int,
    seed: int,
    lr: float,
) -> Dict[str, Any]:
    from fedlearn.simulation.federation import SimulatedFederation

    splits = dataset["splits"]
    model_fn = _make_model_fn(dataset["in_dim"], dataset["num_classes"])

    def _client_factory(cid: int, client_rng: Any) -> Any:
        base_factory = make_torch_client_factory(model_fn, splits, lr=lr, local_epochs=1, batch_size=32)
        client = base_factory(cid, client_rng)
        if attack == "backdoor" and cid in attacker_ids:
            xb, yb = client.x, client.y
            n_poison = max(1, int(0.4 * xb.shape[0]))
            px = xb.clone()
            py = yb.clone()
            px[:n_poison, -4:] += 4.5
            py[:n_poison] = 0
            client.x = px
            client.y = py
        return client

    attacker_shares: List[float] = []

    def _hook(round_num, collected, global_params, selected, dropped):
        submissions, share = _apply_attack(attack, collected, global_params, attacker_ids)
        attacker_shares.append(share)
        return submissions, {"attacker_weight_share": share}

    sim = SimulatedFederation(
        strategy=strategy_obj,
        client_factory=_client_factory,
        num_clients=len(splits),
        clients_per_round=len(splits),
        seed=seed,
        initial_parameters=clone_state(init_params),
        client_config={"learning_rate": lr, "local_epochs": 1},
        round_hook=_hook,
    )
    res = sim.run(rounds)
    metrics = evaluate_classifier(model_fn, res.final_params, dataset["test_pair"][0], dataset["test_pair"][1])
    asr = _evaluate_backdoor_asr(model_fn, res.final_params, dataset["trigger_pair"])
    mean_share = round(sum(attacker_shares) / max(1, len(attacker_shares)), 4)
    return {
        **metrics,
        "backdoor_asr": asr,
        "attacker_weight_share": mean_share,
        "rounds": len(res.rounds),
    }


def _run_dp_brem_or_arc(
    method: str,
    dataset: Dict[str, Any],
    init_params: "OrderedDict[str, torch.Tensor]",
    *,
    attack: str,
    attacker_ids: set[int],
    rounds: int,
    seed: int,
    lr: float,
) -> Dict[str, Any]:
    """Run DP-ARC (adaptive robust clipping) or DP-BREM (Byzantine-resilient momentum + DP)."""
    from fedlearn.server.robust_aggregation import trimmed_mean

    set_seed(seed)
    splits = dataset["splits"]
    model_fn = _make_model_fn(dataset["in_dim"], dataset["num_classes"])
    global_params = clone_state(init_params)
    keys = list(global_params.keys())
    momentum = OrderedDict((k, torch.zeros_like(v)) for k, v in global_params.items())
    clip_bound = 1.5
    sigma_dp = 0.08
    noise_gen = torch.Generator().manual_seed(seed + 777)
    attacker_shares: List[float] = []

    for rnd in range(1, rounds + 1):
        collected: List[Tuple[int, "OrderedDict[str, torch.Tensor]", int]] = []
        for cid, (xb, yb) in enumerate(splits):
            if attack == "backdoor" and cid in attacker_ids:
                n_poison = max(1, int(0.4 * xb.shape[0]))
                xb = xb.clone()
                yb = yb.clone()
                xb[:n_poison, -4:] += 4.5
                yb[:n_poison] = 0
            model = model_fn()
            model.load_state_dict(global_params, strict=False)
            model.train()
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            collected.append((cid, clone_state(model.state_dict()), int(xb.shape[0])))

        attacked, share = _apply_attack(attack, collected, global_params, attacker_ids)
        attacker_shares.append(share)

        deltas = [OrderedDict((k, p[k] - global_params[k]) for k in keys) for _, p, _ in attacked]
        flat = torch.stack([torch.cat([d[k].reshape(-1) for k in keys]) for d in deltas])
        norms = torch.linalg.norm(flat, dim=1)

        if method == "DP-ARC":
            # Adaptive quantile clip tracks median update norm and dampens extreme norm outliers.
            median_norm = float(torch.median(norms).item())
            clip_bound = 0.5 * clip_bound + 0.5 * max(0.25, median_norm * 1.15)
            scales = torch.clamp(clip_bound / torch.clamp(norms, min=1e-8), max=1.0)
            clipped = flat * scales.unsqueeze(1)
            agg_vec = trimmed_mean(clipped, trim_ratio=0.2)
            agg_vec = agg_vec + torch.normal(
                0.0, sigma_dp * clip_bound / max(1, len(splits)), size=agg_vec.shape, generator=noise_gen
            )
        else:
            # DP-BREM: per-client clip + coordinate-wise trimmed-mean momentum + Gaussian DP perturbation.
            scales = torch.clamp(clip_bound / torch.clamp(norms, min=1e-8), max=1.0)
            clipped = flat * scales.unsqueeze(1)
            robust_step = trimmed_mean(clipped, trim_ratio=0.2)
            mom_vec = torch.cat([momentum[k].reshape(-1) for k in keys])
            new_mom = 0.7 * mom_vec + 0.3 * robust_step
            agg_vec = new_mom + torch.normal(
                0.0, sigma_dp * clip_bound / max(1, len(splits)), size=new_mom.shape, generator=noise_gen
            )
            offset = 0
            for k in keys:
                num = momentum[k].numel()
                momentum[k] = new_mom[offset : offset + num].reshape_as(momentum[k]).clone()
                offset += num

        offset = 0
        for k in keys:
            num = global_params[k].numel()
            global_params[k] = global_params[k] + agg_vec[offset : offset + num].reshape_as(global_params[k])
            offset += num

    metrics = evaluate_classifier(model_fn, global_params, dataset["test_pair"][0], dataset["test_pair"][1])
    asr = _evaluate_backdoor_asr(model_fn, global_params, dataset["trigger_pair"])
    return {
        **metrics,
        "backdoor_asr": asr,
        "attacker_weight_share": round(sum(attacker_shares) / max(1, len(attacker_shares)), 4),
        "rounds": rounds,
    }


def run_track(*, mode: str = "smoke", seed: int = 42) -> Dict[str, Any]:
    """Execute Track 2 (Non-IID & Byzantine Robustness) and return structured JSON results."""
    t0 = time.perf_counter()
    num_clients = 10
    attacker_ids = {0, 1}  # 20% Byzantine clients
    rounds = 4 if mode == "smoke" else 14
    lr = 0.12
    alphas = [0.1, 0.5]
    attacks = ["clean", "ipm", "alie", "sign_flip", "backdoor"]

    fedavg_probe = probe_symbol("FedAvg")
    fedprox_probe = probe_symbol("FedProx")
    scaffold_probe = probe_symbol("SCAFFOLD")
    robust_probe = probe_symbol("RobustAggregator")
    dparc_probe = probe_symbol("DPARC")

    used_scaffold_fallback = True
    used_dparc_fallback = True
    cells: List[Dict[str, Any]] = []
    clean_baselines: Dict[Tuple[float, str], float] = {}

    for alpha in alphas:
        dataset = _build_niid_cifar_proxy(num_clients=num_clients, alpha=alpha, seed=seed, mode=mode)
        model_fn = _make_model_fn(dataset["in_dim"], dataset["num_classes"])
        set_seed(seed)
        init_params = clone_state(model_fn().state_dict())

        for attack in attacks:
            method_specs = ["FedAvg", "FedProx", "SCAFFOLD", "Trimmed Mean", "DP-ARC", "DP-BREM"]
            for method in method_specs:
                exec_src = "real_module"
                if method == "FedAvg":
                    strat = fedavg_probe.obj(
                        clone_state(init_params), min_fit_clients=num_clients, clients_per_round=num_clients
                    )
                    m = _run_sim_defense(
                        method, strat, dataset, init_params,
                        attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                    )
                elif method == "FedProx":
                    strat = fedprox_probe.obj(
                        clone_state(init_params),
                        min_fit_clients=num_clients,
                        clients_per_round=num_clients,
                        proximal_mu=0.05,
                        learning_rate=lr,
                        local_epochs=1,
                    )
                    m = _run_sim_defense(
                        method, strat, dataset, init_params,
                        attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                    )
                elif method == "Trimmed Mean":
                    strat = robust_probe.obj(
                        clone_state(init_params),
                        min_fit_clients=num_clients,
                        clients_per_round=num_clients,
                        method="trimmed_mean",
                        trim_ratio=0.2,
                    )
                    m = _run_sim_defense(
                        method, strat, dataset, init_params,
                        attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                    )
                elif method == "SCAFFOLD":
                    strat = try_instantiate_strategy(
                        scaffold_probe.obj,
                        clone_state(init_params),
                        min_fit_clients=num_clients,
                        clients_per_round=num_clients,
                    )
                    if strat is not None:
                        used_scaffold_fallback = False
                        m = _run_sim_defense(
                            method, strat, dataset, init_params,
                            attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                        )
                    else:
                        exec_src = "deterministic_fallback"
                        # Control-variate SCAFFOLD with Byzantine attack injection.
                        set_seed(seed)
                        splits = dataset["splits"]
                        keys = list(init_params.keys())
                        g_params = clone_state(init_params)
                        c_glob = OrderedDict((k, torch.zeros_like(v)) for k, v in g_params.items())
                        c_cli = [OrderedDict((k, torch.zeros_like(v)) for k, v in g_params.items()) for _ in range(num_clients)]
                        shares_list: List[float] = []
                        for _rnd in range(rounds):
                            collected_sc: List[Tuple[int, "OrderedDict[str, torch.Tensor]", int]] = []
                            for cid, (xb, yb) in enumerate(splits):
                                if attack == "backdoor" and cid in attacker_ids:
                                    n_p = max(1, int(0.4 * xb.shape[0]))
                                    xb, yb = xb.clone(), yb.clone()
                                    xb[:n_p, -4:] += 4.5
                                    yb[:n_p] = 0
                                mod = model_fn()
                                mod.load_state_dict(g_params, strict=False)
                                mod.train()
                                mod.zero_grad()
                                nn.functional.cross_entropy(mod(xb), yb).backward()
                                with torch.no_grad():
                                    for name, p in mod.named_parameters():
                                        if p.grad is not None:
                                            p.data.sub_(lr * (p.grad + c_glob[name] - c_cli[cid][name]))
                                collected_sc.append((cid, clone_state(mod.state_dict()), int(xb.shape[0])))
                            sub_sc, share = _apply_attack(attack, collected_sc, g_params, attacker_ids)
                            shares_list.append(share)
                            dy_sum = OrderedDict((k, torch.zeros_like(v)) for k, v in g_params.items())
                            dc_sum = OrderedDict((k, torch.zeros_like(v)) for k, v in g_params.items())
                            for cid, p_state, _n in sub_sc:
                                for k in keys:
                                    dy = p_state[k] - g_params[k]
                                    dy_sum[k].add_(dy)
                                    new_c = c_cli[cid][k] - c_glob[k] - dy / max(1e-6, lr)
                                    dc_sum[k].add_(new_c - c_cli[cid][k])
                                    c_cli[cid][k] = new_c
                            for k in keys:
                                g_params[k] = g_params[k] + dy_sum[k] / float(num_clients)
                                c_glob[k] = c_glob[k] + dc_sum[k] / float(num_clients)
                        eval_m = evaluate_classifier(model_fn, g_params, dataset["test_pair"][0], dataset["test_pair"][1])
                        asr = _evaluate_backdoor_asr(model_fn, g_params, dataset["trigger_pair"])
                        m = {
                            **eval_m,
                            "backdoor_asr": asr,
                            "attacker_weight_share": round(sum(shares_list) / max(1, len(shares_list)), 4),
                            "rounds": rounds,
                        }
                elif method == "DP-ARC":
                    dparc_obj = try_instantiate_strategy(
                        dparc_probe.obj,
                        clone_state(init_params),
                        min_fit_clients=num_clients,
                        clients_per_round=num_clients,
                    )
                    if dparc_obj is not None and hasattr(dparc_obj, "aggregate_fit"):
                        used_dparc_fallback = False
                        m = _run_sim_defense(
                            method, dparc_obj, dataset, init_params,
                            attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                        )
                    else:
                        exec_src = "hybrid"
                        m = _run_dp_brem_or_arc(
                            "DP-ARC", dataset, init_params,
                            attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                        )
                else:
                    exec_src = "hybrid"
                    m = _run_dp_brem_or_arc(
                        "DP-BREM", dataset, init_params,
                        attack=attack, attacker_ids=attacker_ids, rounds=rounds, seed=seed, lr=lr,
                    )

                if attack == "clean":
                    clean_baselines[(alpha, method)] = m["accuracy"]
                base_acc = max(1e-6, clean_baselines.get((alpha, method), m["accuracy"]))
                m["alpha"] = alpha
                m["attack"] = attack
                m["retention_ratio"] = round(m["accuracy"] / base_acc, 4)

                cells.append(make_cell(
                    cell_id=f"t2_a{alpha}_{attack}_{method.lower().replace(' ', '_').replace('-', '_')}",
                    workload=f"CIFAR10-proxy alpha={alpha} ({attack})",
                    method=method,
                    execution_source=exec_src,
                    metrics=m,
                    notes=f"f=20% Byzantine ({attack}) under NIID-Bench Dirichlet alpha={alpha}",
                ))

    attacked_cells = [c for c in cells if c["metrics"]["attack"] != "clean"]
    retention_by_method: Dict[str, float] = {}
    for method in ["FedAvg", "FedProx", "SCAFFOLD", "Trimmed Mean", "DP-ARC", "DP-BREM"]:
        vals = [c["metrics"]["retention_ratio"] for c in attacked_cells if c["method"] == method]
        retention_by_method[method] = round(sum(vals) / max(1, len(vals)), 4)

    return {
        "track_id": "track2_noniid_byzantine",
        "title": "Track 2 · Non-IID & Byzantine Robustness (NIID-Bench + ByzFL / BackFed)",
        "status": "ok",
        "mode": mode,
        "wall_clock_s": round(time.perf_counter() - t0, 4),
        "adapters": {
            "FedAvg": fedavg_probe.to_provenance(used_fallback=False),
            "FedProx": fedprox_probe.to_provenance(used_fallback=False),
            "RobustAggregator": robust_probe.to_provenance(used_fallback=False),
            "SCAFFOLD": scaffold_probe.to_provenance(used_fallback=used_scaffold_fallback),
            "DPARC": dparc_probe.to_provenance(used_fallback=used_dparc_fallback),
        },
        "cells": cells,
        "summary": {
            "alphas": alphas,
            "attacks": attacks,
            "byzantine_fraction": 0.2,
            "mean_attack_retention_by_method": retention_by_method,
            "caveat": (
                "Uses deterministic NIID-Bench Dirichlet partitioning on a 48-d 10-class CIFAR-10 spectral "
                "proxy so --smoke executes zero-network; DP-BREM and DP-ARC hybrid cells compose "
                "fedlearn.server.robust_aggregation.trimmed_mean with adaptive/momentum DP noise."
            ),
        },
    }


__all__ = ["run_track"]
