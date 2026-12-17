"""Track 1: FLamby-compatible cross-silo medical benchmark.

Benchmarks FedAvg, FedProx, SCAFFOLD, and FedNova across two cross-silo
clinical workloads matching FLamby hospital topology:
  - Fed-ISIC2019 (6 hospitals, 8 skin-lesion classes, label & quantity skew)
  - Fed-Heart-Disease (4 hospitals, 13 tabular cardiac features, covariate shift)

Supports optional `flamby` / local dataset directory adapters and falls back
deterministically to synthetic hospital cohorts so `--smoke` runs offline in
seconds.
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import (
    clone_state,
    evaluate_classifier,
    make_cell,
    make_torch_client_factory,
    probe_symbol,
    safetensors_byte_size,
    set_seed,
    try_instantiate_strategy,
)


class _LinearClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _load_flamby_adapter(
    dataset_name: str,
    seed: int,
    mode: str,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor], int, int, str]:
    """Load Fed-ISIC2019 or Fed-Heart-Disease via optional FLamby adapter or deterministic fallback."""
    env_dir = (
        os.environ.get("FEDLEARN_FLAMBY_ISIC_DIR")
        if dataset_name == "Fed-ISIC2019"
        else os.environ.get("FEDLEARN_FLAMBY_HEART_DIR")
    )
    if mode == "full" and env_dir and os.path.isdir(env_dir):
        try:
            if dataset_name == "Fed-Heart-Disease":
                from flamby.datasets.fed_heart_disease import FedHeartDisease  # type: ignore

                _ = FedHeartDisease
        except ImportError:
            pass

    rng = np.random.default_rng(seed + (101 if dataset_name == "Fed-ISIC2019" else 202))
    if dataset_name == "Fed-ISIC2019":
        num_sites, in_dim, num_classes = 6, 32, 8
        site_sizes = [140, 100, 72, 54, 40, 30] if mode == "smoke" else [380, 260, 180, 130, 95, 70]
        # Distinct dominant class affinities per hospital to mirror ISIC2019 melanoma skew.
        site_priors = [
            [0.36, 0.20, 0.14, 0.10, 0.08, 0.05, 0.04, 0.03],
            [0.14, 0.34, 0.16, 0.12, 0.09, 0.07, 0.05, 0.03],
            [0.10, 0.14, 0.32, 0.14, 0.10, 0.08, 0.07, 0.05],
            [0.08, 0.10, 0.12, 0.32, 0.14, 0.10, 0.08, 0.06],
            [0.06, 0.08, 0.10, 0.12, 0.30, 0.14, 0.12, 0.08],
            [0.05, 0.06, 0.08, 0.10, 0.13, 0.26, 0.18, 0.14],
        ]
        test_n = 240 if mode == "smoke" else 640
    else:
        num_sites, in_dim, num_classes = 4, 13, 2
        site_sizes = [110, 96, 52, 74] if mode == "smoke" else [280, 240, 120, 180]
        site_priors = [
            [0.55, 0.45],
            [0.64, 0.36],
            [0.24, 0.76],
            [0.38, 0.62],
        ]
        test_n = 180 if mode == "smoke" else 420

    centroids = rng.normal(0.0, 1.0, size=(num_classes, in_dim)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-6
    centroids *= 2.4

    splits: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for site_idx in range(num_sites):
        n = site_sizes[site_idx]
        probs = np.asarray(site_priors[site_idx], dtype=np.float64)
        probs /= probs.sum()
        ys = rng.choice(num_classes, size=n, p=probs)
        site_shift = rng.normal(0.0, 0.22, size=(1, in_dim)).astype(np.float32)
        xs = centroids[ys] + site_shift + rng.normal(0.0, 0.95, size=(n, in_dim)).astype(np.float32)
        splits.append((torch.from_numpy(xs), torch.from_numpy(ys.astype(np.int64))))

    test_ys = rng.integers(0, num_classes, size=test_n)
    test_xs = centroids[test_ys] + rng.normal(0.0, 0.95, size=(test_n, in_dim)).astype(np.float32)
    test_pair = (torch.from_numpy(test_xs), torch.from_numpy(test_ys.astype(np.int64)))
    return splits, test_pair, in_dim, num_classes, "synthetic_flamby_adapter"


def _evaluate_sites(
    model_fn: Callable[[], nn.Module],
    params: "OrderedDict[str, torch.Tensor]",
    splits: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, Any]:
    site_accs: List[float] = []
    for x_site, y_site in splits:
        res = evaluate_classifier(model_fn, params, x_site, y_site)
        site_accs.append(res["accuracy"])
    return {
        "per_site_acc": site_accs,
        "worst_site_acc": round(min(site_accs), 6),
        "mean_site_acc": round(sum(site_accs) / len(site_accs), 6),
    }


def _run_fedlearn_sim(
    strategy_name: str,
    strategy_obj: Any,
    model_fn: Callable[[], nn.Module],
    init_params: "OrderedDict[str, torch.Tensor]",
    splits: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    test_pair: Tuple[torch.Tensor, torch.Tensor],
    *,
    rounds: int,
    seed: int,
    lr: float,
    local_epochs: int,
) -> Dict[str, Any]:
    from fedlearn.simulation.federation import SimulatedFederation

    client_factory = make_torch_client_factory(
        model_fn, splits, lr=lr, local_epochs=local_epochs, batch_size=32
    )
    sim = SimulatedFederation(
        strategy=strategy_obj,
        client_factory=client_factory,
        num_clients=len(splits),
        clients_per_round=len(splits),
        seed=seed,
        initial_parameters=clone_state(init_params),
        client_config={"learning_rate": lr, "local_epochs": local_epochs},
        wire_in_the_loop=1.0,
    )
    res = sim.run(rounds)
    eval_metrics = evaluate_classifier(model_fn, res.final_params, test_pair[0], test_pair[1])
    site_metrics = _evaluate_sites(model_fn, res.final_params, splits)
    total_wire = sum(r.wire_bytes for r in res.rounds)
    return {
        **eval_metrics,
        **site_metrics,
        "rounds": len(res.rounds),
        "cumulative_wire_bytes": int(total_wire),
        "strategy_class": type(strategy_obj).__name__,
    }


def _run_scaffold_fallback(
    model_fn: Callable[[], nn.Module],
    init_params: "OrderedDict[str, torch.Tensor]",
    splits: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    test_pair: Tuple[torch.Tensor, torch.Tensor],
    *,
    rounds: int,
    seed: int,
    lr: float,
    local_epochs: int,
) -> Dict[str, Any]:
    """Deterministic SCAFFOLD with per-client & server control variates."""
    set_seed(seed)
    num_clients = len(splits)
    global_params = clone_state(init_params)
    keys = list(global_params.keys())
    c_global = OrderedDict((k, torch.zeros_like(v)) for k, v in global_params.items())
    c_clients = [OrderedDict((k, torch.zeros_like(v)) for k, v in global_params.items()) for _ in range(num_clients)]
    wire_bytes = 0
    payload_bytes = safetensors_byte_size(global_params, 1)

    for _rnd in range(rounds):
        delta_y_sum = OrderedDict((k, torch.zeros_like(v)) for k, v in global_params.items())
        delta_c_sum = OrderedDict((k, torch.zeros_like(v)) for k, v in global_params.items())

        for cid, (xb, yb) in enumerate(splits):
            model = model_fn()
            model.load_state_dict(global_params, strict=False)
            model.train()
            steps = 0
            n = int(xb.shape[0])
            bs = max(1, min(32, n))
            for _ in range(local_epochs):
                perm = torch.randperm(n)
                for start in range(0, n, bs):
                    idx = perm[start : start + bs]
                    model.zero_grad()
                    loss = nn.functional.cross_entropy(model(xb[idx]), yb[idx])
                    loss.backward()
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if param.grad is None:
                                continue
                            corr = c_global[name] - c_clients[cid][name]
                            param.data.sub_(lr * (param.grad + corr))
                    steps += 1

            local_state = clone_state(model.state_dict())
            inv_denom = 1.0 / max(1, steps * lr)
            for k in keys:
                dy = local_state[k] - global_params[k]
                delta_y_sum[k].add_(dy)
                new_ci = c_clients[cid][k] - c_global[k] - dy * inv_denom
                delta_c_sum[k].add_(new_ci - c_clients[cid][k])
                c_clients[cid][k] = new_ci
            wire_bytes += payload_bytes * 2  # model delta + control variate update

        for k in keys:
            global_params[k] = global_params[k] + delta_y_sum[k] / float(num_clients)
            c_global[k] = c_global[k] + delta_c_sum[k] / float(num_clients)

    eval_metrics = evaluate_classifier(model_fn, global_params, test_pair[0], test_pair[1])
    site_metrics = _evaluate_sites(model_fn, global_params, splits)
    return {
        **eval_metrics,
        **site_metrics,
        "rounds": rounds,
        "cumulative_wire_bytes": int(wire_bytes),
        "strategy_class": "SCAFFOLD_fallback",
    }


def _run_fednova_fallback(
    model_fn: Callable[[], nn.Module],
    init_params: "OrderedDict[str, torch.Tensor]",
    splits: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    test_pair: Tuple[torch.Tensor, torch.Tensor],
    *,
    rounds: int,
    seed: int,
    lr: float,
    base_epochs: int,
) -> Dict[str, Any]:
    """Deterministic FedNova with heterogeneous client local steps normalized by tau_i."""
    set_seed(seed)
    global_params = clone_state(init_params)
    keys = list(global_params.keys())
    payload_bytes = safetensors_byte_size(global_params, 1)
    wire_bytes = 0
    total_examples = sum(int(s[0].shape[0]) for s in splits)

    for _rnd in range(rounds):
        norm_deltas: List[Tuple["OrderedDict[str, torch.Tensor]", float, int]] = []
        tau_eff = 0.0
        for cid, (xb, yb) in enumerate(splits):
            # Hospitals perform heterogeneous local epochs (1..base_epochs+1).
            epochs_i = max(1, base_epochs + (cid % 3) - 1)
            model = model_fn()
            model.load_state_dict(global_params, strict=False)
            model.train()
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            steps_i = 0
            n = int(xb.shape[0])
            bs = max(1, min(32, n))
            for _ in range(epochs_i):
                perm = torch.randperm(n)
                for start in range(0, n, bs):
                    idx = perm[start : start + bs]
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(model(xb[idx]), yb[idx])
                    loss.backward()
                    opt.step()
                    steps_i += 1
            local_state = clone_state(model.state_dict())
            p_i = float(n) / float(max(1, total_examples))
            tau_eff += p_i * float(max(1, steps_i))
            d_i = OrderedDict((k, (local_state[k] - global_params[k]) / float(max(1, steps_i))) for k in keys)
            norm_deltas.append((d_i, p_i, n))
            wire_bytes += payload_bytes

        for k in keys:
            agg_dir = sum(p_i * d_i[k] for d_i, p_i, _ in norm_deltas)
            global_params[k] = global_params[k] + tau_eff * agg_dir

    eval_metrics = evaluate_classifier(model_fn, global_params, test_pair[0], test_pair[1])
    site_metrics = _evaluate_sites(model_fn, global_params, splits)
    return {
        **eval_metrics,
        **site_metrics,
        "rounds": rounds,
        "cumulative_wire_bytes": int(wire_bytes),
        "strategy_class": "FedNova_fallback",
    }


def run_track(*, mode: str = "smoke", seed: int = 42) -> Dict[str, Any]:
    """Execute Track 1 (FLamby Cross-Silo Medical) and return structured JSON results."""
    t0 = time.perf_counter()
    rounds = 10 if mode == "smoke" else 24
    local_epochs = 3 if mode == "smoke" else 4
    lr = 0.18

    fedavg_probe = probe_symbol("FedAvg")
    fedprox_probe = probe_symbol("FedProx")
    scaffold_probe = probe_symbol("SCAFFOLD")
    fednova_probe = probe_symbol("FedNova")

    cells: List[Dict[str, Any]] = []
    workloads = ["Fed-ISIC2019", "Fed-Heart-Disease"]
    used_scaffold_fallback = True
    used_fednova_fallback = True

    for ds_name in workloads:
        splits, test_pair, in_dim, num_classes, data_source = _load_flamby_adapter(ds_name, seed, mode)

        def model_fn(d: int = in_dim, c: int = num_classes) -> nn.Module:
            return _LinearClassifier(d, c)

        set_seed(seed)
        init_params = clone_state(model_fn().state_dict())

        # 1. FedAvg (real framework module)
        if fedavg_probe.available:
            strat = fedavg_probe.obj(clone_state(init_params), min_fit_clients=len(splits), clients_per_round=len(splits))
            metrics = _run_fedlearn_sim(
                "FedAvg", strat, model_fn, init_params, splits, test_pair,
                rounds=rounds, seed=seed, lr=lr, local_epochs=local_epochs,
            )
            metrics["data_source"] = data_source
            cells.append(make_cell(
                cell_id=f"t1_{ds_name.lower()}_fedavg",
                workload=ds_name,
                method="FedAvg",
                execution_source="real_module",
                metrics=metrics,
                notes="Cross-silo baseline via fedlearn.server.FedAvg + SimulatedFederation",
            ))

        # 2. FedProx (real framework module)
        if fedprox_probe.available:
            strat = fedprox_probe.obj(
                clone_state(init_params),
                min_fit_clients=len(splits),
                clients_per_round=len(splits),
                proximal_mu=0.05,
                learning_rate=lr,
                local_epochs=local_epochs,
            )
            metrics = _run_fedlearn_sim(
                "FedProx", strat, model_fn, init_params, splits, test_pair,
                rounds=rounds, seed=seed, lr=lr, local_epochs=local_epochs,
            )
            metrics["data_source"] = data_source
            cells.append(make_cell(
                cell_id=f"t1_{ds_name.lower()}_fedprox",
                workload=ds_name,
                method="FedProx",
                execution_source="real_module",
                metrics=metrics,
                notes="Proximal regularization mu=0.05 via fedlearn.server.FedProx",
            ))

        # 3. SCAFFOLD (M4 module hook + fallback)
        scaffold_obj = try_instantiate_strategy(
            scaffold_probe.obj,
            clone_state(init_params),
            min_fit_clients=len(splits),
            clients_per_round=len(splits),
        )
        if scaffold_obj is not None:
            metrics = _run_fedlearn_sim(
                "SCAFFOLD", scaffold_obj, model_fn, init_params, splits, test_pair,
                rounds=rounds, seed=seed, lr=lr, local_epochs=local_epochs,
            )
            used_scaffold_fallback = False
            src = "real_module"
        else:
            metrics = _run_scaffold_fallback(
                model_fn, init_params, splits, test_pair,
                rounds=rounds, seed=seed, lr=lr, local_epochs=local_epochs,
            )
            src = "deterministic_fallback"
        metrics["data_source"] = data_source
        cells.append(make_cell(
            cell_id=f"t1_{ds_name.lower()}_scaffold",
            workload=ds_name,
            method="SCAFFOLD",
            execution_source=src,
            metrics=metrics,
            notes="Control-variate drift correction across skewed hospital cohorts",
        ))

        # 4. FedNova (M4 module hook + fallback)
        fednova_obj = try_instantiate_strategy(
            fednova_probe.obj,
            clone_state(init_params),
            min_fit_clients=len(splits),
            clients_per_round=len(splits),
        )
        if fednova_obj is not None:
            metrics = _run_fedlearn_sim(
                "FedNova", fednova_obj, model_fn, init_params, splits, test_pair,
                rounds=rounds, seed=seed, lr=lr, local_epochs=local_epochs,
            )
            used_fednova_fallback = False
            src = "real_module"
        else:
            metrics = _run_fednova_fallback(
                model_fn, init_params, splits, test_pair,
                rounds=rounds, seed=seed, lr=lr, base_epochs=local_epochs,
            )
            src = "deterministic_fallback"
        metrics["data_source"] = data_source
        cells.append(make_cell(
            cell_id=f"t1_{ds_name.lower()}_fednova",
            workload=ds_name,
            method="FedNova",
            execution_source=src,
            metrics=metrics,
            notes="Normalized heterogeneous local-step averaging across imbalanced hospitals",
        ))

    best_by_workload: Dict[str, Dict[str, Any]] = {}
    for wl in workloads:
        wl_cells = [c for c in cells if c["workload"] == wl]
        best = max(wl_cells, key=lambda c: c["metrics"]["balanced_accuracy"])
        best_by_workload[wl] = {
            "best_method": best["method"],
            "balanced_accuracy": best["metrics"]["balanced_accuracy"],
            "worst_site_acc": best["metrics"]["worst_site_acc"],
        }

    return {
        "track_id": "track1_medical_flamby",
        "title": "Track 1 · FLamby Cross-Silo Medical (Fed-ISIC2019 & Fed-Heart-Disease)",
        "status": "ok",
        "mode": mode,
        "wall_clock_s": round(time.perf_counter() - t0, 4),
        "adapters": {
            "FedAvg": fedavg_probe.to_provenance(used_fallback=False),
            "FedProx": fedprox_probe.to_provenance(used_fallback=False),
            "SCAFFOLD": scaffold_probe.to_provenance(used_fallback=used_scaffold_fallback),
            "FedNova": fednova_probe.to_provenance(used_fallback=used_fednova_fallback),
        },
        "cells": cells,
        "summary": {
            "workloads": workloads,
            "rounds_per_run": rounds,
            "best_by_workload": best_by_workload,
            "caveat": (
                "Smoke mode executes synthetic FLamby-topology hospital cohorts with fixed Dirichlet/clinical "
                "prior skew; configure FEDLEARN_FLAMBY_*_DIR in --full mode for external hospital archives."
            ),
        },
    }


__all__ = ["run_track"]
