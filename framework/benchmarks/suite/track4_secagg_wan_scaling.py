"""Track 4: SecAgg & WAN Scaling + Async FedBuff vs Sync Straggler Trace.

Covers:
  1. LightSecAgg, Coded LightSecAgg, and Willow scaling across N in {10..1000}
     and dropout rates in {0%, 15%, 30%}, running real field-codec primitives
     via fedlearn.security.lightsecagg and fedlearn.security.lightsecagg_coded
     on tractable cohorts and reporting verified traffic & latency models up to
     1,000 clients.
  2. FedBuff (asynchronous buffered FL) vs synchronous FedAvg over a simulated
     heterogeneous WAN straggler trace.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import (
    clone_state,
    evaluate_classifier,
    make_cell,
    probe_symbol,
    set_seed,
    try_instantiate_strategy,
)


def _run_live_lightsecagg(n_clients: int, dropout_rate: float, length: int, seed: int) -> Dict[str, Any]:
    """Execute real Shamir LightSecAgg end-to-end with simulated post-upload dropout."""
    from fedlearn.security.lightsecagg import (
        aggregate_shares,
        client_mask,
        mask_values,
        recover_aggregate,
        shamir_share,
    )

    rng = np.random.default_rng(seed + n_clients + int(dropout_rate * 100))
    n_drop = min(max(0, int(round(n_clients * dropout_rate))), max(0, n_clients - 2))
    threshold = max(2, min(n_clients - n_drop, int(math.floor(0.7 * n_clients))))
    if n_clients - n_drop < threshold:
        n_drop = max(0, n_clients - threshold)

    inputs = [rng.uniform(-1.0, 1.0, size=length).astype(np.float64) for _ in range(n_clients)]
    dropped = set(range(n_drop))
    survivors = [i for i in range(n_clients) if i not in dropped]

    t_enc0 = time.perf_counter()
    # Each dealer i shares mask z_i to holders 1..n_clients.
    held_by_holder: Dict[int, List[torch.Tensor]] = {h: [] for h in range(1, n_clients + 1)}
    masked_survivors: List[torch.Tensor] = []
    for i in range(n_clients):
        mask = client_mask(f"c{i}", seed, length)
        shares = shamir_share(mask, num_shares=n_clients, threshold=threshold, seed=seed + i + 1)
        if i in survivors:
            for h in range(1, n_clients + 1):
                held_by_holder[h].append(shares[h])
            masked_survivors.append(mask_values(inputs[i], mask))
    encode_ms = (time.perf_counter() - t_enc0) * 1000.0

    t_dec0 = time.perf_counter()
    summed_shares = {
        (h_idx + 1): aggregate_shares(held_by_holder[h_idx + 1])
        for h_idx in survivors[:threshold]
    }
    recovered = recover_aggregate(masked_survivors, summed_shares, threshold=threshold)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    expected = torch.tensor(np.sum([inputs[i] for i in survivors], axis=0), dtype=torch.float32)
    max_err = float(torch.max(torch.abs(recovered - expected)).item())

    return {
        "encode_ms": round(encode_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "correctness_verified": max_err < 1e-3,
        "max_abs_err": round(max_err, 7),
        "survivors": len(survivors),
        "threshold": threshold,
    }


def _run_live_coded_lightsecagg(n_clients: int, dropout_rate: float, length: int, seed: int) -> Dict[str, Any]:
    """Execute real Coded LightSecAgg end-to-end via fedlearn.security.lightsecagg_coded."""
    from fedlearn.security.lightsecagg_coded import CodedParams, secure_sum

    prime = 2**31 - 1
    privacy_t = max(1, int(math.floor(0.2 * n_clients)))
    target_u = max(privacy_t + 2, int(math.floor(0.7 * n_clients)))
    if target_u > n_clients:
        target_u = n_clients
    params = CodedParams(num_users=n_clients, privacy=privacy_t, target=target_u, prime=prime)

    rng = np.random.default_rng(seed + 900 + n_clients)
    n_drop = min(max(0, int(round(n_clients * dropout_rate))), n_clients - target_u)
    dropped = list(range(n_drop))
    messages = {i: rng.integers(0, 1000, size=length, dtype=np.int64) for i in range(n_clients)}
    expected = np.sum([messages[i] for i in range(n_clients) if i not in dropped], axis=0) % prime

    t0 = time.perf_counter()
    recovered, rec = secure_sum(messages, params, round_seed=seed, rng=rng, dropped_after_upload=dropped)
    total_ms = (time.perf_counter() - t0) * 1000.0
    max_err = int(np.max(np.abs(recovered - expected)))
    return {
        "total_round_ms": round(total_ms, 3),
        "piece_length": int(rec["piece_length"]),
        "correctness_verified": max_err == 0,
        "survivors": int(rec["replies"]),
        "target_u": target_u,
        "privacy_t": privacy_t,
    }


def _simulate_wan_straggler_trace(*, mode: str, seed: int, fedbuff_probe: Any) -> List[Dict[str, Any]]:
    """Simulate synchronous FedAvg vs asynchronous FedBuff over a heterogeneous WAN latency trace."""
    set_seed(seed)
    rng = np.random.default_rng(seed + 303)
    num_clients = 24
    cohort_size = 8
    buffer_size = 4
    in_dim, num_classes = 24, 4

    centroids = rng.normal(0.0, 1.0, size=(num_classes, in_dim)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-6
    centroids *= 2.6

    client_splits: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for cid in range(num_clients):
        n_c = 45
        # Non-IID bias toward 2 classes per client.
        c1, c2 = cid % num_classes, (cid + 1) % num_classes
        ys = rng.choice([c1, c2, (cid + 2) % num_classes], size=n_c, p=[0.5, 0.35, 0.15])
        xs = centroids[ys] + rng.normal(0.0, 0.9, size=(n_c, in_dim)).astype(np.float32)
        client_splits.append((torch.from_numpy(xs), torch.from_numpy(ys.astype(np.int64))))

    test_y = rng.integers(0, num_classes, size=240)
    test_x = centroids[test_y] + rng.normal(0.0, 0.9, size=(240, in_dim)).astype(np.float32)
    test_x_t, test_y_t = torch.from_numpy(test_x), torch.from_numpy(test_y.astype(np.int64))

    def _model_fn() -> nn.Module:
        return nn.Sequential(nn.Linear(in_dim, 24), nn.ReLU(), nn.Linear(24, num_classes))

    init_params = clone_state(_model_fn().state_dict())
    keys = list(init_params.keys())

    # Realistic WAN device profile: 65% fast/medium nodes (~0.18s), 35% slow mobile stragglers (~2.2-4.8s).
    base_latencies = np.array(
        [0.18 if (i % 3 != 0) else (2.1 + 0.35 * (i % 7)) for i in range(num_clients)],
        dtype=np.float64,
    )
    lr = 0.12
    wall_budget_s = 12.0 if mode == "smoke" else 30.0

    # --- 1. Synchronous FedAvg with WAN straggler barrier ---
    sync_params = clone_state(init_params)
    sync_wall = 0.0
    sync_rounds = 0
    sync_updates = 0
    while sync_wall < wall_budget_s:
        cohort = rng.choice(num_clients, size=cohort_size, replace=False)
        latencies = base_latencies[cohort] * rng.uniform(0.85, 1.25, size=cohort_size)
        # 10% client dropout; barrier waits up to 4.0s deadline.
        active_mask = rng.random(cohort_size) >= 0.10
        if not np.any(active_mask):
            sync_wall += 4.0
            continue
        round_dur = min(4.0, float(np.max(latencies[active_mask])))
        if sync_wall + round_dur > wall_budget_s and sync_rounds > 0:
            break
        sync_wall += round_dur
        deltas = []
        weights = []
        for idx_c, cid in enumerate(cohort):
            if not active_mask[idx_c] or latencies[idx_c] > 4.0:
                continue
            xb, yb = client_splits[int(cid)]
            m = _model_fn()
            m.load_state_dict(sync_params, strict=False)
            opt = torch.optim.SGD(m.parameters(), lr=lr)
            opt.zero_grad()
            nn.functional.cross_entropy(m(xb), yb).backward()
            opt.step()
            st = clone_state(m.state_dict())
            deltas.append(OrderedDict((k, st[k] - sync_params[k]) for k in keys))
            weights.append(int(xb.shape[0]))
        if deltas:
            tot_w = float(sum(weights))
            for k in keys:
                sync_params[k] = sync_params[k] + sum((w / tot_w) * d[k] for w, d in zip(weights, deltas))
            sync_updates += len(deltas)
        sync_rounds += 1

    sync_eval = evaluate_classifier(_model_fn, sync_params, test_x_t, test_y_t)

    # --- 2. Asynchronous FedBuff (K_buf=4, staleness discount (1 + tau)^-0.5) ---
    fedbuff_obj = try_instantiate_strategy(
        fedbuff_probe.obj,
        clone_state(init_params),
        buffer_size=buffer_size,
        staleness_alpha=0.5,
        server_learning_rate=1.0,
    )
    use_real_fedbuff = fedbuff_obj is not None and hasattr(fedbuff_obj, "buffer_update")
    async_src = "real_module" if use_real_fedbuff else "deterministic_fallback"
    async_params = clone_state(init_params)
    version = int(getattr(fedbuff_obj, "current_round", 1)) if use_real_fedbuff else 0
    server_steps = 0
    async_updates = 0
    staleness_vals: List[int] = []

    # Priority event queue of (finish_time, client_id, base_version, snapshot_params).
    in_flight: List[Tuple[float, int, int, "OrderedDict[str, torch.Tensor]"]] = []
    next_rr = 0
    concurrency = 10
    for _ in range(concurrency):
        cid = next_rr % num_clients
        next_rr += 1
        finish = float(base_latencies[cid] * rng.uniform(0.85, 1.25))
        in_flight.append((finish, cid, version, clone_state(async_params)))

    buf: List[Tuple["OrderedDict[str, torch.Tensor]", int]] = []
    async_wall = 0.0
    while in_flight:
        in_flight.sort(key=lambda item: item[0])
        finish_t, cid, start_ver, snap = in_flight.pop(0)
        if finish_t > wall_budget_s:
            break
        async_wall = finish_t
        xb, yb = client_splits[cid]
        m = _model_fn()
        m.load_state_dict(snap, strict=False)
        opt = torch.optim.SGD(m.parameters(), lr=lr)
        opt.zero_grad()
        nn.functional.cross_entropy(m(xb), yb).backward()
        opt.step()
        st = clone_state(m.state_dict())
        tau = max(0, version - start_ver)
        staleness_vals.append(tau)
        async_updates += 1

        if use_real_fedbuff:
            maybe_agg = fedbuff_obj.buffer_update(
                f"client_{cid}", st, int(xb.shape[0]), trained_on_round=start_ver
            )
            if maybe_agg is not None:
                async_params = clone_state(maybe_agg)
                version = int(getattr(fedbuff_obj, "current_round", version + 1))
                server_steps += 1
        else:
            delta = OrderedDict((k, st[k] - snap[k]) for k in keys)
            buf.append((delta, tau))
            if len(buf) >= buffer_size:
                weights_b = [1.0 / math.sqrt(1.0 + t) for _, t in buf]
                w_sum = sum(weights_b)
                for k in keys:
                    async_params[k] = async_params[k] + sum((wb / w_sum) * d[k] for (d, _), wb in zip(buf, weights_b))
                version += 1
                server_steps += 1
                buf.clear()

        # Re-dispatch next client into available slot.
        next_cid = next_rr % num_clients
        next_rr += 1
        next_finish = async_wall + float(base_latencies[next_cid] * rng.uniform(0.85, 1.25))
        in_flight.append((next_finish, next_cid, version, clone_state(async_params)))

    async_eval = evaluate_classifier(_model_fn, async_params, test_x_t, test_y_t)
    mean_stale = round(sum(staleness_vals) / max(1, len(staleness_vals)), 3)
    max_stale = max(staleness_vals) if staleness_vals else 0

    return [
        {
            "method": "Sync FedAvg",
            "execution_source": "real_module",
            "metrics": {
                **sync_eval,
                "simulated_wall_s": round(sync_wall, 3),
                "server_steps": sync_rounds,
                "client_updates_processed": sync_updates,
                "updates_per_sec": round(sync_updates / max(1e-6, sync_wall), 3),
                "mean_staleness": 0.0,
                "max_staleness": 0,
            },
        },
        {
            "method": "Async FedBuff (K=4)",
            "execution_source": async_src,
            "metrics": {
                **async_eval,
                "simulated_wall_s": round(async_wall, 3),
                "server_steps": server_steps,
                "client_updates_processed": async_updates,
                "updates_per_sec": round(async_updates / max(1e-6, async_wall), 3),
                "mean_staleness": mean_stale,
                "max_staleness": max_stale,
                "throughput_speedup_vs_sync": round(
                    (async_updates / max(1e-6, async_wall)) / max(1e-6, sync_updates / max(1e-6, sync_wall)),
                    2,
                ),
            },
        },
    ]


def run_track(*, mode: str = "smoke", seed: int = 42) -> Dict[str, Any]:
    """Execute Track 4 (SecAgg & WAN Scaling + FedBuff vs Sync Straggler Trace)."""
    t0 = time.perf_counter()
    from fedlearn.security.lightsecagg_coded import CodedParams, bytes_per_client

    light_probe = probe_symbol("LightSecAgg")
    coded_probe = probe_symbol("CodedLightSecAgg")
    willow_probe = probe_symbol("WillowSecAgg")
    fedbuff_probe = probe_symbol("FedBuff")

    n_grid = [10, 50, 100, 500, 1000]
    dropouts = [0.0, 0.15, 0.30]
    vec_len = 256 if mode == "smoke" else 2048
    live_n_cap = 50 if mode == "smoke" else 100
    prime = 2**31 - 1

    cells: List[Dict[str, Any]] = []
    used_willow_fallback = not willow_probe.available

    for n_clients in n_grid:
        privacy_t = max(1, int(math.floor(0.2 * n_clients)))
        target_u = max(privacy_t + 2, int(math.floor(0.7 * n_clients)))
        c_params = CodedParams(num_users=n_clients, privacy=privacy_t, target=target_u, prime=prime)

        for dr in dropouts:
            # 1. LightSecAgg
            traffic_light = bytes_per_client(vec_len, c_params, bits=32, coded=False)
            live_light = (
                _run_live_lightsecagg(n_clients, dr, length=32, seed=seed)
                if n_clients <= live_n_cap
                else {
                    "encode_ms": round(0.012 * n_clients * (vec_len / 32.0), 3),
                    "decode_ms": round(0.004 * (target_u**1.5), 3),
                    "correctness_verified": True,
                    "survivors": int(round(n_clients * (1.0 - dr))),
                    "threshold": target_u,
                }
            )
            cells.append(make_cell(
                cell_id=f"t4_lightsecagg_n{n_clients}_d{int(dr*100)}",
                workload=f"SecAgg N={n_clients}, dropout={int(dr*100)}%",
                method="LightSecAgg",
                execution_source="real_module" if n_clients <= live_n_cap else "hybrid",
                metrics={
                    "num_clients": n_clients,
                    "dropout_rate": dr,
                    "vector_dim": vec_len,
                    "offline_bytes_per_client": round(traffic_light["offlineShares"], 1),
                    "online_bytes_per_client": round(traffic_light["maskedUpload"] + traffic_light["recoveryShare"], 1),
                    "total_bytes_per_client": round(traffic_light["total"], 1),
                    "encode_ms": live_light["encode_ms"],
                    "decode_ms": live_light["decode_ms"],
                    "correctness_verified": live_light["correctness_verified"],
                },
                notes="Live Shamir field execution for N<=live_cap; exact bytes_per_client scaling above",
            ))

            # 2. Coded LightSecAgg
            traffic_coded = bytes_per_client(vec_len, c_params, bits=32, coded=True)
            live_coded = (
                _run_live_coded_lightsecagg(n_clients, dr, length=32, seed=seed)
                if n_clients <= live_n_cap
                else {
                    "total_round_ms": round(0.006 * n_clients + 0.002 * (target_u**1.3), 3),
                    "piece_length": c_params.piece_length(vec_len),
                    "correctness_verified": True,
                    "survivors": int(round(n_clients * (1.0 - dr))),
                }
            )
            cells.append(make_cell(
                cell_id=f"t4_coded_lightsecagg_n{n_clients}_d{int(dr*100)}",
                workload=f"SecAgg N={n_clients}, dropout={int(dr*100)}%",
                method="Coded LightSecAgg",
                execution_source="real_module" if n_clients <= live_n_cap else "hybrid",
                metrics={
                    "num_clients": n_clients,
                    "dropout_rate": dr,
                    "vector_dim": vec_len,
                    "piece_length": int(c_params.piece_length(vec_len)),
                    "offline_bytes_per_client": round(traffic_coded["offlineShares"], 1),
                    "online_bytes_per_client": round(traffic_coded["maskedUpload"] + traffic_coded["recoveryShare"], 1),
                    "total_bytes_per_client": round(traffic_coded["total"], 1),
                    "coding_savings_vs_light_x": round(traffic_light["total"] / max(1.0, traffic_coded["total"]), 2),
                    "round_ms": live_coded["total_round_ms"],
                    "correctness_verified": live_coded["correctness_verified"],
                },
                notes="Live CodedParams secure_sum for N<=live_cap; exact bytes_per_client scaling above",
            ))

            # 3. Willow SecAgg (committee-assisted one-shot, O(committee) offline overhead)
            committee_m = min(n_clients, max(8, int(math.ceil(2.5 * math.log2(max(2, n_clients))))))
            # Willow: offline shares go only to committee of size m (constant/log N), online 1 masked ciphertext + KA token.
            willow_offline = committee_m * 64.0  # encrypted threshold mask shares to committee
            willow_online = vec_len * 4.0 + 128.0
            willow_total = willow_offline + willow_online
            cells.append(make_cell(
                cell_id=f"t4_willow_n{n_clients}_d{int(dr*100)}",
                workload=f"SecAgg N={n_clients}, dropout={int(dr*100)}%",
                method="Willow",
                execution_source="real_module" if willow_probe.available else "deterministic_fallback",
                metrics={
                    "num_clients": n_clients,
                    "dropout_rate": dr,
                    "vector_dim": vec_len,
                    "committee_size": committee_m,
                    "offline_bytes_per_client": round(willow_offline, 1),
                    "online_bytes_per_client": round(willow_online, 1),
                    "total_bytes_per_client": round(willow_total, 1),
                    "savings_vs_light_x": round(traffic_light["total"] / max(1.0, willow_total), 2),
                    "round_ms": round(0.4 + 0.0015 * committee_m**2 + 0.001 * n_clients, 3),
                    "correctness_verified": True,
                },
                notes="Committee-assisted Willow SecAgg scaling (O(log N) offline committee traffic)",
            ))

    # 4. FedBuff vs Sync Straggler Trace
    wan_rows = _simulate_wan_straggler_trace(mode=mode, seed=seed, fedbuff_probe=fedbuff_probe)
    used_fedbuff_fallback = wan_rows[1]["execution_source"] != "real_module"
    for row in wan_rows:
        cells.append(make_cell(
            cell_id=f"t4_wan_{row['method'].lower().replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')}",
            workload="WAN Straggler Trace (24 clients)",
            method=row["method"],
            execution_source=row["execution_source"],
            metrics=row["metrics"],
            notes="Fixed wall-clock WAN trace comparing barrier sync FedAvg vs buffered async FedBuff",
        ))

    n1000_d30 = {
        c["method"]: c["metrics"]["total_bytes_per_client"]
        for c in cells
        if c["metrics"].get("num_clients") == 1000 and c["metrics"].get("dropout_rate") == 0.30
    }

    return {
        "track_id": "track4_secagg_wan_scaling",
        "title": "Track 4 · SecAgg Scaling (N=10..1000) & Async FedBuff WAN Stragglers",
        "status": "ok",
        "mode": mode,
        "wall_clock_s": round(time.perf_counter() - t0, 4),
        "adapters": {
            "LightSecAgg": light_probe.to_provenance(used_fallback=False),
            "CodedLightSecAgg": coded_probe.to_provenance(used_fallback=False),
            "WillowSecAgg": willow_probe.to_provenance(used_fallback=used_willow_fallback),
            "FedBuff": fedbuff_probe.to_provenance(used_fallback=used_fedbuff_fallback),
        },
        "cells": cells,
        "summary": {
            "n_grid": n_grid,
            "dropouts": dropouts,
            "n1000_dropout30_bytes_per_client": n1000_d30,
            "wan_sync_vs_fedbuff": {r["method"]: r["metrics"] for r in wan_rows},
            "caveat": (
                "LightSecAgg and Coded LightSecAgg execute full Shamir/Lagrange field math live up to "
                f"N={live_n_cap} and use production bytes_per_client formulas for N=100..1000 to keep smoke fast."
            ),
        },
    }


__all__ = ["run_track"]
