"""CLI and programmatic orchestrator for the FedLearn 5-track benchmark suite.

Usage:
    python -m benchmarks.suite.runner --smoke
    python framework/benchmarks/suite/runner.py --smoke --tracks track1,track3 --seed 42
    python framework/benchmarks/suite/runner.py --full --out framework/benchmarks/results/suite_full.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    _BENCH_ROOT = str(Path(__file__).resolve().parents[2])
    if _BENCH_ROOT not in sys.path:
        sys.path.insert(0, _BENCH_ROOT)
    __package__ = "benchmarks.suite"

from . import (
    SCHEMA_VERSION,
    build_provenance_meta,
    probe_all_modules,
)
from . import (
    track1_medical_flamby,
    track2_noniid_byzantine,
    track3_dp_audit,
    track4_secagg_wan_scaling,
    track5_edge_specialty,
)

TRACK_REGISTRY: Dict[str, Tuple[str, Callable[..., Dict[str, Any]]]] = {
    "track1": ("track1_medical_flamby", track1_medical_flamby.run_track),
    "track2": ("track2_noniid_byzantine", track2_noniid_byzantine.run_track),
    "track3": ("track3_dp_audit", track3_dp_audit.run_track),
    "track4": ("track4_secagg_wan_scaling", track4_secagg_wan_scaling.run_track),
    "track5": ("track5_edge_specialty", track5_edge_specialty.run_track),
}

TRACK_ALIASES: Dict[str, str] = {
    "1": "track1",
    "track1": "track1",
    "track1_medical_flamby": "track1",
    "2": "track2",
    "track2": "track2",
    "track2_noniid_byzantine": "track2",
    "3": "track3",
    "track3": "track3",
    "track3_dp_audit": "track3",
    "4": "track4",
    "track4": "track4",
    "track4_secagg_wan_scaling": "track4",
    "5": "track5",
    "track5": "track5",
    "track5_edge_specialty": "track5",
}


def resolve_track_keys(spec: Optional[Sequence[str] | str]) -> List[str]:
    """Normalize track selectors (`all`, `1,3`, `track1_medical_flamby`) to canonical keys."""
    if spec is None:
        return list(TRACK_REGISTRY.keys())
    raw_items: List[str] = []
    if isinstance(spec, str):
        raw_items = [p.strip() for p in spec.split(",") if p.strip()]
    else:
        for item in spec:
            raw_items.extend(p.strip() for p in str(item).split(",") if p.strip())
    if not raw_items or any(x.lower() == "all" for x in raw_items):
        return list(TRACK_REGISTRY.keys())
    resolved: List[str] = []
    for item in raw_items:
        key = TRACK_ALIASES.get(item.lower())
        if key is None:
            raise ValueError(f"Unknown track selector {item!r}; valid keys: {sorted(TRACK_REGISTRY.keys())}")
        if key not in resolved:
            resolved.append(key)
    return resolved


def default_output_path(mode: str) -> Path:
    return Path(__file__).resolve().parents[1] / "results" / "suite_latest.json"


def run_suite(
    *,
    mode: str = "smoke",
    tracks: Optional[Sequence[str] | str] = None,
    seed: int = 42,
    out_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Execute selected benchmark tracks and emit schema-validated JSON with `meta` provenance."""
    if mode not in ("smoke", "full"):
        raise ValueError(f"mode must be 'smoke' or 'full', got {mode!r}")

    selected_keys = resolve_track_keys(tracks)
    t_suite0 = time.perf_counter()
    availability = probe_all_modules()

    track_results: Dict[str, Dict[str, Any]] = {}
    for short_key in selected_keys:
        track_id, fn = TRACK_REGISTRY[short_key]
        res = fn(mode=mode, seed=seed)
        track_results[track_id] = res

    wall_clock_s = time.perf_counter() - t_suite0
    requested_ids = [TRACK_REGISTRY[k][0] for k in selected_keys]
    meta = build_provenance_meta(
        seed=seed,
        mode=mode,
        wall_clock_s=wall_clock_s,
        requested_tracks=requested_ids,
        track_results=track_results,
        availability=availability,
    )
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "meta": meta,
        "tracks": track_results,
    }

    target = Path(out_path) if out_path else default_output_path(mode)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedLearn 5-track OSS benchmark suite runner")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--smoke", action="store_true", help="Fast zero-network verification run (default)")
    mode_group.add_argument("--full", action="store_true", help="Full benchmark sweep")
    parser.add_argument(
        "--tracks",
        default="all",
        help="Comma-separated tracks to execute (e.g. track1,track2 or all)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Destination JSON path (defaults to framework/benchmarks/results/suite_latest.json)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic base PRNG seed")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    mode = "full" if args.full else "smoke"
    out_file = Path(args.out) if args.out else default_output_path(mode)
    payload = run_suite(mode=mode, tracks=args.tracks, seed=args.seed, out_path=out_file)
    meta = payload["meta"]
    cov = meta["coverage"]
    print(
        f"[suite] mode={meta['mode']} seed={meta['seed']} wall={meta['wall_clock_s']:.3f}s "
        f"tracks={len(cov['completed_tracks'])}/{len(cov['requested_tracks'])} "
        f"cells={cov['executed_cells']} (real={cov['real_module_cells']}, "
        f"hybrid={cov['hybrid_cells']}, fallback={cov['fallback_cells']}) "
        f"-> {out_file}"
    )
    return 0 if not cov["failed_tracks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
