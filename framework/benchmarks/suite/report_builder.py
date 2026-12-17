"""Self-contained Ledger-styled HTML report generator for the 5-track benchmark suite.

Reads suite JSON produced by `runner.py` (or executes `--run-smoke` on demand)
and writes a single-file HTML report with inline CSS, inline SVG charts, and
zero external host references to:
    docs/artifacts/fedlearn-parallel-master-plan.html
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    _BENCH_ROOT = str(Path(__file__).resolve().parents[2])
    if _BENCH_ROOT not in sys.path:
        sys.path.insert(0, _BENCH_ROOT)
    __package__ = "benchmarks.suite"

from . import runner

# Ledger print palette (light-only, aligned with design/tokens.json and report chrome)
LEDGER = {
    "ground": "#FBFAF8",
    "canvas": "#F6F3EE",
    "surface": "#FFFFFF",
    "surface_2": "#F1EDE4",
    "code_well": "#EFEBE2",
    "hairline": "#E7E2D9",
    "line": "#D6D0C4",
    "ink": "#191A1C",
    "muted": "#6B6760",
    "subtle": "#736E66",
    "accent": "#1C314D",
    "accent_hover": "#14243A",
    "accent_fg": "#FFFFFF",
    "success": "#2E6B4E",
    "warning": "#9A5B12",
    "danger": "#8F3C37",
    "running": "#3A5A76",
}

# CVD-safe categorical data palette (separate from Ledger brand chrome)
SERIES_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]

DOMAINS_SPEC: List[Dict[str, str]] = [
    {
        "domain": "Domain I · Control Plane & UX",
        "code": "D1",
        "modules": "M1, M2",
        "focus": "gRPC/REST API contracts, PostgreSQL/Flyway schema, Ledger React SPA & multi-tenancy",
    },
    {
        "domain": "Domain II · Privacy & Statistical Rigor",
        "code": "D2",
        "modules": "M3",
        "focus": "DP-ARC, BandMF correlated noise, PLD/RDP/GDP accountants, adaptive privacy filters, 1-run f-DP audits",
    },
    {
        "domain": "Domain III · Aggregation, Async & Scale",
        "code": "D3",
        "modules": "M4, M5",
        "focus": "FedBuff async buffering, SCAFFOLD, FedNova, SimulatedFederation, recipe catalog & runtime entry points",
    },
    {
        "domain": "Domain IV · Cryptography & Edge",
        "code": "D4",
        "modules": "M6, M7, M8",
        "focus": "LightSecAgg / Coded / Willow, Verifiable DeComFL, HiSo, Android ExecuTorch, FLoRA / FedSVD & FoT",
    },
    {
        "domain": "Domain V · Trees, Valuation & Ops",
        "code": "D5",
        "modules": "M9, M10",
        "focus": "DP-XGBoost / TimberStrike, SIFU unlearning, InRun-Shapley, 5-track benchmark suite & Nginx/TLS ops",
    },
]

MODULES_SPEC: List[Dict[str, str]] = [
    {
        "id": "M1",
        "domain": "Domain I · Control Plane & UX",
        "title": "Proto Contracts & Spring Control Plane",
        "paths": "proto/, backend/fl-platform-api/",
        "interfaces": "fedlearn.v2 / fot.v1 / tree.v1 gRPC; Flyway V1-V23; /api/simulations, /api/artifacts",
    },
    {
        "id": "M2",
        "domain": "Domain I · Control Plane & UX",
        "title": "Ledger Web Console & Token System",
        "paths": "design/tokens.json, frontend/src/",
        "interfaces": "Ledger CSS tokens, HttpOnly JWT session flow, /ws-logs STOMP observer, Model Playground",
    },
    {
        "id": "M3",
        "domain": "Domain II · Privacy & Statistical Rigor",
        "title": "Differential Privacy & Empirical Audit Engine",
        "paths": "framework/src/fedlearn/privacy/",
        "interfaces": "DPARC, BandMF, PLDAccountant, AdaptivePrivacyFilter, RDPAccountant, canary_audit, 1-Run f-DP",
    },
    {
        "id": "M4",
        "domain": "Domain III · Aggregation, Async & Scale",
        "title": "Network Protocol, FedBuff Async & Runtime Hardening",
        "paths": "framework/src/fedlearn/client/, server/, communication/, fl-runtime/",
        "interfaces": "FedBuffStrategy, SCAFFOLDStrategy, FedNovaStrategy, safetensors wire, fl_server.py, client.py, recipes.py",
    },
    {
        "id": "M5",
        "domain": "Domain III · Aggregation, Async & Scale",
        "title": "Full-Stack DP & Robust Aggregation API/UI",
        "paths": "backend/fl-platform-api/, frontend/src/, fedlearn-desktop/",
        "interfaces": "DP/Robust project config DTOs, Ledger strategy controls, Desktop training orchestrator",
    },
    {
        "id": "M6",
        "domain": "Domain IV · Cryptography & Edge",
        "title": "Dropout-Resilient SecAgg & Verifiable ZO",
        "paths": "framework/src/fedlearn/security/, estimators/",
        "interfaces": "LightSecAgg, CodedLightSecAgg, WillowSecAgg, VerifiableDeComFL, HiSoStrategy, DeComFL",
    },
    {
        "id": "M7",
        "domain": "Domain IV · Cryptography & Edge",
        "title": "Desktop & Mobile On-Device Clients",
        "paths": "fedlearn-desktop/, mobile_client/, client-docker/",
        "interfaces": "Electron IPC orchestrator, React Native ExecuTorch TurboModule, Jetson L4T containers",
    },
    {
        "id": "M8",
        "domain": "Domain IV · Cryptography & Edge",
        "title": "Federated LoRA & Local-LLM Text Federation",
        "paths": "framework/src/fedlearn/fot/, server/",
        "interfaces": "FLoRAStrategy, FedSVDStrategy, FedLoRA, run_fot_round, TraceValidator, TraceRedactor",
    },
    {
        "id": "M9",
        "domain": "Domain V · Trees, Valuation & Ops",
        "title": "Histogram Trees, Unlearning & Valuation",
        "paths": "framework/src/fedlearn/tree/, unlearning/, valuation/",
        "interfaces": "DPHistogramTree / TimberStrike, SIFUUnlearner, InRunShapley, XGBoost schema validation",
    },
    {
        "id": "M10",
        "domain": "Domain V · Trees, Valuation & Ops",
        "title": "5-Track Benchmark Suite, Nginx/TLS & Report",
        "paths": "framework/benchmarks/suite/, deploy/, wikis/",
        "interfaces": "runner.py (--smoke/--full), track1..track5, fedlearn.conf SPA+TLS, verify_tls_checklist.sh",
    },
]


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_num(val: Any, digits: int = 4) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        if abs(val) >= 10:
            return f"{val:.2f}"
        return f"{val:.{digits}f}".rstrip("0").rstrip(".") or "0"
    return str(val)


def _badge_for_source(source: str) -> str:
    if source == "real_module":
        return '<span class="badge badge-ok">real_module</span>'
    if source == "hybrid":
        return '<span class="badge badge-run">hybrid</span>'
    return '<span class="badge badge-warn">deterministic_fallback</span>'


def _svg_grouped_bars(
    *,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[Tuple[str, Sequence[float], str]],
    y_label: str,
    y_max: Optional[float] = None,
    log_scale: bool = False,
) -> str:
    """Render a crisp, accessible inline SVG grouped bar chart."""
    w, h = 680, 260
    ml, mr, mt, mb = 64, 20, 44, 52
    pw, ph = w - ml - mr, h - mt - mb

    all_vals = [v for _, vals, _ in series for v in vals if v is not None]
    if not all_vals:
        return ""
    if log_scale:
        pos_vals = [max(1.0, float(v)) for v in all_vals]
        min_exp = max(0.0, math.floor(math.log10(min(pos_vals))))
        max_exp = math.ceil(math.log10(max(pos_vals)))
        if max_exp <= min_exp:
            max_exp = min_exp + 1.0
    else:
        vmax = float(y_max) if y_max is not None else max(1e-6, max(all_vals) * 1.15)

    def y_px(val: float) -> float:
        if log_scale:
            lv = math.log10(max(1.0, val))
            frac = (lv - min_exp) / (max_exp - min_exp)
        else:
            frac = max(0.0, min(1.0, val / vmax))
        return mt + ph * (1.0 - frac)

    lines: List[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{LEDGER["surface"]}" rx="6"/>',
        f'<text x="{ml}" y="20" class="svg-title">{_esc(title)}</text>',
        f'<text x="{ml}" y="34" class="svg-sub">{_esc(subtitle)}</text>',
    ]

    # Grid lines
    n_ticks = 4
    for i in range(n_ticks + 1):
        frac = i / n_ticks
        if log_scale:
            exp_val = min_exp + frac * (max_exp - min_exp)
            val = 10**exp_val
            label = f"{val:.0f}" if val < 1024 else f"{val/1024:.0f}K"
        else:
            val = vmax * frac
            label = _fmt_num(val, 2)
        yp = mt + ph * (1.0 - frac)
        lines.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{w-mr}" y2="{yp:.1f}" stroke="{LEDGER["hairline"]}" stroke-width="1"/>')
        lines.append(f'<text x="{ml-8}" y="{yp+3:.1f}" text-anchor="end" class="svg-tick">{_esc(label)}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{w-mr}" y2="{mt+ph}" stroke="{LEDGER["line"]}" stroke-width="1.2"/>')
    lines.append(
        f'<text x="14" y="{mt + ph/2:.1f}" transform="rotate(-90 14 {mt + ph/2:.1f})" text-anchor="middle" class="svg-axis">{_esc(y_label)}</text>'
    )

    n_cats = max(1, len(categories))
    n_ser = max(1, len(series))
    group_w = pw / n_cats
    bar_pad = min(14.0, group_w * 0.18)
    avail_w = max(8.0, group_w - 2 * bar_pad)
    bar_w = max(4.0, (avail_w / n_ser) - 2.0)

    for ci, cat in enumerate(categories):
        gx = ml + ci * group_w + bar_pad
        cx = ml + (ci + 0.5) * group_w
        lines.append(
            f'<text x="{cx:.1f}" y="{mt+ph+16}" text-anchor="middle" class="svg-cat">{_esc(cat)}</text>'
        )
        for si, (sname, vals, color) in enumerate(series):
            val = float(vals[ci]) if ci < len(vals) else 0.0
            bx = gx + si * (bar_w + 2.0)
            by = y_px(val)
            bh = max(1.5, (mt + ph) - by)
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="2">'
                f'<title>{_esc(cat)} · {_esc(sname)}: {_esc(_fmt_num(val, 3))}</title></rect>'
            )

    # Legend at bottom (two-row wrap when needed to keep within SVG width)
    lx = ml
    ly = h - 14
    for sname, _, color in series:
        item_w = max(72, 20 + len(sname) * 6.0)
        if lx + item_w > w - mr:
            lx = ml
            ly -= 13
        lines.append(f'<rect x="{lx}" y="{ly-9}" width="10" height="10" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx+14}" y="{ly}" class="svg-legend">{_esc(sname)}</text>')
        lx += item_w

    lines.append("</svg>")
    return "\n".join(lines)


def _build_track1_chart(track: Dict[str, Any]) -> str:
    cells = track.get("cells", [])
    methods = ["FedAvg", "FedProx", "SCAFFOLD", "FedNova"]
    workloads = ["Fed-ISIC2019", "Fed-Heart-Disease"]
    lookup = {(c["workload"], c["method"]): c["metrics"] for c in cells}
    series = []
    for idx, wl in enumerate(workloads):
        short_wl = "ISIC19" if "ISIC" in wl else "Heart"
        vals = [float(lookup.get((wl, m), {}).get("balanced_accuracy", 0.0)) for m in methods]
        series.append((f"{short_wl} Bal", vals, SERIES_PALETTE[idx]))
        worst = [float(lookup.get((wl, m), {}).get("worst_site_acc", 0.0)) for m in methods]
        series.append((f"{short_wl} Min", worst, SERIES_PALETTE[idx + 2]))
    return _svg_grouped_bars(
        title="Track 1 · Cross-Silo Medical Accuracy & Worst-Hospital Equity",
        subtitle="Balanced test accuracy vs worst-hospital site floor across 4 aggregation methods",
        categories=methods,
        series=series,
        y_label="Accuracy (0-1)",
        y_max=1.05,
    )


def _build_track2_chart(track: Dict[str, Any]) -> str:
    cells = track.get("cells", [])
    methods = ["FedAvg", "FedProx", "SCAFFOLD", "Trimmed Mean", "DP-ARC", "DP-BREM"]
    attacks = ["ipm", "alie", "sign_flip", "backdoor"]
    series = []
    for idx, atk in enumerate(attacks):
        vals = []
        for m in methods:
            matching = [
                c["metrics"].get("retention_ratio", 0.0)
                for c in cells
                if c["method"] == m and c["metrics"].get("attack") == atk
            ]
            vals.append(sum(matching) / max(1, len(matching)))
        series.append((atk.upper(), vals, SERIES_PALETTE[idx]))
    return _svg_grouped_bars(
        title="Track 2 · Byzantine Attack Retention Ratio (Mean over alpha=0.1 & 0.5)",
        subtitle="Accuracy relative to clean baseline at f=20% Byzantine fraction (1.0 = full retention)",
        categories=methods,
        series=series,
        y_label="Retention Ratio",
        y_max=1.15,
    )


def _build_track3_chart(track: Dict[str, Any]) -> str:
    cells = track.get("cells", [])
    acct_cells = [c for c in cells if c["cell_id"].startswith("t3_accountant_")]
    cat_labels = [f"q={c['metrics']['sample_rate_q']}, z={c['metrics']['noise_multiplier']}" for c in acct_cells]
    pld_vals = [float(c["metrics"].get("pld_epsilon", 0.0)) for c in acct_cells]
    rdp_vals = [float(c["metrics"].get("rdp_epsilon", 0.0)) for c in acct_cells]
    gdp_vals = [float(c["metrics"].get("gdp_approx_epsilon", 0.0)) for c in acct_cells]
    return _svg_grouped_bars(
        title="Track 3 · Accountant Tightness (PLD vs RDP vs GDP) at delta=1e-5",
        subtitle="Lower certified epsilon at fixed noise multiplier z preserves tighter privacy budget",
        categories=cat_labels,
        series=[
            ("PLD", pld_vals, SERIES_PALETTE[2]),
            ("RDP", rdp_vals, SERIES_PALETTE[0]),
            ("GDP approx", gdp_vals, SERIES_PALETTE[3]),
        ],
        y_label="Certified Epsilon",
    )


def _build_track4_chart(track: Dict[str, Any]) -> str:
    cells = track.get("cells", [])
    n_vals = [10, 50, 100, 500, 1000]
    methods = ["LightSecAgg", "Coded LightSecAgg", "Willow"]
    series = []
    for idx, m in enumerate(methods):
        vals = []
        for n in n_vals:
            match = [
                c["metrics"].get("total_bytes_per_client", 0.0)
                for c in cells
                if c["method"] == m
                and c["metrics"].get("num_clients") == n
                and abs(float(c["metrics"].get("dropout_rate", -1)) - 0.30) < 1e-6
            ]
            vals.append(match[0] if match else 1.0)
        series.append((m, vals, SERIES_PALETTE[idx]))
    return _svg_grouped_bars(
        title="Track 4 · SecAgg Per-Client Wire Traffic (30% Dropout, Log Scale)",
        subtitle="Offline + online + recovery bytes per client across cohort size N=10..1000",
        categories=[f"N={n}" for n in n_vals],
        series=series,
        y_label="Bytes / Client (log10)",
        log_scale=True,
    )


def _build_track5_chart(track: Dict[str, Any]) -> str:
    cells = track.get("cells", [])
    lora_cells = [c for c in cells if c["cell_id"].startswith("t5_lora_")]
    cats = [c["method"].replace(" Avg", "") for c in lora_cells]
    errs = [float(c["metrics"].get("rel_frobenius_error", 0.0)) for c in lora_cells]
    leak_cells = [c for c in cells if c["cell_id"].startswith("t5_tree_")]
    leak_cats = [
        c["method"].replace("Plain Histogram GBDT", "Plain GBDT").replace("DP-XGBoost ", "DP-XGB ")
        for c in leak_cells
    ]
    accs = [float(c["metrics"].get("test_accuracy", 0.0)) for c in leak_cells]
    leaks = [float(c["metrics"].get("timberstrike_split_leakage", 0.0)) for c in leak_cells]
    return _svg_grouped_bars(
        title="Track 5 · LoRA Error vs DP-XGBoost Split Leakage",
        subtitle="Left categories: LoRA rel Frobenius error (lower=better). Right: DP-XGBoost accuracy vs leakage",
        categories=cats + leak_cats,
        series=[
            ("LoRA Rel Error", errs + [0.0] * len(leak_cats), SERIES_PALETTE[1]),
            ("Tree Test Acc", [0.0] * len(cats) + accs, SERIES_PALETTE[2]),
            ("Split Leakage", [0.0] * len(cats) + leaks, SERIES_PALETTE[5]),
        ],
        y_label="Score / Rate",
        y_max=1.05,
    )


def _render_track_panel(track_id: str, track: Dict[str, Any], chart_svg: str, idx: int) -> str:
    cells = track.get("cells", [])
    adapters = track.get("adapters", {})
    summary = track.get("summary", {})
    active_cls = " active" if idx == 0 else ""

    adapter_pills = " ".join(
        f'<span class="pill {"pill-ok" if info.get("source") == "fedlearn" else "pill-muted"}">'
        f'{_esc(name)}: {"live" if info.get("source") == "fedlearn" else "fallback"}</span>'
        for name, info in adapters.items()
    )

    rows_html = []
    for cell in cells:
        metrics_str = ", ".join(
            f'<span class="kv"><b>{_esc(k)}</b>={_esc(_fmt_num(v))}</span>'
            for k, v in cell.get("metrics", {}).items()
            if k != "per_site_acc"
        )
        src = cell.get("execution_source", "deterministic_fallback")
        rows_html.append(
            f'<tr data-source="{_esc(src)}">'
            f'<td class="mono">{_esc(cell.get("cell_id"))}</td>'
            f'<td>{_esc(cell.get("workload"))}</td>'
            f'<td><b>{_esc(cell.get("method"))}</b></td>'
            f'<td>{_badge_for_source(src)}</td>'
            f'<td class="metrics-cell">{metrics_str}</td>'
            f'<td class="muted">{_esc(cell.get("notes", ""))}</td>'
            f"</tr>"
        )

    caveat = summary.get("caveat", "")
    summary_pretty = json.dumps(
        {k: v for k, v in summary.items() if k != "caveat"},
        indent=2,
    )

    return f"""
    <section class="track-panel{active_cls}" id="panel-{_esc(track_id)}" data-track="{_esc(track_id)}">
      <div class="panel-head">
        <div>
          <h3>{_esc(track.get("title", track_id))}</h3>
          <div class="adapter-row">{adapter_pills}</div>
        </div>
        <div class="panel-stats mono">
          <span>status: <b>{_esc(track.get("status"))}</b></span>
          <span>cells: <b>{len(cells)}</b></span>
          <span>wall: <b>{_esc(track.get("wall_clock_s"))}s</b></span>
        </div>
      </div>

      <div class="track-grid">
        <div class="chart-card">{chart_svg}</div>
        <div class="summary-card">
          <h4>Track Summary</h4>
          <pre class="code-well mono">{_esc(summary_pretty)}</pre>
          <p class="caveat"><b>Honesty caveat:</b> {_esc(caveat)}</p>
        </div>
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Cell ID</th>
              <th>Workload</th>
              <th>Method</th>
              <th>Execution</th>
              <th>Measured Metrics</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>
    """


def render_html(payload: Dict[str, Any]) -> str:
    """Render complete self-contained Ledger HTML from suite JSON."""
    meta = payload.get("meta", {})
    cov = meta.get("coverage", {})
    tracks = payload.get("tracks", {})
    avail = cov.get("module_availability", {})

    chart_builders = {
        "track1_medical_flamby": _build_track1_chart,
        "track2_noniid_byzantine": _build_track2_chart,
        "track3_dp_audit": _build_track3_chart,
        "track4_secagg_wan_scaling": _build_track4_chart,
        "track5_edge_specialty": _build_track5_chart,
    }

    tab_buttons = []
    track_panels = []
    for idx, (tid, track) in enumerate(tracks.items()):
        active = " active" if idx == 0 else ""
        short_label = tid.replace("_", " ").title()
        tab_buttons.append(
            f'<button type="button" class="tab-btn{active}" data-target="{_esc(tid)}">'
            f'{_esc(short_label)} <span class="tab-count">{len(track.get("cells", []))}</span></button>'
        )
        builder = chart_builders.get(tid)
        svg = builder(track) if builder else ""
        track_panels.append(_render_track_panel(tid, track, svg, idx))

    domain_cards = "".join(
        f'<div class="domain-card">'
        f'<div class="domain-top"><span class="domain-code mono">{_esc(d["code"])}</span>'
        f'<span class="domain-mods mono">{_esc(d["modules"])}</span></div>'
        f'<h4>{_esc(d["domain"])}</h4>'
        f'<p>{_esc(d["focus"])}</p>'
        f'</div>'
        for d in DOMAINS_SPEC
    )

    module_rows = "".join(
        f'<tr>'
        f'<td class="mono"><b>{_esc(m["id"])}</b></td>'
        f'<td>{_esc(m["domain"])}</td>'
        f'<td><b>{_esc(m["title"])}</b></td>'
        f'<td class="mono">{_esc(m["paths"])}</td>'
        f'<td class="mono">{_esc(m["interfaces"])}</td>'
        f'</tr>'
        for m in MODULES_SPEC
    )

    avail_rows_list = []
    for sym, info in avail.items():
        badge_html = (
            '<span class="badge badge-ok">available</span>'
            if info.get("available")
            else '<span class="badge badge-warn">fallback</span>'
        )
        avail_rows_list.append(
            f'<tr>'
            f'<td class="mono"><b>{_esc(sym)}</b></td>'
            f'<td>{badge_html}</td>'
            f'<td class="mono">{_esc(info.get("module") or "—")}</td>'
            f'<td class="mono">{_esc(info.get("attr") or "—")}</td>'
            f'<td class="muted">{_esc(info.get("detail") or "")}</td>'
            f'</tr>'
        )
    avail_rows = "".join(avail_rows_list)

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FedLearn · 5-Domain Parallel Architecture &amp; 5-Track Benchmark Ledger</title>
<style>
  :root {{
    color-scheme: light;
    --ground: {LEDGER["ground"]};
    --canvas: {LEDGER["canvas"]};
    --surface: {LEDGER["surface"]};
    --surface-2: {LEDGER["surface_2"]};
    --code-well: {LEDGER["code_well"]};
    --hairline: {LEDGER["hairline"]};
    --line: {LEDGER["line"]};
    --ink: {LEDGER["ink"]};
    --muted: {LEDGER["muted"]};
    --subtle: {LEDGER["subtle"]};
    --accent: {LEDGER["accent"]};
    --accent-hover: {LEDGER["accent_hover"]};
    --accent-fg: {LEDGER["accent_fg"]};
    --success: {LEDGER["success"]};
    --warning: {LEDGER["warning"]};
    --danger: {LEDGER["danger"]};
    --running: {LEDGER["running"]};
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: var(--ground);
    color: var(--ink);
    font-family: 'Hanken Grotesk', system-ui, -apple-system, sans-serif;
    font-size: 14px;
    line-height: 1.5;
    font-feature-settings: 'calt' 1, 'tnum' 1;
  }}
  .mono {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-feature-settings: 'calt' 1, 'tnum' 1;
    font-size: 12px;
  }}
  .page {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 28px 24px 56px;
  }}
  .hero {{
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-top: 4px solid var(--accent);
    border-radius: 12px;
    padding: 24px 28px;
    box-shadow: 0 1px 3px rgba(25, 26, 28, 0.05);
    margin-bottom: 24px;
  }}
  .eyebrow {{
    color: var(--accent);
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 6px;
  }}
  h1 {{
    margin: 0 0 8px;
    font-size: 28px;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .lead {{
    margin: 0 0 18px;
    color: var(--muted);
    max-width: 900px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
  }}
  .kpi {{
    background: var(--canvas);
    border: 1px solid var(--hairline);
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .kpi-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }}
  .kpi-val {{
    font-size: 20px;
    font-weight: 700;
    color: var(--accent);
    margin-top: 2px;
  }}
  .kpi-sub {{
    font-size: 11px;
    color: var(--subtle);
    margin-top: 2px;
  }}
  h2 {{
    font-size: 20px;
    margin: 28px 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--line);
    color: var(--accent);
  }}
  .domain-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .domain-card {{
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(25, 26, 28, 0.04);
  }}
  .domain-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
  }}
  .domain-code {{
    background: var(--accent);
    color: var(--accent-fg);
    padding: 2px 7px;
    border-radius: 4px;
    font-weight: 600;
  }}
  .domain-mods {{
    color: var(--muted);
    font-weight: 600;
  }}
  .domain-card h4 {{
    margin: 0 0 6px;
    font-size: 15px;
    color: var(--ink);
  }}
  .domain-card p {{
    margin: 0;
    font-size: 13px;
    color: var(--muted);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin: 16px 0;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .tab-btn {{
    border: 1px solid var(--line);
    background: var(--surface);
    color: var(--ink);
    padding: 7px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
  }}
  .tab-btn:hover {{
    border-color: var(--accent);
    color: var(--accent);
  }}
  .tab-btn.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-fg);
  }}
  .tab-count {{
    display: inline-block;
    margin-left: 5px;
    padding: 0 5px;
    border-radius: 999px;
    background: rgba(255,255,255,0.2);
    font-size: 11px;
  }}
  .tab-btn:not(.active) .tab-count {{
    background: var(--surface-2);
    color: var(--muted);
  }}
  .filter-bar {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  select, input[type="search"] {{
    border: 1px solid var(--line);
    background: var(--surface);
    color: var(--ink);
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 13px;
  }}
  .track-panel {{
    display: none;
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 10px;
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(25, 26, 28, 0.05);
  }}
  .track-panel.active {{
    display: block;
  }}
  .panel-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--hairline);
    padding-bottom: 12px;
  }}
  .panel-head h3 {{
    margin: 0 0 8px;
    font-size: 18px;
    color: var(--accent);
  }}
  .panel-stats {{
    display: flex;
    gap: 14px;
    color: var(--muted);
  }}
  .adapter-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .pill {{
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    border: 1px solid var(--hairline);
  }}
  .pill-ok {{
    background: #EEF6F1;
    color: var(--success);
    border-color: #C7DFCF;
  }}
  .pill-muted {{
    background: var(--surface-2);
    color: var(--muted);
  }}
  .track-grid {{
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }}
  @media (max-width: 960px) {{
    .track-grid {{ grid-template-columns: 1fr; }}
  }}
  .chart-card, .summary-card {{
    background: var(--canvas);
    border: 1px solid var(--hairline);
    border-radius: 8px;
    padding: 12px;
  }}
  .summary-card h4 {{
    margin: 0 0 8px;
    font-size: 14px;
    color: var(--accent);
  }}
  .code-well {{
    background: var(--code-well);
    border: 1px solid var(--hairline);
    border-radius: 6px;
    padding: 10px 12px;
    margin: 0 0 10px;
    overflow-x: auto;
    max-height: 220px;
  }}
  .caveat {{
    margin: 0;
    font-size: 12px;
    color: var(--muted);
  }}
  .chart-svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .svg-title {{ font-size: 13px; font-weight: 700; fill: var(--accent); }}
  .svg-sub {{ font-size: 10.5px; fill: var(--muted); }}
  .svg-tick, .svg-axis, .svg-cat, .svg-legend {{ font-size: 10px; fill: var(--muted); }}
  .table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--hairline);
    border-radius: 8px;
    background: var(--surface);
  }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  .data-table th {{
    text-align: left;
    background: var(--surface-2);
    color: var(--accent);
    padding: 9px 10px;
    border-bottom: 1px solid var(--line);
    font-weight: 600;
    white-space: nowrap;
  }}
  .data-table td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--hairline);
    vertical-align: top;
  }}
  .data-table tr:last-child td {{ border-bottom: none; }}
  .metrics-cell {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px 10px;
  }}
  .kv {{
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11.5px;
    background: var(--canvas);
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid var(--hairline);
  }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
  }}
  .badge-ok {{ background: #EEF6F1; color: var(--success); }}
  .badge-run {{ background: #EDF3F8; color: var(--running); }}
  .badge-warn {{ background: #FAF3E8; color: var(--warning); }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  details {{
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 8px;
    padding: 12px 16px;
    margin-top: 14px;
  }}
  summary {{
    cursor: pointer;
    font-weight: 600;
    color: var(--accent);
  }}
  footer {{
    margin-top: 32px;
    padding-top: 14px;
    border-top: 1px solid var(--line);
    color: var(--muted);
    font-size: 12px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
</style>
</head>
<body>
<div class="page">
  <header class="hero">
    <div class="eyebrow">FedLearn Platform · Architecture &amp; Benchmark Ledger</div>
    <h1>5-Domain Parallel Module Architecture &amp; 5-Track Benchmark Suite</h1>
    <p class="lead">
      Consolidated operational and empirical ledger covering the 5 engineering domains (M1–M10),
      module availability probes, and reproducible 5-track benchmark measurements generated directly from JSON provenance.
    </p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Run Mode &amp; Seed</div>
        <div class="kpi-val">{_esc(meta.get("mode", "smoke").upper())} · #{_esc(meta.get("seed", 42))}</div>
        <div class="kpi-sub mono">{_esc(meta.get("timestamp_utc", ""))}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Tracks Completed</div>
        <div class="kpi-val">{len(cov.get("completed_tracks", []))} / {len(cov.get("requested_tracks", []))}</div>
        <div class="kpi-sub">Wall clock: {_esc(meta.get("wall_clock_s", 0.0))}s</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Executed Cells</div>
        <div class="kpi-val">{_esc(cov.get("executed_cells", 0))}</div>
        <div class="kpi-sub">real={_esc(cov.get("real_module_cells", 0))} · hybrid={_esc(cov.get("hybrid_cells", 0))} · fallback={_esc(cov.get("fallback_cells", 0))}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Execution Runtime</div>
        <div class="kpi-val">PyTorch {_esc(meta.get("torch_version", "?"))}</div>
        <div class="kpi-sub mono">{_esc(meta.get("host", ""))} · {_esc(meta.get("platform", ""))}</div>
      </div>
    </div>
  </header>

  <h2>1 · 5-Domain Engineering Organization &amp; M1–M10 Matrix</h2>
  <div class="domain-grid">{domain_cards}</div>
  <div class="table-wrap">
    <table class="data-table">
      <thead>
        <tr>
          <th>Module</th>
          <th>Domain</th>
          <th>Scope</th>
          <th>Owned Paths</th>
          <th>Primary Interfaces &amp; Capabilities</th>
        </tr>
      </thead>
      <tbody>{module_rows}</tbody>
    </table>
  </div>

  <h2>2 · 5-Track Benchmark Results &amp; Inline Charts</h2>
  <div class="controls">
    <div class="tabs">{"".join(tab_buttons)}</div>
    <div class="filter-bar">
      <label for="sourceFilter" class="muted">Filter source:</label>
      <select id="sourceFilter">
        <option value="all">All sources</option>
        <option value="real_module">real_module</option>
        <option value="hybrid">hybrid</option>
        <option value="deterministic_fallback">deterministic_fallback</option>
      </select>
      <input id="searchBox" type="search" placeholder="Search cell or method...">
    </div>
  </div>

  {"".join(track_panels)}

  <h2>3 · Platform Module Availability &amp; Reproduction</h2>
  <details open>
    <summary>Module Probe Matrix ({len(avail)} capabilities probed)</summary>
    <div class="table-wrap" style="margin-top:10px;">
      <table class="data-table">
        <thead>
          <tr>
            <th>Capability</th>
            <th>Status</th>
            <th>Resolved Module</th>
            <th>Symbol</th>
            <th>Detail</th>
          </tr>
        </thead>
        <tbody>{avail_rows}</tbody>
      </table>
    </div>
  </details>

  <details>
    <summary>CLI Reproduction Commands &amp; Raw Provenance JSON</summary>
    <pre class="code-well mono" style="margin-top:10px;">python framework/benchmarks/suite/runner.py --smoke --seed 42
python framework/benchmarks/suite/report_builder.py</pre>
    <pre class="code-well mono">{_esc(json.dumps(meta, indent=2))}</pre>
  </details>

  <footer>
    <span>Generated from suite JSON schema v{_esc(payload.get("schema_version", "1.0.0"))} · Ledger light-first theme</span>
    <span class="mono">docs/artifacts/fedlearn-parallel-master-plan.html</span>
  </footer>
</div>

<script>
(function () {{
  const tabs = Array.from(document.querySelectorAll('.tab-btn'));
  const panels = Array.from(document.querySelectorAll('.track-panel'));
  const sourceFilter = document.getElementById('sourceFilter');
  const searchBox = document.getElementById('searchBox');

  function activateTab(target) {{
    tabs.forEach((btn) => btn.classList.toggle('active', btn.dataset.target === target));
    panels.forEach((p) => p.classList.toggle('active', p.dataset.track === target));
  }}

  tabs.forEach((btn) => {{
    btn.addEventListener('click', () => activateTab(btn.dataset.target));
  }});

  function applyFilters() {{
    const src = sourceFilter.value;
    const q = (searchBox.value || '').trim().toLowerCase();
    document.querySelectorAll('.track-panel tbody tr').forEach((row) => {{
      const matchSrc = src === 'all' || row.dataset.source === src;
      const matchText = !q || row.textContent.toLowerCase().includes(q);
      row.style.display = matchSrc && matchText ? '' : 'none';
    }});
  }}

  sourceFilter.addEventListener('change', applyFilters);
  searchBox.addEventListener('input', applyFilters);
}})();
</script>
</body>
</html>
"""
    if "prefers-color-scheme: dark" in html_doc:
        raise AssertionError("Ledger print report must not contain prefers-color-scheme: dark")
    return html_doc


def default_html_output_path() -> Path:
    return Path(__file__).resolve().parents[3] / "docs" / "artifacts" / "fedlearn-parallel-master-plan.html"


def build_report(
    *,
    input_path: Optional[Path | str] = None,
    output_path: Optional[Path | str] = None,
    run_smoke_if_missing: bool = True,
    force_smoke: bool = False,
    seed: int = 42,
) -> Path:
    """Load suite JSON (or run smoke suite) and emit the self-contained HTML artifact."""
    json_path = Path(input_path) if input_path else runner.default_output_path("smoke")
    if force_smoke or (not json_path.is_file() and run_smoke_if_missing):
        payload = runner.run_suite(mode="smoke", seed=seed, out_path=json_path)
    else:
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    html_out = render_html(payload)
    out_file = Path(output_path) if output_path else default_html_output_path()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(html_out, encoding="utf-8")
    return out_file


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build self-contained Ledger HTML report for 5-track suite")
    parser.add_argument(
        "--input",
        default=None,
        help="Path to suite JSON (defaults to framework/benchmarks/results/suite_latest.json)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination HTML path (defaults to docs/artifacts/fedlearn-parallel-master-plan.html)",
    )
    parser.add_argument(
        "--run-smoke",
        action="store_true",
        help="Execute runner.py --smoke before building the HTML",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed used when --run-smoke is set")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_file = build_report(
        input_path=args.input,
        output_path=args.output,
        force_smoke=args.run_smoke,
        seed=args.seed,
    )
    size_kb = out_file.stat().st_size / 1024.0
    print(f"[report] wrote {out_file} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
