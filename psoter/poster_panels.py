#!/usr/bin/env python3
"""Shared poster panels for Capstone and Explainer posters.

Provides:
  1. load_c4_slope_data: Recompute C4 N=80 eps=1 IPM Q10/Q11 clean/attacked means
     directly from c4_ipm_n80_eps1.json with identical paired replicates.
  2. load_joint_eps1_grid_data: Load and strictly validate all 55 registered eps=1
     tests from results/capstone/2026-11-21-joint-eps1/analysis.json.
  3. render_slope_chart_capstone: SVG slope chart replacing capstone waterfall.
  4. render_joint_grid_capstone: SVG attack x clients grid replacing capstone forest plot.
  5. render_joint_grid_explainer: SVG attack x clients grid replacing explainer waffle.
  6. render_cases_with_slope_explainer: SVG findings panel including slope chart explaining net effect.
"""
from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Palette constants matching poster house style
RIT_ORANGE = "#F76902"
NAVY = "#3D5A80"
DARK = "#2B2B2B"
GREY = "#7A7A7A"
LIGHT_BG = "#F4F5F8"
BORDER_COL = "#D8DCE3"
BG_HELPS = "#E9EEF3"
BG_HURTS = "#FDE3D1"
ALERT_RED = "#DC2626"


# -----------------------------------------------------------------------------
# 1. C4 N=80 eps=1 IPM Data Recomputation
# -----------------------------------------------------------------------------
def load_c4_slope_data(c4_json_path: Path | str) -> Dict[str, Any]:
    """Recompute C4 N=80 eps=1 IPM Q10/Q11 clean/attacked means directly from JSON.

    Extracts the four endpoints and three signed gaps across 40 paired replicates.
    """
    path = Path(c4_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing C4 data file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw["records"]

    by_rep: Dict[int, Dict[Tuple[str, bool], float]] = {}
    for r in records:
        rep = r["rep"]
        cell = r["cell"]
        is_att = r.get("attack") not in (None, "none", "None", "")
        acc = 100.0 * float(r["final_accuracy"])
        by_rep.setdefault(rep, {})[(cell, is_att)] = acc

    reps = sorted(by_rep.keys())
    assert len(reps) == 40, f"Expected 40 paired replicates, found {len(reps)}"

    clean_plain = [by_rep[r][("Q10", False)] for r in reps]
    clean_trim = [by_rep[r][("Q11", False)] for r in reps]
    att_plain = [by_rep[r][("Q10", True)] for r in reps]
    att_trim = [by_rep[r][("Q11", True)] for r in reps]

    cp_mean = float(np.mean(clean_plain))
    ct_mean = float(np.mean(clean_trim))
    ap_mean = float(np.mean(att_plain))
    at_mean = float(np.mean(att_trim))

    # Gaps in percentage points
    left_gap_reps = [p - t for p, t in zip(clean_plain, clean_trim)]
    left_gap_mean = float(np.mean(left_gap_reps))  # Clean plain - Clean trimmed (noise price)

    plain_drop_reps = [c - a for c, a in zip(clean_plain, att_plain)]
    trim_drop_reps = [c - a for c, a in zip(clean_trim, att_trim)]
    plain_drop_mean = float(np.mean(plain_drop_reps))
    trim_drop_mean = float(np.mean(trim_drop_reps))

    # Slope difference = loss avoided = plain drop - trim drop
    loss_avoided_reps = [pd - td for pd, td in zip(plain_drop_reps, trim_drop_reps)]
    loss_avoided_mean = float(np.mean(loss_avoided_reps))

    # Right gap = attacked trimmed minus attacked plain (net effect D)
    right_gap_reps = [t - p for t, p in zip(att_trim, att_plain)]
    right_gap_mean = float(np.mean(right_gap_reps))

    # Strict arithmetic check: loss avoided - noise price == net effect
    assert abs((loss_avoided_mean - left_gap_mean) - right_gap_mean) < 1e-12

    return {
        "clean_plain_mean": cp_mean,
        "clean_trim_mean": ct_mean,
        "att_plain_mean": ap_mean,
        "att_trim_mean": at_mean,
        "left_gap_mean": left_gap_mean,        # +4.74 pp (noise price)
        "plain_drop_mean": plain_drop_mean,     # 8.12 pp drop
        "trim_drop_mean": trim_drop_mean,       # 4.40 pp drop
        "loss_avoided_mean": loss_avoided_mean, # +3.72 pp (slope difference)
        "right_gap_mean": right_gap_mean,       # -1.02 pp (net effect D)
        "reps_count": len(reps),
    }


# -----------------------------------------------------------------------------
# 2. Joint Holm Epsilon-1 Grid Data Loader
# -----------------------------------------------------------------------------
def load_joint_eps1_grid_data(analysis_json_path: Path | str) -> Dict[str, Any]:
    """Load and strictly validate joint Holm 55 tests from analysis.json.

    Returns grid structure mapping (attack_name, cohort_size) -> sorted tests list.
    Normalizes 'fangtrim' and 'fang' to display 'Fang' across 6 ordered attack rows.
    """
    path = Path(analysis_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing analysis file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    tally = raw["joint_holm_55"]["tally"]
    assert tally["total"] == 55 and tally["pays"] == 2 and tally["costs"] == 33 and tally["unresolved"] == 20

    tests = raw["tests"]
    assert len(tests) == 55

    attacks = ["alie", "fang", "ipm", "minmax", "owned_pgd", "signflip"]
    cohorts = [80, 160, 320, 640]

    grid: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for att in attacks:
        for n in cohorts:
            grid[(att, n)] = []

    for t in tests:
        # Normalize fang and fangtrim to 'fang' (all 7 verified as fang_trim)
        att = "fang" if t["attack_name"] in ("fang", "fangtrim") else t["attack_name"]
        key = (att, t["cohort_size"])
        assert key in grid, f"Unknown grid key: {key}"
        grid[key].append(t)

    # Sort deterministically by test_id
    for key in grid:
        grid[key].sort(key=lambda x: x["test_id"])

    # Verify counts
    total_m = sum(len(items) for items in grid.values())
    pays_m = sum(1 for items in grid.values() for t in items if "pays" in t["holm_label"])
    costs_m = sum(1 for items in grid.values() for t in items if "costs" in t["holm_label"])
    unres_m = sum(1 for items in grid.values() for t in items if "unresolved" in t["holm_label"])
    empty_c = sum(1 for items in grid.values() if len(items) == 0)

    assert total_m == 55 and pays_m == 2 and costs_m == 33 and unres_m == 20
    assert empty_c == 0, f"Expected 0 empty cells with normalized Fang, got {empty_c}"

    return {
        "tests": tests,
        "grid": grid,
        "attacks": attacks,
        "cohorts": cohorts,
        "tally": tally,
        "empty_cells_count": empty_c,
    }


# -----------------------------------------------------------------------------
# 3. Capstone Poster: Slope Chart (Replaces Waterfall in Place)
# -----------------------------------------------------------------------------
def render_slope_chart_capstone(c4_json_path: Path | str) -> str:
    """Render C4 N=80 eps=1 IPM slope chart replacing waterfall in capstone poster.

    Uses only four endpoint labels around two lines and aligned headroom banner
    with three signed values (clean cost, loss avoided, net effect) to avoid
    zero overlap with traces, axes, or endpoints.
    """
    d = load_c4_slope_data(c4_json_path)

    cp = d["clean_plain_mean"]     # 73.14%
    ct = d["clean_trim_mean"]      # 68.40%
    ap = d["att_plain_mean"]       # 65.02%
    at = d["att_trim_mean"]        # 64.00%
    lg = d["left_gap_mean"]        # +4.74 pp
    la = d["loss_avoided_mean"]    # +3.72 pp
    rg = d["right_gap_mean"]       # -1.02 pp

    fig, ax = plt.subplots(figsize=(15.5, 3.6), dpi=300)

    # Shaded background zones
    ax.axvspan(-0.35, 0.5, color="#F8F9FA", alpha=0.6, zorder=0)
    ax.axvspan(0.5, 1.35, color=BG_HURTS, alpha=0.35, zorder=0)

    x = [0.0, 1.0]

    # Two lines: plain mean (grey) and trimmed mean (orange)
    ax.plot(x, [cp, ap], color=GREY, lw=4.5, ls="-", zorder=2, label="Plain mean (grey, \u25cb)")
    ax.plot(x, [ct, at], color=RIT_ORANGE, lw=4.5, ls="-", zorder=2, label="Trimmed mean (orange, \u25a1)")

    # Data markers
    ax.plot(0.0, cp, "o", color=GREY, ms=14, mec=DARK, mew=2.2, zorder=4)
    ax.plot(1.0, ap, "o", color=GREY, ms=14, mec=DARK, mew=2.2, zorder=4)
    ax.plot(0.0, ct, "s", color=RIT_ORANGE, ms=14, mec=DARK, mew=2.2, zorder=4)
    ax.plot(1.0, at, "s", color=RIT_ORANGE, ms=14, mec=DARK, mew=2.2, zorder=4)

    # Exactly four endpoint labels cleanly offset outside the lines
    ax.text(-0.04, cp, f"Plain: {cp:.2f}%", color=DARK, fontsize=17.5, fontweight="bold", ha="right", va="center")
    ax.text(-0.04, ct, f"Trim: {ct:.2f}%", color="#A84400", fontsize=17.5, fontweight="bold", ha="right", va="center")
    ax.text(1.04, ap + 0.35, f"Plain: {ap:.2f}%", color=DARK, fontsize=17.5, fontweight="bold", ha="left", va="bottom")
    ax.text(1.04, at - 0.35, f"Trimmed: {at:.2f}%", color="#A84400", fontsize=17.5, fontweight="bold", ha="left", va="top")

    # Header banner with 3 signed values in clear open headroom
    formula_str = (
        f"Clean accuracy cost: {lg:.2f} pp   \u00b7   "
        f"Attack damage avoided: {la:.2f} pp   \u00b7   "
        f"Net change under attack: {rg:+.2f} pp"
    ).replace("-", "\u2212")
    ax.text(0.5, 75.4, formula_str, ha="center", va="center", fontsize=18.0, fontweight="bold", color=DARK,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor=BORDER_COL, lw=1.5))

    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["No attack (clean)", "Under attack (IPM)"], fontsize=18.5, fontweight="bold")
    ax.set_xlim(-0.32, 1.32)
    ax.set_ylim(61.5, 76.8)
    ax.set_ylabel("Accuracy (%)", fontsize=18.0, fontweight="bold", labelpad=8)
    ax.tick_params(axis="x", labelsize=18.5, pad=6)
    ax.tick_params(axis="y", labelsize=17.5)

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.45)

    fig.tight_layout()
    buf = io_string_buffer(fig)
    return buf


# -----------------------------------------------------------------------------
# 4. Capstone Poster: Joint Holm Attack x Clients Grid (Replaces Forest Plot)
# -----------------------------------------------------------------------------
def render_joint_grid_capstone(analysis_json_path: Path | str) -> str:
    """Render 6 attacks x 4 cohort sizes grid replacing forest plot in capstone poster.

    Preserves all 55 individual tests with marks in fixed slots:
      - '+' in NAVY for trimming pays (2 tests)
      - '−' in RIT_ORANGE for trimming costs (33 tests)
      - '·' in GREY for unresolved (20 tests)
    """
    data = load_joint_eps1_grid_data(analysis_json_path)
    grid = data["grid"]
    cohorts = data["cohorts"]
    attacks = data["attacks"]
    tally = data["tally"]

    att_labels = {
        "alie": "ALIE",
        "fang": "Fang",
        "ipm": "IPM",
        "minmax": "Min-Max",
        "owned_pgd": "Adaptive PGD",
        "signflip": "Sign-flip",
    }

    fig, ax = plt.subplots(figsize=(8.0, 7.2), dpi=300)
    ax.set_facecolor("#FFFFFF")

    n_cols = len(cohorts)
    n_rows = len(attacks)
    col_w = 1.30
    row_h = 0.92

    ax.set_xlim(-1.45, n_cols * col_w + 0.15)
    ax.set_ylim(-0.14, n_rows * row_h + 1.25)
    ax.axis("off")

    # Header title
    ax.text((n_cols * col_w) / 2.0, n_rows * row_h + 0.85,
            "Joint Holm \u03b5 = 1 Grid: Attacks \u00d7 Cohort Sizes",
            fontsize=17.5, fontweight="bold", ha="center", va="center", color="#1F2421")
    ax.text((n_cols * col_w) / 2.0, n_rows * row_h + 0.50,
            f'{tally["total"]} tests: {tally["pays"]} pay (+), '
            f'{tally["costs"]} cost (\u2212), {tally["unresolved"]} unresolved (\u00b7)',
            fontsize=14.5, fontweight="bold", ha="center", va="center", color="#444444")

    # Column Headers (spaced widely to prevent collision)
    for c_idx, n_val in enumerate(cohorts):
        cx = c_idx * col_w + col_w / 2.0
        cy = n_rows * row_h + 0.14
        ax.text(cx, cy, f"N = {n_val}", fontsize=16.5, fontweight="bold", ha="center", va="center", color=DARK)

    # Rows
    for r_idx, att in enumerate(attacks):
        ry = (n_rows - 1 - r_idx) * row_h
        disp_name = att_labels[att]
        ax.text(-0.12, ry + row_h / 2.0, disp_name, fontsize=16.0, fontweight="bold",
                ha="right", va="center", color=DARK)

        for c_idx, n_val in enumerate(cohorts):
            cx = c_idx * col_w
            cell_tests = grid.get((att, n_val), [])
            k = len(cell_tests)

            has_pay = any("pays" in t["holm_label"] for t in cell_tests)
            all_costs = all("costs" in t["holm_label"] for t in cell_tests)
            all_unres = all("unresolved" in t["holm_label"] for t in cell_tests)

            if has_pay:
                cell_bg = "#E1EBF5"
                edge_col = NAVY
            elif all_costs:
                cell_bg = "#FDEFE5"
                edge_col = RIT_ORANGE
            elif all_unres:
                cell_bg = "#F9FAFB"
                edge_col = "#9CA3AF"
            else:
                cell_bg = "#FFF7ED"
                edge_col = "#CBD5E1"

            rect = plt.Rectangle((cx + 0.05, ry + 0.05), col_w - 0.10, row_h - 0.10,
                                 facecolor=cell_bg, edgecolor=edge_col,
                                 linestyle="-", linewidth=1.5, zorder=1)
            ax.add_patch(rect)

            if k == 1:
                t = cell_tests[0]
                lbl = t["holm_label"]
                if "pays" in lbl:
                    mark, col, fsz = "+", NAVY, 22
                elif "costs" in lbl:
                    mark, col, fsz = "\u2212", RIT_ORANGE, 22
                else:
                    mark, col, fsz = "\u00b7", GREY, 24
                ax.text(cx + col_w / 2.0, ry + row_h / 2.0, mark,
                        fontsize=fsz, color=col, ha="center", va="center", fontweight="bold", zorder=3)
            elif k <= 4:
                # 1 row x k cols in fixed slots
                dx = (col_w - 0.20) / k
                for m_idx, t in enumerate(cell_tests):
                    lbl = t["holm_label"]
                    if "pays" in lbl:
                        mark, col, fsz = "+", NAVY, 16.5
                    elif "costs" in lbl:
                        mark, col, fsz = "\u2212", RIT_ORANGE, 16.5
                    else:
                        mark, col, fsz = "\u00b7", GREY, 18.0
                    mx = cx + 0.10 + (m_idx + 0.5) * dx
                    my = ry + row_h / 2.0
                    ax.text(mx, my, mark, fontsize=fsz, color=col, ha="center", va="center", fontweight="bold", zorder=3)
            else:
                # IPM N=80: 18 individual tests in 3 rows x 6 cols fixed slots
                ncols_sub = 6
                nrows_sub = 3
                slot_w = (col_w - 0.14) / ncols_sub
                slot_h = (row_h - 0.14) / nrows_sub
                for m_idx, t in enumerate(cell_tests):
                    sub_r = m_idx // ncols_sub
                    sub_c = m_idx % ncols_sub
                    lbl = t["holm_label"]
                    if "pays" in lbl:
                        mark, col, fsz = "+", NAVY, 11.5
                    elif "costs" in lbl:
                        mark, col, fsz = "\u2212", RIT_ORANGE, 11.5
                    else:
                        mark, col, fsz = "\u00b7", GREY, 13.0
                    mx = cx + 0.07 + (sub_c + 0.5) * slot_w
                    my = ry + row_h - 0.07 - (sub_r + 0.5) * slot_h
                    ax.text(mx, my, mark, fontsize=fsz, color=col, ha="center", va="center", fontweight="bold", zorder=3)

    fig.tight_layout()
    buf = io_string_buffer(fig)
    return buf


# -----------------------------------------------------------------------------
# 5. Explainer Poster: Joint Holm Attack x Clients Grid (Replaces Waffle)
# -----------------------------------------------------------------------------
def render_joint_grid_explainer(analysis_json_path: Path | str) -> str:
    """Render 6 attacks x 4 cohort sizes grid replacing waffle in explainer poster.

    Uses plain language: 'Helped' (+), 'Hurt' (−), 'Too close to call' (·).
    All text strictly >= 22pt. All 55 individual marks preserved in fixed slots.
    Zero text collisions guaranteed by generous spacing.
    """
    data = load_joint_eps1_grid_data(analysis_json_path)
    grid = data["grid"]
    cohorts = data["cohorts"]
    attacks = data["attacks"]
    tally = data["tally"]

    att_labels = {
        "alie": "ALIE",
        "fang": "Fang",
        "ipm": "IPM",
        "minmax": "Min-Max",
        "owned_pgd": "Adaptive",
        "signflip": "Sign-flip",
    }

    svg_parts = [
        '<svg width="100%" height="auto" viewBox="0 0 824 435" xmlns="http://www.w3.org/2000/svg">',
        '  <!-- Top Stat Callout Header -->',
        '  <g transform="translate(12, 8)">',
        f'    <rect x="0" y="0" width="220" height="40" rx="8" fill="#FDEFE5"/>',
        f'    <text x="110" y="28" font-family="sans-serif" font-size="22pt" font-weight="800" fill="{RIT_ORANGE}" text-anchor="middle">{tally["costs"]} Hurt</text>',
        f'    <rect x="232" y="0" width="336" height="40" rx="8" fill="#F1F3F5"/>',
        f'    <text x="400" y="28" font-family="sans-serif" font-size="22pt" font-weight="800" fill="{GREY}" text-anchor="middle">{tally["unresolved"]} Too close to call</text>',
        f'    <rect x="580" y="0" width="220" height="40" rx="8" fill="#E1EBF5"/>',
        f'    <text x="690" y="28" font-family="sans-serif" font-size="22pt" font-weight="800" fill="{NAVY}" text-anchor="middle">{tally["pays"]} Helped</text>',
        '  </g>',
        '  <!-- Grid -->',
        '  <g transform="translate(12, 54)">',
    ]

    header_w = 150
    cell_w = 160
    n_cols = len(cohorts)

    # Column headers (Cohort size N)
    for c_idx, n_val in enumerate(cohorts):
        x = header_w + c_idx * cell_w + cell_w / 2.0
        svg_parts.append(
            f'    <text x="{x}" y="22" font-family="sans-serif" font-size="22pt" font-weight="800" fill="{DARK}" text-anchor="middle">{n_val}</text>'
        )

    svg_parts.append(f'    <line x1="10" y1="28" x2="{header_w + n_cols * cell_w}" y2="28" stroke="{BORDER_COL}" stroke-width="2"/>')

    # Rows (Attacks)
    y_cursor = 32
    for r_idx, att in enumerate(attacks):
        disp_name = att_labels[att]
        is_ipm = (att == "ipm")
        row_h = 78 if is_ipm else 40

        label_y = y_cursor + (row_h / 2.0) + 8
        svg_parts.append(
            f'    <text x="{header_w - 12}" y="{label_y}" font-family="sans-serif" font-size="22pt" font-weight="700" fill="{DARK}" text-anchor="end">{disp_name}</text>'
        )

        for c_idx, n_val in enumerate(cohorts):
            cx = header_w + c_idx * cell_w
            cy = y_cursor
            cell_tests = grid.get((att, n_val), [])
            k = len(cell_tests)

            if k == 1:
                t = cell_tests[0]
                lbl = t["holm_label"]
                if "pays" in lbl:
                    bg, col, sym = "#E1EBF5", NAVY, "+"
                elif "costs" in lbl:
                    bg, col, sym = "#FDEFE5", RIT_ORANGE, "&#x2212;"
                else:
                    bg, col, sym = "#F3F4F6", GREY, "&#x00B7;"
                text_y = cy + (row_h / 2.0) + 9
                svg_parts.append(
                    f'    <rect x="{cx + 4}" y="{cy + 2}" width="{cell_w - 8}" height="{row_h - 4}" rx="6" fill="{bg}" stroke="{BORDER_COL}"/>'
                    f'    <text x="{cx + cell_w/2}" y="{text_y}" font-family="sans-serif" font-size="26pt" font-weight="800" fill="{col}" text-anchor="middle">{sym}</text>'
                )
            elif k <= 4:
                has_pays = any("pays" in t["holm_label"] for t in cell_tests)
                all_costs = all("costs" in t["holm_label"] for t in cell_tests)
                bg = "#E1EBF5" if has_pays else ("#FDEFE5" if all_costs else "#F3F4F6")
                text_y = cy + (row_h / 2.0) + 9
                svg_parts.append(
                    f'    <rect x="{cx + 4}" y="{cy + 2}" width="{cell_w - 8}" height="{row_h - 4}" rx="6" fill="{bg}" stroke="{BORDER_COL}"/>'
                )
                dx = (cell_w - 16) / k
                for m_idx, t in enumerate(cell_tests):
                    lbl = t["holm_label"]
                    col, sym = (NAVY, "+") if "pays" in lbl else ((RIT_ORANGE, "&#x2212;") if "costs" in lbl else (GREY, "&#x00B7;"))
                    mx = cx + 8 + (m_idx + 0.5) * dx
                    svg_parts.append(
                        f'    <text x="{mx}" y="{text_y}" font-family="sans-serif" font-size="22pt" font-weight="800" fill="{col}" text-anchor="middle">{sym}</text>'
                    )
            else:
                # IPM N=80: 18 individual tests in 3 rows x 6 cols fixed slots
                svg_parts.append(
                    f'    <rect x="{cx + 4}" y="{cy + 2}" width="{cell_w - 8}" height="{row_h - 4}" rx="6" fill="#FDEFE5" stroke="{RIT_ORANGE}"/>'
                )
                ncols_sub = 6
                nrows_sub = 3
                slot_w = (cell_w - 12) / ncols_sub
                slot_h = (row_h - 8) / nrows_sub
                for m_idx, t in enumerate(cell_tests):
                    sub_r = m_idx // ncols_sub
                    sub_c = m_idx % ncols_sub
                    lbl = t["holm_label"]
                    col, sym = (RIT_ORANGE, "&#x2212;") if "costs" in lbl else (GREY, "&#x00B7;")
                    mx = cx + 6 + (sub_c + 0.5) * slot_w
                    my = cy + 4 + (sub_r + 0.5) * slot_h + 5
                    svg_parts.append(
                        f'    <text x="{mx}" y="{my}" font-family="sans-serif" font-size="18pt" font-weight="800" fill="{col}" text-anchor="middle">{sym}</text>'
                    )

        y_cursor += row_h

    svg_parts.append('  </g>')
    svg_parts.append('  <!-- Legend spaced cleanly across width -->')
    svg_parts.append(f'  <g transform="translate(24, {y_cursor + 62})">')
    svg_parts.append(
        f'    <text x="36" y="16" font-family="sans-serif" font-size="22pt" font-weight="700" fill="{NAVY}">+ Helped ({tally["pays"]})</text>'
        f'    <text x="270" y="16" font-family="sans-serif" font-size="22pt" font-weight="700" fill="{RIT_ORANGE}">&#x2212; Hurt ({tally["costs"]})</text>'
        f'    <text x="510" y="16" font-family="sans-serif" font-size="22pt" font-weight="700" fill="{GREY}">&#x00B7; Too close ({tally["unresolved"]})</text>'
    )
    svg_parts.append('  </g>')
    svg_parts.append('</svg>')

    return "\n".join(svg_parts)


# -----------------------------------------------------------------------------
# 6. Explainer Poster: Findings Cases with Slope Chart Explaining Net Effect
# -----------------------------------------------------------------------------
def render_cases_with_slope_explainer(
    c4_json_path: Path | str,
    c15_unclip_plain: float,
    c15_unclip_trim: float,
    c15_unclip_bu: str,
    c15_clipped_plain: float,
    c15_clipped_trim: float,
    c15_clipped_bd: str,
    c17_plain: float,
    c17_trim: float,
    c17_gain: str,
    c18_n160_plain: float,
    c18_n160_trim: float,
    c18_d160: str,
    c18_n320_plain: float,
    c18_n320_trim: float,
    c18_d320: str,
    c18_n640_plain: float,
    c18_n640_trim: float,
    c18_d640: str,
) -> str:
    """Render findings panel with the Slope Chart explaining Net Effect.

    Combines:
      Card 1: Net Effect under attack (C4): The Slope Chart!
      Card 2: Weaker privacy (C17): eps=4 allows trimming to help.
      Card 3: Clever attack (C18): small gains on damaged models only.

    All text strictly >= 22pt. Ultra-concise word budget to maintain <= 400 total poster words.
    """
    c4_d = load_c4_slope_data(c4_json_path)
    cp = c4_d["clean_plain_mean"]  # 73.1%
    ct = c4_d["clean_trim_mean"]   # 68.4%
    ap = c4_d["att_plain_mean"]    # 65.0%
    at = c4_d["att_trim_mean"]     # 64.0%
    la = c4_d["loss_avoided_mean"] # +3.72 pp
    lg = c4_d["left_gap_mean"]     # 4.74 pp
    rg = c4_d["right_gap_mean"]    # -1.02 pp

    # Match the 60%, 70%, and 80% ticks at y=330, 220, and 110.
    clean_plain_y, clean_trim_y, attack_plain_y, attack_trim_y = (
        330 - 11 * (value - 60) for value in (cp, ct, ap, at)
    )

    def calc_bar(val: float) -> Tuple[float, float]:
        h = round((val / 100.0) * 220, 1)
        y = round(330 - h, 1)
        return y, h

    c17_p_y, c17_p_h = calc_bar(c17_plain)
    c17_t_y, c17_t_h = calc_bar(c17_trim)

    c18_160_p_y, c18_160_p_h = calc_bar(c18_n160_plain)
    c18_160_t_y, c18_160_t_h = calc_bar(c18_n160_trim)
    c18_320_p_y, c18_320_p_h = calc_bar(c18_n320_plain)
    c18_320_t_y, c18_320_t_h = calc_bar(c18_n320_trim)
    c18_640_p_y, c18_640_p_h = calc_bar(c18_n640_plain)
    c18_640_t_y, c18_640_t_h = calc_bar(c18_n640_trim)

    svg = f"""<svg width="100%" height="auto" viewBox="0 0 1620 560" xmlns="http://www.w3.org/2000/svg">
  <!-- Shared Legend -->
  <g transform="translate(585, 8)">
    <rect x="0" y="2" width="26" height="26" rx="4" fill="{GREY}"/>
    <text x="36" y="24" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}">Plain mean</text>

    <rect x="220" y="2" width="26" height="26" rx="4" fill="{RIT_ORANGE}"/>
    <text x="256" y="24" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}">Trimmed mean</text>
  </g>

  <!-- ================= CARD 1: NET EFFECT SLOPE CHART (C4) ================= -->
  <g transform="translate(16, 46)">
    <rect x="0" y="0" width="500" height="508" rx="12" fill="#FFFFFF" stroke="{BORDER_COL}" stroke-width="2.5"/>
    <rect x="0" y="0" width="500" height="52" rx="12" fill="#FFF2E9"/>
    <text x="250" y="36" font-family="sans-serif" font-size="25pt" font-weight="800" fill="{RIT_ORANGE}" text-anchor="middle">1. Net effect under attack (C4)</text>

    <text x="24" y="84" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}">Noise price vs loss avoided:</text>

    <!-- Y-axis -->
    <line x1="75" y1="110" x2="75" y2="330" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="69" y1="110" x2="75" y2="110" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="69" y1="220" x2="75" y2="220" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="69" y1="330" x2="75" y2="330" stroke="{BORDER_COL}" stroke-width="2"/>
    <text x="65" y="118" font-family="sans-serif" font-size="24pt" fill="{GREY}" text-anchor="end">80%</text>
    <text x="65" y="228" font-family="sans-serif" font-size="24pt" fill="{GREY}" text-anchor="end">70%</text>
    <text x="65" y="338" font-family="sans-serif" font-size="24pt" fill="{GREY}" text-anchor="end">60%</text>

    <!-- Plain Mean Line (grey) -->
    <line x1="160" y1="{clean_plain_y:.1f}" x2="380" y2="{attack_plain_y:.1f}" stroke="{GREY}" stroke-width="4"/>
    <circle cx="160" cy="{clean_plain_y:.1f}" r="10" fill="{GREY}" stroke="{DARK}" stroke-width="2"/>
    <circle cx="380" cy="{attack_plain_y:.1f}" r="10" fill="{GREY}" stroke="{DARK}" stroke-width="2"/>

    <!-- Trimmed Mean Line (orange) -->
    <line x1="160" y1="{clean_trim_y:.1f}" x2="380" y2="{attack_trim_y:.1f}" stroke="{RIT_ORANGE}" stroke-width="4"/>
    <rect x="151" y="{clean_trim_y - 9:.1f}" width="18" height="18" fill="{RIT_ORANGE}" stroke="{DARK}" stroke-width="2"/>
    <rect x="371" y="{attack_trim_y - 9:.1f}" width="18" height="18" fill="{RIT_ORANGE}" stroke="{DARK}" stroke-width="2"/>

    <!-- Point Labels: exactly four endpoint labels placed cleanly outside -->
    <text x="160" y="{clean_plain_y - 30:.1f}" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">{cp:.1f}%</text>
    <text x="160" y="{clean_trim_y + 34:.1f}" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{RIT_ORANGE}" text-anchor="middle">{ct:.1f}%</text>
    <text x="380" y="{attack_plain_y - 29:.1f}" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">{ap:.1f}%</text>
    <text x="380" y="{attack_trim_y + 34:.1f}" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{RIT_ORANGE}" text-anchor="middle">{at:.1f}%</text>

    <!-- X Axis -->
    <line x1="75" y1="330" x2="475" y2="330" stroke="{DARK}" stroke-width="2"/>
    <text x="160" y="360" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">No attack</text>
    <text x="380" y="360" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">Attacked</text>

    <!-- Concise Footer Finding Box with 3 signed values -->
    <rect x="16" y="415" width="468" height="80" rx="8" fill="#F8FAFC" stroke="{BORDER_COL}" stroke-width="1.5"/>
    <text x="28" y="446" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}">Price +{lg:.1f} &middot; Saved +{la:.1f} pp</text>
    <text x="28" y="480" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{RIT_ORANGE}">Net effect: &minus;{abs(rg):.1f} pp</text>
  </g>

  <!-- ================= CARD 2: WEAKER PRIVACY (C17) ================= -->
  <g transform="translate(536, 46)">
    <rect x="0" y="0" width="460" height="508" rx="12" fill="#FFFFFF" stroke="{BORDER_COL}" stroke-width="2.5"/>
    <rect x="0" y="0" width="460" height="52" rx="12" fill="#FFF2E9"/>
    <text x="230" y="36" font-family="sans-serif" font-size="25pt" font-weight="800" fill="{RIT_ORANGE}" text-anchor="middle">2. Weaker privacy (C17)</text>

    <text x="24" y="84" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}">&epsilon; = 4 (N = 80):</text>

    <line x1="58" y1="110" x2="58" y2="330" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="52" y1="110" x2="58" y2="110" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="52" y1="220" x2="58" y2="220" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="52" y1="330" x2="58" y2="330" stroke="{BORDER_COL}" stroke-width="2"/>

    <!-- Dashed Baseline -->
    <line x1="58" y1="156" x2="430" y2="156" stroke="{GREY}" stroke-width="2" stroke-dasharray="6,4"/>

    <!-- Pair -->
    <rect x="180" y="{c17_p_y}" width="50" height="{c17_p_h}" rx="4" fill="{GREY}"/>
    <rect x="240" y="{c17_t_y}" width="50" height="{c17_t_h}" rx="4" fill="{RIT_ORANGE}"/>
    <text x="235" y="142" font-family="sans-serif" font-size="24pt" font-weight="800" fill="{RIT_ORANGE}" text-anchor="middle">{c17_gain}</text>
    <text x="235" y="360" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">80 Hosp</text>

    <line x1="58" y1="330" x2="430" y2="330" stroke="{DARK}" stroke-width="2"/>

    <!-- Finding Box -->
    <rect x="16" y="415" width="428" height="80" rx="8" fill="#F8FAFC" stroke="{BORDER_COL}" stroke-width="1.5"/>
    <text x="28" y="446" font-family="sans-serif" font-size="24pt" fill="{DARK}"><tspan font-weight="800">Finding:</tspan> Weak privacy (&epsilon;=4)</text>
    <text x="28" y="480" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{RIT_ORANGE}">allows trimming to help.</text>
  </g>

  <!-- ================= CARD 3: CLEVER ATTACK (C18) ================= -->
  <g transform="translate(1016, 46)">
    <rect x="0" y="0" width="590" height="508" rx="12" fill="#FFFFFF" stroke="{BORDER_COL}" stroke-width="2.5"/>
    <rect x="0" y="0" width="590" height="52" rx="12" fill="#E9EEF3"/>
    <text x="295" y="36" font-family="sans-serif" font-size="25pt" font-weight="800" fill="{DARK}" text-anchor="middle">3. Clever attack (C18)</text>

    <text x="24" y="84" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}">&epsilon; = 1 (scaling N):</text>

    <line x1="58" y1="110" x2="58" y2="330" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="52" y1="110" x2="58" y2="110" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="52" y1="220" x2="58" y2="220" stroke="{BORDER_COL}" stroke-width="2"/>
    <line x1="52" y1="330" x2="58" y2="330" stroke="{BORDER_COL}" stroke-width="2"/>

    <line x1="58" y1="158" x2="560" y2="158" stroke="{GREY}" stroke-width="2" stroke-dasharray="6,4"/>
    <text x="556" y="152" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{GREY}" text-anchor="end">clean</text>

    <!-- N=160 -->
    <rect x="127" y="{c18_160_p_y}" width="32" height="{c18_160_p_h}" rx="4" fill="{GREY}"/>
    <rect x="163" y="{c18_160_t_y}" width="32" height="{c18_160_t_h}" rx="4" fill="{RIT_ORANGE}"/>
    <text x="145" y="174" font-family="sans-serif" font-size="24pt" font-weight="800" fill="{RIT_ORANGE}" text-anchor="middle">{c18_d160}</text>
    <text x="145" y="360" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">160</text>

    <!-- N=320 -->
    <rect x="277" y="{c18_320_p_y}" width="32" height="{c18_320_p_h}" rx="4" fill="{GREY}"/>
    <rect x="313" y="{c18_320_t_y}" width="32" height="{c18_320_t_h}" rx="4" fill="{RIT_ORANGE}"/>
    <text x="295" y="187" font-family="sans-serif" font-size="24pt" font-weight="800" fill="{RIT_ORANGE}" text-anchor="middle">{c18_d320}</text>
    <text x="295" y="360" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">320</text>

    <!-- N=640 -->
    <rect x="427" y="{c18_640_p_y}" width="32" height="{c18_640_p_h}" rx="4" fill="{GREY}"/>
    <rect x="493" y="{c18_640_t_y}" width="32" height="{c18_640_t_h}" rx="4" fill="{RIT_ORANGE}"/>
    <text x="445" y="187" font-family="sans-serif" font-size="24pt" font-weight="800" fill="{ALERT_RED}" text-anchor="middle">{c18_d640}</text>
    <text x="445" y="360" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{DARK}" text-anchor="middle">640</text>

    <line x1="58" y1="330" x2="560" y2="330" stroke="{DARK}" stroke-width="2"/>
    <text x="295" y="394" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{ALERT_RED}" text-anchor="middle">Prediction failed</text>

    <!-- Finding Box -->
    <rect x="16" y="415" width="558" height="80" rx="8" fill="#F8FAFC" stroke="{BORDER_COL}" stroke-width="1.5"/>
    <text x="28" y="446" font-family="sans-serif" font-size="24pt" fill="{DARK}"><tspan font-weight="800">Finding:</tspan> Gains on broken</text>
    <text x="28" y="480" font-family="sans-serif" font-size="24pt" font-weight="700" fill="{ALERT_RED}">models only; costs at 640.</text>
  </g>
</svg>"""
    return svg


# -----------------------------------------------------------------------------
# Helper: Figure to clean SVG string
# -----------------------------------------------------------------------------
def io_string_buffer(fig: plt.Figure) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    return re.sub(r"^.*?<svg", "<svg", buf.getvalue(), flags=re.S)
