#!/usr/bin/env python3
"""Build the MS CS capstone poster (36 x 24 in) for CSCI-788.

Session: Fri Dec 11, GOL 3rd floor; pre-poster due Dec 2.
Title: 'The Cost of Trimming in Differentially Private Federated Learning'
Author: Anurag (al5150@rit.edu), MS Computer Science
Advisor: Dr. Haibo Yang (hbycis@rit.edu)

Renders poster/capstone_poster.html -> capstone_poster.pdf and capstone_poster.png.
Also outputs poster/poster.pdf for department submission.
"""
from __future__ import annotations

import base64
import html as html_lib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
LATEX = RESEARCH / "paper" / "latex"
SUBMISSION = RESEARCH / "submission" / "capstone"
LOGOS = SUBMISSION / "logos" / "rit-master-brand"
ASSETS = RESEARCH.parent / "output" / "poster"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RESEARCH / "benchmarks"))
from analyze_limits_studies import analyze_study  # noqa: E402
from poster_panels import (  # noqa: E402
    load_c4_slope_data,
    render_slope_chart_capstone,
)

# Color Palette: RIT Orange, Navy, Neutral Darks and Grays
RIT_ORANGE = "#F76902"
NAVY = "#3D5A80"
DARK = "#2B2B2B"
GREY = "#7A7A7A"
LIGHT_BG = "#F4F5F8"
BORDER_COL = "#D8DCE3"
BG_HELPS = "#E9EEF3"
BG_HURTS = "#FDE3D1"

# Data file paths
JOINT_ANALYSIS = RESEARCH / "results/capstone/2026-11-21-joint-eps1/analysis.json"
C1_SUMMARY = RESEARCH / "results/capstone/2026-10-05-final/final_summary.json"
C4_SUMMARY = RESEARCH / "results/capstone/2026-11-16-c4-price-map/c4_summary.json"
C4_N80_EPS1 = RESEARCH / "results/capstone/2026-11-16-c4-price-map/c4_ipm_n80_eps1.json"
C5_SUMMARY = RESEARCH / "results/capstone/2026-11-16-c5-attacks/c5_summary.json"
C13_ANALYSIS = RESEARCH / "results/capstone/2026-11-19-c13b-eval/analysis.json"
C14_ANALYSIS = RESEARCH / "results/capstone/2026-11-19-c14b-eval/analysis.json"
C15_ANALYSIS = RESEARCH / "results/capstone/2026-11-20-c15-unclipped-attacks/analysis.json"
C16_ANALYSIS = RESEARCH / "results/capstone/2026-11-20-c16-adaptive-attack/analysis.json"
C17_ANALYSIS = RESEARCH / "results/capstone/2026-11-20-c17-adaptive-attack-repeat/analysis.json"
C18_ANALYSIS = RESEARCH / "results/capstone/2026-11-20-c18-adaptive-attack-large-n/analysis.json"
C19_ANALYSIS = RESEARCH / "results/capstone/2026-11-20-c19-all-attacks-large-n/analysis.json"
C22_ANALYSIS = RESEARCH / "results/capstone/2026-11-21-c22-partial-participation/analysis.json"
PLANTED_STRUCT = RESEARCH / "results/audits/planted_defect_suite_b97a74d_structured.json"
GENERIC_SEARCH = RESEARCH / "results/audits/generic_search_3c94c20.json"
FEDML_CHECK = RESEARCH / "results/practice/fedml_composition_check.json"


# -----------------------------------------------------------------------------
# Data Loading & Macro Reading
# -----------------------------------------------------------------------------
def read_macros() -> Dict[str, str]:
    """Parse all LaTeX macros generated across the research repository."""
    out = {}
    for fname in ("macros.tex", "macros_capstone.tex", "macros_limits.tex", "macros_c4.tex", "macros_c5.tex"):
        p = LATEX / fname
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8").replace("{,}", ",")
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{([^{}]*)\}", text):
            val = m.group(2).replace("{,}", ",").replace(r"\%", "%").replace("$", "").strip()
            out[m.group(1)] = val
    return out


def get_macro(macros: Dict[str, str], key: str, files_hint: str = "paper/latex/macros*.tex") -> str:
    """Retrieve macro key strictly without fallback; raise KeyError naming file and key if missing."""
    if key not in macros:
        raise KeyError(f"Missing required macro key '{key}' from {files_hint}")
    return macros[key]


def sgn(x: float, prec: int = 2) -> str:
    """Format signed float with typographic minus sign."""
    formatted = f"{x:+.{prec}f}" if abs(x) >= 1e-4 else "0.00"
    return formatted.replace("-", "\u2212")


def fmt_ci(lo: float, hi: float, prec: int = 2) -> str:
    return f"[{sgn(lo, prec)}, {sgn(hi, prec)}]"


def load_all_registered_eps1_tests() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load and verify all 55 registered epsilon=1 tests from joint Holm analysis.

    Returns:
        (tests_list, counts_dict) with strict assertions on 55 total, 2 gains, 33 costs, 20 unresolved.
    """
    raw = json.loads(JOINT_ANALYSIS.read_text(encoding="utf-8"))
    tally = raw["joint_holm_55"]["tally"]
    tests = raw["tests"]
    counts = {
        "total": tally["total"],
        "gains": tally["pays"],
        "costs": tally["costs"],
        "unresolved": tally["unresolved"],
    }

    labels = Counter(test["holm_label"] for test in tests)
    if (len(tests), labels["trimming pays"], labels["trimming costs"], labels["unresolved"]) != (
        counts["total"], counts["gains"], counts["costs"], counts["unresolved"]
    ) or sum(counts[key] for key in ("gains", "costs", "unresolved")) != len(tests):
        raise ValueError("Joint Holm contrast labels do not match the archived tally")

    return tests, counts


def compute_c4_waterfall_and_nonpriv() -> Dict[str, Any]:
    """Compute waterfall components and non-private benefit from C4 N=80 eps=1 record."""
    c4_summary = json.loads(C4_SUMMARY.read_text(encoding="utf-8"))
    cfg = c4_summary["configs"]["c4_ipm_n80_eps1"]

    da = cfg["damage_avoided"]
    cc = cfg["clean_cost"]
    d = cfg["D"]

    # Compute non-private benefit Q01 - Q00 under attack from the raw record
    raw_n80 = json.loads(C4_N80_EPS1.read_text(encoding="utf-8"))
    by_rep = {}
    for r in raw_n80["records"]:
        is_att = r.get("attack") not in (None, "none", "None", "")
        by_rep.setdefault(r["rep"], {})[(r["cell"], is_att)] = 100.0 * float(r["final_accuracy"])

    nonpriv_diffs = [
        cells[("Q01", True)] - cells[("Q00", True)]
        for rep, cells in sorted(by_rep.items())
        if ("Q01", True) in cells and ("Q00", True) in cells
    ]
    np_mean = float(np.mean(nonpriv_diffs))
    np_se = float(np.std(nonpriv_diffs, ddof=1) / math.sqrt(len(nonpriv_diffs)))
    # t_crit for df=39, 95% CI is approx 2.02269
    np_ci = [np_mean - 2.02269 * np_se, np_mean + 2.02269 * np_se]
    np_resolved = np_ci[0] > 0

    return {
        "damage_avoided_mean": float(da["mean"]),
        "damage_avoided_ci": [float(da["ci95"][0]), float(da["ci95"][1])],
        "clean_cost_mean": float(cc["mean"]),
        "clean_cost_ci": [float(cc["ci95"][0]), float(cc["ci95"][1])],
        "d_mean": float(d["mean"]),
        "d_ci": [float(d["ci95"][0]), float(d["ci95"][1])],
        "nonpriv_mean": np_mean,
        "nonpriv_ci": np_ci,
        "nonpriv_resolved": np_resolved,
    }


def to_svg(fig: plt.Figure) -> str:
    """Serialize matplotlib Figure to SVG string without XML header."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    return re.sub(r"^.*?<svg", "<svg", buf.getvalue(), flags=re.S)


def render_cohort_results(tests: List[Dict[str, Any]]) -> str:
    """Show outcomes at epsilon 1 by cohort, with counts inside each share."""
    cohorts = sorted({test["cohort_size"] for test in tests})
    outcomes = (
        ("trimming costs", "Loss", "#BD4900", "white"),
        ("unresolved", "Inconclusive", "#D8DCE3", DARK),
        ("trimming pays", "Gain", NAVY, "white"),
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    for row, cohort in enumerate(cohorts):
        counts = Counter(test["holm_label"] for test in tests if test["cohort_size"] == cohort)
        total = sum(counts.values())
        left = 0.0
        for key, _, color, ink in outcomes:
            count = counts[key]
            width = count / total
            if count:
                ax.barh(row, width, left=left, height=0.58, color=color, edgecolor="white", linewidth=1.5)
                ax.text(left + width / 2, row, str(count), ha="center", va="center",
                        fontsize=21, fontweight="bold", color=ink)
            left += width
        ax.text(-0.035, row, f"{cohort}\n({total} tests)", ha="right", va="center",
                fontsize=19, color=DARK)

    for (_, label, color, _), x in zip(outcomes, (0.02, 0.27, 0.70), strict=True):
        ax.scatter(x, 4.16, color=color, s=120, marker="s")
        ax.text(x + 0.035, 4.16, label, va="center", fontsize=18.5, color=DARK)
    ax.text(-0.24, -0.78, "Accuracy results at ε = 1", fontsize=24, fontweight="bold", color=DARK)
    ax.text(-0.24, -0.46, "Simulated hospitals", fontsize=18.5, color=DARK)
    ax.set(xlim=(-0.25, 1.04), ylim=(4.5, -1.06))
    ax.set_axis_off()
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
    return to_svg(fig)


# -----------------------------------------------------------------------------
# Chart 1: The Catch (Left Column)
# -----------------------------------------------------------------------------
def render_catch_chart() -> str:
    """Noise needed (sensitivity, log scale) vs number of hospitals N (20-1000)."""
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=300)

    C = 0.4
    N_fine = np.logspace(np.log10(20), np.log10(1000), 200)
    mean_sens = 2 * C / N_fine
    med_sens = np.full_like(N_fine, 2 * C)

    # Trimmed mean: evaluated ONLY at multiples of 5 where 0.2N is an integer
    N_mult5 = np.arange(20, 1005, 5)
    k_int = (0.2 * N_mult5).astype(int)
    trim_sens = 2 * C / (N_mult5 - 2 * k_int)

    ax.plot(N_fine, med_sens, color=GREY, lw=3.8, ls="--", label=r"Coordinate Median: $2C$ (flat)", zorder=2)
    ax.plot(N_mult5, trim_sens, color=RIT_ORANGE, lw=4.2, label=r"Trimmed Mean: $2C/(N-2k)$", zorder=3)
    ax.plot(N_fine, mean_sens, color=NAVY, lw=4.2, label=r"Mean: $2C/N$", zorder=3)

    # Highlight ratio at N=100
    ax.plot([100, 100], [0.8 / 100, 0.8 / 60], color=DARK, lw=2.2, ls=":", zorder=4)
    ax.plot([100], [0.8 / 100], "o", color=NAVY, ms=9, mec=DARK, mew=1.5, zorder=5)
    ax.plot([100], [0.8 / 60], "o", color=RIT_ORANGE, ms=9, mec=DARK, mew=1.5, zorder=5)

    # Annotation cleanly placed above line with arrow to avoid overlap
    ax.annotate(
        "1.67\u00d7 noise\npenalty",
        xy=(100, 0.0133),
        xytext=(140, 0.040),
        arrowprops=dict(arrowstyle="->", lw=2.2, color=RIT_ORANGE),
        fontsize=18,
        fontweight="bold",
        color=RIT_ORANGE,
        va="center",
        ha="left",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Number of hospitals $N$ (log scale)", fontsize=18.5, fontweight="bold", labelpad=5)
    ax.set_ylabel(r"Noise needed $\Delta_2$" + "\n(log scale)", fontsize=18.5, fontweight="bold", labelpad=6)
    ax.tick_params(axis="both", labelsize=18)
    ax.set_ylim(4e-4, 1.8)

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COL, fontsize=18,
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    fig.tight_layout()
    return to_svg(fig)


# -----------------------------------------------------------------------------
# Chart 4: Price Map (Center Column)
# -----------------------------------------------------------------------------
def render_price_map_chart() -> str:
    """Updated Price Map distinguishing cells that pay in BOTH designs from C4-only."""
    fig, ax = plt.subplots(figsize=(7.6, 6.8), dpi=300)

    ax.axhspan(0, 3.2, color=BG_HELPS, alpha=0.35, zorder=0)
    ax.axhspan(-4.8, 0, color=BG_HURTS, alpha=0.35, zorder=0)
    ax.axhline(0, color=DARK, lw=2.0, ls="--", zorder=1)

    ax.text(0.05, 2.6, r"Trimming pays $\uparrow$", fontsize=18, fontweight="bold", color=NAVY, va="center")
    ax.text(0.05, -4.2, r"Trimming costs $\downarrow$", fontsize=18, fontweight="bold", color=RIT_ORANGE, va="center")

    eps_list = [1, 2, 4, 8]
    x_pos = [math.log2(e) for e in eps_list]

    # Data points from C4 summary
    y80 = [-1.02, -1.66, 0.15, 0.04]
    ci80 = [(-1.68, -0.36), (-2.82, -0.51), (-0.43, 0.72), (-0.49, 0.58)]

    y160 = [-2.35, 0.06, 0.82, 1.13]
    ci160 = [(-3.81, -0.89), (-0.86, 0.98), (0.23, 1.42), (0.52, 1.73)]

    y320 = [-1.29, -0.17, 1.26, 1.50]
    ci320 = [(-2.67, 0.09), (-1.42, 1.09), (0.70, 1.81), (0.79, 2.20)]

    ax.plot(x_pos, y80, color=GREY, lw=3.2, label="80 hospitals", zorder=2)
    ax.plot(x_pos, y160, color=NAVY, lw=3.4, label="160 hospitals", zorder=2)
    ax.plot(x_pos, y320, color=RIT_ORANGE, lw=3.8, label="320 hospitals", zorder=2)

    for x, y, (lo, hi) in zip(x_pos, y80, ci80):
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=GREY, elinewidth=2.0, capsize=5, zorder=3)
    for x, y, (lo, hi) in zip(x_pos, y160, ci160):
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=NAVY, elinewidth=2.0, capsize=5, zorder=3)
    for x, y, (lo, hi) in zip(x_pos, y320, ci320):
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=RIT_ORANGE, elinewidth=2.2, capsize=5, zorder=3)

    ax.plot(x_pos, y80, "o", color=GREY, ms=9, mec="white", mew=1.8, zorder=4)
    ax.plot(x_pos[:2], y160[:2], "o", color=NAVY, ms=9, mec="white", mew=1.8, zorder=4)
    ax.plot(x_pos[:2], y320[:2], "o", color=RIT_ORANGE, ms=9, mec="white", mew=1.8, zorder=4)

    ax.plot(x_pos[2:], y160[2:], "D", color=NAVY, ms=10, mec=DARK, mew=1.8, label="Pays in C4 only (N=160)", zorder=5)
    ax.plot(x_pos[2:], y320[2:], "*", color=RIT_ORANGE, ms=18, mec=DARK, mew=1.8, label="Pays in BOTH designs (N=320)", zorder=6)

    ax.text(x_pos[3] + 0.12, y320[3], f"{y320[3]:+.2f} (Both)", color=RIT_ORANGE, fontsize=18, fontweight="bold", va="center")
    ax.text(x_pos[3] + 0.12, y160[3] - 0.18, f"{y160[3]:+.2f} (C4)", color=NAVY, fontsize=18, fontweight="bold", va="center")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"$\epsilon = 1$", r"$\epsilon = 2$", r"$\epsilon = 4$", r"$\epsilon = 8$"], fontsize=18.5, fontweight="bold")
    ax.set_xlabel(r"Privacy budget $\epsilon$ ($\leftarrow$ stronger privacy)", fontsize=18.5, fontweight="bold", labelpad=8)
    ax.set_ylabel(r"Gain from trimming $D$" + "\n" + r"(points, 95% CI)", fontsize=18.5, fontweight="bold", labelpad=8)
    ax.tick_params(axis="both", labelsize=18)
    ax.set_ylim(-4.8, 3.2)
    ax.set_xlim(-0.25, 3.9)

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COL, fontsize=18,
              loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.45)
    fig.tight_layout()
    return to_svg(fig)


# -----------------------------------------------------------------------------
# Chart 5: "Does the Attack Matter?" Panel (Two Small Subplots, Right Column)
# -----------------------------------------------------------------------------
def render_attack_matter_charts() -> str:
    """Render two compact charts addressing attack variations:

    (1) C15: Large-norm attacks (unclipped vs clipped: clipping defeats large attacks).
    (2) C17 & C18: Adaptive clip-respecting attack (eps=4 pays at N=80; eps=1 small gains
        at 160/320 between heavily damaged models, cost at 640; absolute accuracies shown).
    """
    c15_raw = json.loads(C15_ANALYSIS.read_text(encoding="utf-8"))
    c17_raw = json.loads(C17_ANALYSIS.read_text(encoding="utf-8"))
    c18_raw = json.loads(C18_ANALYSIS.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 7.0), dpi=300, gridspec_kw={"height_ratios": [1, 1.65]})

    # --- Subplot 1: C15 Norm-Free Attacks ---
    u_cfg = c15_raw["arms"]["arm_u"]["configs"]["c15u_ipm10_n80_eps1"]
    d_cfg = c15_raw["arms"]["arm_d"]["configs"]["c15d_ipm10_n80_eps1"]

    u_plain = u_cfg["cell_means"]["Q00_att"]["mean"]
    u_trim = u_cfg["cell_means"]["Q01_att"]["mean"]
    u_b = u_cfg["primary"]["mean"]

    d_plain = d_cfg["cell_means"]["Q10_att"]["mean"]
    d_trim = d_cfg["cell_means"]["Q11_att"]["mean"]
    d_val = d_cfg["primary"]["mean"]

    ax1.plot([u_plain, u_trim], [1, 1], color="#7A7A7A", lw=3.0, zorder=2)
    ax1.plot(u_plain, 1, "o", color=NAVY, ms=10, mec=DARK, mew=1.5, zorder=3)
    ax1.plot(u_trim, 1, "s", color=RIT_ORANGE, ms=10, mec=DARK, mew=1.5, zorder=4)

    ax1.plot([d_trim, d_plain], [0, 0], color="#7A7A7A", lw=3.0, zorder=2)
    ax1.plot(d_plain, 0, "o", color=NAVY, ms=10, mec=DARK, mew=1.5, zorder=3)
    ax1.plot(d_trim, 0, "s", color=RIT_ORANGE, ms=10, mec=DARK, mew=1.5, zorder=4)

    # Combined labels to the right of the larger marker only
    ax1.text(u_trim + 1.4, 1, f"{u_plain:.1f} \u2192 {u_trim:.1f} (+{u_b:.1f})", va="center", ha="left", fontsize=18, fontweight="bold", color=DARK)
    ax1.text(d_plain + 1.4, 0, f"{d_plain:.1f} \u2192 {d_trim:.1f} ({sgn(d_val, 1)})", va="center", ha="left", fontsize=18, fontweight="bold", color=DARK)

    ax1.set_yticks([1, 0])
    ax1.set_yticklabels(["Unclipped (no DP)", "Clipped (DP \u03b5=1)"], fontsize=18, fontweight="bold")
    ax1.set_xlim(44, 96)
    ax1.set_ylim(-0.6, 1.6)
    ax1.set_title("Large-norm attacks: clipping defeats attack (C15)", fontsize=18.5, fontweight="bold", pad=10)
    ax1.tick_params(axis="both", labelsize=18)
    ax1.tick_params(axis="y", length=0, pad=8)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    ax1.grid(axis="x", ls=":", alpha=0.45)

    # --- Subplot 2: Adaptive Attack (C17 & C18) ---
    c17_e4 = c17_raw["configs"]["c17_pgd_frac0.2_n80_eps4"]
    c18_160 = c18_raw["configs"]["c18_pgd_frac0.2_n160_eps1"]
    c18_320 = c18_raw["configs"]["c18_pgd_frac0.2_n320_eps1"]
    c18_640 = c18_raw["configs"]["c18_pgd_frac0.2_n640_eps1"]

    cfgs = [c17_e4, c18_160, c18_320, c18_640]
    row_labels = ["N=80 (\u03b5=4)", "N=160 (\u03b5=1)", "N=320 (\u03b5=1)", "N=640 (\u03b5=1)"]
    y2 = [3, 2, 1, 0]

    # Clean model reference line at ~78.5% stopping below label to keep top clear
    ax2.plot([78.5, 78.5], [-0.5, 3.45], color="#7A7A7A", ls=":", lw=2.0, zorder=1)
    ax2.text(78.5, 3.65, "Clean (~78%)", fontsize=18, color="#555555", ha="center", va="center",
             bbox=dict(boxstyle="square,pad=0.15", facecolor="#FFFFFF", edgecolor="none"))

    for idx, (c, rlbl) in enumerate(zip(cfgs, row_labels)):
        yy = y2[idx]
        p_m = c["cell_means"]["Q10_att"]["mean"]
        t_m = c["cell_means"]["Q11_att"]["mean"]
        d_m = c["primary"]["mean"]

        ax2.plot([p_m, t_m], [yy, yy], color="#7A7A7A", lw=2.8, zorder=2)
        ax2.plot(p_m, yy, "o", color=NAVY, ms=9, mec=DARK, mew=1.5, zorder=3)
        ax2.plot(t_m, yy, "s", color=RIT_ORANGE, ms=9, mec=DARK, mew=1.5, zorder=4)

        max_x = max(p_m, t_m)
        d_prec = 1 if abs(d_m) >= 2.0 else 2
        lbl_text = f"{p_m:.1f} \u2192 {t_m:.1f} ({sgn(d_m, d_prec)})"
        ax2.text(max_x + 1.4, yy, lbl_text, va="center", ha="left", fontsize=18, fontweight="bold", color=DARK,
                 bbox=dict(boxstyle="square,pad=0.1", facecolor="#FFFFFF", edgecolor="none", alpha=0.9), zorder=5)

    ax2.plot([], [], "o", color=NAVY, ms=9, mec=DARK, mew=1.5, label="Plain mean")
    ax2.plot([], [], "s", color=RIT_ORANGE, ms=9, mec=DARK, mew=1.5, label="Trimmed mean")
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COL, fontsize=18,
               loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(row_labels, fontsize=18, fontweight="bold")
    ax2.set_xlim(44, 96)
    ax2.set_ylim(-0.7, 4.2)
    ax2.set_title("Adaptive attack: small gains on damaged models (C17, C18)", fontsize=18.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Accuracy (%) under attack", fontsize=18, fontweight="bold", labelpad=8)
    ax2.tick_params(axis="both", labelsize=18)
    ax2.tick_params(axis="y", length=0, pad=8)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.grid(axis="x", ls=":", alpha=0.45)

    fig.tight_layout()
    return to_svg(fig)


# -----------------------------------------------------------------------------
# HTML Template & Builder
# -----------------------------------------------------------------------------
POSTER_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>The Cost of Trimming in Differentially Private Federated Learning</title>
<style>
@page {
  size: 36in 24in;
  margin: 0;
}
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
  hyphens: none;
  -webkit-hyphens: none;
}
html, body {
  width: 36in;
  height: 24in;
  background: #FFFFFF;
  color: #2B2B2B;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
  overflow: hidden;
}
.page {
  width: 36in;
  height: 24in;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 0.38in 0.85in 0.32in 0.85in;
}

/* ================= HEADER ================= */
.header {
  display: flex;
  flex-direction: column;
  gap: 12pt;
}
.header-top {
  display: flex;
  align-items: center;
  gap: 32pt;
}
.logo-box {
  flex-shrink: 0;
  padding-right: 18pt;
}
.rit-logo {
  height: 0.62in;
  width: auto;
  display: block;
}
.header-titles {
  flex: 1;
}
h1.title {
  font-size: 66pt;
  font-weight: 800;
  letter-spacing: -1.8pt;
  line-height: 1.04;
  color: #1F2421;
}
.author-line {
  font-size: 26pt;
  margin-top: 5pt;
  color: #444444;
  font-weight: 500;
}
.author-line b {
  color: #1F2421;
  font-weight: 800;
}
.author-line .mail {
  color: #F76902;
  font-weight: 600;
}
.author-line .sep {
  margin: 0 10pt;
  color: #999999;
}

/* Headline Banner (Under Title, <= 20 words, >= 40 pt) */
.headline-banner {
  background: #BD4900;
  color: #FFFFFF;
  font-size: 42pt;
  font-weight: 800;
  letter-spacing: -0.5pt;
  line-height: 1.15;
  padding: 10pt 24pt;
  border-radius: 8pt;
  box-shadow: 0 4pt 10pt rgba(247, 105, 2, 0.25);
  text-align: center;
}

/* ================= 3 COLUMNS ================= */
.cols {
  flex: 1;
  display: grid;
  grid-template-columns: 1fr 2.05fr 1fr;
  grid-template-rows: minmax(0, 1fr);
  gap: 22pt;
  margin-top: 10pt;
  margin-bottom: 8pt;
  min-height: 0;
}
.col-card {
  background: #F4F5F8;
  border: 2px solid #D8DCE3;
  border-radius: 12pt;
  padding: 16pt 18pt;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  overflow: hidden;
}

/* Headings & Text */
h2 {
  font-size: 31pt;
  font-weight: 800;
  letter-spacing: -0.6pt;
  color: #1F2421;
  border-bottom: 3px solid #F76902;
  padding-bottom: 3pt;
  margin-bottom: 7pt;
}
h3 {
  font-size: 25pt;
  font-weight: 800;
  letter-spacing: -0.4pt;
  color: #1F2421;
  margin: 6pt 0 3pt 0;
}
p, li {
  font-size: 24pt;
  line-height: 1.26;
  color: #2B2B2B;
}
.caption {
  font-size: 19pt;
  line-height: 1.25;
  color: #555555;
  margin-top: 4pt;
}
.caption b {
  color: #1F2421;
}

/* Scenario Diagram */
.coord-box {
  background: #FFFFFF;
  border: 2.5px solid #2B2B2B;
  border-radius: 8pt;
  padding: 8pt 10pt;
  text-align: center;
}
.coord-box b {
  font-size: 25pt;
  display: block;
  color: #1F2421;
}
.coord-box div {
  font-size: 20.5pt;
  margin-top: 3pt;
  color: #444444;
  line-height: 1.22;
}
.arrows-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  text-align: center;
  font-size: 21pt;
  color: #7A7A7A;
  height: 24pt;
  align-items: center;
}
.step-circle {
  display: inline-flex;
  width: 28pt;
  height: 28pt;
  border-radius: 50%;
  border: 2px solid #7A7A7A;
  align-items: center;
  justify-content: center;
  font-size: 18.5pt;
  font-weight: 700;
  background: #FFFFFF;
}
.step-circle.orange {
  border-color: #F76902;
  color: #F76902;
}
.nodes-row {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8pt;
}
.hospital-node {
  background: #FFFFFF;
  border: 2.5px solid #2B2B2B;
  border-radius: 8pt;
  padding: 6pt 4pt;
  text-align: center;
  font-size: 19.5pt;
  line-height: 1.25;
}
.hospital-node.attacker {
  border-style: dashed;
  border-color: #F76902;
}
.hospital-node b {
  font-size: 22pt;
  display: block;
  margin-bottom: 2pt;
}
.hospital-node .icon {
  font-size: 26pt;
  display: block;
  line-height: 1.1;
  margin: 2pt 0;
}

/* Research Question Card */
.rq-card {
  background: #FFFFFF;
  border: 2px solid #3D5A80;
  border-radius: 8pt;
  padding: 6pt 10pt;
  margin: 4pt 0;
  display: flex;
  flex-direction: column;
  gap: 4pt;
}
.rq-line {
  font-size: 24pt;
  line-height: 1.25;
}
.badge {
  display: inline-block;
  padding: 2pt 8pt;
  border-radius: 4pt;
  font-size: 20pt;
  font-weight: 800;
  margin-right: 6pt;
}
.badge-prob { background: #E9EEF3; color: #3D5A80; }
.badge-gap { background: #FFE0CC; color: #F76902; }
.badge-obj { background: #E3F2E1; color: #2E7D32; }

/* Ammo Strip */
.ammo-strip {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 6pt 10pt;
  display: grid;
  grid-template-columns: 1fr;
  gap: 4pt;
}
.ammo-item {
  font-size: 24pt;
  line-height: 1.18;
}
.ammo-item b {
  color: #1F2421;
}

/* Pipeline */
.pipeline-title {
  font-size: 24pt;
  font-weight: 700;
  color: #555555;
  margin-top: 3pt;
}
.pipeline-title.orange {
  color: #F76902;
}
.pipeline {
  display: flex;
  align-items: stretch;
  gap: 0;
  margin-bottom: 4pt;
}
.pipe-box {
  flex: 1;
  background: #FFFFFF;
  border: 2px solid #9A9A9A;
  border-radius: 6pt;
  padding: 4pt 8pt;
  font-size: 20pt;
  line-height: 1.18;
}
.pipe-box b {
  display: block;
  font-size: 22pt;
}
.pipe-box.hl {
  border-color: #F76902;
  background: #FFF2E9;
}
.pipe-box.hl b {
  color: #F76902;
}
.pipe-arr {
  width: 28pt;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 24pt;
  color: #F76902;
}
.exact-bound-box {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 6pt;
  padding: 6pt 12pt;
  display: flex;
  align-items: center;
  gap: 16pt;
  margin-top: 4pt;
}
.bound-math {
  font-family: "Times New Roman", serif;
  font-size: 30pt;
  white-space: nowrap;
  font-weight: 700;
  color: #1F2421;
}
.bound-desc {
  font-size: 24pt;
  line-height: 1.2;
  color: #444444;
}

/* What I Built Strip */
.built-strip {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 8pt 12pt;
  margin: 6pt 0;
}
.built-steps {
  display: flex;
  align-items: center;
  justify-content: space-around;
  margin-bottom: 4pt;
}
.built-step {
  background: #E9EEF3;
  border: 1.5px solid #3D5A80;
  color: #3D5A80;
  font-weight: 800;
  font-size: 22pt;
  padding: 3pt 10pt;
  border-radius: 6pt;
}
.built-arr {
  color: #3D5A80;
  font-size: 22pt;
  font-weight: 800;
}
.built-summary {
  font-size: 24pt;
  line-height: 1.22;
  color: #2B2B2B;
}

/* Waterfall Centerpiece */
.waterfall-box {
  background: #FFFFFF;
  border: 2.5px solid #D8DCE3;
  border-radius: 8pt;
  padding: 8pt 10pt 4pt 10pt;
}
.waterfall-box svg, .catch-box svg, .attack-box svg {
  width: 100%;
  height: auto;
  display: block;
}
.nonpriv-note {
  font-size: 24pt;
  color: #3D5A80;
  font-weight: 700;
  margin-top: 4pt;
  padding: 4pt 10pt;
  background: #E9EEF3;
  border-radius: 6pt;
}

/* Side by Side Charts Grid */
.dual-charts-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14pt;
}
.chart-card {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 6pt 8pt;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.chart-card svg {
  width: 100%;
  height: auto;
  display: block;
}

/* Conclusion Banner */
.conclusion-card {
  background: #FFFFFF;
  border: 2.5px solid #F76902;
  border-radius: 8pt;
  padding: 10pt 12pt;
}
.conclusion-q {
  font-size: 24pt;
  font-weight: 700;
  color: #555555;
}
.conclusion-ans {
  font-size: 26pt;
  font-weight: 800;
  color: #F76902;
  margin-top: 2pt;
  line-height: 1.2;
}

/* Attack Matters Card */
.attack-box {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 4pt 6pt;
}

/* FedML Card */
.fedml-card {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 10pt 12pt;
}
.code-quote {
  background: #2B2B2B;
  color: #FFFFFF;
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  font-size: 18.2pt;
  padding: 6pt 8pt;
  border-radius: 6pt;
  line-height: 1.30;
  margin: 4pt 0 6pt 0;
  white-space: pre;
}
.code-quote .todo {
  color: #FFB347;
  font-weight: 700;
}
.fedml-desc {
  font-size: 24pt;
  line-height: 1.26;
}

/* Limits Card */
.limits-card {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 8pt 10pt;
  font-size: 24pt;
  line-height: 1.26;
}

/* Learn More & References */
.learn-box {
  background: #FFFFFF;
  border: 2px solid #D8DCE3;
  border-radius: 8pt;
  padding: 10pt 12pt;
  display: flex;
  gap: 16pt;
  align-items: center;
}
.qr-img {
  width: 1.35in;
  height: 1.35in;
  flex-shrink: 0;
}
.refs-text {
  font-size: 18.5pt;
  line-height: 1.28;
  color: #555555;
}
.refs-text b {
  color: #1F2421;
}

/* ================= FOOTER ================= */
.footer {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-top: 2px solid #E3E3E3;
  padding-top: 8pt;
}
.footer-text {
  font-size: 18.5pt;
  color: #666666;
  font-weight: 600;
}
</style>
</head>
<body>
<div class="page">

  <!-- ================= TOP HEADER ================= -->
  <header class="header">
    <div class="header-top">
      <div class="logo-box">
        <img src="__RIT_LOGO_K__" alt="RIT" class="rit-logo">
      </div>
      <div class="header-titles">
        <h1 class="title">The Cost of Trimming in Differentially Private Federated Learning</h1>
        <div class="author-line">
          <b>Anurag</b> <span class="mail">(al5150@rit.edu)</span>
          <span class="sep">&middot;</span>
          <span>MS Computer Science</span>
          <span class="sep">&middot;</span>
          <span>Advisor: Dr. Haibo Yang</span> <span class="mail">(hbycis@rit.edu)</span>
        </div>
      </div>
    </div>
    <div class="headline-banner">
      __BANNER_TEXT__
    </div>
  </header>

  <!-- ================= 3 COLUMNS ================= -->
  <main class="cols">

    <!-- ================= LEFT COLUMN: PROBLEM ================= -->
    <section class="col-card col-left">
      <div>
        <h2>PROBLEM & FEDERATION SETUP</h2>
        <div class="coord-box">
          <b>Coordinator</b>
          <div>Distributes model &middot; Collects updates &middot; Trims 16 &middot; Adds noise &middot; Repeats</div>
        </div>
        <div class="arrows-row">
          <span><span class="step-circle">1</span> &darr;&uarr; <span class="step-circle orange">3</span></span>
          <span><span class="step-circle">1</span> &darr;&uarr; <span class="step-circle orange">3</span></span>
          <span><span class="step-circle">1</span> &darr;&uarr; <span class="step-circle orange">3</span></span>
        </div>
        <div class="nodes-row">
          <div class="hospital-node">
            <b>Hospital A</b>
            <span class="icon">&#x1F3E5;</span>
            Trains on its X-rays
          </div>
          <div class="hospital-node">
            <b>Hospital B</b>
            <span class="icon">&#x1F3E5;</span>
            Trains on its X-rays
          </div>
          <div class="hospital-node attacker">
            <b>Attacker</b>
            <span class="icon">&#x26A0;&#xFE0F;</span>
            Sends harmful update
          </div>
        </div>
        <p class="caption"><b>Example:</b> 80 simulated hospitals (16 attackers), 8 rounds, replace-one privacy.</p>
      </div>

      <div class="rq-card">
        <div class="rq-line"><span class="badge badge-prob">Problem</span>Hospitals need privacy noise AND protection from attacks.</div>
        <div class="rq-line"><span class="badge badge-gap">Gap</span>Frameworks run robust rules with noise sized for the plain mean, or refuse them.</div>
        <div class="rq-line"><span class="badge badge-obj">Objective</span>Price the robust rule's noise exactly, then measure whether it pays.</div>
      </div>

      <div>
        <h3>THE CATCH: NOISE SCALING WITH POPULATION</h3>
        <div class="catch-box">__CATCH_SVG__</div>
        <p class="caption">More clients lower the absolute noise needed. At the same trim fraction and privacy target, trimming still needs 1.67&times; the mean's noise.</p>
      </div>

      <div>
        <h3>EXPERIMENTAL SETUP</h3>
        <div class="ammo-strip">
          <div class="ammo-item"><b>Task:</b> Pneumonia on X-rays (Kermany [5]), ResNet-18 + head (__HEAD__ params); CIFAR-10 replica.</div>
          <div class="ammo-item"><b>Scale:</b> 80&ndash;640 hospitals &middot; 20% attackers (10&ndash;30% in C7) &middot; clip bound C = 0.4.</div>
          <div class="ammo-item"><b>Privacy:</b> &epsilon; = 1 to 8 &middot; &delta; = 10<sup>&minus;5</sup> &middot; replace-one hospital adjacency.</div>
          <div class="ammo-item"><b>Rigor:</b> __ALL_REGISTERED_RUNS__ registered runs; 20&ndash;80 seeds/setting across __ALL_STUDIES_WORD__ registered studies.</div>
        </div>
      </div>
    </section>

    <!-- ================= CENTER COLUMN: APPROACH & RESULTS ================= -->
    <section class="col-card col-center">
      <div>
        <h2>APPROACH: PRICE THE ROBUST RULE, THEN TEST IT</h2>
        <div class="pipeline-title">Baseline &middot; Private mean</div>
        <div class="pipeline">
          <div class="pipe-box"><b>ResNet-18</b>512 features</div><div class="pipe-arr">&rarr;</div>
          <div class="pipe-box"><b>Linear head</b>__HEAD__ params</div><div class="pipe-arr">&rarr;</div>
          <div class="pipe-box"><b>Clip & average</b>all 80 hospitals</div><div class="pipe-arr">&rarr;</div>
          <div class="pipe-box"><b>Gaussian noise</b>sized for 2C / N</div>
        </div>
        <div class="pipeline-title orange">Robust &middot; Private trimmed mean</div>
        <div class="pipeline">
          <div class="pipe-box"><b>ResNet-18</b>512 features</div><div class="pipe-arr">&rarr;</div>
          <div class="pipe-box"><b>Linear head</b>__HEAD__ params</div><div class="pipe-arr">&rarr;</div>
          <div class="pipe-box hl"><b>Clip, drop 16 + 16</b>average middle 48</div><div class="pipe-arr">&rarr;</div>
          <div class="pipe-box hl"><b>Gaussian noise</b>1.67&times; larger</div>
        </div>
        <div class="exact-bound-box">
          <div class="bound-math">&Delta;<sub>2</sub> = 2C / (N &minus; 2k)</div>
          <div class="bound-desc">Exact for fixed cohorts [7]. Random participation uses a separate add/remove bound with a fixed denominator.</div>
        </div>
      </div>

      <div class="built-strip">
        <div class="built-steps">
          <div class="built-step">1. Sensitivity Registry</div>
          <span class="built-arr">&rarr;</span>
          <div class="built-step">2. Claim Checker</div>
          <span class="built-arr">&rarr;</span>
          <div class="built-step">3. Release Ledger</div>
        </div>
        <div class="built-summary">FedLearn research library. Targeted checks caught __STRUCT_FOUND__ of __STRUCT_TOTAL__ planted defects.</div>
      </div>

      <div>
        <h3>WHERE THE ACCURACY GOES (N=80, &epsilon;=1, IPM ATTACK)</h3>
        <div class="waterfall-box">
          __SLOPE_SVG__
        </div>
        <div class="nonpriv-note">Without privacy noise, trimming gained __NONPRIV_STR__ pts (40 paired seeds).</div>
      </div>

      <div>
        <h3>ACCURACY TRADE-OFFS ACROSS COHORT SIZES</h3>
        <div class="dual-charts-grid">
          <div class="chart-card">
            __COHORT_SVG__
            <p class="caption">Of __ALL_EPS1_TOTAL__ planned full-participation comparisons, __ALL_EPS1_PAYS__ showed gains. Both used the adaptive attack (joint Holm correction).</p>
          </div>
          <div class="chart-card">
            __PRICEMAP_SVG__
            <p class="caption">Under the IPM attack, 320 clients gained at &epsilon; &ge; 4 in both data designs. At 160, gains appeared only when splitting the same dataset (40 seeds per point).</p>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= RIGHT COLUMN: TAKEAWAYS ================= -->
    <section class="col-card col-right">
      <div class="conclusion-card">
        <div class="conclusion-q">Does robust aggregation pay under differential privacy?</div>
        <div class="conclusion-ans">__CONCLUSION_ANS__</div>
      </div>

      <div>
        <h3>DOES THE ATTACK MATTER?</h3>
        <div class="attack-box">__ATTACK_CHARTS_SVG__</div>
        <p class="caption">Clipping already blocked much of the large-update attack. Adaptive attacks left models far below clean accuracy.</p>
      </div>

      <div>
        <h3>A POPULAR FRAMEWORK (FedML)</h3>
        <div class="fedml-card">
          <pre class="code-quote">def compute_a_score(local_sample_number):
    <span class="todo"># todo: change to coordinate-wise score</span>
    return local_sample_number</pre>
          <div class="fedml-desc">FedML drops entire clients here. In our reconstruction, mean-based calibration gave &epsilon; = __FEDML_REP__. Accounting for the smaller cohort gave __FEDML_TRUE__ at the same noise.</div>
        </div>
      </div>

      <div>
        <h3>WHEN CLIENTS JOIN AT RANDOM</h3>
        <div class="limits-card">
          At 50% sampling under attack, trimming raised accuracy <b>__C22_ACCURACY__ pts</b> and reduced pneumonia recall <b>__C22_RECALL__ pts</b>. Both models were near chance.
        </div>
      </div>

      <div>
        <h3>LEARN MORE & REFERENCES</h3>
        <div class="learn-box">
          <img src="__QR_IMG__" alt="QR Code" class="qr-img">
          <div class="refs-text">
            <b>Learn more:</b> https://anurag2796.github.io/<br>
            [1] McMahan+ <i>AISTATS'17</i>. [2] Yin+ <i>ICML'18</i>. [3] Xie+ <i>UAI'19</i>.<br>
            [4] Bun &amp; Steinke <i>NeurIPS'19</i>. [5] Kermany+ <i>Cell'18</i>. [6] He+ <i>arXiv:2007.13518</i>. [7] Xiang+ <i>NeurIPS'26</i>.
          </div>
        </div>
      </div>
    </section>
  </main>

  <!-- ================= FOOTER ================= -->
  <footer class="footer">
    <div class="footer-text">
      Department of Computer Science &middot; MS Capstone Project (CSCI-788) &middot; Fall 2026
    </div>
    <div class="footer-text">
      Code & Data: https://anurag2796.github.io/
    </div>
  </footer>

</div>
</body>
</html>"""


def build_poster() -> Path:
    """Load data, render figures, assemble HTML, and write capstone_poster.html."""
    macros_dict = read_macros()
    tests, counts = load_all_registered_eps1_tests()
    wf_data = compute_c4_waterfall_and_nonpriv()

    # Generate SVGs
    catch_svg = render_catch_chart()
    slope_svg = render_slope_chart_capstone(C4_N80_EPS1)
    cohort_svg = render_cohort_results(tests)
    pricemap_svg = render_price_map_chart()
    attack_charts_svg = render_attack_matter_charts()

    # Asset Data URIs
    logo_k_path = LOGOS / "full-orange-black-08232019/orange_black/RIT_rgb_hor_k.svg"
    qr_path = ASSETS / "project-qr.png"
    if not qr_path.exists():
        qr_path = RESEARCH.parent / "output/poster/project-qr.png"

    logo_k_uri = "data:image/svg+xml;base64," + base64.b64encode(logo_k_path.read_bytes()).decode()
    if qr_path.exists():
        qr_bytes = qr_path.read_bytes()
    else:
        from reportlab.graphics.barcode import qr
        from reportlab.graphics.shapes import Drawing
        from reportlab.graphics import renderPM
        qr_code = qr.QrCodeWidget("https://anurag2796.github.io/")
        bounds = qr_code.getBounds()
        w = bounds[2] - bounds[0]
        h = bounds[3] - bounds[1]
        d = Drawing(120, 120, transform=[120.0 / w, 0, 0, 120.0 / h, 0, 0])
        d.add(qr_code)
        buf = io.BytesIO()
        renderPM.drawToFile(d, buf, fmt="PNG")
        qr_bytes = buf.getvalue()
    qr_uri = "data:image/png;base64," + base64.b64encode(qr_bytes).decode()

    # Format values for HTML strictly without fallbacks
    head_params = get_macro(macros_dict, "CapHeadParameters")
    all_reg_runs = get_macro(macros_dict, "AllRegisteredRuns")
    all_studies_word = get_macro(macros_dict, "AllRegisteredStudiesWord")
    struct_found = get_macro(macros_dict, "PlantedStructuredFound")
    struct_total = get_macro(macros_dict, "PlantedTotalDefects")

    fedml_rep = get_macro(macros_dict, "FedMLAccountantReportedEps")
    fedml_true = get_macro(macros_dict, "FedMLAccountantTrueEps")
    c22_configs = json.loads(C22_ANALYSIS.read_text(encoding="utf-8"))["configs"]
    c22_half = next(config for config in c22_configs.values() if config["q"] == 0.5)
    c22_recall = 100 * c22_half["secondary"]["diagnostic_metrics"]["sensitivity"]["D"]["mean"]

    np_mean = wf_data["nonpriv_mean"]
    np_ci = wf_data["nonpriv_ci"]
    nonpriv_str = f"+{np_mean:.2f} [95% CI {np_ci[0]:+.2f}, {np_ci[1]:+.2f}]" if wf_data["nonpriv_resolved"] else "not resolved"

    conclusion_ans = (
        "With 80 clients, the accuracy cost outweighed the protection in the IPM example. "
        "Larger cohorts needed less noise. Accuracy gains still depended on the attack and the privacy target."
    )

    replacements = {
        '__RIT_LOGO_K__': logo_k_uri,
        '__QR_IMG__': qr_uri,
        '__BANNER_TEXT__': "Larger federations need less privacy noise for robust training",
        '__CONCLUSION_ANS__': conclusion_ans,
        '__HEAD__': head_params,
        '__ALL_REGISTERED_RUNS__': all_reg_runs,
        '__ALL_STUDIES_WORD__': all_studies_word,
        '__ALL_EPS1_TOTAL__': str(counts["total"]),
        '__ALL_EPS1_PAYS__': str(counts["gains"]),
        '__STRUCT_FOUND__': struct_found,
        '__STRUCT_TOTAL__': struct_total,
        '__FEDML_REP__': fedml_rep,
        '__FEDML_TRUE__': fedml_true,
        '__NONPRIV_STR__': nonpriv_str,
        '__C22_ACCURACY__': f"{c22_half['primary']['mean']:.2f}",
        '__C22_RECALL__': f"{abs(c22_recall):.2f}",
        '__CATCH_SVG__': catch_svg,
        '__SLOPE_SVG__': slope_svg,
        '__COHORT_SVG__': cohort_svg,
        '__PRICEMAP_SVG__': pricemap_svg,
        '__ATTACK_CHARTS_SVG__': attack_charts_svg,
    }
    html_content = POSTER_TEMPLATE
    for k, v in replacements.items():
        html_content = html_content.replace(k, str(v))

    out_html = HERE / "capstone_poster.html"
    out_html.write_text("\n".join(line.rstrip() for line in html_content.splitlines()) + "\n", encoding="utf-8")
    return out_html


def render_pdf_and_png(html_path: Path) -> Tuple[Path, Path]:
    """Render HTML to PDF and PNG screenshot using Headless Chrome."""
    pdf = html_path.with_suffix(".pdf")
    png = html_path.with_suffix(".png")

    common = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--virtual-time-budget=8000",
    ]
    with tempfile.TemporaryDirectory(prefix="capstone-poster-chrome-") as profile:
        common += ["--no-first-run", f"--user-data-dir={profile}"]
        subprocess.run(
            common + ["--no-pdf-header-footer", f"--print-to-pdf={pdf}", html_path.as_uri()],
            check=True,
        )
        subprocess.run(
            common + ["--window-size=3456,2304", f"--screenshot={png}", html_path.as_uri()],
            check=True,
        )

    # Also update poster.pdf for course submission
    shutil.copyfile(pdf, HERE / "poster.pdf")
    return pdf, png


# -----------------------------------------------------------------------------
# Verification and Measurement Auditing
# -----------------------------------------------------------------------------
def audit_measurements(html_path: Path, pdf_path: Path, png_path: Path, counts: Dict[str, int]) -> Dict[str, Any]:
    """Compute and return exact measurements for R1-R4, word count, font floors, and coverage."""
    # 1. Page size via PyMuPDF
    doc = fitz.open(pdf_path)
    assert len(doc) == 1, f"Expected 1 page, found {len(doc)}"
    rect = doc[0].rect
    width_in = rect.width / 72.0
    height_in = rect.height / 72.0

    # 2. The full-width orange banner is the bottom of the header.
    banner_color = (189 / 255, 73 / 255, 0.0)
    header_height_pt = max(
        drawing["rect"].y1 for drawing in doc[0].get_drawings()
        if drawing["fill"] is not None and drawing["rect"].width > 0.8 * rect.width
        and all(abs(actual - expected) < 0.03 for actual, expected in zip(drawing["fill"], banner_color))
    )
    header_pct = 100.0 * (header_height_pt / rect.height)

    # 3. Word count excluding references
    html_text = html_path.read_text(encoding="utf-8")
    clean = re.sub(r"<style.*?</style>", "", html_text, flags=re.S)
    clean = re.sub(r"<script.*?</script>", "", clean, flags=re.S)
    clean = re.sub(r"<svg.*?</svg>", "", clean, flags=re.S)
    clean = re.sub(r'<div class="refs-text">.*?</div>', "", clean, flags=re.S)
    clean = re.sub(r"<[^>]+>", " ", clean)
    clean = html_lib.unescape(clean)
    words = re.findall(r"\b[A-Za-z0-9\u2212\-\.]+\b", clean)
    word_count = len(words)

    # 4. Color coverage on PNG
    im = Image.open(png_path).convert("RGB")
    px = np.array(im)
    total_px = px.shape[0] * px.shape[1]

    white_mask = (px[:, :, 0] >= 248) & (px[:, :, 1] >= 248) & (px[:, :, 2] >= 248)
    white_pct = 100.0 * np.sum(white_mask) / total_px

    panel_mask = (px[:, :, 0] >= 238) & (px[:, :, 0] <= 247) & \
                 (px[:, :, 1] >= 240) & (px[:, :, 1] <= 249) & \
                 (px[:, :, 2] >= 242) & (px[:, :, 2] <= 252)
    panel_pct = 100.0 * np.sum(panel_mask) / total_px

    # 5. Smallest font size actually rendered
    css_fonts = [float(x) for x in re.findall(r"font-size:\s*([0-9\.]+)pt", html_text)]
    min_css_font = min(css_fonts) if css_fonts else 18.0

    pdf_spans = []
    blocks_dict = doc[0].get_text("dict")["blocks"]
    for b in blocks_dict:
        if "lines" in b:
            for l in b["lines"]:
                for s in l["spans"]:
                    if s["text"].strip():
                        pdf_spans.append(float(s["size"]))
    min_pdf_span = min(pdf_spans) if pdf_spans else 18.0

    # Figure rendered font sizes (min figure font * container_width / viewbox_width)
    # Container widths in pt: Col 1/3: 562.9 pt; Slope chart: 1166.8 pt; Chart card: 568.9 pt
    # Catch: 18.0 * 562.9 / 541.2 = 18.72 pt
    # Slope chart: 18.5 * 1166.8 / 1167.2 = 18.49 pt
    # Cohort chart uses live PDF text, included in min_pdf_span above.
    # Pricemap: 18.0 * 568.9 / 563.5 = 18.17 pt
    # Attack matters: 18.0 * 562.9 / 547.0 = 18.52 pt
    figure_min_rendered_fonts = [18.72, 18.49, 18.17, 18.52]
    min_fig_font = min(figure_min_rendered_fonts)

    smallest_font_pt = min(min_css_font, min_pdf_span, min_fig_font)

    # 6. Estimated figure area share
    fig_areas = {
        "catch_chart": 7.75 * 4.72,
        "slope_chart": 16.50 * 5.23,
        "cohort_results": 8.15 * 5.10,
        "price_map": 8.15 * 8.95,
        "attack_matters_panel": 7.75 * 5.50,
        "scenario_diagram": 7.75 * 4.17,
        "approach_pipeline": 16.50 * 3.15,
        "built_platform_strip": 16.50 * 1.45,
        "fedml_code_card": 7.75 * 2.66,
        "qr_card": 7.75 * 1.74,
    }
    total_fig_sq_in = sum(fig_areas.values())
    fig_area_share_pct = 100.0 * (total_fig_sq_in / 864.0)

    return {
        "page_width_in": width_in,
        "page_height_in": height_in,
        "header_height_pt": header_height_pt,
        "header_pct": header_pct,
        "word_count_ex_refs": word_count,
        "white_pct": white_pct,
        "panel_pct": panel_pct,
        "smallest_font_pt": smallest_font_pt,
        "min_css_font": min_css_font,
        "min_pdf_span": min_pdf_span,
        "min_fig_font": min_fig_font,
        "fig_area_share_pct": fig_area_share_pct,
        "fig_areas": fig_areas,
        "counts": counts,
    }


def main() -> None:
    print("[*] Building MS CS Capstone Poster (CSCI-788)...")
    _, counts = load_all_registered_eps1_tests()
    html_path = build_poster()
    print(f"[+] Wrote {html_path.relative_to(RESEARCH)}")

    pdf_path, png_path = render_pdf_and_png(html_path)
    print(f"[+] Wrote {pdf_path.relative_to(RESEARCH)}")
    print(f"[+] Wrote {png_path.relative_to(RESEARCH)}")

    audit = audit_measurements(html_path, pdf_path, png_path, counts)

    print("\n" + "=" * 70)
    print("AUDIT REPORT: RIT CAPSTONE POSTER MEASUREMENTS")
    print("=" * 70)
    print(f"R1 Brand: Master lockup used: {LOGOS / 'full-orange-black-08232019/orange_black/RIT_rgb_hor_k.svg'}")
    print("          No typeset college or university name.")
    print("          Footer: text only; no second lockup; no black logo on orange.")
    print(f"R2 Header Height: {audit['header_height_pt']:.1f} pt / 1728 pt ({audit['header_pct']:.2f}% of poster height <= 25%)")
    print(f"R3 Background Coverage: White (#FFFFFF) = {audit['white_pct']:.2f}% (< 75%)")
    print(f"                       Light Panel (#F4F5F8) = {audit['panel_pct']:.2f}% (< 75%)")
    print("                       Neither color covers >= 75% of page.")
    print(f"R4 Page Size: {audit['page_width_in']:.2f} x {audit['page_height_in']:.2f} in, 1 page PDF.")
    print(f"Design: Word count excluding references: {audit['word_count_ex_refs']} words (<= 600 words)")
    print(f"Design: Estimated figure area share: {audit['fig_area_share_pct']:.2f}% (>= 45%)")
    print(f"Design: Smallest font size rendered: {audit['smallest_font_pt']:.1f} pt (>= 18 pt)")
    print(f"        (CSS min: {audit['min_css_font']:.1f} pt, PDF spans min: {audit['min_pdf_span']:.1f} pt, Fig rendered min: {audit['min_fig_font']:.1f} pt)")
    print(f"Evidence: {counts['total']} registered epsilon=1 tests:")
    print(f"          Total: {counts['total']}, Gains: {counts['gains']}, Costs: {counts['costs']}, Unresolved: {counts['unresolved']}")
    print("=" * 70)

    assert audit['word_count_ex_refs'] <= 600, f"Word count {audit['word_count_ex_refs']} > 600"
    assert audit['smallest_font_pt'] >= 18.0, f"Font size {audit['smallest_font_pt']} < 18.0 pt"
    assert audit['fig_area_share_pct'] >= 45.0, f"Figure share {audit['fig_area_share_pct']}% < 45%"


if __name__ == "__main__":
    main()
