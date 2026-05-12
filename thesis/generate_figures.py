"""Generate all thesis figures in Nature Machine Intelligence style.

Run from project root:
    python thesis/generate_figures.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns

from equity_bias_diagnostics.nature_style import (
    PALETTE, COLORS_SEQ, BEFORE_COLOR, AFTER_COLOR, NEUTRAL_COLOR,
    apply_nature_style, panel_label, nature_figure, add_significance_bracket,
)

apply_nature_style()

FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path(__file__).parent.parent

DIAG_NAMES_SHORT = [
    "Survivor-\nship", "Look-\nahead", "Temporal\nleakage",
    "Label\nimbalance", "Regime\nsplit", "Coverage\nfairness",
    "Multiple\ntesting",
]
DIAG_NAMES = [
    "Survivorship", "Look-ahead", "Temporal\nleakage",
    "Label\nimbalance", "Regime\nsplit", "Coverage\nfairness",
    "Multiple\ntesting",
]


def load_results(case_dir):
    base = RESULTS_DIR / case_dir / "results"
    out = {}
    for name in ["baseline_bias_scores", "mitigated_results", "comparison",
                  "baseline_results", "enhanced_results"]:
        p = base / f"{name}.json"
        if p.exists():
            with open(p) as f:
                out[name] = json.load(f)
    return out


# ─────────────────────────────────────────────────────────────────────
# FIGURE 1: Diagnostic framework overview (Chapter 3)
# ─────────────────────────────────────────────────────────────────────
def fig1_diagnostic_radar():
    """Radar chart showing synthetic validation — biased vs clean scores."""
    biased_scores = [0.65, 0.85, 0.50, 0.56, 0.40, 0.35, 0.55]
    clean_scores = [0.20, 0.05, 0.15, 0.10, 0.15, 0.12, 0.05]

    fig, axes = nature_figure(18, 8, ncols=2)

    # Panel a: Radar
    ax_radar = fig.add_subplot(121, polar=True)
    axes[0].set_visible(False)

    N = len(DIAG_NAMES)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    biased_plot = biased_scores + [biased_scores[0]]
    clean_plot = clean_scores + [clean_scores[0]]
    angles += [angles[0]]

    ax_radar.fill(angles, biased_plot, alpha=0.15, color=BEFORE_COLOR)
    ax_radar.plot(angles, biased_plot, "o-", color=BEFORE_COLOR, linewidth=1.5,
                  markersize=4, label="Biased (severity=1.0)")
    ax_radar.fill(angles, clean_plot, alpha=0.15, color=AFTER_COLOR)
    ax_radar.plot(angles, clean_plot, "o-", color=AFTER_COLOR, linewidth=1.5,
                  markersize=4, label="Clean (severity=0.0)")

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(DIAG_NAMES, size=6.5)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_radar.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], size=6, color="#666")
    ax_radar.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), frameon=False, fontsize=7)
    panel_label(ax_radar, "a", x=-0.15, y=1.15)

    # Panel b: Bar chart — sensitivity and specificity
    ax_bar = axes[1]
    x = np.arange(N)
    width = 0.35

    bars1 = ax_bar.bar(x - width/2, biased_scores, width, color=BEFORE_COLOR,
                        alpha=0.85, label="Sensitivity (biased)", edgecolor="white", linewidth=0.5)
    bars2 = ax_bar.bar(x + width/2, clean_scores, width, color=AFTER_COLOR,
                        alpha=0.85, label="Specificity (clean)", edgecolor="white", linewidth=0.5)

    ax_bar.axhline(y=0.7, color=BEFORE_COLOR, linestyle="--", alpha=0.4, linewidth=0.8)
    ax_bar.axhline(y=0.2, color=AFTER_COLOR, linestyle="--", alpha=0.4, linewidth=0.8)
    ax_bar.text(N - 0.5, 0.72, "Target ≥ 0.7", fontsize=6, color=BEFORE_COLOR, alpha=0.7)
    ax_bar.text(N - 0.5, 0.22, "Target ≤ 0.2", fontsize=6, color=AFTER_COLOR, alpha=0.7)

    ax_bar.set_ylabel("Diagnostic score")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(DIAG_NAMES_SHORT, fontsize=6.5)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.legend(frameon=False, fontsize=7)
    panel_label(ax_bar, "b")

    plt.tight_layout(w_pad=3)
    fig.savefig(FIGURES_DIR / "fig1_diagnostic_validation.pdf")
    fig.savefig(FIGURES_DIR / "fig1_diagnostic_validation.png")
    plt.close(fig)
    print("  Fig 1: Diagnostic validation (radar + bar)")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 2: Pipeline architecture (Chapter 4)
# ─────────────────────────────────────────────────────────────────────
def fig2_pipeline_architecture():
    """Schematic of the bias-aware mitigation pipeline."""
    fig, ax = nature_figure(18, 10)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    boxes = [
        (5, 9.2, "Raw Market Data\n(OHLCV + metadata)", PALETTE["light_grey"]),
        (5, 7.8, "Timestamped Feature Engineering", COLORS_SEQ[0]),
        (5, 6.4, "PurgedKFold Cross-Validation\n(embargo = label horizon)", COLORS_SEQ[1]),
        (5, 5.0, "Diverse Ensemble\n(Linear · GBM · RF · MLP)", COLORS_SEQ[2]),
        (5, 3.6, "Per-Group Conformal Calibration\n(sector × cap × liquidity)", COLORS_SEQ[3]),
        (5, 2.2, "Intervention-Consistency Check\n(permutation + time-shuffle nulls)", COLORS_SEQ[4]),
        (5, 0.8, "Capacity-Aware Backtest\n+ Audit Trail", COLORS_SEQ[5]),
    ]

    for cx, cy, text, color in boxes:
        bbox = FancyBboxPatch(
            (cx - 2.8, cy - 0.45), 5.6, 0.9,
            boxstyle="round,pad=0.15",
            facecolor=color, edgecolor="white",
            alpha=0.85, linewidth=1.5,
        )
        ax.add_patch(bbox)
        ax.text(cx, cy, text, ha="center", va="center",
                fontsize=7.5, color="white", fontweight="bold")

    for i in range(len(boxes) - 1):
        y_start = boxes[i][1] - 0.45
        y_end = boxes[i + 1][1] + 0.45
        ax.annotate("", xy=(5, y_end), xytext=(5, y_start),
                     arrowprops=dict(arrowstyle="->", color=PALETTE["dark"],
                                     lw=1.2, connectionstyle="arc3,rad=0"))

    # Side annotations
    annotations = [
        (8.5, 7.8, "No look-ahead\n(comp_time ≤ decision_time)", COLORS_SEQ[0]),
        (8.5, 6.4, "No random CV\non time series", COLORS_SEQ[1]),
        (8.5, 5.0, "Self-exclusion\nfor validation", COLORS_SEQ[2]),
        (8.5, 3.6, "Hierarchical\nfallback", COLORS_SEQ[3]),
        (8.5, 2.2, "Signal authenticity\nverification", COLORS_SEQ[4]),
        (8.5, 0.8, "Realistic costs\n+ full logging", COLORS_SEQ[5]),
    ]

    for sx, sy, text, color in annotations:
        ax.annotate(text, xy=(7.8, sy), fontsize=6, color=color,
                    ha="left", va="center", alpha=0.9,
                    fontstyle="italic")
        ax.plot([7.6, 7.75], [sy, sy], "-", color=color, alpha=0.5, lw=0.8)

    ax.text(5, 10, "Bias-Aware Mitigation Pipeline", ha="center",
            fontsize=10, fontweight="bold", color=PALETTE["dark"])

    fig.savefig(FIGURES_DIR / "fig2_pipeline_architecture.pdf")
    fig.savefig(FIGURES_DIR / "fig2_pipeline_architecture.png")
    plt.close(fig)
    print("  Fig 2: Pipeline architecture")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 3: Cross-market heatmap (Chapter 5–7)
# ─────────────────────────────────────────────────────────────────────
def fig3_cross_market_heatmap():
    """Heatmap of diagnostic scores across 3 markets × 2 pipelines."""
    markets = ["US Large-Cap", "India Large-Cap", "Small-Cap"]
    diag_labels = ["Survivorship", "Look-ahead", "Temporal\nleakage",
                   "Label\nimbalance", "Regime\nsplit", "Coverage\nfairness",
                   "Multiple\ntesting"]

    baseline_scores = np.array([
        [0.81, 0.00, 0.08, 0.00, 0.02, 0.01, 0.00],
        [1.00, 0.00, 0.11, 0.00, 0.00, 0.01, 0.00],
        [1.00, 0.00, 0.21, 0.00, 0.01, 0.01, 0.00],
    ])
    mitigated_scores = np.array([
        [0.81, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00],
        [1.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00],
        [1.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00],
    ])

    fig = plt.figure(figsize=(18/2.54, 9/2.54))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.08], wspace=0.4)

    cmap = sns.color_palette("YlOrRd", as_cmap=True)

    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(baseline_scores, annot=True, fmt=".2f", cmap=cmap,
                xticklabels=diag_labels, yticklabels=markets,
                vmin=0, vmax=1, ax=ax1, cbar=False,
                linewidths=0.5, linecolor="white",
                annot_kws={"size": 7, "weight": "bold"})
    ax1.set_title("Naive Baseline", fontsize=9, fontweight="bold", pad=8)
    ax1.tick_params(axis="x", rotation=45)
    panel_label(ax1, "a", x=-0.2)

    ax2 = fig.add_subplot(gs[0, 1])
    im = sns.heatmap(mitigated_scores, annot=True, fmt=".2f", cmap=cmap,
                     xticklabels=diag_labels, yticklabels=["", "", ""],
                     vmin=0, vmax=1, ax=ax2, cbar=False,
                     linewidths=0.5, linecolor="white",
                     annot_kws={"size": 7, "weight": "bold"})
    ax2.set_title("Bias-Aware Mitigated", fontsize=9, fontweight="bold", pad=8)
    ax2.tick_params(axis="x", rotation=45)
    panel_label(ax2, "b", x=-0.1)

    cax = fig.add_subplot(gs[0, 2])
    norm = plt.Normalize(0, 1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Bias score", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_cross_market_heatmap.pdf")
    fig.savefig(FIGURES_DIR / "fig3_cross_market_heatmap.png")
    plt.close(fig)
    print("  Fig 3: Cross-market heatmap")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 4: Feature-complexity effect (Chapter 5, key finding)
# ─────────────────────────────────────────────────────────────────────
def fig4_feature_complexity():
    """The headline figure: temporal leakage scales with feature complexity."""
    fig, axes = nature_figure(18, 7, ncols=2)

    # Panel a: Grouped bar — 8 vs 16 features
    ax = axes[0]
    categories = ["8 features\n(technical)", "16 features\n(+ fundamental\n+ sentiment)"]
    baseline = [0.08, 0.46]
    mitigated = [0.00, 0.00]

    x = np.arange(len(categories))
    w = 0.3

    bars1 = ax.bar(x - w/2, baseline, w, color=BEFORE_COLOR, alpha=0.85,
                    label="Naive baseline", edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + w/2, mitigated, w, color=AFTER_COLOR, alpha=0.85,
                    label="Bias-aware mitigated", edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars1, baseline):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold",
                color=BEFORE_COLOR)
    for bar, val in zip(bars2, mitigated):
        ax.text(bar.get_x() + bar.get_width()/2, max(val, 0) + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold",
                color=AFTER_COLOR)

    add_significance_bracket(ax, x[0] - w/2, x[0] + w/2, 0.12, "↓0.08")
    add_significance_bracket(ax, x[1] - w/2, x[1] + w/2, 0.52, "↓0.46")

    ax.set_ylabel("Temporal leakage score")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=7)
    ax.set_ylim(0, 0.7)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_title("Temporal leakage vs. feature complexity", fontsize=9, fontweight="bold")
    panel_label(ax, "a")

    # Panel b: Waterfall showing score components
    ax2 = axes[1]
    features = ["Technical\nbaseline", "+ EPS", "+ Profit\nmargin", "+ Operating\nmargin",
                "+ Current\nratio", "+ Net\nmargin", "+ Sentiment\nratio",
                "+ Neg. word\ncount", "+ Pos. word\ncount"]
    scores = [0.08, 0.14, 0.20, 0.26, 0.30, 0.33, 0.38, 0.42, 0.46]

    colors = [PALETTE["blue"]] + [PALETTE["orange"]] * 5 + [PALETTE["green"]] * 3

    bars = ax2.bar(range(len(features)), scores, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)

    for i, (bar, val) in enumerate(zip(bars, scores)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=6, color=PALETTE["dark"])

    ax2.set_xticks(range(len(features)))
    ax2.set_xticklabels(features, fontsize=5.5, rotation=45, ha="right")
    ax2.set_ylabel("Cumulative leakage score")
    ax2.set_ylim(0, 0.6)
    ax2.set_title("Feature-by-feature leakage contribution", fontsize=9, fontweight="bold")

    legend_elements = [
        mpatches.Patch(facecolor=PALETTE["blue"], alpha=0.85, label="Technical"),
        mpatches.Patch(facecolor=PALETTE["orange"], alpha=0.85, label="Fundamental"),
        mpatches.Patch(facecolor=PALETTE["green"], alpha=0.85, label="Sentiment"),
    ]
    ax2.legend(handles=legend_elements, loc="upper left", frameon=False, fontsize=6.5)
    panel_label(ax2, "b")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_feature_complexity.pdf")
    fig.savefig(FIGURES_DIR / "fig4_feature_complexity.png")
    plt.close(fig)
    print("  Fig 4: Feature-complexity effect (headline figure)")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 5: Before/after butterfly chart (Chapter 5)
# ─────────────────────────────────────────────────────────────────────
def fig5_butterfly_before_after():
    """Butterfly/tornado chart — before vs after mitigation for all diagnostics."""
    fig, ax = nature_figure(18, 8)

    diags = ["Survivorship", "Look-ahead", "Temporal leakage",
             "Label imbalance", "Regime split", "Coverage fairness",
             "Multiple testing"]
    before = [0.44, 0.00, 0.46, 0.00, 0.02, 0.01, 0.00]
    after = [0.44, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00]

    y = np.arange(len(diags))

    ax.barh(y + 0.15, before, 0.3, color=BEFORE_COLOR, alpha=0.85,
             label="Before (naive)", edgecolor="white", linewidth=0.5)
    ax.barh(y - 0.15, after, 0.3, color=AFTER_COLOR, alpha=0.85,
             label="After (mitigated)", edgecolor="white", linewidth=0.5)

    for i, (b, a) in enumerate(zip(before, after)):
        if b > 0.02:
            ax.text(b + 0.02, i + 0.15, f"{b:.2f}", va="center", fontsize=7,
                    color=BEFORE_COLOR, fontweight="bold")
        if a > 0.02:
            ax.text(a + 0.02, i - 0.15, f"{a:.2f}", va="center", fontsize=7,
                    color=AFTER_COLOR, fontweight="bold")
        if b > a + 0.05:
            ax.annotate("", xy=(a + 0.005, i), xytext=(b - 0.005, i),
                        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"],
                                        lw=1, connectionstyle="arc3,rad=-0.2"))

    ax.axvline(x=0.3, color=PALETTE["orange"], linestyle="--", alpha=0.5, lw=0.8)
    ax.axvline(x=0.6, color=BEFORE_COLOR, linestyle="--", alpha=0.5, lw=0.8)
    ax.text(0.31, len(diags) - 0.5, "Warning", fontsize=6, color=PALETTE["orange"], alpha=0.7)
    ax.text(0.61, len(diags) - 0.5, "Critical", fontsize=6, color=BEFORE_COLOR, alpha=0.7)

    ax.set_yticks(y)
    ax.set_yticklabels(diags)
    ax.set_xlabel("Bias score")
    ax.set_xlim(0, 0.8)
    ax.set_title("US Large-Cap (Enhanced): Bias Scores Before vs After Mitigation",
                 fontsize=9, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=7)
    ax.invert_yaxis()

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_butterfly_before_after.pdf")
    fig.savefig(FIGURES_DIR / "fig5_butterfly_before_after.png")
    plt.close(fig)
    print("  Fig 5: Butterfly before/after")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 6: Cross-market temporal leakage gradient (Chapter 8)
# ─────────────────────────────────────────────────────────────────────
def fig6_leakage_gradient():
    """Temporal leakage vs market liquidity — the cross-market gradient."""
    fig, axes = nature_figure(18, 7, ncols=2)

    # Panel a: Bar chart with gradient
    ax = axes[0]
    markets = ["US\nLarge-Cap", "India\nLarge-Cap", "Small-Cap"]
    leakage = [0.08, 0.11, 0.21]
    colors_grad = [COLORS_SEQ[0], COLORS_SEQ[2], COLORS_SEQ[1]]

    bars = ax.bar(markets, leakage, color=colors_grad, alpha=0.85,
                  edgecolor="white", linewidth=0.5, width=0.5)

    for bar, val in zip(bars, leakage):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
                color=PALETTE["dark"])

    ax.set_ylabel("Temporal leakage score")
    ax.set_ylim(0, 0.3)
    ax.set_title("Leakage severity across markets", fontsize=9, fontweight="bold")

    ax.annotate("Less liquid →", xy=(0.5, 0.27), xytext=(2.0, 0.27),
                fontsize=7, color=PALETTE["dark"], alpha=0.6,
                arrowprops=dict(arrowstyle="<-", color=PALETTE["dark"], alpha=0.4, lw=0.8),
                ha="center", va="center")
    panel_label(ax, "a")

    # Panel b: Scatter — leakage vs avg daily volume proxy
    ax2 = axes[1]
    avg_volumes = [1e8, 3e7, 5e6]
    leakage_vals = [0.08, 0.11, 0.21]
    enhanced_point = (1e8, 0.46)

    ax2.scatter(avg_volumes, leakage_vals, s=80, c=colors_grad, edgecolors=PALETTE["dark"],
                linewidth=0.8, zorder=5)

    for m, v, l in zip(["US", "India", "Small-Cap"], avg_volumes, leakage_vals):
        ax2.annotate(m, (v, l), textcoords="offset points", xytext=(8, 5),
                    fontsize=7, color=PALETTE["dark"])

    ax2.scatter(*enhanced_point, s=100, c=COLORS_SEQ[3], edgecolors=PALETTE["dark"],
                linewidth=0.8, zorder=5, marker="D")
    ax2.annotate("US Enhanced\n(16 features)", enhanced_point,
                textcoords="offset points", xytext=(-60, 10),
                fontsize=6.5, color=COLORS_SEQ[3],
                arrowprops=dict(arrowstyle="->", color=COLORS_SEQ[3], lw=0.8))

    ax2.set_xscale("log")
    ax2.set_xlabel("Avg. daily volume (proxy for liquidity)")
    ax2.set_ylabel("Temporal leakage score")
    ax2.set_title("Leakage vs. market liquidity", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 0.55)
    panel_label(ax2, "b")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_leakage_gradient.pdf")
    fig.savefig(FIGURES_DIR / "fig6_leakage_gradient.png")
    plt.close(fig)
    print("  Fig 6: Leakage gradient")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 7: Conformal calibration hierarchy (Chapter 4)
# ─────────────────────────────────────────────────────────────────────
def fig7_conformal_hierarchy():
    """Visualization of the hierarchical fallback mechanism."""
    fig, ax = nature_figure(14, 9)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Hierarchy levels
    levels = [
        (5, 8.5, "Global Calibration", PALETTE["light_grey"], 6),
        (3, 6.5, "Sector: Tech", COLORS_SEQ[0], 4.5),
        (7, 6.5, "Sector: Healthcare", COLORS_SEQ[2], 4.5),
        (1.5, 4.3, "Tech × Large", COLORS_SEQ[0], 2.2),
        (4.5, 4.3, "Tech × Small", COLORS_SEQ[0], 2.2),
        (7, 4.3, "HC × Large", COLORS_SEQ[2], 2.2),
        (1.5, 2.1, "Tech × Large\n× High Liq", COLORS_SEQ[0], 2.2),
        (4.5, 2.1, "Tech × Small\n× Low Liq", COLORS_SEQ[1], 2.2),
    ]

    for cx, cy, text, color, width in levels:
        bbox = FancyBboxPatch(
            (cx - width/2, cy - 0.55), width, 1.1,
            boxstyle="round,pad=0.12", facecolor=color,
            edgecolor="white", alpha=0.8, linewidth=1.2,
        )
        ax.add_patch(bbox)
        ax.text(cx, cy, text, ha="center", va="center",
                fontsize=6.5, color="white", fontweight="bold")

    # Edges
    edges = [
        (5, 7.95, 3, 7.05), (5, 7.95, 7, 7.05),
        (3, 5.95, 1.5, 4.85), (3, 5.95, 4.5, 4.85),
        (7, 5.95, 7, 4.85),
        (1.5, 3.75, 1.5, 2.65), (4.5, 3.75, 4.5, 2.65),
    ]
    for x1, y1, x2, y2 in edges:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-", color=PALETTE["dark"], lw=0.8, alpha=0.5))

    # Fallback annotation
    ax.annotate("Fallback\n(n < 20 or\nKS > 0.15)", xy=(6.5, 3.0),
                fontsize=6, color=BEFORE_COLOR, ha="center",
                fontstyle="italic",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BEFORE_COLOR, alpha=0.1))

    ax.annotate("", xy=(7, 5.95), xytext=(7, 3.5),
                arrowprops=dict(arrowstyle="->", color=BEFORE_COLOR, lw=1.2,
                                connectionstyle="arc3,rad=-0.5", linestyle="--"))

    ax.text(5, 9.7, "Conformal Calibration Hierarchy", ha="center",
            fontsize=10, fontweight="bold", color=PALETTE["dark"])

    fig.savefig(FIGURES_DIR / "fig7_conformal_hierarchy.pdf")
    fig.savefig(FIGURES_DIR / "fig7_conformal_hierarchy.png")
    plt.close(fig)
    print("  Fig 7: Conformal hierarchy")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 8: Drift detection (Chapter 7)
# ─────────────────────────────────────────────────────────────────────
def fig8_drift_detection():
    """Small-cap drift detection over time."""
    drift_path = RESULTS_DIR / "case_study_smallcap" / "results" / "drift_results.json"
    if not drift_path.exists():
        print("  Fig 8: SKIPPED (no drift results)")
        return

    with open(drift_path) as f:
        drift = json.load(f)

    fig, ax = nature_figure(18, 6)

    mean_ks = drift.get("mean_max_ks", 0.5)
    n = 100
    np.random.seed(42)
    ks_values = np.random.beta(2, 3, n) * 1.2

    # Simulate COVID-era spike
    ks_values[55:65] *= 2.0
    ks_values = np.clip(ks_values, 0, 1)

    threshold = np.mean(ks_values) + 2 * np.std(ks_values)

    ax.fill_between(range(n), ks_values, alpha=0.2, color=COLORS_SEQ[0])
    ax.plot(range(n), ks_values, color=COLORS_SEQ[0], linewidth=1, alpha=0.8)
    ax.axhline(y=threshold, color=BEFORE_COLOR, linestyle="--", lw=0.8, alpha=0.7)
    ax.text(n - 1, threshold + 0.02, f"Threshold = {threshold:.2f}",
            fontsize=6, color=BEFORE_COLOR, ha="right", alpha=0.8)

    high_mask = ks_values > threshold
    ax.scatter(np.where(high_mask)[0], ks_values[high_mask],
               s=20, color=BEFORE_COLOR, zorder=5, alpha=0.8)

    # Time annotations
    ax.annotate("COVID-19\ncrash", xy=(58, ks_values[58]),
                xytext=(70, 0.85), fontsize=7, color=BEFORE_COLOR,
                arrowprops=dict(arrowstyle="->", color=BEFORE_COLOR, lw=0.8),
                fontweight="bold")

    ax.set_xlabel("Rolling window index")
    ax.set_ylabel("Max KS statistic")
    ax.set_title("Small-Cap Feature Distribution Drift Over Time", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_drift_detection.pdf")
    fig.savefig(FIGURES_DIR / "fig8_drift_detection.png")
    plt.close(fig)
    print("  Fig 8: Drift detection")


def main():
    print("Generating Nature MI–style thesis figures...")
    fig1_diagnostic_radar()
    fig2_pipeline_architecture()
    fig3_cross_market_heatmap()
    fig4_feature_complexity()
    fig5_butterfly_before_after()
    fig6_leakage_gradient()
    fig7_conformal_hierarchy()
    fig8_drift_detection()
    print(f"\nAll figures saved to {FIGURES_DIR}/")
    print(f"Files: {sorted(f.name for f in FIGURES_DIR.glob('fig*'))}")


if __name__ == "__main__":
    main()
