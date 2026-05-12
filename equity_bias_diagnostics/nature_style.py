"""Nature Machine Intelligence–inspired figure styling.

Color palette, typography, and layout conventions matching
high-impact journal standards.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Nature MI color palette — accessible, muted, professional
PALETTE = {
    "blue": "#3B7DD8",
    "red": "#E64B35",
    "green": "#4DBBD5",
    "orange": "#F39B7F",
    "purple": "#8491B4",
    "yellow": "#F0E442",
    "grey": "#7E6148",
    "dark": "#2C3E50",
    "light_grey": "#B8B8B8",
    "bg": "#FFFFFF",
    "grid": "#E8E8E8",
}

COLORS_SEQ = [
    PALETTE["blue"], PALETTE["red"], PALETTE["green"],
    PALETTE["orange"], PALETTE["purple"], PALETTE["grey"],
]

BEFORE_COLOR = "#E64B35"
AFTER_COLOR = "#3B7DD8"
NEUTRAL_COLOR = "#B8B8B8"


def apply_nature_style():
    """Apply Nature MI journal style globally."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": False,
    })


def panel_label(ax, label, x=-0.12, y=1.08):
    """Add Nature-style panel label (a, b, c...) to axes."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left")


def add_significance_bracket(ax, x1, x2, y, text="*", lw=0.8):
    """Add significance bracket between two bars."""
    ax.plot([x1, x1, x2, x2], [y, y + 0.02, y + 0.02, y], lw=lw, c=PALETTE["dark"])
    ax.text((x1 + x2) / 2, y + 0.025, text, ha="center", va="bottom",
            fontsize=8, color=PALETTE["dark"])


def nature_figure(width_cm=18, height_cm=12, ncols=1, nrows=1, **kwargs):
    """Create a figure with Nature MI dimensions (single or double column)."""
    w_inch = width_cm / 2.54
    h_inch = height_cm / 2.54
    fig, axes = plt.subplots(nrows, ncols, figsize=(w_inch, h_inch), **kwargs)
    return fig, axes
