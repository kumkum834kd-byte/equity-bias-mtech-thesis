"""Visualization helpers for bias diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from equity_bias_diagnostics.types import BiasAuditReport


def plot_diagnostic_heatmap(
    reports: dict[str, BiasAuditReport],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of diagnostic scores across datasets."""
    datasets = list(reports.keys())
    if not datasets:
        return plt.figure()

    diag_names = [r.name for r in reports[datasets[0]].results]
    matrix = np.array([
        [r.score for r in reports[ds].results] for ds in datasets
    ])

    fig, ax = plt.subplots(figsize=(10, max(4, len(datasets) * 1.2)))
    sns.heatmap(
        matrix, annot=True, fmt=".2f", cmap="RdYlGn_r",
        xticklabels=diag_names, yticklabels=datasets,
        vmin=0, vmax=1, ax=ax,
    )
    ax.set_title("Bias Diagnostic Scores")
    ax.set_xlabel("Diagnostic")
    ax.set_ylabel("Dataset")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_before_after(
    before: BiasAuditReport,
    after: BiasAuditReport,
    title: str = "Bias Scores: Before vs After Mitigation",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Bar chart comparing before/after mitigation scores."""
    names = [r.name for r in before.results]
    before_scores = [r.score for r in before.results]
    after_scores = [r.score for r in after.results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width / 2, before_scores, width, label="Before (Naive)", color="#e74c3c", alpha=0.8)
    bars2 = ax.bar(x + width / 2, after_scores, width, label="After (Mitigated)", color="#2ecc71", alpha=0.8)

    ax.set_ylabel("Bias Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.3, color="orange", linestyle="--", alpha=0.5, label="Warning threshold")
    ax.axhline(y=0.6, color="red", linestyle="--", alpha=0.5, label="Critical threshold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_radar(
    report: BiasAuditReport,
    title: str = "Bias Radar",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Radar/spider chart of diagnostic scores."""
    names = [r.name for r in report.results]
    scores = [r.score for r in report.results]
    n = len(names)

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    scores_plot = scores + [scores[0]]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, scores_plot, alpha=0.25, color="#e74c3c")
    ax.plot(angles, scores_plot, "o-", color="#e74c3c", linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(names, size=9)
    ax.set_ylim(0, 1)
    ax.set_title(title, pad=20)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
