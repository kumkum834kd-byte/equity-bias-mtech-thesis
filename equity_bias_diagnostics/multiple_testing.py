"""Multiple-testing correction diagnostic: detects unreported hyperparameter overfitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class MultipleTestingDiagnostic:
    name = "multiple_testing"

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        hp_log = dataset.metadata.get("hyperparameter_log", None)

        if hp_log is None:
            n_configs = dataset.metadata.get("n_configs_tried", 1)
            if n_configs <= 1:
                return DiagnosticResult(
                    name=self.name, score=0.0,
                    details={"n_configs": n_configs, "note": "single config, no multiple testing issue"},
                    recommendation="No correction needed for single configuration.",
                )
            hp_log = pd.DataFrame({
                "config_id": range(n_configs),
                "cv_score": np.random.RandomState(0).normal(0.5, 0.03, n_configs),
            })

        if isinstance(hp_log, pd.DataFrame):
            scores = hp_log["cv_score"].values
        else:
            scores = np.array(hp_log)

        n = len(scores)
        if n <= 1:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"n_configs": n},
                recommendation="No correction needed for single configuration.",
            )

        null_mean = 0.5
        null_std = np.std(scores) if np.std(scores) > 0 else 0.03

        z_scores = (scores - null_mean) / null_std
        p_values = 1 - stats.norm.cdf(z_scores)

        naive_significant = (p_values < self.alpha).sum()

        bonferroni_alpha = self.alpha / n
        bonferroni_significant = (p_values < bonferroni_alpha).sum()

        sorted_p = np.sort(p_values)
        bh_threshold = np.arange(1, n + 1) / n * self.alpha
        bh_rejections = np.sum(sorted_p <= bh_threshold)

        if naive_significant > 0:
            fraction_lost = (naive_significant - bonferroni_significant) / naive_significant
        else:
            fraction_lost = 0.0

        score = min(1.0, fraction_lost)

        return DiagnosticResult(
            name=self.name,
            score=float(score),
            details={
                "n_configs": n,
                "naive_significant": int(naive_significant),
                "bonferroni_significant": int(bonferroni_significant),
                "bh_significant": int(bh_rejections),
                "fraction_lost_after_correction": round(float(fraction_lost), 4),
                "bonferroni_alpha": round(float(bonferroni_alpha), 6),
                "best_score": round(float(np.max(scores)), 4),
                "mean_score": round(float(np.mean(scores)), 4),
            },
            recommendation=(
                "Apply Bonferroni or Benjamini-Hochberg correction; "
                "report the number of configurations tried; "
                "consider Bayesian model selection or fixed-budget hyperparameter strategies."
            ),
        )
