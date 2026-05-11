"""Coverage-fairness analysis: detects concentrated bets on specific sectors/buckets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class CoverageFairnessDiagnostic:
    name = "coverage_fairness"

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        merged = dataset._merged
        if merged is None or "sector" not in merged.columns:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "no sector information"},
                recommendation="Add sector metadata for coverage-fairness analysis.",
            )

        X = np.asarray(dataset.features)
        y = np.asarray(dataset.labels)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]
        sectors_clean = merged.loc[mask, "sector"].values

        if len(X) < 200:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "insufficient data"},
                recommendation="Need more data for coverage analysis.",
            )

        est = model if model is not None else LogisticRegression(max_iter=500, random_state=0)

        try:
            est_clone = clone(est)
        except Exception:
            est_clone = LogisticRegression(max_iter=500, random_state=0)

        train_size = int(len(X) * 0.6)
        est_clone.fit(X[:train_size], y[:train_size])
        preds = est_clone.predict(X[train_size:])
        y_test = y[train_size:]
        sectors_test = sectors_clean[train_size:]

        per_group = {}
        precisions = []

        for sector in np.unique(sectors_test):
            sector_mask = sectors_test == sector
            if sector_mask.sum() < 20:
                continue

            y_s = y_test[sector_mask]
            p_s = preds[sector_mask]

            if len(np.unique(y_s)) < 2 or len(np.unique(p_s)) < 2:
                prec = 0.5
            else:
                prec = precision_score(y_s, p_s, zero_division=0.0)

            precisions.append(prec)
            per_group[sector] = {
                "n_samples": int(sector_mask.sum()),
                "precision": round(float(prec), 4),
                "hit_rate": round(float((y_s == p_s).mean()), 4),
            }

        if len(precisions) < 2:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "fewer than 2 groups with enough data"},
                recommendation="Need more diverse sector representation.",
            )

        mean_prec = np.mean(precisions)
        std_prec = np.std(precisions)
        cv = std_prec / max(mean_prec, 0.01)

        score = 1 / (1 + np.exp(-10 * (cv - 0.5)))

        return DiagnosticResult(
            name=self.name,
            score=float(score),
            details={
                "per_group": per_group,
                "mean_precision": round(float(mean_prec), 4),
                "std_precision": round(float(std_prec), 4),
                "coefficient_of_variation": round(float(cv), 4),
            },
            recommendation=(
                "Apply per-group conformal calibration (Mondrian); "
                "report per-group metrics; consider rebalancing confidence across groups."
            ),
        )
