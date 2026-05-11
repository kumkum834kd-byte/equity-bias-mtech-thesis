"""Regime-conditional performance split: detects strategies that degrade under specific regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class RegimeSplitDiagnostic:
    name = "regime_split"

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        merged = dataset._merged
        if merged is None or len(merged) < 200:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "insufficient data for regime analysis"},
                recommendation="Need at least 200 samples for regime-split analysis.",
            )

        feature_names = dataset.metadata.get("feature_names", None)
        X = np.asarray(dataset.features)
        y = np.asarray(dataset.labels)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]
        merged_clean = merged[mask].copy()

        if len(X) < 200:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "insufficient clean data"},
                recommendation="Check for NaN/Inf in features.",
            )

        daily_vol = merged_clean.groupby("date")["ret_1d"].std() if "ret_1d" in merged_clean.columns else None

        if daily_vol is not None and len(daily_vol) > 20:
            vol_median = daily_vol.median()
            high_vol_dates = set(daily_vol[daily_vol > vol_median].index)
            regime_mask = merged_clean["date"].isin(high_vol_dates).values
        else:
            n = len(X)
            regime_mask = np.arange(n) >= n // 2

        est = model if model is not None else LogisticRegression(max_iter=500, random_state=0)

        try:
            est_clone = clone(est)
        except Exception:
            est_clone = LogisticRegression(max_iter=500, random_state=0)

        train_size = int(len(X) * 0.6)
        est_clone.fit(X[:train_size], y[:train_size])
        preds = est_clone.predict(X[train_size:])
        y_test = y[train_size:]
        regime_test = regime_mask[train_size:]

        if regime_test.sum() < 20 or (~regime_test).sum() < 20:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "insufficient samples per regime"},
                recommendation="Need more data per regime for meaningful analysis.",
            )

        high_vol_acc = balanced_accuracy_score(y_test[regime_test], preds[regime_test])
        low_vol_acc = balanced_accuracy_score(y_test[~regime_test], preds[~regime_test])
        aggregate_acc = balanced_accuracy_score(y_test, preds)

        gap = abs(high_vol_acc - low_vol_acc)
        score = gap / max(aggregate_acc, 0.01)
        score = min(1.0, score)

        return DiagnosticResult(
            name=self.name,
            score=float(score),
            details={
                "high_vol_accuracy": round(float(high_vol_acc), 4),
                "low_vol_accuracy": round(float(low_vol_acc), 4),
                "aggregate_accuracy": round(float(aggregate_acc), 4),
                "performance_gap": round(float(gap), 4),
                "n_high_vol": int(regime_test.sum()),
                "n_low_vol": int((~regime_test).sum()),
            },
            recommendation=(
                "Train regime-conditional models or report per-regime metrics. "
                "If the strategy works only in one regime, label it appropriately."
            ),
        )
