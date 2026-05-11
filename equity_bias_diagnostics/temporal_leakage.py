"""Temporal-leakage measurement: compares random CV vs purged CV performance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class TemporalLeakageDiagnostic:
    name = "temporal_leakage"

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        X = np.asarray(dataset.features)
        y = np.asarray(dataset.labels)

        if len(X) < 100:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "too few samples"},
                recommendation="Need at least 100 samples for temporal leakage test.",
            )

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]

        if len(X) < 100:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "too few finite samples"},
                recommendation="Check for NaN/Inf in features.",
            )

        est = model if model is not None else LogisticRegression(max_iter=500, random_state=0)

        random_cv = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        random_scores = cross_val_score(est, X, y, cv=random_cv, scoring="balanced_accuracy")
        random_mean = float(random_scores.mean())

        purged_scores = self._purged_cv_score(est, X, y)
        purged_mean = float(np.mean(purged_scores))

        gap = random_mean - purged_mean
        score = max(0.0, min(1.0, gap / 0.15))

        return DiagnosticResult(
            name=self.name,
            score=score,
            details={
                "random_cv_score": round(random_mean, 4),
                "purged_cv_score": round(purged_mean, 4),
                "gap": round(gap, 4),
                "n_splits": self.n_splits,
                "n_samples": len(X),
            },
            recommendation=(
                "Switch all CV to PurgedKFold with embargo = label horizon."
            ),
        )

    def _purged_cv_score(self, estimator, X, y):
        n = len(X)
        embargo = max(1, int(n * self.embargo_pct))
        fold_size = n // self.n_splits
        scores = []

        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = min((i + 1) * fold_size, n)

            purge_start = max(0, test_start - embargo)
            purge_end = min(n, test_end + embargo)

            train_mask = np.ones(n, dtype=bool)
            train_mask[purge_start:purge_end] = False

            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_start:test_end], y[test_start:test_end]

            if len(X_train) < 10 or len(X_test) < 10:
                continue

            from sklearn.base import clone
            est = clone(estimator)
            est.fit(X_train, y_train)
            pred = est.predict(X_test)
            from sklearn.metrics import balanced_accuracy_score
            scores.append(balanced_accuracy_score(y_test, pred))

        return scores if scores else [0.5]
