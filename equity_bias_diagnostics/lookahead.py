"""Look-ahead detection: finds features using future information."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class LookAheadDiagnostic:
    name = "lookahead_bias"

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        ft = dataset.feature_timestamps
        if ft is None or len(ft) == 0:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "no feature_timestamps available"},
                recommendation="Track computation_time per feature to enable look-ahead detection.",
            )

        if "uses_future_data" in ft.columns:
            n_leaking = ft["uses_future_data"].sum()
            total = len(ft)
            score = n_leaking / total if total > 0 else 0.0

            return DiagnosticResult(
                name=self.name,
                score=float(score),
                details={
                    "n_features": int(total),
                    "n_leaking": int(n_leaking),
                    "leaking_features": ft[ft["uses_future_data"]]["feature_name"].tolist(),
                },
                recommendation=(
                    "Re-engineer feature pipeline to track computation time per feature; "
                    "assert comp_time <= decision_time in unit tests."
                ),
            )

        merged = dataset._merged
        if merged is not None and "feature_computation_time" in merged.columns:
            violations = merged["feature_computation_time"] > merged["date"]
            n_violations = violations.sum()
            total = len(merged)
            fraction = n_violations / total if total > 0 else 0.0

            avg_days_ahead = 0.0
            if n_violations > 0:
                delta = (merged.loc[violations, "feature_computation_time"] -
                         merged.loc[violations, "date"]).dt.days
                avg_days_ahead = float(delta.mean())

            severity_weight = min(1.0, avg_days_ahead / 5.0) if avg_days_ahead > 0 else 0.0
            score = fraction * (1 + severity_weight) / 2

            return DiagnosticResult(
                name=self.name,
                score=min(1.0, float(score)),
                details={
                    "n_rows": int(total),
                    "n_violations": int(n_violations),
                    "fraction_violating": round(float(fraction), 4),
                    "avg_days_ahead": round(avg_days_ahead, 1),
                },
                recommendation=(
                    "Re-engineer feature pipeline to track computation time per feature; "
                    "assert comp_time <= decision_time in unit tests."
                ),
            )

        return DiagnosticResult(
            name=self.name, score=0.0,
            details={"note": "No timestamp data to check"},
            recommendation="Add feature_computation_time tracking to your feature pipeline.",
        )
