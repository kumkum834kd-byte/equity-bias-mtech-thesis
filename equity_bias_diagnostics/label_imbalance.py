"""Label-imbalance diagnostic: detects per-sector/per-bucket class distribution skew."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class LabelImbalanceDiagnostic:
    name = "label_imbalance"

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        merged = dataset._merged
        if merged is None or "sector" not in merged.columns:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "no sector information"},
                recommendation="Add sector metadata to enable label-imbalance analysis.",
            )

        labels = merged["label"]
        sectors = merged["sector"]

        ratios = []
        per_sector = {}

        for sector in sectors.unique():
            mask = sectors == sector
            sector_labels = labels[mask]
            if len(sector_labels) < 10:
                continue

            counts = sector_labels.value_counts(normalize=True)
            if len(counts) < 2:
                ratio = 10.0
            else:
                ratio = float(counts.max() / counts.min())

            ratios.append(ratio)
            per_sector[sector] = {
                "n_samples": int(mask.sum()),
                "class_ratio": round(ratio, 2),
                "class_distribution": {str(k): round(float(v), 4) for k, v in counts.items()},
            }

        if not ratios:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "no sectors with enough data"},
                recommendation="Need more data per sector for imbalance analysis.",
            )

        weighted_scores = [max(0.0, (r - 2) / 8) for r in ratios]
        avg_score = float(np.mean(weighted_scores))
        max_score = float(max(weighted_scores))
        combined_score = 0.5 * avg_score + 0.5 * max_score
        worst_ratio = max(ratios)
        worst_sector = max(per_sector, key=lambda s: per_sector[s]["class_ratio"])

        return DiagnosticResult(
            name=self.name,
            score=min(1.0, combined_score),
            details={
                "per_sector": per_sector,
                "worst_sector": worst_sector,
                "worst_ratio": round(worst_ratio, 2),
                "avg_ratio": round(float(np.mean(ratios)), 2),
            },
            recommendation=(
                "Apply class-weighting or per-bucket resampling; "
                "report per-bucket metrics rather than aggregate accuracy."
            ),
        )
