"""Survivorship-bias diagnostic: detects datasets missing delisted securities."""

from __future__ import annotations

import numpy as np

from equity_bias_diagnostics.types import Dataset, DiagnosticResult


class SurvivorshipDiagnostic:
    name = "survivorship_bias"

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult:
        ticker_info = dataset.ticker_info
        if ticker_info is None or len(ticker_info) == 0:
            return DiagnosticResult(
                name=self.name, score=0.0,
                details={"error": "no ticker_info available"},
                recommendation="Provide ticker lifecycle data for survivorship analysis.",
            )

        end_date = ticker_info["last_date"].max()
        f_still_listed = (ticker_info["last_date"] == end_date).mean()

        span_years = dataset.span_years if dataset.span_years > 0 else 1.0
        delist_rate = dataset.metadata.get("delist_rate", 0.03)

        expected_surviving = (1 - delist_rate) ** span_years

        gap = f_still_listed - expected_surviving
        score = max(0.0, min(1.0, gap / 0.3))

        original_n = dataset.metadata.get("n_tickers", len(ticker_info))
        original_tickers = dataset.metadata.get("original_tickers", None)
        if original_tickers is not None:
            original_n = len(original_tickers)
        current_n = len(ticker_info)
        if original_n > current_n:
            removal_frac = 1 - current_n / original_n
            expected_removal = 1 - expected_surviving
            if removal_frac < expected_removal * 0.5:
                removal_score = max(0.0, min(1.0, (expected_removal - removal_frac) / 0.2))
                score = max(score, removal_score)

        return DiagnosticResult(
            name=self.name,
            score=score,
            details={
                "fraction_still_listed": round(float(f_still_listed), 4),
                "expected_surviving": round(float(expected_surviving), 4),
                "gap": round(float(gap), 4),
                "delist_rate_assumed": delist_rate,
                "span_years": round(span_years, 1),
                "n_tickers": len(ticker_info),
            },
            recommendation=(
                "Augment universe with delisted-security data from CRSP, NSE/BSE archives; "
                "if unavailable, disclose survivorship caveat in all results."
            ),
        )
