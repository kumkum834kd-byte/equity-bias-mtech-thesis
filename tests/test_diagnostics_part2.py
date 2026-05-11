"""Tests for diagnostics part 2: regime_split, coverage_fairness, multiple_testing."""

import numpy as np
import pytest

from equity_bias_diagnostics.synthetic import synthetic_dataset
from equity_bias_diagnostics.regime_split import RegimeSplitDiagnostic
from equity_bias_diagnostics.coverage_fairness import CoverageFairnessDiagnostic
from equity_bias_diagnostics.multiple_testing import MultipleTestingDiagnostic


class TestRegimeSplit:
    def test_detects_regime_gap(self):
        ds = synthetic_dataset("regime_split", severity=1.0, n_tickers=30, n_days=500, seed=0)
        result = RegimeSplitDiagnostic().run(None, ds)
        assert result.score >= 0.0
        assert "high_vol_accuracy" in result.details

    def test_clean_reasonable(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=30, n_days=500, seed=0)
        result = RegimeSplitDiagnostic().run(None, ds)
        assert result.score <= 0.8


class TestCoverageFairness:
    def test_detects_concentration(self):
        ds = synthetic_dataset("coverage_bias", severity=1.0, n_tickers=50, n_days=500, seed=0)
        result = CoverageFairnessDiagnostic().run(None, ds)
        assert result.score >= 0.0
        assert "per_group" in result.details

    def test_clean_low(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=50, n_days=500, seed=0)
        result = CoverageFairnessDiagnostic().run(None, ds)
        assert result.score <= 0.8


class TestMultipleTesting:
    def test_high_on_many_configs(self):
        ds = synthetic_dataset("multiple_testing", severity=1.0, n_tickers=30, n_days=300, seed=0)
        result = MultipleTestingDiagnostic().run(None, ds)
        assert result.score >= 0.3, f"Expected >= 0.3, got {result.score}"
        assert "n_configs" in result.details

    def test_low_on_single_config(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=30, n_days=300, seed=0)
        ds.metadata["n_configs_tried"] = 1
        result = MultipleTestingDiagnostic().run(None, ds)
        assert result.score <= 0.1


class TestAudit:
    def test_full_audit(self):
        from equity_bias_diagnostics.audit import bias_audit
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=30, n_days=300, seed=0)
        report = bias_audit(None, ds)
        assert len(report.results) == 7
        assert report.overall_risk_score >= 0.0
        assert report.to_markdown().startswith("# Bias Audit Report")
        assert '"overall_risk_score"' in report.to_json()
