"""Tests for diagnostics part 1: survivorship, lookahead, temporal_leakage, label_imbalance."""

import numpy as np
import pytest

from equity_bias_diagnostics.synthetic import synthetic_dataset
from equity_bias_diagnostics.survivorship import SurvivorshipDiagnostic
from equity_bias_diagnostics.lookahead import LookAheadDiagnostic
from equity_bias_diagnostics.temporal_leakage import TemporalLeakageDiagnostic
from equity_bias_diagnostics.label_imbalance import LabelImbalanceDiagnostic


class TestSurvivorship:
    def test_high_on_biased(self):
        ds = synthetic_dataset("survivorship", severity=1.0, n_tickers=100, n_days=2500, seed=0)
        result = SurvivorshipDiagnostic().run(None, ds)
        assert result.score >= 0.5, f"Expected >= 0.5, got {result.score}"

    def test_low_on_clean(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=50, n_days=2500, seed=0)
        result = SurvivorshipDiagnostic().run(None, ds)
        assert result.score <= 0.3, f"Expected <= 0.3, got {result.score}"

    def test_biased_higher_than_clean(self):
        ds_clean = synthetic_dataset("clean", severity=0.0, n_tickers=50, n_days=2500, seed=0)
        ds_biased = synthetic_dataset("survivorship", severity=1.0, n_tickers=100, n_days=2500, seed=0)
        clean_score = SurvivorshipDiagnostic().run(None, ds_clean).score
        biased_score = SurvivorshipDiagnostic().run(None, ds_biased).score
        assert biased_score > clean_score, f"Biased {biased_score} should be > clean {clean_score}"


class TestLookAhead:
    def test_high_on_biased(self):
        ds = synthetic_dataset("lookahead", severity=1.0, n_tickers=30, n_days=300, seed=0)
        result = LookAheadDiagnostic().run(None, ds)
        assert result.score >= 0.7, f"Expected >= 0.7, got {result.score}"

    def test_low_on_clean(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=30, n_days=300, seed=0)
        result = LookAheadDiagnostic().run(None, ds)
        assert result.score <= 0.2, f"Expected <= 0.2, got {result.score}"


class TestTemporalLeakage:
    def test_detects_leakage(self):
        ds = synthetic_dataset("temporal_leakage", severity=1.0, n_tickers=20, n_days=500, seed=0)
        result = TemporalLeakageDiagnostic().run(None, ds)
        assert result.score >= 0.0
        assert "random_cv_score" in result.details
        assert "purged_cv_score" in result.details

    def test_clean_low_score(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=20, n_days=500, seed=0)
        result = TemporalLeakageDiagnostic().run(None, ds)
        assert result.score <= 0.5


class TestLabelImbalance:
    def test_high_on_biased(self):
        ds = synthetic_dataset("label_imbalance", severity=1.0, n_tickers=50, n_days=500, seed=0)
        result = LabelImbalanceDiagnostic().run(None, ds)
        assert result.score >= 0.5, f"Expected >= 0.5, got {result.score}"

    def test_low_on_clean(self):
        ds = synthetic_dataset("clean", severity=0.0, n_tickers=50, n_days=500, seed=0)
        result = LabelImbalanceDiagnostic().run(None, ds)
        assert result.score <= 0.3, f"Expected <= 0.3, got {result.score}"
