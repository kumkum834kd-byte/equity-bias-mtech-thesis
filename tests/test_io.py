"""Tests for dataset IO and feature engineering."""

import numpy as np
import pandas as pd
import pytest

from equity_bias_diagnostics.features import FEATURE_COLS, compute_features, compute_labels
from equity_bias_diagnostics.types import Dataset


def _make_mock_prices(n_tickers=3, n_days=100, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_days)
    records = []
    for t in range(n_tickers):
        ticker = f"TICK{t}"
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0005, 0.02)
            price *= 1 + ret
            records.append({
                "date": d, "ticker": ticker,
                "open": price * (1 + rng.normal(0, 0.005)),
                "high": price * (1 + abs(rng.normal(0, 0.01))),
                "low": price * (1 - abs(rng.normal(0, 0.01))),
                "close": price,
                "volume": int(rng.uniform(1e5, 1e7)),
            })
    return pd.DataFrame(records)


def test_compute_features_shape():
    prices = _make_mock_prices(n_tickers=3, n_days=100)
    features = compute_features(prices)
    assert "ret_1d" in features.columns
    assert "feature_computation_time" in features.columns
    assert len(features) > 0
    for col in FEATURE_COLS:
        assert col in features.columns


def test_compute_labels_direction():
    prices = _make_mock_prices(n_tickers=2, n_days=100)
    labels = compute_labels(prices, horizon=5)
    assert "label" in labels.columns
    assert "label_horizon_end" in labels.columns
    assert set(labels["label"].unique()).issubset({0, 1})
    assert len(labels) < len(prices)


def test_feature_timestamps_no_lookahead():
    prices = _make_mock_prices(n_tickers=2, n_days=100)
    features = compute_features(prices)
    assert (features["feature_computation_time"] <= features["date"]).all()
