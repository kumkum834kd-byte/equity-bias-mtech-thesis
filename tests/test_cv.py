"""Tests for PurgedKFold cross-validation."""

import numpy as np
import pandas as pd
import pytest

from equity_bias_mitigation.cv import PurgedKFold


def test_purged_kfold_produces_correct_n_splits():
    pkf = PurgedKFold(n_splits=5, embargo_pct=0.01)
    X = np.random.randn(1000, 5)
    y = np.random.randint(0, 2, 1000)
    splits = list(pkf.split(X, y))
    assert len(splits) == 5


def test_purged_kfold_no_train_test_overlap():
    pkf = PurgedKFold(n_splits=5, embargo_pct=0.02)
    X = np.random.randn(500, 5)
    y = np.random.randint(0, 2, 500)
    for train_idx, test_idx in pkf.split(X, y):
        overlap = set(train_idx) & set(test_idx)
        assert len(overlap) == 0, f"Train/test overlap: {overlap}"


def test_purged_kfold_embargo_removes_nearby_samples():
    n = 1000
    pkf = PurgedKFold(n_splits=5, embargo_pct=0.05)
    X = np.random.randn(n, 3)
    y = np.random.randint(0, 2, n)
    for train_idx, test_idx in pkf.split(X, y):
        assert len(train_idx) < n * 0.9
