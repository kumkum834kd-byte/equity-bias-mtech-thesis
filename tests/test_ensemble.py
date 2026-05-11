"""Tests for DiverseEnsemble."""

import numpy as np
from sklearn.datasets import make_classification

from equity_bias_mitigation.ensemble import DiverseEnsemble


def test_ensemble_predict_shape():
    X, y = make_classification(n_samples=500, n_features=10, random_state=0)
    ens = DiverseEnsemble.default()
    ens.fit(X, y)
    proba = ens.predict_proba(X)
    assert proba.shape == (500, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=0.01)


def test_ensemble_self_exclusion():
    X, y = make_classification(n_samples=500, n_features=10, random_state=0)
    ens = DiverseEnsemble.default()
    ens.fit(X, y)
    proba_full = ens.predict_proba(X)
    proba_excl = ens.predict_proba_self_excluded(X, "linear")
    assert proba_excl.shape == (500, 2)
    assert not np.allclose(proba_full, proba_excl)


def test_ensemble_predict_binary():
    X, y = make_classification(n_samples=300, n_features=8, random_state=42)
    ens = DiverseEnsemble.default()
    ens.fit(X, y)
    preds = ens.predict(X)
    assert set(np.unique(preds)).issubset({0, 1})
