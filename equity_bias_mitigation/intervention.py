"""Intervention-consistency checks for signal authenticity."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class InterventionCheck:
    """ICE-style permutation tests for signal authenticity.

    For each candidate signal, run:
      1. Permutation null on top-k important features: signal should weaken.
      2. Placebo null on bottom-k features: signal should remain stable.
      3. Time-shuffle null: if signal is robust to time shuffling, red flag.
    """

    def __init__(
        self,
        model=None,
        top_k: int = 3,
        n_perm: int = 30,
        alpha: float = 0.05,
        random_state: int = 0,
    ):
        self.model = model
        self.top_k = top_k
        self.n_perm = n_perm
        self.alpha = alpha
        self.rng = np.random.RandomState(random_state)

    def check(self, X, y, model=None):
        """Run intervention checks on the model's predictions.

        Args:
            X: Feature array (n_samples, n_features).
            y: True labels.
            model: Model to check (overrides self.model).

        Returns:
            dict with is_authentic, and per-test results.
        """
        model = model or self.model
        if model is None:
            return {"is_authentic": True, "error": "no model provided"}

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]

        if len(X) < 50:
            return {"is_authentic": True, "error": "too few samples"}

        importances = self._get_feature_importances(model, X)
        sorted_features = np.argsort(importances)[::-1]
        top_features = sorted_features[:self.top_k]
        bottom_features = sorted_features[-self.top_k:]

        baseline = self._score(model, X, y)

        top_perm_result = self._permutation_test(model, X, y, top_features, baseline)
        bottom_perm_result = self._permutation_test(model, X, y, bottom_features, baseline)
        time_shuffle_result = self._time_shuffle_test(model, X, y, baseline)

        top_drops = baseline - top_perm_result["mean_score"] > 2 * top_perm_result["std_score"]
        bottom_stable = abs(baseline - bottom_perm_result["mean_score"]) < 1 * bottom_perm_result["std_score"]
        time_sensitive = baseline - time_shuffle_result["mean_score"] > 1 * time_shuffle_result["std_score"]

        is_authentic = top_drops and bottom_stable and time_sensitive

        return {
            "is_authentic": bool(is_authentic),
            "baseline_score": round(float(baseline), 4),
            "top_k_permutation": {
                "features": top_features.tolist(),
                "mean_score": round(float(top_perm_result["mean_score"]), 4),
                "std_score": round(float(top_perm_result["std_score"]), 4),
                "signal_drops": bool(top_drops),
            },
            "bottom_k_permutation": {
                "features": bottom_features.tolist(),
                "mean_score": round(float(bottom_perm_result["mean_score"]), 4),
                "std_score": round(float(bottom_perm_result["std_score"]), 4),
                "signal_stable": bool(bottom_stable),
            },
            "time_shuffle": {
                "mean_score": round(float(time_shuffle_result["mean_score"]), 4),
                "std_score": round(float(time_shuffle_result["std_score"]), 4),
                "time_sensitive": bool(time_sensitive),
            },
        }

    def _get_feature_importances(self, model, X):
        if hasattr(model, "feature_importances_"):
            return model.feature_importances_
        if hasattr(model, "coef_"):
            return np.abs(model.coef_).flatten()
        return np.ones(X.shape[1]) / X.shape[1]

    def _score(self, model, X, y):
        from sklearn.metrics import balanced_accuracy_score
        pred = model.predict(X)
        return balanced_accuracy_score(y, pred)

    def _permutation_test(self, model, X, y, feature_indices, baseline):
        scores = []
        for _ in range(self.n_perm):
            X_perm = X.copy()
            for fi in feature_indices:
                X_perm[:, fi] = self.rng.permutation(X_perm[:, fi])
            scores.append(self._score(model, X_perm, y))
        return {"mean_score": np.mean(scores), "std_score": max(np.std(scores), 1e-6)}

    def _time_shuffle_test(self, model, X, y, baseline):
        scores = []
        window = min(30, len(X) // 5)
        for _ in range(self.n_perm):
            X_shuffled = X.copy()
            for start in range(0, len(X) - window, window):
                end = min(start + window, len(X))
                idx = self.rng.permutation(np.arange(start, end))
                X_shuffled[start:end] = X[idx]
            scores.append(self._score(model, X_shuffled, y))
        return {"mean_score": np.mean(scores), "std_score": max(np.std(scores), 1e-6)}
