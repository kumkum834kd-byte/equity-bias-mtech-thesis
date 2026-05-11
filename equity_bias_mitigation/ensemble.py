"""Diverse ensemble of architecturally distinct models with self-exclusion."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)


class DiverseEnsemble:
    """Ensemble of 4 architecturally distinct models for orthogonal error patterns."""

    def __init__(
        self,
        members: list[tuple[str, object]] | None = None,
        aggregation: str = "median",
        random_state: int = 0,
    ):
        self.aggregation = aggregation
        self.random_state = random_state
        self.members = members or self._default_members()
        self._fitted = False
        self._oof_residuals = None

    def _default_members(self):
        return [
            ("linear", LogisticRegression(max_iter=1000, random_state=self.random_state)),
            ("gbm", self._make_gbm()),
            ("rf", RandomForestClassifier(
                n_estimators=100, max_depth=8, random_state=self.random_state, n_jobs=-1
            )),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=500,
                random_state=self.random_state, early_stopping=True,
            )),
        ]

    def _make_gbm(self):
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                random_state=self.random_state, verbose=-1, n_jobs=-1,
            )
        except ImportError:
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                random_state=self.random_state, verbosity=0, n_jobs=-1,
            )

    @classmethod
    def default(cls, random_state: int = 0):
        return cls(random_state=random_state)

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]

        for name, est in self.members:
            try:
                if sample_weight is not None:
                    est.fit(X, y, sample_weight=sample_weight[mask])
                else:
                    est.fit(X, y)
            except Exception as e:
                logger.warning(f"Failed to fit {name}: {e}")

        self._fitted = True
        self._check_diversity(X, y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        per_member = self._collect_probas(X, exclude=None)
        return self._aggregate(per_member)

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int)

    def predict_proba_self_excluded(self, X, excluded_member: str):
        X = np.asarray(X, dtype=np.float64)
        per_member = self._collect_probas(X, exclude=excluded_member)
        return self._aggregate(per_member)

    def _collect_probas(self, X, exclude=None):
        probas = []
        for name, est in self.members:
            if name == exclude:
                continue
            try:
                p = est.predict_proba(X)
                if p.shape[1] == 1:
                    p = np.column_stack([1 - p, p])
                probas.append(p)
            except Exception:
                continue
        return np.stack(probas) if probas else np.zeros((1, len(X), 2))

    def _aggregate(self, per_member):
        if self.aggregation == "median":
            agg = np.median(per_member, axis=0)
        elif self.aggregation == "mean":
            agg = np.mean(per_member, axis=0)
        elif self.aggregation == "trimmed_mean":
            if per_member.shape[0] > 2:
                sorted_members = np.sort(per_member, axis=0)
                agg = np.mean(sorted_members[1:-1], axis=0)
            else:
                agg = np.mean(per_member, axis=0)
        else:
            agg = np.mean(per_member, axis=0)

        row_sums = agg.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        return agg / row_sums

    def _check_diversity(self, X, y):
        preds = []
        for name, est in self.members:
            try:
                p = est.predict_proba(X)[:, 1]
                preds.append(p)
            except Exception:
                continue

        if len(preds) < 2:
            return

        corr_matrix = np.corrcoef(np.array(preds))
        names = [n for n, _ in self.members[:len(preds)]]

        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                if abs(corr_matrix[i, j]) > 0.95:
                    logger.warning(
                        f"Ensemble diversity warning: {names[i]} and {names[j]} "
                        f"have correlation {corr_matrix[i, j]:.3f} — ensemble lacks diversity"
                    )

        self._diversity_matrix = corr_matrix
        self._diversity_names = names

    @property
    def member_names(self):
        return [name for name, _ in self.members]
