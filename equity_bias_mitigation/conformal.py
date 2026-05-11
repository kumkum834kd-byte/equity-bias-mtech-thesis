"""Per-group conformal calibration with hierarchical fallback."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


class PerGroupConformal:
    """Mondrian-style conformal calibration with hierarchical fallback.

    Provides per-group prediction intervals at level (1 - alpha).
    Falls back to parent groups when leaf groups have insufficient data
    or fail the KS-gate check.
    """

    def __init__(
        self,
        group_fn=None,
        alpha: float = 0.1,
        min_calibration_size: int = 20,
        ks_threshold: float = 0.15,
    ):
        self.group_fn = group_fn or (lambda x: ("global",))
        self.alpha = alpha
        self.min_calibration_size = min_calibration_size
        self.ks_threshold = ks_threshold
        self.quantiles = {}
        self.group_sizes = {}
        self.fallback_levels = {}
        self._global_quantile = None

    def fit(self, X_cal, y_cal, predictor, groups=None):
        """Fit conformal quantiles per group.

        Args:
            X_cal: Calibration features.
            y_cal: Calibration labels.
            predictor: Fitted model with predict_proba or predict method.
            groups: Array of group labels, or None to use group_fn.
        """
        X_cal = np.asarray(X_cal, dtype=np.float64)
        y_cal = np.asarray(y_cal)

        if hasattr(predictor, "predict_proba"):
            pred_cal = predictor.predict_proba(X_cal)[:, 1]
        else:
            pred_cal = predictor.predict(X_cal).astype(float)

        conformity_scores = np.abs(y_cal - pred_cal)

        if groups is None:
            groups = np.array([self.group_fn(x) for x in X_cal])

        global_q = np.quantile(conformity_scores, 1 - self.alpha)
        self._global_quantile = float(global_q)
        self._global_scores = conformity_scores

        unique_groups = np.unique(groups)

        for group in unique_groups:
            mask = groups == group
            group_scores = conformity_scores[mask]
            n = len(group_scores)

            self.group_sizes[group] = n

            if n < self.min_calibration_size:
                self.quantiles[group] = self._global_quantile
                self.fallback_levels[group] = 3
                continue

            ks_stat, _ = ks_2samp(group_scores, conformity_scores)

            if ks_stat > self.ks_threshold and n < self.min_calibration_size * 3:
                self.quantiles[group] = self._global_quantile
                self.fallback_levels[group] = 2
            else:
                q = np.quantile(group_scores, 1 - self.alpha)
                self.quantiles[group] = float(q)
                self.fallback_levels[group] = 0

        return self

    def predict_interval(self, X_test, predictor, groups=None):
        """Predict intervals for test samples.

        Returns:
            Array of (lower, upper, group, fallback_level) tuples.
        """
        X_test = np.asarray(X_test, dtype=np.float64)

        if hasattr(predictor, "predict_proba"):
            pred = predictor.predict_proba(X_test)[:, 1]
        else:
            pred = predictor.predict(X_test).astype(float)

        if groups is None:
            groups = np.array([self.group_fn(x) for x in X_test])

        results = []
        for i, (p, g) in enumerate(zip(pred, groups)):
            q = self.quantiles.get(g, self._global_quantile or 0.5)
            fallback = self.fallback_levels.get(g, 3)
            lower = max(0, p - q)
            upper = min(1, p + q)
            results.append((lower, upper, g, fallback))

        return results

    def empirical_coverage(self, X_test, y_test, predictor, groups=None):
        """Compute per-group empirical coverage."""
        X_test = np.asarray(X_test, dtype=np.float64)
        y_test = np.asarray(y_test)

        intervals = self.predict_interval(X_test, predictor, groups)

        if groups is None:
            groups = np.array([self.group_fn(x) for x in X_test])

        coverage_by_group = defaultdict(list)
        for i, (lower, upper, g, _) in enumerate(intervals):
            covered = lower <= y_test[i] <= upper
            coverage_by_group[g].append(covered)

        result = {}
        for g, covered in coverage_by_group.items():
            result[g] = {
                "coverage": float(np.mean(covered)),
                "n_samples": len(covered),
                "target": 1 - self.alpha,
            }

        return result
