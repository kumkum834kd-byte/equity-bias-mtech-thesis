"""Drift monitor: detects feature distribution shifts over time."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


class DriftMonitor:
    """Monitors feature-distribution drift using rolling KS tests."""

    def __init__(
        self,
        window_size: int = 60,
        step_size: int = 20,
        alpha: float = 0.05,
    ):
        self.window_size = window_size
        self.step_size = step_size
        self.alpha = alpha

    def detect_drift(
        self,
        features: np.ndarray,
        timestamps: np.ndarray | None = None,
        feature_names: list[str] | None = None,
    ) -> dict:
        """Detect feature distribution drift over time.

        Args:
            features: (n_samples, n_features) array.
            timestamps: Optional timestamp array for time-based windows.
            feature_names: Optional names for each feature.

        Returns:
            dict with drift periods, per-feature results, and regime changes.
        """
        features = np.asarray(features, dtype=np.float64)
        n_samples, n_features = features.shape

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]

        reference = features[:self.window_size]
        drift_results = []

        for start in range(self.window_size, n_samples - self.window_size, self.step_size):
            end = start + self.window_size
            current = features[start:end]

            per_feature = {}
            max_ks = 0
            n_drifting = 0

            for j in range(n_features):
                ref_col = reference[:, j]
                cur_col = current[:, j]

                ref_clean = ref_col[np.isfinite(ref_col)]
                cur_clean = cur_col[np.isfinite(cur_col)]

                if len(ref_clean) < 10 or len(cur_clean) < 10:
                    continue

                ks_stat, p_value = ks_2samp(ref_clean, cur_clean)
                per_feature[feature_names[j]] = {
                    "ks_stat": round(float(ks_stat), 4),
                    "p_value": round(float(p_value), 6),
                    "drifting": p_value < self.alpha,
                }
                max_ks = max(max_ks, ks_stat)
                if p_value < self.alpha:
                    n_drifting += 1

            drift_results.append({
                "window_start": start,
                "window_end": end,
                "timestamp_start": timestamps[start] if timestamps is not None else start,
                "timestamp_end": timestamps[min(end, len(timestamps) - 1)] if timestamps is not None else end,
                "max_ks": round(float(max_ks), 4),
                "n_features_drifting": n_drifting,
                "fraction_drifting": round(n_drifting / max(n_features, 1), 4),
                "per_feature": per_feature,
            })

        regime_changes = self._detect_regime_changes(drift_results)

        return {
            "n_windows": len(drift_results),
            "drift_windows": drift_results,
            "regime_changes": regime_changes,
            "summary": {
                "mean_max_ks": round(float(np.mean([d["max_ks"] for d in drift_results])), 4) if drift_results else 0,
                "n_regime_changes": len(regime_changes),
                "high_drift_fraction": round(
                    sum(1 for d in drift_results if d["fraction_drifting"] > 0.5) / max(len(drift_results), 1),
                    4
                ),
            },
        }

    def _detect_regime_changes(self, drift_results):
        if len(drift_results) < 3:
            return []

        ks_series = np.array([d["max_ks"] for d in drift_results])
        threshold = np.mean(ks_series) + 2 * np.std(ks_series)

        changes = []
        in_drift = False
        for i, d in enumerate(drift_results):
            if d["max_ks"] > threshold and not in_drift:
                in_drift = True
                changes.append({
                    "window_idx": i,
                    "window_start": d["window_start"],
                    "timestamp": d["timestamp_start"],
                    "max_ks": d["max_ks"],
                    "type": "drift_onset",
                })
            elif d["max_ks"] <= threshold and in_drift:
                in_drift = False
                changes.append({
                    "window_idx": i,
                    "window_start": d["window_start"],
                    "timestamp": d["timestamp_start"],
                    "max_ks": d["max_ks"],
                    "type": "drift_end",
                })

        return changes
