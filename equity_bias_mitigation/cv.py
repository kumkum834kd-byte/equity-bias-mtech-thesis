"""PurgedKFold: time-respecting cross-validation per Lopez de Prado ch.7."""

from __future__ import annotations

import numpy as np
import pandas as pd


class PurgedKFold:
    """Time-respecting k-fold CV that removes overlapping labels and adds embargo.

    For each test fold:
      - Removes training samples whose labels overlap the test period.
      - Adds an embargo gap after the test period to prevent leakage.
    """

    def __init__(
        self,
        n_splits: int = 5,
        embargo_pct: float = 0.01,
        label_horizon: int | None = None,
    ):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct
        self.label_horizon = label_horizon

    def split(self, X, y, t=None):
        """Generate (train_idx, test_idx) tuples respecting time ordering.

        Args:
            X: Feature array (n_samples, n_features).
            y: Label array (n_samples,).
            t: Timestamp index (n_samples,). If None, assumes data is already time-ordered.

        Yields:
            (train_indices, test_indices) tuples.
        """
        n = len(X)
        embargo = max(1, int(n * self.embargo_pct))
        if self.label_horizon:
            embargo = max(embargo, self.label_horizon)

        if t is not None:
            sort_idx = np.argsort(t)
        else:
            sort_idx = np.arange(n)

        fold_size = n // self.n_splits

        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = min((i + 1) * fold_size, n) if i < self.n_splits - 1 else n

            test_idx = sort_idx[test_start:test_end]

            purge_start = max(0, test_start - embargo)
            purge_end = min(n, test_end + embargo)

            train_mask = np.ones(n, dtype=bool)
            train_mask[purge_start:purge_end] = False

            train_idx = sort_idx[train_mask]

            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx

    def get_n_splits(self):
        return self.n_splits
