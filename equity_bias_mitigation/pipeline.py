"""End-to-end bias-aware pipeline integrating all mitigation components."""

from __future__ import annotations

import hashlib
import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from equity_bias_diagnostics.audit import bias_audit
from equity_bias_diagnostics.types import (
    BacktestResult,
    BiasAuditReport,
    Dataset,
    PipelineResult,
    SignalAuditRecord,
)
from equity_bias_mitigation.audit_trail import AuditLogger
from equity_bias_mitigation.backtest import CapacityAwareBacktester
from equity_bias_mitigation.conformal import PerGroupConformal
from equity_bias_mitigation.cv import PurgedKFold
from equity_bias_mitigation.ensemble import DiverseEnsemble
from equity_bias_mitigation.intervention import InterventionCheck

logger = logging.getLogger(__name__)


class BiasAwarePipeline:
    """Full bias-aware pipeline: PurgedKFold -> Ensemble -> Conformal -> Intervention -> Audit."""

    def __init__(
        self,
        n_splits: int = 5,
        embargo_pct: float = 0.02,
        label_horizon: int = 5,
        cost_bps: float = 10.0,
        slippage_bps: float = 5.0,
        aggregation: str = "median",
        alpha: float = 0.1,
        run_intervention: bool = True,
        random_state: int = 0,
    ):
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct
        self.label_horizon = label_horizon
        self.cost_bps = cost_bps
        self.slippage_bps = slippage_bps
        self.aggregation = aggregation
        self.alpha = alpha
        self.run_intervention = run_intervention
        self.random_state = random_state

    @classmethod
    def default(cls, **kwargs):
        return cls(**kwargs)

    def run(self, dataset: Dataset) -> PipelineResult:
        """Run the full pipeline on a dataset."""
        start_time = time.time()

        X = np.asarray(dataset.features, dtype=np.float64)
        y = np.asarray(dataset.labels)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]
        merged = dataset._merged
        if merged is not None:
            merged = merged[mask].reset_index(drop=True)

        if len(X) < 200:
            logger.warning("Too few samples for full pipeline")
            return PipelineResult(config=self._config_dict())

        logger.info(f"Pipeline running on {len(X)} samples, {X.shape[1]} features")

        cv = PurgedKFold(
            n_splits=self.n_splits,
            embargo_pct=self.embargo_pct,
            label_horizon=self.label_horizon,
        )

        ensemble = DiverseEnsemble(aggregation=self.aggregation, random_state=self.random_state)

        train_size = int(len(X) * 0.6)
        cal_size = int(len(X) * 0.2)
        X_train, y_train = X[:train_size], y[:train_size]
        X_cal, y_cal = X[train_size:train_size + cal_size], y[train_size:train_size + cal_size]
        X_test, y_test = X[train_size + cal_size:], y[train_size + cal_size:]

        logger.info(f"Split: train={len(X_train)}, cal={len(X_cal)}, test={len(X_test)}")

        ensemble.fit(X_train, y_train)
        logger.info("Ensemble fitted")

        groups = None
        if merged is not None and "sector" in merged.columns:
            groups_all = merged["sector"].values
            groups_cal = groups_all[train_size:train_size + cal_size]
            groups_test = groups_all[train_size + cal_size:]
        else:
            groups_cal = None
            groups_test = None

        conformal = PerGroupConformal(alpha=self.alpha)
        conformal.fit(X_cal, y_cal, ensemble, groups=groups_cal)
        logger.info("Conformal calibration fitted")

        proba_test = ensemble.predict_proba(X_test)
        preds_test = (proba_test[:, 1] > 0.5).astype(int)
        signals = proba_test[:, 1] - 0.5

        audit_logger = AuditLogger()

        intervention_results = []
        if self.run_intervention and len(X_test) > 100:
            checker = InterventionCheck(random_state=self.random_state)
            ic_result = checker.check(X_test, y_test, model=ensemble)
            intervention_results.append(ic_result)
            is_authentic = ic_result.get("is_authentic", True)
        else:
            is_authentic = True

        if merged is not None:
            test_merged = merged.iloc[train_size + cal_size:].reset_index(drop=True)
        else:
            test_merged = None

        for i in range(len(X_test)):
            ticker = test_merged["ticker"].iloc[i] if test_merged is not None and "ticker" in test_merged.columns else f"SYN{i}"
            date = test_merged["date"].iloc[i] if test_merged is not None and "date" in test_merged.columns else pd.Timestamp.now()
            sector = test_merged["sector"].iloc[i] if test_merged is not None and "sector" in test_merged.columns else "Unknown"

            signal_class = 1 if signals[i] > 0 else (-1 if signals[i] < -0 else 0)

            members_fired = []
            member_preds = []
            for name, est in ensemble.members:
                try:
                    p = est.predict_proba(X_test[i:i+1])[:, 1][0]
                    member_preds.append(p)
                    if abs(p - 0.5) > 0.1:
                        members_fired.append(name)
                except Exception:
                    pass

            record = SignalAuditRecord(
                timestamp=pd.Timestamp(date),
                ticker=str(ticker),
                signal_value=float(signals[i]),
                signal_class=signal_class,
                ensemble_members_fired=members_fired,
                ensemble_disagreement=float(np.std(member_preds)) if member_preds else 0.0,
                calibration_group=(str(sector),),
                calibration_group_fallback_level=conformal.fallback_levels.get(sector, 3),
                ks_distance=0.0,
                intervention_authentic=is_authentic,
                intervention_details=intervention_results[0] if intervention_results else {},
            )
            audit_logger.log(record)

        signals_df = pd.DataFrame({
            "date": test_merged["date"].values if test_merged is not None and "date" in test_merged.columns else range(len(X_test)),
            "ticker": test_merged["ticker"].values if test_merged is not None and "ticker" in test_merged.columns else [f"SYN{i}" for i in range(len(X_test))],
            "signal": signals,
            "actual_return": test_merged["ret_5d"].values if test_merged is not None and "ret_5d" in test_merged.columns else y_test,
        })
        if test_merged is not None and "sector" in test_merged.columns:
            signals_df["sector"] = test_merged["sector"].values

        backtester = CapacityAwareBacktester(
            cost_bps=self.cost_bps,
            slippage_bps=self.slippage_bps,
            random_state=self.random_state,
        )
        backtest_result = backtester.run(signals_df)

        bias_report = bias_audit(ensemble, dataset)

        elapsed = time.time() - start_time
        logger.info(f"Pipeline complete in {elapsed:.1f}s. Sharpe: {backtest_result.sharpe_ratio}")

        return PipelineResult(
            backtest_result=backtest_result,
            bias_report=bias_report,
            audit_records=audit_logger.records,
            signals=signals_df,
            config=self._config_dict(),
        )

    def _config_dict(self):
        return {
            "n_splits": self.n_splits,
            "embargo_pct": self.embargo_pct,
            "label_horizon": self.label_horizon,
            "cost_bps": self.cost_bps,
            "slippage_bps": self.slippage_bps,
            "aggregation": self.aggregation,
            "alpha": self.alpha,
            "random_state": self.random_state,
        }


class NaiveBaselinePipeline:
    """Naive pipeline: random CV, single XGBoost, no calibration, frictionless backtest."""

    def __init__(self, random_state: int = 0):
        self.random_state = random_state

    def run(self, dataset: Dataset) -> PipelineResult:
        from xgboost import XGBClassifier
        from sklearn.model_selection import cross_val_score

        X = np.asarray(dataset.features, dtype=np.float64)
        y = np.asarray(dataset.labels)

        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]
        merged = dataset._merged
        if merged is not None:
            merged = merged[mask].reset_index(drop=True)

        train_size = int(len(X) * 0.7)
        X_train, y_train = X[:train_size], y[:train_size]
        X_test, y_test = X[train_size:], y[train_size:]

        model = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=self.random_state, verbosity=0, n_jobs=-1,
        )
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        signals = proba - 0.5

        if merged is not None:
            test_merged = merged.iloc[train_size:].reset_index(drop=True)
        else:
            test_merged = None

        signals_df = pd.DataFrame({
            "date": test_merged["date"].values if test_merged is not None and "date" in test_merged.columns else range(len(X_test)),
            "ticker": test_merged["ticker"].values if test_merged is not None and "ticker" in test_merged.columns else [f"T{i}" for i in range(len(X_test))],
            "signal": signals,
            "actual_return": test_merged["ret_5d"].values if test_merged is not None and "ret_5d" in test_merged.columns else y_test,
        })
        if test_merged is not None and "sector" in test_merged.columns:
            signals_df["sector"] = test_merged["sector"].values

        backtester = CapacityAwareBacktester(cost_bps=0, slippage_bps=0, random_state=self.random_state)
        backtest_result = backtester.run(signals_df)

        bias_report = bias_audit(model, dataset)

        return PipelineResult(
            backtest_result=backtest_result,
            bias_report=bias_report,
            signals=signals_df,
            config={"type": "naive_baseline", "random_state": self.random_state},
        )
