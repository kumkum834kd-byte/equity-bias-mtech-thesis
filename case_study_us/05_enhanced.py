"""US Large-Cap Case Study — Step 5: Enhanced with Kaggle real data.

Uses 16 features (8 technical + 5 fundamental + 3 sentiment),
larger ticker universe, and proper GICS sector classifications.
Compares enhanced baseline vs enhanced mitigated pipeline.
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
SEED = 0


def main():
    from equity_bias_diagnostics.io_enhanced import build_enhanced_dataset
    from equity_bias_diagnostics.audit import bias_audit
    from equity_bias_mitigation.pipeline import BiasAwarePipeline, NaiveBaselinePipeline
    from equity_bias_mitigation.backtest import CapacityAwareBacktester

    logger.info("Building enhanced US dataset (Kaggle: fundamentals + sentiment)...")
    ds = build_enhanced_dataset(
        "us_large_cap",
        include_delisted=True,
        include_fundamentals=True,
        include_sentiment=True,
    )
    logger.info(f"Enhanced dataset: {ds.n_tickers} tickers, {ds.features.shape} features")
    logger.info(f"Feature names: {ds.metadata['feature_names']}")

    # --- Naive baseline ---
    logger.info("Running enhanced naive baseline...")
    from xgboost import XGBClassifier

    X = np.asarray(ds.features, dtype=np.float64)
    y = np.asarray(ds.labels)
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]
    merged = ds._merged[mask].reset_index(drop=True) if ds._merged is not None else None

    train_size = int(len(X) * 0.7)
    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:], y[train_size:]

    model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        random_state=SEED, verbosity=0, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    test_merged = merged.iloc[train_size:].reset_index(drop=True) if merged is not None else None
    proba = model.predict_proba(X_test)[:, 1]
    signals = proba - 0.5

    signals_df = pd.DataFrame({
        "date": test_merged["date"].values if test_merged is not None else range(len(X_test)),
        "ticker": test_merged["ticker"].values if test_merged is not None else [f"T{i}" for i in range(len(X_test))],
        "signal": signals,
        "actual_return": test_merged["ret_5d"].values if test_merged is not None and "ret_5d" in test_merged.columns else y_test,
    })
    if test_merged is not None and "sector" in test_merged.columns:
        signals_df["sector"] = test_merged["sector"].values

    bt_free = CapacityAwareBacktester(cost_bps=0, slippage_bps=0, random_state=SEED)
    bt_real = CapacityAwareBacktester(cost_bps=10, slippage_bps=5, random_state=SEED)
    result_free = bt_free.run(signals_df)
    result_real = bt_real.run(signals_df)

    logger.info("Running bias audit on enhanced baseline...")
    baseline_report = bias_audit(model, ds)

    # --- Mitigated ---
    logger.info("Running enhanced mitigated pipeline...")
    pipeline = BiasAwarePipeline(
        n_splits=5, embargo_pct=0.02, label_horizon=5,
        cost_bps=10, slippage_bps=5,
        aggregation="median", alpha=0.1,
        run_intervention=False,
        random_state=SEED,
    )
    mitigated_result = pipeline.run(ds)

    # --- Save results ---
    enhanced_results = {
        "type": "enhanced_real_data",
        "data_source": "kaggle",
        "n_tickers": ds.n_tickers,
        "n_features": len(ds.metadata["feature_names"]),
        "feature_names": ds.metadata["feature_names"],
        "n_samples_total": int(len(X)),
        "n_train": train_size,
        "n_test": int(len(X_test)),
        "baseline": {
            "sharpe_frictionless": result_free.sharpe_ratio,
            "sharpe_realistic": result_real.sharpe_ratio,
            "max_drawdown": result_real.max_drawdown,
            "bias_scores": {r.name: round(r.score, 4) for r in baseline_report.results},
            "overall_risk": round(baseline_report.overall_risk_score, 4),
        },
        "mitigated": {
            "sharpe_realistic": mitigated_result.backtest_result.sharpe_ratio if mitigated_result.backtest_result else None,
            "sharpe_ci": list(mitigated_result.backtest_result.sharpe_ci) if mitigated_result.backtest_result else None,
            "max_drawdown": mitigated_result.backtest_result.max_drawdown if mitigated_result.backtest_result else None,
            "bias_scores": {r.name: round(r.score, 4) for r in mitigated_result.bias_report.results} if mitigated_result.bias_report else {},
            "overall_risk": round(mitigated_result.bias_report.overall_risk_score, 4) if mitigated_result.bias_report else None,
            "n_audit_records": len(mitigated_result.audit_records),
        },
        "comparison": {},
    }

    # Compute deltas
    for diag_name in enhanced_results["baseline"]["bias_scores"]:
        before = enhanced_results["baseline"]["bias_scores"][diag_name]
        after = enhanced_results["mitigated"]["bias_scores"].get(diag_name, 0)
        enhanced_results["comparison"][diag_name] = {
            "before": before, "after": after,
            "delta": round(before - after, 4),
        }

    with open(RESULTS_DIR / "enhanced_results.json", "w") as f:
        json.dump(enhanced_results, f, indent=2, default=str)

    # Summary CSV
    rows = [{"diagnostic": n, **v} for n, v in enhanced_results["comparison"].items()]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "enhanced_summary.csv", index=False)

    logger.info("\n=== Enhanced US Case Study Results ===")
    logger.info(f"Dataset: {ds.n_tickers} tickers, {len(ds.metadata['feature_names'])} features")
    logger.info(f"Baseline Sharpe (frictionless): {result_free.sharpe_ratio}")
    logger.info(f"Baseline Sharpe (realistic):    {result_real.sharpe_ratio}")
    if mitigated_result.backtest_result:
        logger.info(f"Mitigated Sharpe (realistic):   {mitigated_result.backtest_result.sharpe_ratio}")
    logger.info(f"\nBias score comparison:")
    for name, scores in enhanced_results["comparison"].items():
        arrow = "↓" if scores["delta"] > 0 else "↑" if scores["delta"] < 0 else "="
        logger.info(f"  {name}: {scores['before']:.2f} → {scores['after']:.2f} ({arrow}{abs(scores['delta']):.2f})")

    logger.info(f"\nImprovement: 8 → 16 features, 50 → {ds.n_tickers} tickers, real fundamentals + sentiment")


if __name__ == "__main__":
    main()
