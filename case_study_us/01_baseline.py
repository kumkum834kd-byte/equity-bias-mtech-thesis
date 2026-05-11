"""US Large-Cap Case Study — Step 1: Naive baseline pipeline."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from equity_bias_diagnostics.io import load_dataset
from equity_bias_mitigation.backtest import CapacityAwareBacktester

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
SEED = 0


def main():
    logger.info("Loading US large-cap dataset...")
    ds = load_dataset("us_large_cap")

    X = np.asarray(ds.features, dtype=np.float64)
    y = np.asarray(ds.labels)
    merged = ds._merged

    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]
    merged = merged[mask].reset_index(drop=True)

    logger.info(f"Dataset: {len(X)} samples, {X.shape[1]} features")

    train_size = int(len(X) * 0.7)
    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:], y[train_size:]
    test_merged = merged.iloc[train_size:].reset_index(drop=True)

    logger.info("Training naive XGBoost baseline (random CV, single model)...")
    model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        random_state=SEED, verbosity=0, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    signals = proba - 0.5

    signals_df = pd.DataFrame({
        "date": test_merged["date"].values,
        "ticker": test_merged["ticker"].values,
        "signal": signals,
        "actual_return": test_merged["ret_5d"].values if "ret_5d" in test_merged.columns else y_test,
    })
    if "sector" in test_merged.columns:
        signals_df["sector"] = test_merged["sector"].values

    logger.info("Running frictionless backtest (naive)...")
    backtester_free = CapacityAwareBacktester(cost_bps=0, slippage_bps=0, random_state=SEED)
    result_free = backtester_free.run(signals_df)

    logger.info("Running realistic-cost backtest (10 bps)...")
    backtester_real = CapacityAwareBacktester(cost_bps=10, slippage_bps=5, random_state=SEED)
    result_real = backtester_real.run(signals_df)

    results = {
        "pipeline": "naive_baseline",
        "market": "us_large_cap",
        "n_train": train_size,
        "n_test": len(X_test),
        "frictionless": result_free.summary(),
        "realistic_cost": result_real.summary(),
        "seed": SEED,
    }

    output_path = RESULTS_DIR / "baseline_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Frictionless Sharpe: {result_free.sharpe_ratio}")
    logger.info(f"Realistic Sharpe:    {result_real.sharpe_ratio}")
    logger.info(f"Results saved to {output_path}")

    import joblib
    joblib.dump(model, RESULTS_DIR / "baseline_model.joblib")


if __name__ == "__main__":
    main()
