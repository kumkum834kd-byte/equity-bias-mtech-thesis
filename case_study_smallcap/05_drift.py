"""Small-Cap Case Study — Step 5: Drift analysis."""

import json, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from equity_bias_diagnostics.io import load_dataset
from equity_bias_mitigation.drift import DriftMonitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
RESULTS_DIR = Path(__file__).parent / "results"

def main():
    ds = load_dataset("smallcap")
    X = np.asarray(ds.features, dtype=np.float64)
    mask = np.isfinite(X).all(axis=1)
    X_clean = X[mask]
    timestamps = ds._merged["date"].values[mask] if ds._merged is not None else None
    feature_names = ds.metadata.get("feature_names", None)

    monitor = DriftMonitor(window_size=60, step_size=20, alpha=0.05)
    results = monitor.detect_drift(X_clean, timestamps=timestamps, feature_names=feature_names)

    with open(RESULTS_DIR / "drift_results.json", "w") as f:
        json.dump(results["summary"], f, indent=2, default=str)

    logger.info(f"Drift summary: {results['summary']}")
    logger.info(f"Regime changes detected: {len(results['regime_changes'])}")

    if results["drift_windows"]:
        ks_values = [d["max_ks"] for d in results["drift_windows"]]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(ks_values, "-o", markersize=3)
        ax.set_xlabel("Window Index")
        ax.set_ylabel("Max KS Statistic")
        ax.set_title("Small-Cap Feature Distribution Drift Over Time")
        ax.axhline(y=np.mean(ks_values) + 2 * np.std(ks_values), color="r", linestyle="--", label="Regime change threshold")
        ax.legend()
        plt.tight_layout()
        fig.savefig(RESULTS_DIR / "drift_plot.png", dpi=150)
        plt.close(fig)

    for rc in results["regime_changes"]:
        logger.info(f"  {rc['type']} at window {rc['window_idx']}, KS={rc['max_ks']:.3f}")

if __name__ == "__main__":
    main()
