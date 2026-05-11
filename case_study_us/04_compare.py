"""US Large-Cap Case Study — Step 4: Side-by-side comparison."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from equity_bias_diagnostics.viz import plot_before_after

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"


def main():
    with open(RESULTS_DIR / "baseline_results.json") as f:
        baseline = json.load(f)
    with open(RESULTS_DIR / "baseline_bias_scores.json") as f:
        baseline_bias = json.load(f)
    with open(RESULTS_DIR / "mitigated_results.json") as f:
        mitigated = json.load(f)

    from equity_bias_diagnostics.types import BiasAuditReport, DiagnosticResult

    def _load_report(data):
        report = BiasAuditReport()
        for d in data["diagnostics"]:
            report.add_result(DiagnosticResult(
                name=d["name"], score=d["score"],
                threshold_warning=d.get("threshold_warning", 0.3),
                threshold_critical=d.get("threshold_critical", 0.6),
                details=d.get("details", {}),
                recommendation=d.get("recommendation", ""),
            ))
        return report

    before_report = _load_report(baseline_bias)
    after_report = _load_report(mitigated["bias_audit"])

    fig = plot_before_after(
        before_report, after_report,
        title="US Large-Cap: Bias Scores Before vs After Mitigation",
        save_path=RESULTS_DIR / "us_bias_comparison.png",
    )
    plt.close(fig)

    comparison = {
        "market": "us_large_cap",
        "baseline": {
            "sharpe_frictionless": baseline["frictionless"]["sharpe_ratio"],
            "sharpe_realistic": baseline["realistic_cost"]["sharpe_ratio"],
            "max_drawdown": baseline["realistic_cost"]["max_drawdown"],
        },
        "mitigated": {
            "sharpe_realistic": mitigated["backtest"].get("sharpe_ratio", 0),
            "sharpe_ci": mitigated["backtest"].get("sharpe_ci_95", [0, 0]),
            "max_drawdown": mitigated["backtest"].get("max_drawdown", 0),
        },
        "bias_scores": {},
    }

    for b_diag, m_diag in zip(baseline_bias["diagnostics"], mitigated["bias_audit"]["diagnostics"]):
        name = b_diag["name"]
        comparison["bias_scores"][name] = {
            "before": round(b_diag["score"], 4),
            "after": round(m_diag["score"], 4),
            "delta": round(b_diag["score"] - m_diag["score"], 4),
        }

    improved = sum(1 for v in comparison["bias_scores"].values() if v["delta"] >= 0.3)
    comparison["n_diagnostics_improved_by_0.3"] = improved

    with open(RESULTS_DIR / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    summary_rows = []
    for name, scores in comparison["bias_scores"].items():
        summary_rows.append({
            "diagnostic": name,
            "before": scores["before"],
            "after": scores["after"],
            "delta": scores["delta"],
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "results_summary.csv", index=False)

    logger.info("\n=== US Large-Cap Comparison ===")
    logger.info(f"Baseline Sharpe (frictionless): {comparison['baseline']['sharpe_frictionless']}")
    logger.info(f"Baseline Sharpe (realistic):    {comparison['baseline']['sharpe_realistic']}")
    logger.info(f"Mitigated Sharpe (realistic):   {comparison['mitigated']['sharpe_realistic']}")
    logger.info(f"\nBias score changes:")
    for name, scores in comparison["bias_scores"].items():
        arrow = "↓" if scores["delta"] > 0 else "↑" if scores["delta"] < 0 else "="
        logger.info(f"  {name}: {scores['before']:.2f} → {scores['after']:.2f} ({arrow}{abs(scores['delta']):.2f})")
    logger.info(f"\nDiagnostics improved by ≥0.3: {improved}/7")


if __name__ == "__main__":
    main()
