"""India Large-Cap Case Study — Step 4: Side-by-side comparison."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from equity_bias_diagnostics.types import BiasAuditReport, DiagnosticResult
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

    def _load_report(data):
        report = BiasAuditReport()
        for d in data["diagnostics"]:
            report.add_result(DiagnosticResult(
                name=d["name"], score=d["score"],
                details=d.get("details", {}),
                recommendation=d.get("recommendation", ""),
            ))
        return report

    before_report = _load_report(baseline_bias)
    after_report = _load_report(mitigated["bias_audit"])

    plot_before_after(
        before_report, after_report,
        title="India Large-Cap: Bias Scores Before vs After Mitigation",
        save_path=RESULTS_DIR / "india_bias_comparison.png",
    )

    comparison = {"market": "india_large_cap", "bias_scores": {}}
    for b, m in zip(baseline_bias["diagnostics"], mitigated["bias_audit"]["diagnostics"]):
        comparison["bias_scores"][b["name"]] = {
            "before": round(b["score"], 4),
            "after": round(m["score"], 4),
            "delta": round(b["score"] - m["score"], 4),
        }

    comparison["baseline_sharpe"] = baseline["realistic_cost"]["sharpe_ratio"]
    comparison["mitigated_sharpe"] = mitigated["backtest"].get("sharpe_ratio", 0)

    with open(RESULTS_DIR / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    rows = [{"diagnostic": n, **v} for n, v in comparison["bias_scores"].items()]
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "results_summary.csv", index=False)

    logger.info("India comparison saved.")
    for n, v in comparison["bias_scores"].items():
        logger.info(f"  {n}: {v['before']:.2f} → {v['after']:.2f}")


if __name__ == "__main__":
    main()
