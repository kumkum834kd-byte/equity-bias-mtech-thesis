"""India Large-Cap Case Study — Step 3: Bias-aware mitigated pipeline."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from equity_bias_diagnostics.io import load_dataset
from equity_bias_mitigation.pipeline import BiasAwarePipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    ds = load_dataset("india_large_cap")

    pipeline = BiasAwarePipeline(
        n_splits=5,
        embargo_pct=0.02,
        label_horizon=5,
        cost_bps=15,
        slippage_bps=10,
        aggregation="median",
        alpha=0.1,
        run_intervention=True,
        random_state=0,
    )
    result = pipeline.run(ds)

    bt = result.backtest_result
    results = {
        "pipeline": "bias_aware_mitigated",
        "market": "india_large_cap",
        "backtest": bt.summary() if bt else {},
        "bias_audit": {
            "overall_risk_score": result.bias_report.overall_risk_score if result.bias_report else None,
            "diagnostics": [r.to_dict() for r in result.bias_report.results] if result.bias_report else [],
        },
        "n_audit_records": len(result.audit_records),
        "config": result.config,
    }

    with open(RESULTS_DIR / "mitigated_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    if bt:
        logger.info(f"Mitigated Sharpe: {bt.sharpe_ratio}")
    if result.bias_report:
        for r in result.bias_report.results:
            logger.info(f"  {r.name}: {r.score:.2f} ({r.severity})")


if __name__ == "__main__":
    main()
