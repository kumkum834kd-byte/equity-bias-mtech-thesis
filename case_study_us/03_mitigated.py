"""US Large-Cap Case Study — Step 3: Bias-aware mitigated pipeline."""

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
    logger.info("Loading US large-cap dataset...")
    ds = load_dataset("us_large_cap")

    logger.info("Running bias-aware mitigated pipeline...")
    pipeline = BiasAwarePipeline(
        n_splits=5,
        embargo_pct=0.02,
        label_horizon=5,
        cost_bps=10,
        slippage_bps=5,
        aggregation="median",
        alpha=0.1,
        run_intervention=True,
        random_state=0,
    )
    result = pipeline.run(ds)

    bt = result.backtest_result
    results = {
        "pipeline": "bias_aware_mitigated",
        "market": "us_large_cap",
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
        logger.info(f"Mitigated Sharpe: {bt.sharpe_ratio} (CI: {bt.sharpe_ci})")
        logger.info(f"Max drawdown: {bt.max_drawdown}")

    if result.bias_report:
        logger.info(f"Overall risk: {result.bias_report.overall_risk_score:.2f}")
        for r in result.bias_report.results:
            logger.info(f"  {r.name}: {r.score:.2f} ({r.severity})")

    # Save audit trail
    from equity_bias_mitigation.audit_trail import AuditLogger
    audit_logger = AuditLogger()
    audit_logger.records = result.audit_records
    audit_logger.save_parquet(RESULTS_DIR / "audit_trail.parquet")

    logger.info(f"Audit trail: {len(result.audit_records)} records")


if __name__ == "__main__":
    main()
