"""US Large-Cap Case Study — Step 2: Bias audit of naive baseline."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib

from equity_bias_diagnostics.audit import bias_audit
from equity_bias_diagnostics.io import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"


def main():
    logger.info("Loading US large-cap dataset and baseline model...")
    ds = load_dataset("us_large_cap")
    model = joblib.load(RESULTS_DIR / "baseline_model.joblib")

    logger.info("Running bias audit on naive baseline...")
    report = bias_audit(model, ds, output_path=RESULTS_DIR / "baseline_bias_audit")

    logger.info("\n" + report.to_markdown())

    results = {
        "pipeline": "naive_baseline",
        "market": "us_large_cap",
        "overall_risk_score": report.overall_risk_score,
        "severity_flags": report.severity_flags,
        "diagnostics": [r.to_dict() for r in report.results],
    }

    with open(RESULTS_DIR / "baseline_bias_scores.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Overall risk score: {report.overall_risk_score:.2f}")
    for r in report.results:
        logger.info(f"  {r.name}: {r.score:.2f} ({r.severity})")


if __name__ == "__main__":
    main()
