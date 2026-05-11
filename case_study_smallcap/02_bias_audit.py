"""Small-Cap Case Study — Step 2: Bias audit."""

import json, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
from equity_bias_diagnostics.audit import bias_audit
from equity_bias_diagnostics.io import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
RESULTS_DIR = Path(__file__).parent / "results"

def main():
    ds = load_dataset("smallcap")
    model = joblib.load(RESULTS_DIR / "baseline_model.joblib")
    report = bias_audit(model, ds, output_path=RESULTS_DIR / "baseline_bias_audit")
    results = {
        "pipeline": "naive_baseline", "market": "smallcap",
        "overall_risk_score": report.overall_risk_score,
        "diagnostics": [r.to_dict() for r in report.results],
    }
    with open(RESULTS_DIR / "baseline_bias_scores.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    for r in report.results:
        logging.info(f"  {r.name}: {r.score:.2f} ({r.severity})")

if __name__ == "__main__":
    main()
