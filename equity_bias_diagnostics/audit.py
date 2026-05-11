"""Top-level bias audit: runs all 7 diagnostics and produces a report."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from equity_bias_diagnostics.coverage_fairness import CoverageFairnessDiagnostic
from equity_bias_diagnostics.label_imbalance import LabelImbalanceDiagnostic
from equity_bias_diagnostics.lookahead import LookAheadDiagnostic
from equity_bias_diagnostics.multiple_testing import MultipleTestingDiagnostic
from equity_bias_diagnostics.regime_split import RegimeSplitDiagnostic
from equity_bias_diagnostics.survivorship import SurvivorshipDiagnostic
from equity_bias_diagnostics.temporal_leakage import TemporalLeakageDiagnostic
from equity_bias_diagnostics.types import BiasAuditReport, Dataset

logger = logging.getLogger(__name__)

ALL_DIAGNOSTICS = [
    SurvivorshipDiagnostic,
    LookAheadDiagnostic,
    TemporalLeakageDiagnostic,
    LabelImbalanceDiagnostic,
    RegimeSplitDiagnostic,
    CoverageFairnessDiagnostic,
    MultipleTestingDiagnostic,
]


def bias_audit(
    model,
    dataset: Dataset,
    metadata: dict | None = None,
    output_path: Path | None = None,
) -> BiasAuditReport:
    """Run all 7 diagnostics and produce a BiasAuditReport."""
    report = BiasAuditReport()

    for diag_cls in ALL_DIAGNOSTICS:
        diag = diag_cls()
        try:
            result = diag.run(model, dataset, metadata)
            report.add_result(result)
            logger.info(f"{result.name}: {result.score:.2f} ({result.severity})")
        except Exception as e:
            logger.error(f"{diag.name} failed: {e}")
            from equity_bias_diagnostics.types import DiagnosticResult
            report.add_result(DiagnosticResult(
                name=diag.name, score=0.0,
                details={"error": str(e)},
                recommendation=f"Diagnostic {diag.name} failed; investigate error.",
            ))

    if output_path:
        output_path = Path(output_path)
        md_path = output_path.with_suffix(".md")
        json_path = output_path.with_suffix(".json")

        md_path.write_text(report.to_markdown())
        json_path.write_text(report.to_json())
        logger.info(f"Report saved to {md_path} and {json_path}")

    return report
