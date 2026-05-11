from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass
class DiagnosticResult:
    name: str
    score: float
    severity: str = ""
    threshold_warning: float = 0.3
    threshold_critical: float = 0.6
    details: dict = field(default_factory=dict)
    recommendation: str = ""

    def __post_init__(self):
        self.score = max(0.0, min(1.0, self.score))
        if self.score >= self.threshold_critical:
            self.severity = "critical"
        elif self.score >= self.threshold_warning:
            self.severity = "warning"
        else:
            self.severity = "clean"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "score": round(self.score, 4),
            "severity": self.severity,
            "threshold_warning": self.threshold_warning,
            "threshold_critical": self.threshold_critical,
            "details": self.details,
            "recommendation": self.recommendation,
        }


@dataclass
class Dataset:
    prices: pd.DataFrame
    features: pd.DataFrame
    labels: pd.Series
    timestamps: pd.DatetimeIndex
    metadata: dict = field(default_factory=dict)
    feature_timestamps: pd.DataFrame | None = None
    ticker_info: pd.DataFrame | None = None
    _merged: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def n_tickers(self) -> int:
        if "ticker" in self.prices.columns:
            return self.prices["ticker"].nunique()
        return self.metadata.get("n_tickers", 0)

    @property
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self.timestamps.min(), self.timestamps.max()

    @property
    def span_years(self) -> float:
        start, end = self.date_range
        return (end - start).days / 365.25


class Diagnostic(Protocol):
    name: str

    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult: ...


@dataclass
class BiasAuditReport:
    results: list[DiagnosticResult] = field(default_factory=list)
    overall_risk_score: float = 0.0
    severity_flags: list[str] = field(default_factory=list)

    def __post_init__(self):
        self._recompute()

    def _recompute(self):
        if self.results:
            self.overall_risk_score = max(r.score for r in self.results)
            self.severity_flags = [r.name for r in self.results if r.severity == "critical"]

    def add_result(self, result: DiagnosticResult):
        self.results.append(result)
        self._recompute()

    def to_markdown(self) -> str:
        lines = ["# Bias Audit Report\n"]
        lines.append(f"**Overall risk score:** {self.overall_risk_score:.2f}")
        if self.severity_flags:
            lines.append(f"**Critical flags:** {', '.join(self.severity_flags)}")
        lines.append("")
        lines.append("| Diagnostic | Score | Severity | Recommendation |")
        lines.append("|---|---|---|---|")
        for r in self.results:
            lines.append(f"| {r.name} | {r.score:.2f} | {r.severity} | {r.recommendation} |")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "overall_risk_score": round(self.overall_risk_score, 4),
                "severity_flags": self.severity_flags,
                "diagnostics": [r.to_dict() for r in self.results],
            },
            indent=2,
        )


@dataclass
class BacktestResult:
    cumulative_returns: pd.Series
    sharpe_ratio: float
    sharpe_ci: tuple[float, float] = (0.0, 0.0)
    max_drawdown: float = 0.0
    total_trades: int = 0
    avg_holding_days: float = 0.0
    per_sector_hit_rate: dict = field(default_factory=dict)
    total_cost_bps: float = 0.0
    capacity_adjusted_return: float = 0.0
    annual_return: float = 0.0

    def summary(self) -> dict:
        return {
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "sharpe_ci_95": [round(x, 4) for x in self.sharpe_ci],
            "max_drawdown": round(self.max_drawdown, 4),
            "annual_return": round(self.annual_return, 4),
            "total_trades": self.total_trades,
            "total_cost_bps": round(self.total_cost_bps, 2),
        }


@dataclass
class SignalAuditRecord:
    timestamp: pd.Timestamp
    ticker: str
    signal_value: float
    signal_class: int
    ensemble_members_fired: list[str] = field(default_factory=list)
    ensemble_disagreement: float = 0.0
    calibration_group: tuple = ()
    calibration_group_fallback_level: int = 0
    ks_distance: float = 0.0
    intervention_authentic: bool = True
    intervention_details: dict = field(default_factory=dict)
    feature_timestamps: dict = field(default_factory=dict)
    model_version_hash: str = ""
    pipeline_config_hash: str = ""


@dataclass
class PipelineResult:
    backtest_result: BacktestResult | None = None
    bias_report: BiasAuditReport | None = None
    audit_records: list[SignalAuditRecord] = field(default_factory=list)
    signals: pd.DataFrame | None = None
    config: dict = field(default_factory=dict)

    def config_hash(self) -> str:
        return hashlib.md5(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:8]
