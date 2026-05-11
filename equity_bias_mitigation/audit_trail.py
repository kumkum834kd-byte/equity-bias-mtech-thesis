"""Audit trail: per-signal logging for reproducibility and inspection."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from equity_bias_diagnostics.types import SignalAuditRecord

logger = logging.getLogger(__name__)


class AuditLogger:
    """Logs SignalAuditRecords to a list and optionally to disk."""

    def __init__(self):
        self.records: list[SignalAuditRecord] = []

    def log(self, record: SignalAuditRecord):
        self.records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "timestamp": r.timestamp,
                "ticker": r.ticker,
                "signal_value": r.signal_value,
                "signal_class": r.signal_class,
                "ensemble_members_fired": ",".join(r.ensemble_members_fired),
                "ensemble_disagreement": r.ensemble_disagreement,
                "calibration_group": str(r.calibration_group),
                "calibration_fallback_level": r.calibration_group_fallback_level,
                "ks_distance": r.ks_distance,
                "intervention_authentic": r.intervention_authentic,
                "model_version_hash": r.model_version_hash,
            }
            for r in self.records
        ])

    def save_parquet(self, path: str | Path):
        df = self.to_dataframe()
        if not df.empty:
            df.to_parquet(path, index=False)
            logger.info(f"Audit trail saved: {len(df)} records to {path}")

    def summary(self) -> dict:
        if not self.records:
            return {"n_records": 0}
        df = self.to_dataframe()
        return {
            "n_records": len(df),
            "n_authentic": int(df["intervention_authentic"].sum()),
            "n_flagged": int((~df["intervention_authentic"]).sum()),
            "mean_disagreement": round(float(df["ensemble_disagreement"].mean()), 4),
            "mean_ks_distance": round(float(df["ks_distance"].mean()), 4),
            "fallback_distribution": df["calibration_fallback_level"].value_counts().to_dict(),
        }
