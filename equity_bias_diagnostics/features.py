"""Feature engineering with timestamping for look-ahead prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_features(prices: pd.DataFrame, decision_date_col: str = "date") -> pd.DataFrame:
    """Compute technical features from OHLCV data. Every feature uses only past data.

    Args:
        prices: DataFrame with columns [date, ticker, open, high, low, close, volume].
        decision_date_col: Column name for the decision timestamp.

    Returns:
        DataFrame with features and a feature_computation_time column
        (always <= decision_date to prevent look-ahead).
    """
    df = prices.sort_values(["ticker", "date"]).copy()
    grouped = df.groupby("ticker")

    close = grouped["close"]
    volume = grouped["volume"]

    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)
    df["vol_20d"] = close.pct_change(1).transform(lambda x: x.rolling(20, min_periods=10).std())
    df["mom_60d"] = close.pct_change(60)
    df["vol_ratio"] = volume.transform(lambda x: x / x.rolling(20, min_periods=5).mean())
    df["rsi_14"] = close.transform(_rsi)
    df["ma_cross"] = close.transform(
        lambda x: x.rolling(20, min_periods=10).mean() / x.rolling(50, min_periods=20).mean()
    )

    df["feature_computation_time"] = df[decision_date_col]

    feature_cols = [
        "ret_1d", "ret_5d", "ret_20d", "vol_20d",
        "mom_60d", "vol_ratio", "rsi_14", "ma_cross",
    ]

    result = df[["date", "ticker"] + feature_cols + ["feature_computation_time"]].copy()
    result = result.dropna(subset=feature_cols, how="all")
    return result


def compute_labels(
    prices: pd.DataFrame, horizon: int = 5, label_type: str = "direction"
) -> pd.DataFrame:
    """Compute forward-looking labels.

    Args:
        prices: DataFrame with [date, ticker, close].
        horizon: Number of trading days forward.
        label_type: "direction" (binary up/down) or "return" (continuous).

    Returns:
        DataFrame with [date, ticker, label, label_horizon_end].
    """
    df = prices.sort_values(["ticker", "date"]).copy()

    df["future_ret"] = df.groupby("ticker")["close"].pct_change(horizon).shift(-horizon)

    if label_type == "direction":
        df["label"] = (df["future_ret"] > 0).astype(int)
    else:
        df["label"] = df["future_ret"]

    df["label_horizon_end"] = df.groupby("ticker")["date"].shift(-horizon)
    result = df[["date", "ticker", "label", "label_horizon_end"]].dropna()
    return result


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_20d", "vol_20d",
    "mom_60d", "vol_ratio", "rsi_14", "ma_cross",
]
