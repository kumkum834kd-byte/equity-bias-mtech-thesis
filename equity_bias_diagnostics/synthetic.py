"""Synthetic dataset factory with controlled bias injection for diagnostic testing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from equity_bias_diagnostics.features import FEATURE_COLS
from equity_bias_diagnostics.types import Dataset


def synthetic_dataset(
    bias_type: str,
    severity: float = 0.5,
    n_tickers: int = 100,
    n_days: int = 1000,
    seed: int = 0,
) -> Dataset:
    """Generate a synthetic equity-like dataset with a controlled bias.

    Args:
        bias_type: One of "clean", "survivorship", "lookahead", "temporal_leakage",
            "label_imbalance", "regime_split", "coverage_bias", "multiple_testing".
        severity: 0.0 = no bias, 1.0 = maximally biased.
        n_tickers: Number of synthetic tickers.
        n_days: Number of trading days.
        seed: Random seed for reproducibility.

    Returns:
        Dataset with controlled bias level.
    """
    rng = np.random.RandomState(seed)
    severity = max(0.0, min(1.0, severity))

    dates = pd.bdate_range("2015-01-01", periods=n_days)
    sectors = ["Tech", "Healthcare", "Finance", "Energy", "Consumer"]
    caps = ["large", "mid", "small"]

    tickers = [f"SYN{i:04d}" for i in range(n_tickers)]
    ticker_sectors = [sectors[i % len(sectors)] for i in range(n_tickers)]
    ticker_caps = [caps[i % len(caps)] for i in range(n_tickers)]

    match bias_type:
        case "clean":
            return _build_clean(rng, tickers, dates, ticker_sectors, ticker_caps, n_tickers, n_days)
        case "survivorship":
            return _build_survivorship(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case "lookahead":
            return _build_lookahead(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case "temporal_leakage":
            return _build_temporal_leakage(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case "label_imbalance":
            return _build_label_imbalance(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case "regime_split":
            return _build_regime_split(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case "coverage_bias":
            return _build_coverage_bias(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case "multiple_testing":
            return _build_multiple_testing(rng, tickers, dates, ticker_sectors, ticker_caps, severity, n_tickers, n_days)
        case _:
            raise ValueError(f"Unknown bias_type: {bias_type}")


def _generate_base_prices(rng, tickers, dates, n_tickers, n_days):
    """Generate random-walk prices for all tickers."""
    records = []
    for i, ticker in enumerate(tickers):
        price = 50 + rng.uniform(0, 100)
        for j, date in enumerate(dates):
            ret = rng.normal(0.0003, 0.02)
            price *= 1 + ret
            price = max(price, 0.01)
            records.append({
                "date": date, "ticker": ticker,
                "open": price * (1 + rng.normal(0, 0.005)),
                "high": price * (1 + abs(rng.normal(0, 0.01))),
                "low": price * (1 - abs(rng.normal(0, 0.01))),
                "close": price,
                "volume": int(rng.uniform(1e5, 1e7)),
            })
    return pd.DataFrame(records)


def _compute_basic_features(prices_df, rng, n_features=8):
    """Compute features from prices (no look-ahead)."""
    grouped = prices_df.groupby("ticker")
    close = grouped["close"]

    prices_df = prices_df.copy()
    prices_df["ret_1d"] = close.pct_change(1)
    prices_df["ret_5d"] = close.pct_change(5)
    prices_df["ret_20d"] = close.pct_change(20)
    prices_df["vol_20d"] = close.pct_change(1).transform(lambda x: x.rolling(20, min_periods=5).std())
    prices_df["mom_60d"] = close.pct_change(60)
    prices_df["vol_ratio"] = grouped["volume"].transform(lambda x: x / x.rolling(20, min_periods=5).mean())
    prices_df["rsi_14"] = close.transform(_rsi_simple)
    prices_df["ma_cross"] = close.transform(
        lambda x: x.rolling(20, min_periods=5).mean() / x.rolling(50, min_periods=10).mean()
    )

    prices_df["feature_computation_time"] = prices_df["date"]
    return prices_df


def _rsi_simple(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _compute_labels(prices_df, horizon=5):
    """Forward-looking labels (direction)."""
    df = prices_df.copy()
    df["future_ret"] = df.groupby("ticker")["close"].pct_change(horizon).shift(-horizon)
    df["label"] = (df["future_ret"] > 0).astype(float)
    df["label_horizon_end"] = df.groupby("ticker")["date"].shift(-horizon)
    return df


def _make_dataset(prices_df, features_df, ticker_sectors, ticker_caps, tickers, dates, metadata_extra=None):
    """Assemble a Dataset from processed DataFrames."""
    feat_cols = FEATURE_COLS
    merged = features_df.dropna(subset=feat_cols + ["label"])

    sector_df = pd.DataFrame({"ticker": tickers, "sector": ticker_sectors})
    cap_df = pd.DataFrame({"ticker": tickers, "cap_bucket": ticker_caps})

    merged = merged.merge(sector_df, on="ticker", how="left")
    merged = merged.merge(cap_df, on="ticker", how="left")

    ticker_info = prices_df.groupby("ticker").agg(
        first_date=("date", "min"),
        last_date=("date", "max"),
        n_days=("date", "count"),
    ).reset_index()

    timestamps = pd.DatetimeIndex(sorted(merged["date"].unique()))

    feature_timestamps = pd.DataFrame({
        "feature_name": feat_cols,
        "uses_future_data": [False] * len(feat_cols),
    })

    metadata = {
        "n_tickers": len(tickers),
        "tickers": tickers,
        "sector_info": sector_df.copy(),
        "feature_names": feat_cols,
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    return Dataset(
        prices=prices_df,
        features=merged[feat_cols].values,
        labels=merged["label"].reset_index(drop=True),
        timestamps=timestamps,
        metadata=metadata,
        feature_timestamps=feature_timestamps,
        ticker_info=ticker_info,
        _merged=merged.reset_index(drop=True),
    )


def _build_clean(rng, tickers, dates, sectors, caps, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)

    delist_rate = 0.03
    span_years = n_days / 252
    n_to_delist = int(n_tickers * (1 - (1 - delist_rate) ** span_years))
    if n_to_delist > 0:
        dead_tickers = rng.choice(tickers, size=min(n_to_delist, n_tickers - 10), replace=False)
        for t in dead_tickers:
            death_day = rng.randint(n_days // 4, 3 * n_days // 4)
            death_date = dates[death_day]
            prices = prices[~((prices["ticker"] == t) & (prices["date"] > death_date))]

    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)
    remaining_tickers = prices["ticker"].unique().tolist()
    remaining_sectors = [sectors[tickers.index(t)] if t in tickers else "Unknown" for t in remaining_tickers]
    remaining_caps = [caps[tickers.index(t)] if t in tickers else "Unknown" for t in remaining_tickers]
    return _make_dataset(prices, features, remaining_sectors, remaining_caps,
                         remaining_tickers, dates,
                         {"bias_type": "clean", "severity": 0.0, "delist_rate": delist_rate})


def _build_survivorship(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)

    n_to_remove = int(n_tickers * 0.3 * severity)
    if n_to_remove > 0:
        dead_tickers = rng.choice(tickers, size=n_to_remove, replace=False)
        for t in dead_tickers:
            death_day = rng.randint(n_days // 4, 3 * n_days // 4)
            death_date = dates[death_day]
            prices = prices[~((prices["ticker"] == t) & (prices["date"] > death_date))]

        if severity > 0.5:
            prices = prices[~prices["ticker"].isin(dead_tickers)]

    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)
    remaining_tickers = prices["ticker"].unique().tolist()
    remaining_sectors = [sectors[tickers.index(t)] if t in tickers else "Unknown" for t in remaining_tickers]
    remaining_caps = [caps[tickers.index(t)] if t in tickers else "Unknown" for t in remaining_tickers]
    return _make_dataset(prices, features, remaining_sectors, remaining_caps,
                         remaining_tickers, dates,
                         {"bias_type": "survivorship", "severity": severity,
                          "original_tickers": tickers, "delist_rate": 0.05})


def _build_lookahead(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)
    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)

    n_leak_features = max(1, int(len(FEATURE_COLS) * severity))
    leak_cols = FEATURE_COLS[:n_leak_features]

    for col in leak_cols:
        future_info = features.groupby("ticker")["close"].pct_change(5).shift(-5)
        features[col] = features[col] + severity * future_info.fillna(0) * 10

    features["feature_computation_time"] = features["date"] + pd.Timedelta(days=int(5 * severity))

    ft = pd.DataFrame({
        "feature_name": FEATURE_COLS,
        "uses_future_data": [col in leak_cols for col in FEATURE_COLS],
    })

    ds = _make_dataset(prices, features, sectors, caps, tickers, dates,
                       {"bias_type": "lookahead", "severity": severity})
    ds.feature_timestamps = ft
    return ds


def _build_temporal_leakage(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)
    features = _compute_basic_features(prices, rng)

    overlap = int(20 * severity)
    features["future_ret"] = features.groupby("ticker")["close"].pct_change(5).shift(-5)
    features["label"] = (features["future_ret"] > 0).astype(float)

    if overlap > 0:
        for col in FEATURE_COLS[:3]:
            autocorr_signal = features.groupby("ticker")[col].transform(
                lambda x: x.rolling(overlap, min_periods=1).mean()
            )
            features[col] = features[col] * (1 - severity * 0.5) + autocorr_signal * severity * 0.5

    features["label_horizon_end"] = features.groupby("ticker")["date"].shift(-5)
    return _make_dataset(prices, features, sectors, caps, tickers, dates,
                         {"bias_type": "temporal_leakage", "severity": severity,
                          "label_overlap_days": overlap})


def _build_label_imbalance(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)
    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)

    target_sector = "Tech"
    mask = features["ticker"].isin([t for t, s in zip(tickers, sectors) if s == target_sector])

    if severity > 0:
        flip_prob = severity * 0.8
        flip_mask = mask & (rng.random(len(features)) < flip_prob)
        features.loc[flip_mask, "label"] = 1.0

    return _make_dataset(prices, features, sectors, caps, tickers, dates,
                         {"bias_type": "label_imbalance", "severity": severity,
                          "imbalanced_sector": target_sector})


def _build_regime_split(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)
    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)

    mid_point = n_days // 2
    regime_dates = dates[mid_point:]

    regime_mask = features["date"].isin(regime_dates)

    if severity > 0:
        noise_scale = severity * 2
        for col in FEATURE_COLS:
            features.loc[regime_mask, col] += rng.normal(0, noise_scale, regime_mask.sum())
        flip_prob = severity * 0.4
        flip_mask = regime_mask & (rng.random(len(features)) < flip_prob)
        features.loc[flip_mask, "label"] = 1 - features.loc[flip_mask, "label"]

    vol_series = features.groupby("date")["ret_1d"].std().reset_index()
    vol_series.columns = ["date", "daily_vol"]
    vol_median = vol_series["daily_vol"].median()
    vol_series["regime"] = np.where(vol_series["daily_vol"] > vol_median, "high_vol", "low_vol")

    return _make_dataset(prices, features, sectors, caps, tickers, dates,
                         {"bias_type": "regime_split", "severity": severity,
                          "regime_info": vol_series})


def _build_coverage_bias(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)
    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)

    favored_sector = "Tech"
    favored_mask = features["ticker"].isin(
        [t for t, s in zip(tickers, sectors) if s == favored_sector]
    )

    if severity > 0:
        signal_strength = severity * 0.5
        future_ret = features.groupby("ticker")["close"].pct_change(5).shift(-5)
        features.loc[favored_mask, FEATURE_COLS[0]] += signal_strength * future_ret[favored_mask].fillna(0)

    return _make_dataset(prices, features, sectors, caps, tickers, dates,
                         {"bias_type": "coverage_bias", "severity": severity,
                          "favored_sector": favored_sector})


def _build_multiple_testing(rng, tickers, dates, sectors, caps, severity, n_tickers, n_days):
    prices = _generate_base_prices(rng, tickers, dates, n_tickers, n_days)
    features = _compute_basic_features(prices, rng)
    features = _compute_labels(features)

    n_configs = int(10 + 490 * severity)
    config_scores = rng.normal(0.5, 0.03, n_configs)
    best_idx = np.argmax(config_scores)

    hp_log = pd.DataFrame({
        "config_id": range(n_configs),
        "cv_score": config_scores,
        "p_value": 1 - config_scores,
    })

    ds = _make_dataset(prices, features, sectors, caps, tickers, dates,
                       {"bias_type": "multiple_testing", "severity": severity,
                        "hyperparameter_log": hp_log,
                        "n_configs_tried": n_configs,
                        "best_config_id": int(best_idx),
                        "best_score": float(config_scores[best_idx])})
    return ds
