"""Dataset I/O: download via yfinance, cache as parquet, load as Dataset objects."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

from equity_bias_diagnostics.features import FEATURE_COLS, compute_features, compute_labels
from equity_bias_diagnostics.types import Dataset

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

US_LARGE_CAP_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "BRK-B", "JPM", "JNJ", "V",
    "UNH", "PG", "HD", "MA", "DIS", "BAC", "XOM", "PFE", "CSCO", "VZ",
    "ADBE", "CRM", "CMCSA", "NFLX", "INTC", "KO", "PEP", "ABT", "WMT", "MRK",
    "TMO", "COST", "AVGO", "ACN", "MDT", "LLY", "NEE", "TXN", "UPS", "QCOM",
    "HON", "BMY", "ORCL", "PM", "IBM", "AMGN", "CVX", "LIN", "LOW", "SBUX",
]

INDIA_LARGE_CAP_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "ITC.NS",
    "LT.NS", "HCLTECH.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "SUNPHARMA.NS", "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "ULTRACEMCO.NS",
    "NESTLEIND.NS", "TECHM.NS", "NTPC.NS", "TATAMOTORS.NS", "POWERGRID.NS",
    "M&M.NS", "ONGC.NS", "JSWSTEEL.NS", "TATASTEEL.NS", "ADANIENT.NS",
    "HDFCLIFE.NS", "BAJAJFINSV.NS", "DIVISLAB.NS", "GRASIM.NS", "CIPLA.NS",
    "BPCL.NS", "DRREDDY.NS", "SBILIFE.NS", "INDUSINDBK.NS", "BRITANNIA.NS",
    "HEROMOTOCO.NS", "APOLLOHOSP.NS", "EICHERMOT.NS", "COALINDIA.NS", "TATACONSUM.NS",
    "UPL.NS", "HINDALCO.NS", "BAJAJ-AUTO.NS", "ADANIPORTS.NS", "LTIM.NS",
]

SMALLCAP_TICKERS = [
    "RAIN.NS", "EIDPARRY.NS", "JKLAKSHMI.NS", "ZENSARTECH.NS", "GRINDWELL.NS",
    "APLAPOLLO.NS", "CERA.NS", "FINEORG.NS", "KPRMILL.NS", "RATNAMANI.NS",
    "GARFIBRES.NS", "GPPL.NS", "ROUTE.NS", "HAPPSTMNDS.NS", "MASTEK.NS",
    "PERSISTENT.NS", "LTTS.NS", "TRENT.NS", "PGHL.NS", "HONAUT.NS",
    "VINATIORGA.NS", "LXCHEM.NS", "CLEAN.NS", "PNCINFRA.NS", "HEG.NS",
    "GRAPHITE.NS", "AAVAS.NS", "CANFINHOME.NS", "METROPOLIS.NS", "BLUEDART.NS",
    "IIFL.NS", "RADICO.NS", "VBL.NS", "JKCEMENT.NS", "CARBORUNIV.NS",
    "MINDACORP.NS", "TEAMLEASE.NS", "QUESS.NS", "ECLERX.NS", "BIRLASOFT.NS",
    "MPHASIS.NS", "CYIENT.NS", "SONACOMS.NS", "SUNDRMFAST.NS", "SUPRAJIT.NS",
    "TIMKEN.NS", "SCHAEFFLER.NS", "SKFINDIA.NS", "CUMMINSIND.NS", "THERMAX.NS",
]

MARKET_CONFIGS = {
    "us_large_cap": {
        "tickers": US_LARGE_CAP_TICKERS,
        "start": "2010-01-01",
        "end": "2023-12-31",
        "delist_rate": 0.02,
        "sector_source": "yfinance",
    },
    "india_large_cap": {
        "tickers": INDIA_LARGE_CAP_TICKERS,
        "start": "2010-01-01",
        "end": "2023-12-31",
        "delist_rate": 0.04,
        "sector_source": "yfinance",
    },
    "smallcap": {
        "tickers": SMALLCAP_TICKERS,
        "start": "2015-01-01",
        "end": "2023-12-31",
        "delist_rate": 0.08,
        "sector_source": "yfinance",
    },
}


def fetch_prices(
    tickers: list[str],
    start: str = "2010-01-01",
    end: str = "2023-12-31",
) -> pd.DataFrame:
    """Download OHLCV data via yfinance and return in long format."""
    logger.info(f"Downloading {len(tickers)} tickers from {start} to {end}")

    all_frames = []
    failed = []

    for ticker in tqdm(tickers, desc="Downloading"):
        try:
            data = yf.download(
                ticker, start=start, end=end,
                auto_adjust=True, progress=False, timeout=30,
            )
            if data.empty:
                failed.append(ticker)
                continue

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            data = data.reset_index()
            data.columns = [c.lower() for c in data.columns]
            data["ticker"] = ticker
            all_frames.append(data)
        except Exception as e:
            logger.warning(f"Failed to download {ticker}: {e}")
            failed.append(ticker)

    if failed:
        logger.warning(f"Failed tickers ({len(failed)}): {failed}")

    if not all_frames:
        raise RuntimeError("No data downloaded for any ticker")

    df = pd.concat(all_frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    return df


def fetch_sector_info(tickers: list[str]) -> pd.DataFrame:
    """Fetch sector and market cap info for tickers."""
    records = []
    for ticker in tqdm(tickers, desc="Fetching sector info"):
        try:
            info = yf.Ticker(ticker).info
            records.append({
                "ticker": ticker,
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap", 0),
            })
        except Exception:
            records.append({
                "ticker": ticker,
                "sector": "Unknown",
                "industry": "Unknown",
                "market_cap": 0,
            })
    return pd.DataFrame(records)


def build_dataset(
    market: str,
    max_tickers: int | None = None,
    years: int | None = None,
    label_horizon: int = 5,
    seed: int = 0,
) -> Dataset:
    """Build a complete Dataset from market config."""
    config = MARKET_CONFIGS[market]
    tickers = config["tickers"]

    if max_tickers and max_tickers < len(tickers):
        tickers = tickers[:max_tickers]

    start = config["start"]
    end = config["end"]

    if years:
        end_dt = pd.Timestamp(end)
        start = str((end_dt - pd.DateOffset(years=years)).date())

    cache_path = DATA_DIR / market
    cache_path.mkdir(parents=True, exist_ok=True)

    prices_file = cache_path / "prices.parquet"
    sector_file = cache_path / "sectors.parquet"

    if prices_file.exists():
        logger.info(f"Loading cached prices from {prices_file}")
        prices = pd.read_parquet(prices_file)
        if max_tickers:
            prices = prices[prices["ticker"].isin(tickers)]
        if years:
            prices = prices[prices["date"] >= start]
    else:
        prices = fetch_prices(tickers, start, end)
        prices.to_parquet(prices_file, index=False)

    if sector_file.exists():
        sector_info = pd.read_parquet(sector_file)
    else:
        sector_info = fetch_sector_info(tickers)
        sector_info.to_parquet(sector_file, index=False)

    features_df = compute_features(prices)
    labels_df = compute_labels(prices, horizon=label_horizon)

    merged = features_df.merge(labels_df, on=["date", "ticker"], how="inner")
    merged = merged.dropna(subset=FEATURE_COLS + ["label"])

    feature_timestamps = pd.DataFrame({
        "feature_name": FEATURE_COLS,
        "uses_future_data": [False] * len(FEATURE_COLS),
    })

    ticker_info = prices.groupby("ticker").agg(
        first_date=("date", "min"),
        last_date=("date", "max"),
        n_days=("date", "count"),
    ).reset_index()

    timestamps = pd.DatetimeIndex(merged["date"].sort_values().unique())

    cap_buckets = _compute_cap_buckets(prices, sector_info)
    merged = merged.merge(
        sector_info[["ticker", "sector"]], on="ticker", how="left"
    )
    merged["sector"] = merged["sector"].fillna("Unknown")

    if cap_buckets is not None:
        merged = merged.merge(cap_buckets, on="ticker", how="left")
        merged["cap_bucket"] = merged["cap_bucket"].astype(str).fillna("Unknown")
    else:
        merged["cap_bucket"] = "Unknown"

    return Dataset(
        prices=prices,
        features=merged[FEATURE_COLS].values if len(merged) > 0 else np.empty((0, len(FEATURE_COLS))),
        labels=merged["label"] if len(merged) > 0 else pd.Series(dtype=float),
        timestamps=timestamps,
        metadata={
            "market": market,
            "n_tickers": len(tickers),
            "tickers": tickers,
            "start": start,
            "end": end,
            "label_horizon": label_horizon,
            "delist_rate": config["delist_rate"],
            "sector_info": sector_info,
            "feature_names": FEATURE_COLS,
            "seed": seed,
        },
        feature_timestamps=feature_timestamps,
        ticker_info=ticker_info,
        _merged=merged,
    )


def _compute_cap_buckets(prices: pd.DataFrame, sector_info: pd.DataFrame) -> pd.DataFrame | None:
    if sector_info is None or "market_cap" not in sector_info.columns:
        return None
    cap_df = sector_info[["ticker", "market_cap"]].copy()
    cap_df = cap_df[cap_df["market_cap"] > 0]
    if len(cap_df) == 0:
        return None
    cap_df["cap_bucket"] = pd.qcut(
        cap_df["market_cap"], q=3, labels=["small", "mid", "large"], duplicates="drop"
    )
    return cap_df[["ticker", "cap_bucket"]]


def load_dataset(
    name: str,
    max_tickers: int | None = None,
    years: int | None = None,
    label_horizon: int = 5,
) -> Dataset:
    """Load or build a named dataset."""
    if name not in MARKET_CONFIGS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(MARKET_CONFIGS.keys())}")
    return build_dataset(name, max_tickers=max_tickers, years=years, label_horizon=label_horizon)


def _compute_checksums(data_dir: Path) -> dict:
    checksums = {}
    for f in data_dir.rglob("*.parquet"):
        rel = str(f.relative_to(data_dir))
        checksums[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
    return checksums


def save_checksums(data_dir: Path | None = None):
    data_dir = data_dir or DATA_DIR
    checksums = _compute_checksums(data_dir)
    with open(data_dir / "CHECKSUMS.json", "w") as f:
        json.dump(checksums, f, indent=2)
