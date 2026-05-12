"""Enhanced dataset IO using Kaggle real data — includes delisted stocks and fundamentals."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from equity_bias_diagnostics.features import FEATURE_COLS, compute_features, compute_labels
from equity_bias_diagnostics.types import Dataset

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KAGGLE_DIR = DATA_DIR / "kaggle"

SP500_HISTORICAL_TICKERS = [
    "aapl", "msft", "amzn", "googl", "meta", "nvda", "brk-b", "jpm", "jnj", "v",
    "unh", "pg", "hd", "ma", "dis", "bac", "xom", "pfe", "csco", "vz",
    "adbe", "crm", "cmcsa", "nflx", "intc", "ko", "pep", "abt", "wmt", "mrk",
    "tmo", "cost", "avgo", "acn", "mdt", "lly", "nee", "txn", "ups", "qcom",
    "hon", "bmy", "orcl", "pm", "ibm", "amgn", "cvx", "lin", "low", "sbux",
    "ge", "f", "gm", "aa", "s", "chk", "enrn", "wmu", "leh", "bsc",
    "wag", "sun", "mu", "aig", "c", "ms", "gs", "wfc", "axp", "cat",
    "mmm", "ba", "rtx", "cop", "slb", "hal", "bhp", "rio", "fcx", "nem",
    "aes", "d", "duk", "so", "exc", "peg", "ed", "dte", "wec", "cms",
    "t", "tmus", "cts", "lumn", "ftr", "win", "cvc", "lvlt", "twx", "fox",
]

DELISTED_EXAMPLES = [
    "enrn", "leh", "bsc", "wmu", "s", "chk", "ftr", "win", "lvlt", "twx",
    "sun", "wag", "aa", "gm", "cvc",
]


def load_kaggle_us_stocks(
    max_tickers: int | None = None,
    start: str = "2010-01-01",
    end: str = "2023-12-31",
    include_delisted: bool = True,
) -> pd.DataFrame:
    """Load US stock data from Kaggle's huge stock dataset (7195 tickers, includes delisted)."""
    stocks_dir = KAGGLE_DIR / "us_stocks" / "Stocks"
    if not stocks_dir.exists():
        raise FileNotFoundError(f"Kaggle US stocks not found at {stocks_dir}. Run: kaggle datasets download -d borismarjanovic/price-volume-data-for-all-us-stocks-etfs")

    target_tickers = SP500_HISTORICAL_TICKERS.copy()
    if not include_delisted:
        target_tickers = [t for t in target_tickers if t not in DELISTED_EXAMPLES]

    if max_tickers:
        target_tickers = target_tickers[:max_tickers]

    all_frames = []
    loaded = []

    for ticker in target_tickers:
        fname = f"{ticker}.us.txt"
        fpath = stocks_dir / fname
        if not fpath.exists():
            continue
        try:
            df = pd.read_csv(fpath)
            df.columns = [c.lower() for c in df.columns]
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start) & (df["date"] <= end)]
            if len(df) < 20:
                continue
            df["ticker"] = ticker.upper()
            df = df[["date", "ticker", "open", "high", "low", "close", "volume"]]
            all_frames.append(df)
            loaded.append(ticker.upper())
        except Exception as e:
            logger.warning(f"Failed to load {ticker}: {e}")

    if not all_frames:
        raise RuntimeError("No stock data loaded")

    prices = pd.concat(all_frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    logger.info(f"Loaded {len(loaded)} tickers, {len(prices)} rows (include_delisted={include_delisted})")
    return prices


def load_kaggle_nifty50(
    start: str = "2010-01-01",
    end: str = "2023-12-31",
) -> pd.DataFrame:
    """Load NIFTY-50 data from Kaggle with extended history."""
    nifty_dir = KAGGLE_DIR / "nifty50"
    if not nifty_dir.exists():
        raise FileNotFoundError(f"Kaggle NIFTY50 not found at {nifty_dir}")

    all_frames = []
    for fpath in sorted(nifty_dir.glob("*.csv")):
        try:
            df = pd.read_csv(fpath)
            df.columns = [c.lower().strip() for c in df.columns]
            if "date" not in df.columns:
                continue
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start) & (df["date"] <= end)]
            if len(df) < 20:
                continue

            ticker = fpath.stem
            rename = {}
            for col in df.columns:
                if "close" in col and "prev" not in col:
                    rename[col] = "close"
                elif "open" in col:
                    rename[col] = "open"
                elif "high" in col:
                    rename[col] = "high"
                elif "low" in col:
                    rename[col] = "low"
                elif "volume" in col:
                    rename[col] = "volume"

            df = df.rename(columns=rename)
            required = ["date", "open", "high", "low", "close", "volume"]
            if not all(c in df.columns for c in required):
                continue

            df["ticker"] = ticker
            df = df[required + ["ticker"]]
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype(int)
            all_frames.append(df)
        except Exception as e:
            logger.warning(f"Failed to load {fpath.name}: {e}")

    if not all_frames:
        raise RuntimeError("No NIFTY50 data loaded")

    prices = pd.concat(all_frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    logger.info(f"Loaded {prices['ticker'].nunique()} NIFTY50 tickers, {len(prices)} rows")
    return prices


def load_nyse_fundamentals() -> pd.DataFrame:
    """Load NYSE fundamental data — adds financial features beyond technicals."""
    fund_path = KAGGLE_DIR / "nyse" / "fundamentals.csv"
    sec_path = KAGGLE_DIR / "nyse" / "securities.csv"

    if not fund_path.exists():
        raise FileNotFoundError(f"NYSE fundamentals not found at {fund_path}")

    fund = pd.read_csv(fund_path)
    fund.columns = [c.strip().lower().replace(" ", "_").replace("'", "").replace("/", "_") for c in fund.columns]

    features = fund[["ticker_symbol", "period_ending", "for_year"]].copy()
    features = features.rename(columns={"ticker_symbol": "ticker", "period_ending": "date"})
    features["date"] = pd.to_datetime(features["date"])

    for col in ["earnings_per_share", "profit_margin", "operating_margin",
                 "current_ratio", "quick_ratio", "after_tax_roe", "cash_ratio"]:
        if col in fund.columns:
            features[col] = pd.to_numeric(fund[col], errors="coerce")

    if "total_revenue" in fund.columns and "net_income" in fund.columns:
        rev = pd.to_numeric(fund["total_revenue"], errors="coerce")
        ni = pd.to_numeric(fund["net_income"], errors="coerce")
        features["net_margin"] = ni / rev.replace(0, np.nan)

    if sec_path.exists():
        sec = pd.read_csv(sec_path)
        sec.columns = [c.strip().lower().replace(" ", "_") for c in sec.columns]
        if "ticker_symbol" in sec.columns and "gics_sector" in sec.columns:
            sector_map = sec.set_index("ticker_symbol")["gics_sector"].to_dict()
            features["sector"] = features["ticker"].map(sector_map)

    logger.info(f"Loaded NYSE fundamentals: {len(features)} records, {features['ticker'].nunique()} tickers")
    return features


def load_news_sentiment() -> pd.DataFrame:
    """Load daily news headlines + DJIA labels for sentiment features."""
    news_path = KAGGLE_DIR / "news" / "Combined_News_DJIA.csv"
    if not news_path.exists():
        raise FileNotFoundError(f"News data not found at {news_path}")

    df = pd.read_csv(news_path)
    df["Date"] = pd.to_datetime(df["Date"])

    headline_cols = [c for c in df.columns if c.startswith("Top")]
    df["all_headlines"] = df[headline_cols].apply(
        lambda row: " ".join(str(v) for v in row if pd.notna(v)), axis=1
    )
    df["headline_length"] = df["all_headlines"].str.len()
    df["n_headlines"] = df[headline_cols].notna().sum(axis=1)

    negative_words = ["war", "crash", "crisis", "fall", "drop", "loss", "fear",
                      "recession", "bankrupt", "fraud", "scandal", "attack", "kill",
                      "death", "bomb", "terror", "panic", "collapse", "default"]
    positive_words = ["surge", "rally", "gain", "rise", "profit", "growth",
                      "record", "boom", "breakthrough", "deal", "peace", "recovery"]

    text_lower = df["all_headlines"].str.lower()
    df["negative_word_count"] = text_lower.apply(
        lambda t: sum(1 for w in negative_words if w in t)
    )
    df["positive_word_count"] = text_lower.apply(
        lambda t: sum(1 for w in positive_words if w in t)
    )
    df["sentiment_ratio"] = (df["positive_word_count"] + 1) / (df["negative_word_count"] + 1)

    result = df[["Date", "Label", "headline_length", "n_headlines",
                  "negative_word_count", "positive_word_count", "sentiment_ratio"]].copy()
    result = result.rename(columns={"Date": "date", "Label": "djia_direction"})

    logger.info(f"Loaded news sentiment: {len(result)} days, {result['date'].min()} to {result['date'].max()}")
    return result


def build_enhanced_dataset(
    market: str = "us_large_cap",
    include_delisted: bool = True,
    include_fundamentals: bool = True,
    include_sentiment: bool = True,
    max_tickers: int | None = None,
    label_horizon: int = 5,
) -> Dataset:
    """Build an enhanced Dataset with real data from multiple Kaggle sources."""
    if market == "us_large_cap":
        prices = load_kaggle_us_stocks(
            max_tickers=max_tickers,
            include_delisted=include_delisted,
        )
        delist_rate = 0.02
    elif market == "india_large_cap":
        prices = load_kaggle_nifty50()
        delist_rate = 0.04
    else:
        raise ValueError(f"Unknown market: {market}. Use 'us_large_cap' or 'india_large_cap'.")

    features_df = compute_features(prices)
    labels_df = compute_labels(prices, horizon=label_horizon)
    merged = features_df.merge(labels_df, on=["date", "ticker"], how="inner")
    merged = merged.dropna(subset=FEATURE_COLS + ["label"])

    extra_feature_cols = []

    if include_fundamentals and market == "us_large_cap":
        try:
            fund = load_nyse_fundamentals()
            fund_features = ["earnings_per_share", "profit_margin", "operating_margin",
                             "current_ratio", "net_margin"]
            fund_features = [f for f in fund_features if f in fund.columns]

            if fund_features:
                fund_slim = fund[["ticker", "date"] + fund_features].copy()
                fund_slim["date"] = fund_slim["date"].dt.to_period("Y")
                merged["period"] = merged["date"].dt.to_period("Y")

                for col in fund_features:
                    ticker_year_map = fund_slim.groupby(["ticker", "date"])[col].first().to_dict()
                    merged[col] = merged.apply(
                        lambda row: ticker_year_map.get((row["ticker"], row["period"]), np.nan),
                        axis=1,
                    )
                    extra_feature_cols.append(col)

                merged = merged.drop(columns=["period"])
                logger.info(f"Added {len(fund_features)} fundamental features")
        except Exception as e:
            logger.warning(f"Could not load fundamentals: {e}")

    if include_sentiment and market == "us_large_cap":
        try:
            sentiment = load_news_sentiment()
            sent_features = ["sentiment_ratio", "negative_word_count", "positive_word_count"]
            merged = merged.merge(sentiment[["date"] + sent_features], on="date", how="left")
            for col in sent_features:
                merged[col] = merged[col].fillna(merged[col].median())
                extra_feature_cols.append(col)
            logger.info(f"Added {len(sent_features)} sentiment features")
        except Exception as e:
            logger.warning(f"Could not load sentiment: {e}")

    all_feature_cols = FEATURE_COLS + extra_feature_cols

    ticker_info = prices.groupby("ticker").agg(
        first_date=("date", "min"),
        last_date=("date", "max"),
        n_days=("date", "count"),
    ).reset_index()

    timestamps = pd.DatetimeIndex(sorted(merged["date"].unique()))

    if "sector" not in merged.columns:
        try:
            fund = load_nyse_fundamentals()
            if "sector" in fund.columns:
                sector_map = fund.groupby("ticker")["sector"].first().to_dict()
                merged["sector"] = merged["ticker"].map(sector_map).fillna("Unknown")
            else:
                merged["sector"] = "Unknown"
        except Exception:
            merged["sector"] = "Unknown"

    merged["cap_bucket"] = "Unknown"

    feature_timestamps = pd.DataFrame({
        "feature_name": all_feature_cols,
        "uses_future_data": [False] * len(all_feature_cols),
    })

    X = merged[all_feature_cols].values

    return Dataset(
        prices=prices,
        features=X,
        labels=merged["label"].reset_index(drop=True),
        timestamps=timestamps,
        metadata={
            "market": market,
            "n_tickers": prices["ticker"].nunique(),
            "tickers": prices["ticker"].unique().tolist(),
            "start": str(prices["date"].min().date()),
            "end": str(prices["date"].max().date()),
            "label_horizon": label_horizon,
            "delist_rate": delist_rate,
            "feature_names": all_feature_cols,
            "include_delisted": include_delisted,
            "include_fundamentals": include_fundamentals,
            "include_sentiment": include_sentiment,
            "data_source": "kaggle",
            "sector_info": merged.groupby("ticker")["sector"].first().reset_index() if "sector" in merged.columns else None,
        },
        feature_timestamps=feature_timestamps,
        ticker_info=ticker_info,
        _merged=merged.reset_index(drop=True),
    )
