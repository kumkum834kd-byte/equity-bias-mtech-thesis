# Datasets

Free or university-accessible only. **Do not use paid data feeds in this project** — the thesis must be reproducible by an independent researcher with no commercial subscriptions.

## Primary datasets

### 1. US Large-Caps — S&P 500

**Source:** Yahoo Finance via `yfinance` Python library (free, MIT-licensed wrapper).

**Coverage:**
- Daily OHLCV for current S&P 500 constituents
- 2010-01-01 through latest available
- Splits and dividends adjusted

**Known caveats:**
- **Survivorship bias built in:** Yahoo returns *current* index constituents, not historical. Stocks that were delisted between 2010 and 2023 are missing entirely. The survivorship diagnostic will (correctly) flag this dataset.
- **Mitigation:** use Wikipedia's "List of S&P 500 historical components" article (cited in `data/PROVENANCE.md`) to build a point-in-time membership table. Combine with `yfinance`'s ability to fetch delisted-ticker data (limited; some tickers return 404).

**Acquisition:**
```python
import yfinance as yf
import pandas as pd

tickers = ["AAPL", "MSFT", "GOOG", ...]  # from PIT membership table
df = yf.download(tickers, start="2010-01-01", end="2023-12-31",
                 auto_adjust=True, progress=False)
```

**Storage:** Parquet files, partitioned by year. Approximate disk footprint: 200 MB.

### 2. India Large-Caps — NIFTY 50

**Source:** NSE official archives via `nsepy` (deprecated but functional) or the `nsetools` library. Backup: `yfinance` with `.NS` suffix (e.g., `RELIANCE.NS`).

**Coverage:**
- Daily OHLCV for current NIFTY 50 constituents
- 2010-01-01 through latest available
- Bonus and split-adjusted

**Known caveats:**
- NSE rebalances NIFTY 50 ~5–8 times per year. The same survivorship-correction approach as US applies. Historical constituent lists are available from NSE's archive PDFs.
- F&O introduction dates differ across stocks; some stocks have different liquidity characteristics before and after F&O.
- Circuit-breaker rules may affect available daily-return distributions for low-cap names.

**Acquisition:**
```python
import yfinance as yf
nifty50 = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", ...]
df = yf.download(nifty50, start="2010-01-01", end="2023-12-31", auto_adjust=True)
```

**Storage:** Parquet, ~100 MB.

### 3. Small-Caps — NIFTY Smallcap 250 (preferred) or Russell 2000 subset

**Source:**
- India: NSE archive PDFs for NIFTY Smallcap 250 PIT membership; `yfinance` for prices.
- US fallback: Russell 2000 constituents via Wikipedia / FTSE Russell announcements; `yfinance` for prices.

**Coverage:**
- 2015–2023 (shorter window because liquidity issues compound for older small-caps)
- 100–250 tickers (subsample to keep compute manageable)

**Known caveats:**
- **Worst survivorship:** small-caps delist frequently. Expect ~5–10% annual delisting rate.
- **Liquidity-tier instability:** the same name can move between liquidity tiers within the dataset window.
- **Sectoral classification changes:** Indian small-caps have less stable industry classifications than large-caps.

**Acquisition:** same pattern as above, with smaller universe.

**Storage:** Parquet, ~50 MB.

---

## Supplementary datasets (optional)

### News headlines

**Source:** Financial news public datasets (free):
- **FNSPID** (Financial News & Stock Price Integration Dataset) — Hugging Face: `FinanceMTEB/FNSPID`. CC-BY-SA.
- **Bloomberg headlines** — Kaggle public dataset (search "bloomberg news headlines"). Verify license before using.
- **EDGAR filings** — SEC official, public domain.

Used only for the stretch-goal NLP-bias module. Skip if focusing on the headline thesis contribution.

### Volatility index

**Source:**
- **US VIX** — CBOE official, free historical data.
- **India VIX** — NSE official archive.

Used for the regime-split diagnostic. Single file, < 5 MB.

### Sector / cap-bucket / liquidity-tier metadata

**Source:**
- US sector: GICS classifications from S&P, available in `yfinance` ticker info or Wikipedia.
- India sector: NSE industry classification, available in archive PDFs.
- Market-cap buckets: computed from price × shares outstanding, both from `yfinance`.
- Liquidity tier: computed from trailing 30-day ADV, derived from daily volume.

This metadata is computed locally at dataset-build time and stored alongside the price data.

---

## Data-build pipeline

Every dataset goes through this pipeline:

```
1. Acquire raw OHLCV + corporate actions
2. Validate: no negative prices, no zero volume on trading days, splits applied consistently
3. Compute PIT constituent membership
4. Compute sector / cap / liquidity metadata at each date
5. Compute features (with timestamping)
6. Compute labels (with horizon and embargo)
7. Save as Parquet with provenance metadata
```

Each step writes a checksum to `data/CHECKSUMS.json`. Re-running the pipeline produces identical output iff the upstream data is unchanged.

## Provenance metadata

Every dataset has a `data/<name>/PROVENANCE.md` with:
- Source URL(s)
- Access date
- License
- Number of tickers, date range, missing-data treatment
- Known caveats (survivorship, etc.)
- How to re-acquire from scratch (commands and dependencies)
- Per-file SHA-256 checksums

The thesis references provenance metadata in the data-availability statement.

## What NOT to use

- **Bloomberg Terminal data** — paid; non-reproducible by outside researchers.
- **Refinitiv / Eikon** — same.
- **CRSP / Compustat (WRDS)** — only if accessible through the university with no licensing restriction on academic publication. If accessible, it's the gold standard for US survivorship-corrected data, and explicit citation is required. If unavailable, document this and use the Yahoo-with-PIT-correction approach.
- **Quandl Premium feeds** — paid tiers.
- **Web scraping from sites with terms-of-service prohibiting it** — never. (Wikipedia, EDGAR, NSE archive PDFs are explicit about permitting research use; the project sticks to these.)

## Ethical and legal notes

- All data sources are public or university-licensed.
- The thesis does not use any data sourced through web scraping in violation of a website's terms of service.
- All data is used for non-commercial academic research.
- The released code does not include the data itself — only the scripts to re-acquire it. This keeps the public release free of any data-licensing disputes.
- For NSE/BSE data: NSE permits non-commercial academic use of its historical archives; the thesis cites this permission explicitly in the data-availability statement.

## Storage and version control

- All data files are git-ignored.
- A `data/MANIFEST.json` lists every file expected to exist, its source, its checksum, and its size.
- `make data` re-builds the entire dataset from scratch given internet access. The thesis's reproducibility statement points to this.
