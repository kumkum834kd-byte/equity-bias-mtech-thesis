# Bias Diagnostics — Specification

The main contribution of the thesis. Seven diagnostics, each takes (model, dataset, metadata) and returns a score in $[0, 1]$ where 0 = clean, 1 = severely biased. Each has a threshold-tunable interpretation and a synthetic-data validation test.

## Common interface

```python
from dataclasses import dataclass
from typing import Protocol

@dataclass
class DiagnosticResult:
    name: str                       # e.g., "survivorship_bias"
    score: float                    # in [0, 1]
    severity: str                   # "clean", "warning", "critical"
    threshold_warning: float        # default 0.3
    threshold_critical: float       # default 0.6
    details: dict                   # diagnostic-specific data for the report
    recommendation: str             # one-sentence remediation suggestion


class Diagnostic(Protocol):
    name: str
    def run(self, model, dataset, metadata) -> DiagnosticResult: ...
```

`bias_audit(model, dataset, metadata)` runs all seven and produces a `BiasAuditReport` aggregating the individual results.

## 1. Survivorship-bias check

**What it detects:** dataset universes that include only currently-listed securities, omitting delistings.

**Computation:**
1. From `dataset.metadata`, extract the list of unique tickers and their first-seen and last-seen dates.
2. Compute the fraction of tickers whose last-seen date is the dataset's end date: $f_{\text{still-listed}}$.
3. Compare against a baseline delisting rate $r_{\text{delist}}$ for the market and period:
   - US large-caps 2010–2023: $r_{\text{delist}} \approx 0.02$/year (rough; cite Schwert 2018 or use empirical estimate).
   - India NIFTY 50: index rebalances ~5–8 changes per year out of 50.
4. **Expected** fraction still listed = $(1 - r_{\text{delist}})^T$ where $T$ is the dataset span in years.
5. Score: $\max(0, \min(1, (f_{\text{still-listed}} - (1-r_{\text{delist}})^T) / 0.3))$ — saturates at 1 when the gap exceeds 30 percentage points.

**Synthetic test:**
- Generate a dataset of 500 tickers, each with an exponential survival time at rate $r = 0.05$/year over 10 years.
- "Clean" version retains all tickers through their entire actual lifespan.
- "Biased" version retains only tickers that survive to year 10.
- Score must be ≥ 0.7 on the biased version, ≤ 0.2 on the clean version.

**Recommendation when triggered:**
- "Augment universe with delisted-security data from CRSP, Bloomberg PIT, or NSE/BSE archives; if unavailable, explicitly disclose survivorship caveat in all results."

## 2. Look-ahead detection

**What it detects:** features computed using information unavailable at the decision time.

**Computation:**
1. Inspect feature timestamps via `dataset.feature_timestamps` (a DataFrame with columns: feature_name, computation_time, decision_time).
2. For each feature, check: $\text{computation\_time} \leq \text{decision\_time}$.
3. Score = fraction of features that violate the constraint, with severity-weighted penalty for the magnitude of the violation (how far into the future).

**Edge cases:**
- Earnings data: announcement date != fiscal end date. Score should flag use of fiscal-end-date data on or before the actual announcement.
- Forward-fill of close prices: a feature that uses today's close to predict today's return uses look-ahead implicitly.
- Index constituents at time $t$: if the dataset uses today's constituents instead of point-in-time, this is look-ahead via the universe definition (counted by the survivorship check, but cross-referenced here).

**Synthetic test:**
- Generate two feature sets: (i) "future-leak" includes tomorrow's return as a feature; (ii) "clean" uses only $t-1$ and earlier.
- Score ≥ 0.7 on (i), ≤ 0.1 on (ii).

**Recommendation:**
- "Re-engineer feature pipeline to track computation time per feature; assert `comp_time <= decision_time` in unit tests."

## 3. Temporal-leakage measurement

**What it detects:** validation-protocol leakage from overlapping labels, autocorrelation, or random splits on time series.

**Computation:**
1. Compute model performance (e.g., balanced accuracy or AUC) using **random k-fold CV** ($k = 5$).
2. Compute the same model's performance using **purged k-fold with embargo** ($k = 5$, embargo = $h$ where $h$ is the label horizon).
3. Gap = random-CV score − purged-CV score.
4. Score: $\max(0, \min(1, \text{gap} / 0.15))$ — saturates at 1 when the gap exceeds 15 percentage points (a large leakage).

**Synthetic test:**
- Generate a synthetic time series where the label has a 5-day forward horizon and labels overlap.
- Verify gap is large when random CV is used, small with purging.

**Recommendation:**
- "Switch all CV to `equity_bias_mitigation.cv.PurgedKFold` with embargo = label horizon."

## 4. Label-imbalance and class-distribution analysis

**What it detects:** signals that look good on aggregate but fail on under-represented classes (sectors, market-cap buckets).

**Computation:**
1. Bucket samples by sector and market-cap quintile.
2. Within each bucket, compute the class distribution.
3. Compute the imbalance ratio $r_b = \max_c P(y = c \mid b) / \min_c P(y = c \mid b)$.
4. Aggregate score: weighted average of $\max(0, (r_b - 2) / 8)$ across buckets — saturates at 1 when buckets average $r_b \geq 10$.
5. Also report the worst-bucket imbalance separately.

**Synthetic test:**
- Inject one bucket with $r_b = 20$; verify the diagnostic flags it.

**Recommendation:**
- "Apply class-weighting or per-bucket resampling; report per-bucket metrics rather than aggregate accuracy."

## 5. Regime-conditional performance split

**What it detects:** strategies that look stable in aggregate but degrade abruptly under specific regimes.

**Computation:**
1. Define regime indicators: e.g., VIX > 25 vs ≤ 25 (US); India VIX or rolling 30-day return volatility (India).
2. Compute the model's out-of-sample performance metric (e.g., balanced accuracy, Sharpe) in each regime.
3. Score: $|m_{\text{high-vol}} - m_{\text{low-vol}}| / m_{\text{aggregate}}$, clipped to $[0, 1]$.

**Synthetic test:**
- Generate two regimes with different signal strengths; verify the diagnostic flags large gaps.

**Recommendation:**
- "Train regime-conditional models or report per-regime metrics. If the strategy works only in one regime, label it appropriately."

## 6. Coverage-fairness analysis

**What it detects:** strategies whose apparent edge comes from concentrated bets on one or two sectors / cap buckets.

**Computation:**
1. Group predictions by (sector, cap-bucket, liquidity-tier).
2. Per group, compute precision and recall.
3. Score: variance of per-group precision divided by mean per-group precision (a coefficient-of-variation measure), clipped to $[0, 1]$ via a sigmoid centered at 0.5.

**Synthetic test:**
- Generate a predictor that performs perfectly on one sector and random elsewhere; verify diagnostic flags concentration.

**Recommendation:**
- "Apply per-group conformal calibration (Mondrian); report per-group metrics; consider rebalancing the predictor's confidence across groups."

## 7. Multiple-testing correction

**What it detects:** hyperparameter sweeps that report the best out-of-many configuration without correcting for multiple testing.

**Computation:**
1. Inspect the hyperparameter search log via `metadata.hyperparameter_log` (a DataFrame: config_id, cv_score).
2. Compute number of independent trials $N$.
3. For the reported best score, compute the Bonferroni-adjusted significance level required to reject the null at $\alpha = 0.05$: $\alpha_{\text{eff}} = 0.05 / N$.
4. Score: fraction of "significant" configurations under naive $\alpha = 0.05$ that become insignificant after correction.

**Synthetic test:**
- Generate 500 random configurations against a known-null label; verify the diagnostic flags the false discoveries that survive naive thresholding.

**Recommendation:**
- "Apply Bonferroni or Benjamini-Hochberg correction; report the number of configurations tried; consider Bayesian model selection or fixed-budget hyperparameter strategies."

## Aggregate report

`BiasAuditReport` collects all seven results and produces:

- **Overall risk score:** the worst single diagnostic score, *not* the average (the worst-case is what kills the system).
- **Severity flags:** which diagnostics are at "critical" level.
- **Markdown summary** with one paragraph per diagnostic.
- **JSON dump** for machine-readable downstream use.

## Threshold sensitivity

Each diagnostic's score includes a confidence interval (bootstrap, 1000 resamples). The thesis reports a **threshold sensitivity study**: how do conclusions change if `threshold_warning` is set to 0.2 or 0.4 instead of 0.3?

## When to add diagnostics not on this list

If a market-specific bias surfaces (e.g., circuit-breaker bias in Indian small-caps, F&O-induced selection in NIFTY), add a new diagnostic following the same template:

1. Define the bias formally
2. Implement the computation
3. Validate on synthetic data with known bias level
4. Apply to real data
5. Document in the thesis

Each new diagnostic adds < 1 week of work if it follows the template strictly.

## Out of scope

- **Causal-inference biases** (endogeneity, simultaneity) — these require structural models that are beyond the scope.
- **NLP-specific annotation bias** — addressed only at the stretch-goal level (if a news-text module is built).
- **High-frequency biases** (microstructure noise, latency arbitrage) — daily frequency only.
