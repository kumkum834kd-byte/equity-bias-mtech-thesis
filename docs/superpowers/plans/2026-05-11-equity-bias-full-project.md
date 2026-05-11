# Equity Bias Diagnostics & Mitigation — Full Project Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete bias-diagnostic Python package (7 diagnostics), a bias-aware mitigation pipeline, run 3 case studies, and draft a LaTeX thesis — from zero code to thesis-ready.

**Architecture:** Two packages (`equity_bias_diagnostics`, `equity_bias_mitigation`) with a shared types module. Diagnostics take (model, dataset, metadata) → score ∈ [0,1]. Mitigation pipeline chains PurgedKFold → DiverseEnsemble → PerGroupConformal → InterventionCheck → AuditTrail → CapacityAwareBacktester. Case studies compare naive vs mitigated pipelines on US, India, and small-cap datasets.

**Tech Stack:** Python 3.10, scikit-learn, XGBoost, LightGBM, PyTorch (small MLP, CPU-only), pandas, numpy, scipy, yfinance, SHAP, conformal prediction (custom), LaTeX for thesis.

**System constraints:** 8GB RAM, no GPU, 12GB disk free, 4 CPU cores.

---

## Phase 1: Scaffolding & Environment

### Task 1: Git init and project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `Makefile`
- Create: `requirements.txt`
- Create: `equity_bias_diagnostics/__init__.py`
- Create: `equity_bias_diagnostics/types.py`
- Create: `equity_bias_mitigation/__init__.py`
- Create: `tests/__init__.py`
- Create: `notebooks/.gitkeep`
- Create: `data/.gitkeep`
- Create: `case_study_us/.gitkeep`
- Create: `case_study_india/.gitkeep`
- Create: `case_study_smallcap/.gitkeep`
- Create: `thesis/.gitkeep`
- Create: `NOTES.md`

- [ ] **Step 1: Initialize git repo**

```bash
cd /home/kumkum/mtech_project_equity_bias && git init
git config user.name "kumkum"
git config user.email "swdeveloper10@nielit.ac.in"
```

- [ ] **Step 2: Create pyproject.toml**

```toml
[project]
name = "equity-bias-mtech"
version = "0.1.0"
description = "Bias diagnostics and mitigation for ML-based equity decision systems"
requires-python = ">=3.10"
dependencies = [
  "numpy>=1.24,<2.0",
  "pandas>=2.0",
  "scipy>=1.10",
  "scikit-learn>=1.3",
  "lightgbm>=4.0",
  "xgboost>=2.0",
  "torch>=2.0",
  "shap>=0.43",
  "yfinance>=0.2.40",
  "matplotlib>=3.7",
  "seaborn>=0.12",
  "pyarrow>=14.0",
  "tqdm>=4.65",
  "click>=8.1",
]

[project.optional-dependencies]
dev = [
  "pytest>=7.4",
  "pytest-cov>=4.1",
  "ruff>=0.1",
  "black>=23.0",
  "ipykernel>=6.0",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"
```

- [ ] **Step 3: Create Makefile with all targets**

- [ ] **Step 4: Create core types module** (`equity_bias_diagnostics/types.py`)

```python
from dataclasses import dataclass, field
from typing import Protocol
import pandas as pd

@dataclass
class DiagnosticResult:
    name: str
    score: float
    severity: str
    threshold_warning: float = 0.3
    threshold_critical: float = 0.6
    details: dict = field(default_factory=dict)
    recommendation: str = ""

    def __post_init__(self):
        if self.score >= self.threshold_critical:
            self.severity = "critical"
        elif self.score >= self.threshold_warning:
            self.severity = "warning"
        else:
            self.severity = "clean"

@dataclass
class Dataset:
    prices: pd.DataFrame
    features: pd.DataFrame
    labels: pd.Series
    timestamps: pd.DatetimeIndex
    metadata: dict = field(default_factory=dict)
    feature_timestamps: pd.DataFrame | None = None
    ticker_info: pd.DataFrame | None = None

class Diagnostic(Protocol):
    name: str
    def run(self, model, dataset: Dataset, metadata: dict | None = None) -> DiagnosticResult: ...

@dataclass
class BiasAuditReport:
    results: list[DiagnosticResult]
    overall_risk_score: float = 0.0
    severity_flags: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.results:
            self.overall_risk_score = max(r.score for r in self.results)
            self.severity_flags = [r.name for r in self.results if r.severity == "critical"]
```

- [ ] **Step 5: Create package __init__.py files**

- [ ] **Step 6: Create directory placeholders and NOTES.md**

- [ ] **Step 7: Install missing dependencies (lightgbm, shap)**

```bash
pip install lightgbm shap
```

- [ ] **Step 8: Commit scaffolding**

```bash
git add -A
git commit -m "scaffold: project structure, pyproject.toml, types module"
```

---

## Phase 2: Data Acquisition & IO

### Task 2: Dataset loader and data acquisition

**Files:**
- Create: `equity_bias_diagnostics/io.py`
- Create: `equity_bias_diagnostics/features.py`
- Create: `data/MANIFEST.json`
- Create: `data/CHECKSUMS.json`
- Test: `tests/test_io.py`

- [ ] **Step 1: Write test for dataset loader**

```python
def test_load_dataset_returns_dataset_object():
    ds = load_dataset("us_large_cap", max_tickers=5, years=1)
    assert isinstance(ds, Dataset)
    assert len(ds.prices) > 0
    assert ds.timestamps is not None
```

- [ ] **Step 2: Implement io.py with yfinance download + parquet caching**

Key functions:
- `fetch_prices(tickers, start, end) -> pd.DataFrame`
- `compute_features(prices) -> pd.DataFrame` (basic: returns, volatility, momentum, volume ratio)
- `compute_labels(prices, horizon=5) -> pd.Series` (forward return sign)
- `build_dataset(market, max_tickers, start, end) -> Dataset`
- `load_dataset(name) -> Dataset` (loads from parquet cache, rebuilds if missing)

Ticker lists:
- US: top 50 S&P 500 by market cap (hardcoded list to avoid scraping)
- India: NIFTY 50 tickers with .NS suffix
- Small-cap: 50 NIFTY Smallcap 250 tickers

- [ ] **Step 3: Implement features.py with timestamped features**

Every feature gets a `computation_time` column. Features:
- `ret_1d`, `ret_5d`, `ret_20d` — trailing returns
- `vol_20d` — 20-day rolling volatility
- `mom_60d` — 60-day momentum
- `vol_ratio` — volume / 20-day average volume
- `rsi_14` — 14-day RSI
- `ma_cross` — 20-day MA / 50-day MA ratio

- [ ] **Step 4: Run data download for a small test (5 tickers, 1 year)**

```bash
pytest tests/test_io.py -xvs
```

- [ ] **Step 5: Download full datasets (50 tickers each, 2010-2023)**

- [ ] **Step 6: Create MANIFEST.json and CHECKSUMS.json**

- [ ] **Step 7: Commit**

```bash
git add equity_bias_diagnostics/io.py equity_bias_diagnostics/features.py tests/test_io.py
git commit -m "feat: dataset loader with yfinance, feature engineering, parquet cache"
```

---

## Phase 3: Synthetic Data Generator

### Task 3: Synthetic dataset factory

**Files:**
- Create: `equity_bias_diagnostics/synthetic.py`
- Test: `tests/test_synthetic.py`

- [ ] **Step 1: Write test**

```python
def test_synthetic_clean_dataset():
    ds = synthetic_dataset("clean", severity=0.0, n_tickers=50, n_days=500)
    assert isinstance(ds, Dataset)
    assert len(ds.prices) == 50 * 500

def test_synthetic_survivorship_biased():
    ds = synthetic_dataset("survivorship", severity=1.0, n_tickers=50, n_days=500)
    # All tickers should survive to end (biased)
    last_dates = ds.ticker_info.groupby("ticker")["date"].max()
    assert (last_dates == ds.timestamps[-1]).all()
```

- [ ] **Step 2: Implement synthetic_dataset() with all 7 bias types**

```python
def synthetic_dataset(
    bias_type: str,
    severity: float,
    n_tickers: int = 100,
    n_days: int = 1000,
    seed: int = 0,
) -> Dataset:
```

Bias injection mechanisms:
- `"clean"` — no bias
- `"survivorship"` — remove tickers that "died" proportional to severity
- `"lookahead"` — leak future returns into features proportional to severity
- `"temporal_leakage"` — inject autocorrelated labels with overlapping windows
- `"label_imbalance"` — skew class distribution in specific sectors
- `"regime_split"` — make signal strength regime-dependent
- `"coverage_bias"` — concentrate predictive power in one sector
- `"multiple_testing"` — generate many random configs, report best

- [ ] **Step 3: Run test**

- [ ] **Step 4: Commit**

---

## Phase 4: Bias Diagnostics (7 diagnostics)

### Task 4: Survivorship-bias diagnostic

**Files:**
- Create: `equity_bias_diagnostics/survivorship.py`
- Test: `tests/test_diagnostics_part1.py`

- [ ] **Step 1: Write test**

```python
def test_survivorship_high_on_biased():
    ds = synthetic_dataset("survivorship", severity=1.0)
    result = SurvivorshipDiagnostic().run(None, ds)
    assert result.score >= 0.7

def test_survivorship_low_on_clean():
    ds = synthetic_dataset("clean", severity=0.0)
    result = SurvivorshipDiagnostic().run(None, ds)
    assert result.score <= 0.2
```

- [ ] **Step 2: Implement**

Computation: fraction of tickers surviving to end vs expected delisting rate.

- [ ] **Step 3: Verify tests pass**

- [ ] **Step 4: Commit**

### Task 5: Look-ahead diagnostic

**Files:**
- Create: `equity_bias_diagnostics/lookahead.py`
- Test: `tests/test_diagnostics_part1.py` (append)

- [ ] **Step 1: Write test**

```python
def test_lookahead_high_on_biased():
    ds = synthetic_dataset("lookahead", severity=1.0)
    result = LookAheadDiagnostic().run(None, ds)
    assert result.score >= 0.7

def test_lookahead_low_on_clean():
    ds = synthetic_dataset("clean", severity=0.0)
    result = LookAheadDiagnostic().run(None, ds)
    assert result.score <= 0.2
```

- [ ] **Step 2: Implement** — check feature_timestamps vs decision_time

- [ ] **Step 3: Run and commit**

### Task 6: Temporal-leakage diagnostic

**Files:**
- Create: `equity_bias_diagnostics/temporal_leakage.py`

- [ ] **Step 1: Write test** — gap between random CV and purged CV

- [ ] **Step 2: Implement** — run both CV methods, compute gap, score = gap/0.15 clipped

- [ ] **Step 3: Run and commit**

### Task 7: Label-imbalance diagnostic

**Files:**
- Create: `equity_bias_diagnostics/label_imbalance.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement** — per-sector class distribution, imbalance ratio

- [ ] **Step 3: Run and commit**

### Task 8: Regime-split diagnostic

**Files:**
- Create: `equity_bias_diagnostics/regime_split.py`
- Test: `tests/test_diagnostics_part2.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement** — define regimes by volatility, compare per-regime performance

- [ ] **Step 3: Run and commit**

### Task 9: Coverage-fairness diagnostic

**Files:**
- Create: `equity_bias_diagnostics/coverage_fairness.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement** — per-group precision CV, sigmoid mapping

- [ ] **Step 3: Run and commit**

### Task 10: Multiple-testing diagnostic

**Files:**
- Create: `equity_bias_diagnostics/multiple_testing.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement** — Bonferroni + BH correction on hyperparameter search log

- [ ] **Step 3: Run and commit**

### Task 11: Audit report generator

**Files:**
- Create: `equity_bias_diagnostics/audit.py`
- Create: `equity_bias_diagnostics/viz.py`
- Test: `tests/test_audit.py`

- [ ] **Step 1: Write test**

```python
def test_bias_audit_runs_all_diagnostics():
    ds = synthetic_dataset("clean", severity=0.0)
    model = LogisticRegression().fit(ds.features, ds.labels)
    report = bias_audit(model, ds)
    assert len(report.results) == 7
    assert all(r.score <= 0.3 for r in report.results)
```

- [ ] **Step 2: Implement bias_audit() orchestrator**

- [ ] **Step 3: Implement viz.py** — heatmap of diagnostic scores, bar chart, radar plot

- [ ] **Step 4: Implement Markdown + JSON report output**

- [ ] **Step 5: Run and commit**

---

## Phase 5: Mitigation Pipeline

### Task 12: PurgedKFold cross-validation

**Files:**
- Create: `equity_bias_mitigation/cv.py`
- Test: `tests/test_cv.py`

- [ ] **Step 1: Write test**

```python
def test_purged_kfold_no_overlap():
    n = 1000
    t = pd.date_range("2020-01-01", periods=n, freq="D")
    pkf = PurgedKFold(n_splits=5, embargo_pct=0.01)
    for train_idx, test_idx in pkf.split(np.arange(n), np.zeros(n), t):
        train_dates = t[train_idx]
        test_dates = t[test_idx]
        embargo = int(n * 0.01)
        # No train date within embargo of any test date
        for td in test_dates:
            assert all(abs((d - td).days) > embargo for d in train_dates
                       if abs((d - td).days) < embargo * 2)
```

- [ ] **Step 2: Implement PurgedKFold** per Lopez de Prado ch.7

- [ ] **Step 3: Run and commit**

### Task 13: Diverse ensemble

**Files:**
- Create: `equity_bias_mitigation/ensemble.py`
- Create: `equity_bias_mitigation/self_exclusion.py`
- Test: `tests/test_ensemble.py`

- [ ] **Step 1: Write test**

```python
def test_ensemble_predict_shape():
    ens = DiverseEnsemble.default()
    X, y = make_classification(n_samples=500, n_features=10, random_state=0)
    ens.fit(X, y)
    proba = ens.predict_proba(X)
    assert proba.shape == (500, 2)

def test_self_exclusion_reduces_members():
    ens = DiverseEnsemble.default()
    X, y = make_classification(n_samples=500, n_features=10, random_state=0)
    ens.fit(X, y)
    proba_full = ens.predict_proba(X)
    proba_excl = ens.predict_proba_self_excluded(X, "linear")
    # Should still produce valid probabilities
    assert proba_excl.shape == (500, 2)
```

- [ ] **Step 2: Implement DiverseEnsemble** with 4 members (LogReg, LightGBM, RF, small MLP via sklearn MLPClassifier)

- [ ] **Step 3: Implement diversity check** (pairwise OOF residual correlation)

- [ ] **Step 4: Run and commit**

### Task 14: Per-group conformal calibration

**Files:**
- Create: `equity_bias_mitigation/conformal.py`
- Test: `tests/test_conformal.py`

- [ ] **Step 1: Write test**

```python
def test_per_group_coverage():
    # Generate data with 3 groups
    # Fit conformal predictor
    # Check per-group coverage is within ±0.05 of 1-alpha
```

- [ ] **Step 2: Implement PerGroupConformal** with hierarchical fallback

- [ ] **Step 3: Run and commit**

### Task 15: Intervention-consistency checks

**Files:**
- Create: `equity_bias_mitigation/intervention.py`
- Test: `tests/test_intervention.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement InterventionCheck** with permutation null, placebo null, time-shuffle null

- [ ] **Step 3: Run and commit**

### Task 16: Audit trail

**Files:**
- Create: `equity_bias_mitigation/audit_trail.py`
- Test: `tests/test_audit_trail.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement SignalAuditRecord and AuditLogger**

- [ ] **Step 3: Run and commit**

### Task 17: Capacity-aware backtester

**Files:**
- Create: `equity_bias_mitigation/backtest.py`
- Test: `tests/test_backtest.py`

- [ ] **Step 1: Write test**

```python
def test_backtest_costs_reduce_returns():
    # Same signals, cost=0 vs cost=10bps
    # cost=10bps result should have lower returns
```

- [ ] **Step 2: Implement CapacityAwareBacktester** with configurable costs, slippage, position limits

- [ ] **Step 3: Run and commit**

### Task 18: Drift monitor

**Files:**
- Create: `equity_bias_mitigation/drift.py`
- Test: `tests/test_drift.py`

- [ ] **Step 1: Write test**

- [ ] **Step 2: Implement DriftMonitor** with rolling KS tests

- [ ] **Step 3: Run and commit**

### Task 19: End-to-end pipeline

**Files:**
- Create: `equity_bias_mitigation/pipeline.py`
- Create: `equity_bias_mitigation/features.py`
- Test: `tests/test_pipeline_integration.py`

- [ ] **Step 1: Write integration test**

```python
def test_full_pipeline_runs():
    ds = synthetic_dataset("clean", severity=0.0, n_tickers=20, n_days=500)
    result = BiasAwarePipeline.default().run(ds)
    assert result.backtest_result is not None
    assert result.audit_records is not None
    assert result.bias_report is not None
```

- [ ] **Step 2: Implement BiasAwarePipeline** orchestrating all components

- [ ] **Step 3: Run and commit**

---

## Phase 6: Case Studies

### Task 20: Case study — US large-caps

**Files:**
- Create: `case_study_us/01_baseline.py`
- Create: `case_study_us/02_bias_audit.py`
- Create: `case_study_us/03_mitigated.py`
- Create: `case_study_us/04_compare.py`
- Create: `case_study_us/README.md`

- [ ] **Step 1: Implement baseline** — random CV, single XGBoost, frictionless backtest
- [ ] **Step 2: Run bias audit** on baseline
- [ ] **Step 3: Implement mitigated pipeline** — full pipeline with all components
- [ ] **Step 4: Compare** — side-by-side, save results to CSV
- [ ] **Step 5: Commit**

### Task 21: Case study — India large-caps

**Files:**
- Create: `case_study_india/01_baseline.py` through `04_compare.py`

- [ ] **Step 1-5: Same structure as US, adapted for NIFTY 50**

### Task 22: Case study — Small-caps + drift

**Files:**
- Create: `case_study_smallcap/01_baseline.py` through `05_drift.py`

- [ ] **Step 1-5: Same structure + drift analysis**

---

## Phase 7: Notebooks

### Task 23: Smoke test and demo notebooks

**Files:**
- Create: `notebooks/00_smoke_test.ipynb`
- Create: `notebooks/02_diagnostic_demos.ipynb`
- Create: `notebooks/03_mitigation_demo.ipynb`
- Create: `notebooks/06_audit_walkthrough.ipynb`

- [ ] **Step 1: Create smoke test notebook**
- [ ] **Step 2: Create diagnostic demo notebook**
- [ ] **Step 3: Create mitigation demo notebook**
- [ ] **Step 4: Create audit walkthrough**
- [ ] **Step 5: Commit**

---

## Phase 8: Thesis

### Task 24: LaTeX thesis

**Files:**
- Create: `thesis/main.tex`
- Create: `thesis/chapters/ch1_introduction.tex` through `ch9_conclusion.tex`
- Create: `thesis/references.bib`
- Create: `thesis/figures/` (generated from case study results)

- [ ] **Step 1: Find/create IIT Patna thesis template**
- [ ] **Step 2: Write Chapter 1 — Introduction**
- [ ] **Step 3: Write Chapter 2 — Background and Related Work**
- [ ] **Step 4: Write Chapter 3 — Bias Diagnostic Suite**
- [ ] **Step 5: Write Chapter 4 — Mitigation Pipeline**
- [ ] **Step 6: Write Chapters 5-7 — Case Studies** (populated from results)
- [ ] **Step 7: Write Chapter 8 — Discussion**
- [ ] **Step 8: Write Chapter 9 — Conclusion**
- [ ] **Step 9: Write Appendices**
- [ ] **Step 10: Compile references.bib**
- [ ] **Step 11: Final compile and commit**
