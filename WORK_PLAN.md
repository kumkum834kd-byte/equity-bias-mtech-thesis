# Work Plan — M.Tech Thesis

12-month plan (extendable to 18 months if the program timeline allows). Each month has: objectives, concrete deliverables, success criteria, and risks. Every deliverable is committable to git.

## Headline contribution

A **bias-aware equity decision pipeline** with two software outputs and one academic output:

1. `equity_bias_diagnostics/` — Python package: 7 diagnostics, each takes a model + dataset and returns a bias score in $[0, 1]$.
2. `equity_bias_mitigation/` — Python package: time-aware CV + diverse ensemble + per-sector conformal calibration + audit-trail logging.
3. `thesis.pdf` — ~80–120 page thesis, plus a 4-page workshop-paper draft.

---

## Month 1 — Foundations: literature, environment, smoke test

**Objectives**
- Understand the bias landscape in equity ML.
- Stand up the Python environment.
- Run an end-to-end smoke test on real data.

**Deliverables**
- Annotated reading log of 15 core papers (see `LITERATURE_REVIEW.md`).
- `equity_bias_*/` package skeletons with `pyproject.toml`, `requirements.txt`, dummy `__init__.py`.
- `notebooks/00_smoke_test.ipynb`: downloads NIFTY 50 daily data via `yfinance`, builds simple next-day-direction features, trains a logistic regression, computes naive accuracy. Confirms the development loop works.
- One paragraph in `NOTES.md` per week documenting what was read and any open questions.

**Success criterion**
- Smoke notebook produces a baseline accuracy number, and the student can explain why naive accuracy is a misleading metric for this task. If the second part fails, return to the literature.

**Risk**
- Over-reading without coding. Cap: 2 papers per week, 3 days of coding minimum.

---

## Month 2 — Bias taxonomy and dataset acquisition

**Objectives**
- Translate the abstract's five bias categories into 7 concrete, measurable diagnostics.
- Acquire three candidate datasets covering different market regimes / geographies.

**Deliverables**
- `BIAS_DIAGNOSTICS_SPEC.md` (already in this repo as a starter — update as needed) with each diagnostic formalized: input format, computation, output score, edge cases.
- `data/` directory populated with three datasets:
  - **US large-caps:** S&P 500 daily OHLCV + EDGAR 10-K text snippets, 2010–2023.
  - **India large-caps:** NIFTY 50 daily OHLCV + corporate-announcement headlines, 2010–2023.
  - **Emerging-market small-caps:** Russell 2000 subset OR NIFTY Smallcap 250, 2015–2023 (smaller window because liquidity bias is more pronounced here).
- A short `data/PROVENANCE.md` per dataset: source URL, access date, license, columns, known caveats.

**Success criterion**
- All three datasets load via `equity_bias_diagnostics.io.load_dataset(name)`. The same function signature works for all three; no per-dataset hacks.
- Each diagnostic in the spec has its computation written as pseudocode.

**Risk**
- Survivorship bias in the datasets themselves. Yahoo Finance by default returns *current* index constituents, not historical. Document this. Plan: use point-in-time constituent lists from NSE archives / academic mirrors where possible; otherwise explicitly disclose the survivorship caveat in every result.

---

## Month 3 — Bias diagnostics: implementation (part 1)

**Objectives**
- Build the first 4 of 7 diagnostics with unit tests.

**Deliverables**
- `equity_bias_diagnostics/survivorship.py` — checks the dataset's universe for delisted-stock inclusion; flags survivorship-only datasets.
- `equity_bias_diagnostics/lookahead.py` — scans feature pipelines for feature-time > decision-time leakage.
- `equity_bias_diagnostics/temporal_leakage.py` — runs purged k-fold CV with configurable embargo; reports gap between random-CV and purged-CV performance.
- `equity_bias_diagnostics/label_imbalance.py` — per-sector / per-bucket class distribution; computes balanced-accuracy gap vs naive accuracy.
- Synthetic-data test for each: inject the bias deliberately, verify the diagnostic catches it.
- Unit tests at `tests/test_diagnostics_part1.py`.

**Success criterion**
- Each synthetic test produces score > 0.7 on biased data, < 0.2 on clean data.
- All 4 diagnostics run on all 3 real datasets; results are recorded in `runs/month3_baseline_scores.csv`.

**Risk**
- The diagnostics may overfit to the synthetic injection. Mitigation: each diagnostic also tested with a *different* synthetic injection mechanism (e.g., introduce look-ahead via two different leakage paths) — score should still be ≥ 0.7.

---

## Month 4 — Bias diagnostics: implementation (part 2)

**Objectives**
- Build the remaining 3 diagnostics and integrate everything into a single audit-report generator.

**Deliverables**
- `equity_bias_diagnostics/regime_split.py` — detects regimes (e.g., VIX-defined high/low vol, bull/bear) and reports per-regime model performance.
- `equity_bias_diagnostics/coverage_fairness.py` — per-sector and per-cap-bucket precision/recall; flags concentrated bets.
- `equity_bias_diagnostics/multiple_testing.py` — wraps any hyperparameter-search function and reports Bonferroni / Benjamini-Hochberg-corrected significance.
- `equity_bias_diagnostics/audit.py` — top-level `bias_audit(model, dataset, features) -> AuditReport` that runs all 7 diagnostics and produces a Markdown + JSON report.
- Unit tests at `tests/test_diagnostics_part2.py`.

**Success criterion**
- `bias_audit()` runs on all 3 real datasets, produces a structured report in < 5 minutes per dataset.
- Report identifies at least one substantive bias in each baseline pipeline (any pipeline that doesn't have at least one detected bias means the diagnostics are not catching real-world issues).

**Risk**
- Audit may flag too many false positives. Mitigation: each diagnostic has a configurable threshold; defaults chosen to favor false positives (better to over-warn than miss a real bias).

---

## Month 5 — Mitigation pipeline: time-aware CV and ensemble

**Objectives**
- Build the time-respecting evaluation harness.
- Build the diverse-ensemble component.

**Deliverables**
- `equity_bias_mitigation/cv.py` — `PurgedKFold(n_splits, embargo_pct).split(X, y, t)` returning (train_idx, test_idx) tuples that respect time and apply embargo. Follows the Lopez de Prado specification.
- `equity_bias_mitigation/ensemble.py` — `DiverseEnsemble(models, aggregation)` where `models` is a list of (name, estimator) pairs spanning at least 4 architectures (linear, tree boosting, random forest, small MLP). The aggregator is configurable (mean, median, trimmed mean, weighted by per-fold CV score).
- `equity_bias_mitigation/self_exclusion.py` — when ensemble member $M$ generates a signal for material $X$, $M$ is excluded from the validation step that scores that signal. Borrowed from ICE-CoT's 3-rewriter protocol.
- Walk-forward backtester at `equity_bias_mitigation/backtest.py` with configurable transaction cost (in bps) and slippage model.

**Success criterion**
- On the US large-cap dataset: ensemble walk-forward Sharpe ratio at 10 bps round-trip cost is computed and reported with bootstrap CI. The number itself is not the success criterion; the *honest reporting with CI* is.
- The diversity is empirically verified: pairwise correlation of out-of-fold residuals across the 4 ensemble members is computed; if any pair has $|r| > 0.95$, the ensemble lacks diversity and one member is replaced.

**Risk**
- Ensemble may not improve over best single model. Honest reporting: if it doesn't, the contribution becomes "diverse ensembles match single-model performance but provide narrower bootstrap CIs and orthogonal failure coverage" — still publishable but different framing.

---

## Month 6 — Mitigation pipeline: per-sector calibration and audit trail

**Objectives**
- Add per-sector / per-cap conformal calibration (Mondrian-style).
- Add audit-trail logging for every signal generated.

**Deliverables**
- `equity_bias_mitigation/conformal.py` — `PerGroupConformal(group_fn, alpha).fit(X_cal, y_cal).predict_interval(X_test)`. `group_fn(x)` returns a sector × cap-bucket × liquidity-tier key; the per-group calibration ensures per-group $(1 - \alpha)$ coverage subject to local-Lipschitz CDF regularity (assumption-dependent — explicitly documented).
- `equity_bias_mitigation/audit_trail.py` — every signal is logged with: which ensemble members fired, which group it was calibrated against, the empirical KS distance between local and pooled conformity scores (a runtime diagnostic for when the per-group calibration's assumption holds vs fails), the intervention-consistency check result, the timestamp of every input feature.
- `notebooks/06_audit_walkthrough.ipynb` — walks through 5 example signals, displaying their full audit records.

**Success criterion**
- Per-group empirical coverage measured on out-of-fold predictions: within $\pm 0.05$ of nominal for every group with $n_{cal} \geq 50$. For smaller groups, report the Hoeffding finite-sample bound rather than a point estimate.
- One audit-walkthrough example must show a signal where the KS distance was high, the system abstained, and the recorded reason is human-inspectable.

**Risk**
- Some sector × cap × liquidity buckets will have very few samples. Mitigation: hierarchical fallback — if a leaf bucket has $n_{cal} < 20$, fall back to its parent (sector only, or cap only); if still insufficient, fall back to global. Audit trail records which level was used.

---

## Month 7 — Intervention-consistency checks

**Objectives**
- Add ICE-style intervention checks to each signal.
- Validate that the checks distinguish genuine signal from spurious correlation.

**Deliverables**
- `equity_bias_mitigation/intervention.py` — for each candidate signal, run:
  - **Permutation null:** randomly permute the input features that the model deems "causal" (top-k by SHAP); the signal should significantly weaken or flip.
  - **Placebo null:** permute features the model deems uninformative; the signal should remain stable.
  - **Time-shuffle null:** shuffle the temporal order within a 30-day window for the input series; if the signal is robust to this, it's likely not exploiting the time structure (red flag).
- A signal is "ICE-consistent" iff both nulls behave as expected. Inconsistent signals get a flag in the audit trail (not necessarily filtered out — flagged for review).
- Validate on synthetic data with known ground truth.

**Success criterion**
- On synthetic data where the true signal is known: ICE-consistency flag fires for ≥ 90% of true signals, ≤ 20% of spurious signals.
- On real data: at least 20% of generated signals are flagged inconsistent (if 0% are flagged, the test is too lax; if > 60%, too strict — both are problems).

**Risk**
- SHAP values are slow on large ensembles. Mitigation: use TreeSHAP for tree models, KernelSHAP with sampling for others; cache importances per model fit.

---

## Month 8 — Case study 1: US large-caps

**Objectives**
- Run the full pipeline on S&P 500.
- Produce honest bias-before-mitigation and bias-after-mitigation numbers.

**Deliverables**
- `case_study_us/` directory with:
  - `01_baseline.py` — naive pipeline (random CV, single XGBoost, no calibration, frictionless backtest). Captures the bias-prone "default" workflow.
  - `02_bias_audit.py` — run `bias_audit()` on the baseline; produce report.
  - `03_mitigated.py` — full pipeline (purged CV + ensemble + per-sector calibration + audit trail + intervention checks).
  - `04_compare.py` — side-by-side: baseline vs mitigated on identical out-of-sample test period (2020–2023). Report:
    - Bias scores (7 diagnostics) before vs after.
    - Out-of-sample Sharpe with realistic costs.
    - Maximum drawdown.
    - Per-sector hit rates.
    - Capacity-adjusted performance.

**Success criterion**
- At least 4 of 7 bias scores drop by ≥ 0.3 after mitigation.
- Out-of-sample Sharpe (with realistic costs) of mitigated pipeline: report whatever number comes out, including if it is lower than the baseline. The thesis-level finding is the *bias reduction*, not the alpha; alpha differences are reported honestly without spin.

**Risk**
- Mitigated pipeline may have *worse* backtest performance than naive baseline (because naive backtests are usually inflated by exactly the biases we're removing). This is the *expected* result and must be framed correctly in the thesis: "naive backtests overstate returns; bias-aware backtests give defensible numbers."

---

## Month 9 — Case study 2: India large-caps

**Objectives**
- Repeat the case study on NIFTY 50.
- Identify India-specific biases (regulatory changes, F&O introduction, BSE/NSE listing differences).

**Deliverables**
- `case_study_india/` parallel to the US directory.
- One new diagnostic if India-specific bias surfaces (e.g., circuit-breaker bias, F&O-induced selection bias). If a new diagnostic is added, it goes into `equity_bias_diagnostics/` and gets a corresponding synthetic test.

**Success criterion**
- Comparable structure to US case study.
- At least one bias pattern is *quantitatively different* between US and India, characterized in the thesis. (If everything is identical, either the diagnostics are too coarse or one market is underdiagnosed — investigate.)

**Risk**
- India data is sparser, especially for sectoral assignments at point-in-time. Mitigation: document the data limitations explicitly; do not paper over them.

---

## Month 10 — Case study 3: Small-caps + drift

**Objectives**
- Test the pipeline on small-cap data where liquidity bias and survivorship are more severe.
- Add a drift-monitoring component.

**Deliverables**
- `case_study_smallcap/` directory.
- `equity_bias_mitigation/drift.py` — monitors feature-distribution drift over time using Kolmogorov-Smirnov tests on rolling windows; flags significant drift.
- Re-evaluate the trained ensemble on the most-drifted vs least-drifted periods; report performance gap.

**Success criterion**
- Drift detector flags at least 2 distinct regime changes in the 2015–2023 small-cap data.
- Performance gap between high-drift and low-drift periods is measured and reported.

**Risk**
- Small-cap data noise may swamp the signal. Mitigation: predict longer-horizon labels (weekly or monthly) rather than daily.

---

## Month 11 — Writing and consolidation

**Objectives**
- Draft the thesis.
- Produce summary figures.
- Submit the workshop paper (optional but encouraged).

**Deliverables**
- `thesis/` directory with chapters per `THESIS_OUTLINE.md`.
- Six headline figures (heatmaps, before/after diagnostic scores, cumulative-return curves with confidence bands, drift plots).
- `paper_draft/workshop_v1.tex` — 4-6 page condensed version for ICAIF, FinanceCom, or KDD-MLF workshop.

**Success criterion**
- Thesis draft has all chapters at least at outline + key results level.
- Supervisor reads and gives go/no-go for revision.

**Risk**
- Writing reveals gaps in analyses. Budget 2 weeks for "writing reveals a needed experiment, run it" iterations.

---

## Month 12 — Polish, defense, release

**Objectives**
- Final thesis revision.
- Open-source release.
- Defense prep.

**Deliverables**
- Final `thesis.pdf`.
- `equity_bias_diagnostics/` and `equity_bias_mitigation/` packages tagged v0.1.0 on GitHub.
- README with quick-start example, license (MIT or Apache-2.0), citation file.
- Defense slides (~30 slides for a 45-minute presentation).
- `ETHICS_AND_DISCLAIMERS.md` reviewed and prominent in the released code.

**Success criterion**
- Thesis defended.
- Public repository has at least the README, the two packages, the three case studies (with their results notebooks), and a CITATION.cff.

---

## Stretch goals (only if Month 7 is hit on time)

- **News-text bias module.** Add a 7th diagnostic for NLP-on-financial-text bias (annotation drift, terminology shift). Requires basic transformer fine-tuning experience.
- **Live paper-trading.** Connect the mitigated pipeline to a paper-trading API (Alpaca, Zerodha Streak in India) for one month of forward testing.
- **Workshop publication.** Aim for ICAIF (NeurIPS-affiliated workshop on AI in Finance) or KDD-MLF.

## Hard constraints (do not violate)

1. **No look-ahead.** Repeat from CLAUDE.md.
2. **No random CV on time series.** Repeat.
3. **No frictionless backtests in headline results.** Repeat.
4. **Multiple-testing correction on every hyperparameter sweep.**
5. **Reproducibility from a single entry point.**
6. **No financial advice in any output.** Include the disclaimer.
7. **Open data only.** No paid feeds.

## Help / escalation policy

If a milestone is at risk by > 2 weeks, escalate to the supervisor with: (a) what is blocking, (b) what was tried, (c) two candidate paths forward. Do not silently slip schedule.

If a result is surprising or "too good" (e.g., Sharpe > 3 with realistic costs on out-of-sample), assume bias before assuming alpha. Audit the pipeline before reporting.

If a diagnostic finding contradicts the literature, double-check the diagnostic; if it still holds after a thorough audit, this is a thesis-worthy result and should be foregrounded.
