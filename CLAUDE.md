# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state (update as the project progresses)

**Implementation complete.** Both Python packages (`equity_bias_diagnostics`, `equity_bias_mitigation`) are built with 27 passing tests. Three case studies (US, India, small-cap) have been run with results in `case_study_*/results/`. LaTeX thesis drafted in `thesis/`. Datasets cached in `data/` (git-ignored). IIT Patna thesis template available on Overleaf (`iitpthesis` class).

## Build and development commands

```bash
# Environment setup
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
make test                   # pytest -xvs tests/
pytest tests/test_cv.py     # single test file

# Lint
make lint                   # ruff check + black --check

# Smoke test
make smoke                  # runs notebooks/00_smoke_test.ipynb

# Data acquisition
make data                   # fetches all datasets via equity_bias_diagnostics.io

# Case studies
make case-us                # full US large-cap pipeline
make case-india             # full India large-cap pipeline
make case-smallcap          # full small-cap + drift pipeline

# Full reproducibility run
make all                    # data + test + all case studies
```

## What this project is

Auto-loaded in `mtech_project_equity_bias/`. Read before doing anything.

## What this project is

An M.Tech thesis project on **detecting and mitigating bias in machine-learning-based equity decision systems** (research screens, signal generation, portfolio construction, risk controls). The student is the lead investigator; this directory is the project workspace and handoff documentation.

**Target outcomes:**
1. A bias-diagnostic Python package (the main contribution) — measures 7 specific bias types in any equity-ML pipeline.
2. A mitigation pipeline (secondary) — time-aware CV + diverse ensemble + per-sector conformal calibration + audit trail.
3. A thesis with literature review, methodology, case studies on 3 datasets, results, discussion.
4. Open-source release of the diagnostic + mitigation code.
5. (Stretch) A short publication at an Indian or international ML-finance venue (FinanceCom, ICAIF, or domestic IIT-IIIT proceedings).

## Reading order

1. `WORK_PLAN.md` — month-by-month plan with deliverables. Master document.
2. `THESIS_OUTLINE.md` — chapter structure of the final thesis.
3. `BIAS_DIAGNOSTICS_SPEC.md` — detailed spec for the 7 diagnostics (the headline contribution).
4. `MITIGATION_DESIGN.md` — design of the bias-aware ensemble pipeline.
5. `DATASETS.md` — accessible data sources (Yahoo Finance, NSE/BSE, EDGAR, free news APIs).
6. `LITERATURE_REVIEW.md` — starter reading list (Lopez de Prado, Bailey, Cont, fairness-in-ML).
7. `IMPLEMENTATION_GUIDE.md` — Python package layout, dependencies, code organization.
8. `EVALUATION_PROTOCOL.md` — how to measure success per deliverable.
9. `ETHICS_AND_DISCLAIMERS.md` — financial-advice disclaimers + data licenses.

## Project scope and discipline

**This is an M.Tech thesis, not a PhD or industry research project.** Calibrate ambition accordingly:

- One year of project work, single student
- Standard ML tools (Python, scikit-learn, XGBoost, PyTorch for any NN work, pandas, numpy)
- Compute: laptop or small workstation (≤ 16 GB RAM, ideally with GPU but not required)
- Datasets: free / open / university-accessible only (NO paid data feeds)
- Contribution: a *well-engineered, well-evaluated* bias diagnostic + mitigation system, not a fundamentally new ML method
- Honest evaluation: report negative results, regime failures, and limitations prominently

## Non-negotiable constraints

1. **No look-ahead bias in any experiment.** Every feature must have a timestamp; only data available at decision time may be used. The student must build this discipline into the pipeline from day 1, not patch it later.

2. **Time-aware splits only.** Purged k-fold CV with embargo, walk-forward analysis. NO random splits on time series data.

3. **Realistic costs in all backtests.** Transaction costs, slippage, capacity constraints. Frictionless backtests are forbidden in this project.

4. **Multiple-testing correction.** Every hyperparameter sweep, every feature search, gets corrected p-values (Bonferroni or FDR). Report the number of trials.

5. **Reproducibility.** Every result must be reproducible from a single `make all` or `python run_experiments.py`. Random seeds documented. Data sources documented with access dates.

6. **No financial advice.** The thesis is a research artifact, not investment guidance. Include the disclaimer from `ETHICS_AND_DISCLAIMERS.md` in any public release.

7. **Open data only.** Do not use paid feeds. If WRDS/CRSP is accessible through the university, use it; otherwise stick to Yahoo Finance + NSE/BSE official + EDGAR + free news APIs.

## Intellectual lineage (where ideas come from)

The mitigation pipeline draws on patterns from the supervisor's broader research program:

| Pattern | Origin | Adapted as |
|---|---|---|
| Per-taxonomy conformal calibration | KG-Structured Conformal Prediction (KSCP) | Per-sector / per-market-cap-bucket calibration |
| Ensemble with self-exclusion | ICE-CoT 3-rewriter recall detection | Diverse-architecture ensemble where each model is excluded from its own validation step |
| Audit trail per decision | HSE06 Architecture B deterministic gating | Audit log per signal: which models, which features, which intervention checks passed |
| Intervention-consistency check | ICE-CoT faithfulness framework | Permute non-causal features → signal should remain; permute causal → signal changes |
| Architecture orthogonality | PCM model-specific MLIP failure modes | Diverse ensemble exploits orthogonal failure modes across XGBoost / LightGBM / RF / MLP |
| Fixed-budget Pareto reporting | HSE06 Pareto reframe | Cost-aware backtest comparison at matched transaction budget |
| Lipschitz-with-empirical-measurement | Compressed Transformers Theorem 11 | Formal error bound on backtest noise via empirical autocorrelation measurement |

Each of these is adapted to the equity-ML context; the student does not need to know the original projects' details. Each appearance in this project is self-contained and standalone-defensible.

## What the student should NOT try to do

- **Not building a profitable trading system.** The contribution is diagnostic and methodological, not commercial.
- **Not making market predictions.** Any predictive results are research artifacts.
- **Not chasing state-of-the-art alpha.** Modest predictive performance is acceptable if the bias-mitigation story is sound.
- **Not promising regulatory compliance.** The framework supports auditability; it does not certify a system as regulator-compliant.
- **Not over-engineering the codebase.** Single-author Python package with clear modules, not a microservice architecture.
- **Not racing to publish.** Thesis quality > publication count. A clean thesis with one possible workshop paper at the end is better than three rushed submissions.

## How to start

1. Read `WORK_PLAN.md` end-to-end. It maps months to deliverables.
2. Set up the Python environment per `IMPLEMENTATION_GUIDE.md`.
3. Run the smoke test: download 6 months of NIFTY 50 daily prices via `yfinance`, train a baseline classifier (next-day up/down), run the first diagnostic (look-ahead check) against it. Confirms the pipeline works end-to-end on real data before scaling up.
4. Begin Month 1 work: literature review + dataset acquisition.

## Hard rules carried over from the supervisor's other projects

- **No fabricated citations.** Every paper cited has a verifiable DOI/arXiv. Skipping verification has bitten other projects in this lab.
- **Negative results are findings, not failures.** Report them prominently.
- **If a baseline beats your method at fixed cost/budget, say so.** Honesty about Pareto position is mandatory.
- **Audit trail before optimization.** Make decisions auditable before trying to make them better.

If you are a Claude Code instance picking this up: assume the student is competent in Python and standard ML but new to financial-ML specifics. Explain finance concepts (e.g., what "purged k-fold" is, why look-ahead matters) when introducing them. Keep code idiomatic Python; avoid clever one-liners that obscure intent.
