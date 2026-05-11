# Thesis Outline

Target length: 80–120 pages excluding bibliography. Chapter sizes are guides, not constraints.

## Front matter

- Title page
- Declaration of originality
- Acknowledgements
- Abstract (300 words)
- Table of contents, list of figures, list of tables, list of abbreviations
- **Disclaimer** (see `ETHICS_AND_DISCLAIMERS.md`): this thesis is a research artifact and does not constitute investment advice.

## Chapter 1 — Introduction (8–12 pages)

1.1 The role of ML in equity decision systems
1.2 What bias means in this context — five categories from the problem statement
1.3 Why bias matters: economic, regulatory, and scientific consequences
1.4 Research questions:
   - RQ1: Can the five-category bias taxonomy be operationalized into measurable diagnostics?
   - RQ2: Does a bias-aware ensemble pipeline produce defensible out-of-sample results compared to standard practice?
   - RQ3: How do bias patterns differ across markets (US large-cap vs Indian large-cap vs small-cap)?
1.5 Contributions of this thesis (see Section 1.6)
1.6 Thesis structure

## Chapter 2 — Background and Related Work (12–18 pages)

2.1 ML/NLP applications in equity systems (literature scan)
2.2 Sources of bias in financial ML
   - Survivorship and delisting
   - Look-ahead and timestamping
   - Selection effects (tradability, liquidity)
   - Labeling and annotation bias (especially in financial NLP)
   - Temporal leakage and autocorrelation
   - Multiple testing and hyperparameter overfitting
   - Coverage / concentration fairness
2.3 Existing mitigation literature
   - Lopez de Prado's purged k-fold and embargo
   - Bailey & Lopez de Prado on backtest overfitting probability
   - Cont's empirical-properties survey
   - Algorithmic fairness for ML (Hardt 2016, Mehrabi survey)
   - Conformal prediction for time series (Vovk, Tibshirani 2019, Gibbs & Candès 2021)
   - Ensemble methods in finance
2.4 Gap in the literature: an *integrated* diagnostic suite + mitigation pipeline with audit trail is missing. Existing tools address single bias types in isolation.

## Chapter 3 — Bias Diagnostic Suite (15–20 pages)

The methodological core, part 1.

3.1 Design principles
   - Each diagnostic: input is (model, dataset, metadata); output is a score in $[0, 1]$.
   - Synthetic-data validation: each diagnostic is tested against a deliberately biased synthetic dataset where the bias magnitude is known, and against a clean control.
   - Threshold defaults favor false-positive over false-negative — better to over-warn than miss a real bias.

3.2 The seven diagnostics
   3.2.1 Survivorship-bias check
   3.2.2 Look-ahead detection
   3.2.3 Temporal-leakage measurement (random-CV vs purged-CV gap)
   3.2.4 Label-imbalance and class-distribution analysis
   3.2.5 Regime-conditional performance split
   3.2.6 Coverage-fairness (per-sector, per-cap, per-liquidity-tier)
   3.2.7 Multiple-testing correction

3.3 The audit-report generator
   - JSON + Markdown output
   - Aggregate "overall bias risk" score

3.4 Limitations
   - The diagnostics measure *known* bias types; novel bias mechanisms may evade detection.
   - Thresholds are heuristic; sensitivity analysis is reported.

## Chapter 4 — Mitigation Pipeline (15–20 pages)

The methodological core, part 2.

4.1 Design principles
   - Time-respecting evaluation (no random CV).
   - Diverse ensemble for orthogonal failure coverage.
   - Per-group calibration for fair coverage.
   - Intervention checks for signal authenticity.
   - Audit trail per decision.

4.2 Time-aware cross-validation
   - Purged k-fold with embargo
   - Walk-forward analysis
   - Implementation details

4.3 Diverse ensemble
   - Member selection (linear, tree boosting, random forest, small MLP)
   - Pairwise diversity verification
   - Self-exclusion protocol borrowed from intervention-consistency literature

4.4 Per-group conformal calibration
   - Group definition: sector × cap × liquidity
   - Hierarchical fallback for sparse groups
   - **Assumption-dependent guarantee:** coverage is $(1-\alpha) - L_k(1-\lambda_k)|\hat{q}_k - \hat{q}_{\text{parent}}|$ under local CDF regularity; this is *not* a distribution-free bound. Tested via runtime KS gate.

4.5 Intervention-consistency checks
   - Permutation nulls
   - Time-shuffle null
   - Empirical decision threshold

4.6 Audit trail
   - Per-signal log structure
   - Reproducibility implications

4.7 Capacity-aware backtesting
   - Transaction cost model (bps + spread)
   - Slippage as a function of position size
   - Realistic position limits

## Chapter 5 — Case Study 1: US Large-Caps (12–15 pages)

5.1 Dataset (S&P 500 constituents 2010–2023)
5.2 Bias audit of a naive baseline pipeline
   - All seven diagnostic scores reported with bootstrap CIs.
5.3 Application of the mitigation pipeline
5.4 Before/after comparison
   - Bias scores (Table)
   - Out-of-sample Sharpe with realistic costs (Figure)
   - Drawdown profile (Figure)
   - Per-sector hit rate (Figure)
5.5 Honest framing of results
   - Naive backtests are usually inflated; bias-aware backtests give defensible numbers, even if they look "worse."
   - The thesis-level finding is the bias reduction, not the alpha.

## Chapter 6 — Case Study 2: Indian Large-Caps (10–12 pages)

6.1 Dataset (NIFTY 50, 2010–2023)
6.2 India-specific bias considerations
   - F&O introduction timing
   - Sectoral classification changes
   - Liquidity tier shifts
6.3 Bias audit
6.4 Mitigation results
6.5 Comparison with the US case study: where do bias patterns differ?

## Chapter 7 — Case Study 3: Small-Caps and Drift (10–12 pages)

7.1 Dataset (NIFTY Smallcap 250 or Russell 2000 subset, 2015–2023)
7.2 Higher-severity bias considerations
   - Survivorship: highest of the three datasets
   - Liquidity: time-varying and uneven
   - Regulatory effects on small-cap volatility
7.3 Drift detection
7.4 Performance gap: high-drift vs low-drift periods
7.5 Reflection on the limits of the framework

## Chapter 8 — Discussion (8–12 pages)

8.1 Synthesis across case studies
   - What bias categories are universal?
   - What is market-specific?
   - Which diagnostics give the most value per compute spent?
8.2 The bias-alpha trade-off
   - Honest reporting that bias mitigation often reduces apparent alpha
   - Why this is a feature, not a bug
8.3 Comparison with prior work
   - Where this thesis overlaps with Lopez de Prado, Bailey, and others
   - Where it adds something new (integrated diagnostic + mitigation + audit trail)
8.4 Limitations
   - Open-data-only constraint
   - Daily frequency (intraday biases out of scope)
   - Single-asset-class (equities only)
   - No deep NLP (kept to bag-of-features for tractability; news-text module is a stretch goal)
8.5 Future work
   - Multi-asset-class generalization
   - LLM-based news analysis with bias-aware fine-tuning
   - Live forward testing
   - Integration with existing portfolio-construction tools

## Chapter 9 — Conclusion (3–5 pages)

9.1 Summary of contributions
9.2 Answer to research questions (RQ1–RQ3)
9.3 Closing remarks

## Bibliography

Target: 60–100 references. See `LITERATURE_REVIEW.md` for the starter list.

## Appendices

A. Mathematical formulation of each diagnostic
B. Per-group conformal-prediction proof sketch with explicit Lipschitz-regularity assumption
C. Full hyperparameter tables for every model trained
D. Per-dataset reproducibility checklist
E. Code availability and licensing
F. List of figures and tables with locations

## Style guidelines

- Past tense for completed work; future tense reserved for "future work" section only.
- No first-person plural ("we") in single-author thesis; use passive voice or single-author "I".
- Every figure has: a one-sentence caption summary, a paragraph in the text describing what the figure shows, the data source, and the random seed (if applicable).
- Every table has the same metadata.
- Every numerical claim has either a citation, a confidence interval, or a reference to the figure/table where the underlying data is plotted.
- No phrase like "obviously" or "clearly" — show the reasoning instead.
- No phrase like "state-of-the-art" without a benchmark comparison.

## Honest-reporting policy (carry into the thesis)

- If a result is negative, headline it.
- If a baseline matches the proposed method, say so without spin.
- If a diagnostic's threshold is sensitive, run the sensitivity study and report it.
- If a finding contradicts prior work, double-check it; if it still holds, foreground it.
- If a result is "too good to be true," audit before reporting.
