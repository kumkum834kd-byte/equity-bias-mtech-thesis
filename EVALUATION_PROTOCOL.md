# Evaluation Protocol

How to measure success for each deliverable. Anchored to the research questions from `THESIS_OUTLINE.md`.

## Research questions and their evaluation

### RQ1: Can the bias taxonomy be operationalized into measurable diagnostics?

**Operational measure.** Each of the 7 diagnostics must satisfy:

| Property | Test | Acceptance criterion |
|---|---|---|
| **Sensitivity** | Run on synthetic dataset with deliberate bias (severity = 1.0) | score ≥ 0.7 |
| **Specificity** | Run on synthetic clean dataset (severity = 0.0) | score ≤ 0.2 |
| **Monotonicity** | Run across 5 severity levels (0.0, 0.25, 0.5, 0.75, 1.0) | Spearman $\rho > 0.7$ between severity and score |
| **Robustness** | Repeat sensitivity test with 3 different injection mechanisms | All three score ≥ 0.7 |
| **Speed** | Single-diagnostic call on full real dataset | < 60 seconds |
| **Reproducibility** | Re-run with same seed and config | Bit-identical output |

A diagnostic fails RQ1 if any of these is missed. The thesis records each metric in a per-diagnostic table.

**Aggregate measure of RQ1.** RQ1 is "answered positively" iff at least 6 of the 7 diagnostics meet all six properties.

### RQ2: Does a bias-aware ensemble pipeline produce defensible out-of-sample results vs standard practice?

**Operational measure.** For each case study (US, India, small-cap), compare two pipelines on the **same out-of-sample period**:

| Pipeline | Description |
|---|---|
| **Naive baseline** | Random k-fold CV, single XGBoost, no calibration, frictionless backtest |
| **Bias-aware mitigated** | PurgedKFold + diverse ensemble + per-group conformal + intervention checks + capacity-aware backtest |

**Comparison metrics:**

1. **Bias-score reduction** (the primary metric):
   - Sum of bias scores before vs after.
   - Acceptance: ≥ 4 of 7 diagnostics drop by ≥ 0.3.

2. **Out-of-sample performance with realistic costs** (secondary, honestly reported):
   - Walk-forward Sharpe ratio with bootstrap CI (1000 resamples).
   - Maximum drawdown.
   - Per-sector hit rate.
   - **The mitigated pipeline is expected to show *lower* Sharpe than the naive baseline because the naive baseline is inflated by exactly the biases the mitigated pipeline removes. This is the expected and correct outcome, not a failure.**

3. **Capacity adjustment:**
   - Effective return after capacity caps.
   - Realistic vs frictionless backtest gap.

4. **Reproducibility:**
   - Both pipelines run from `make case-us` (etc.) end-to-end.
   - Results bit-identical on re-run.

**RQ2 is "answered positively" iff:**
- Bias-score reduction is achieved in all 3 case studies, AND
- The mitigated pipeline's results survive a hostile audit (see below), AND
- All claims are reproducible from the codebase.

### RQ3: How do bias patterns differ across markets?

**Operational measure.** Cross-tabulate per-diagnostic scores across (US, India, small-cap) and produce a comparative table:

| Diagnostic | US large-cap score | India large-cap score | Small-cap score | Pattern observed |
|---|---|---|---|---|
| Survivorship | ... | ... | ... | (descriptive) |
| Look-ahead | ... | ... | ... | ... |
| Temporal leakage | ... | ... | ... | ... |
| ... | | | | |

**RQ3 is "answered positively" iff:**
- At least one diagnostic shows *quantitatively different* patterns across markets (not just noisy variations of the same value), AND
- The thesis articulates *why* the pattern differs (regulatory, microstructure, data-availability reasons), AND
- The difference survives a sensitivity-analysis pass (different time windows, different parameter choices).

## Hostile-audit protocol

Before claiming any positive result, the student runs a hostile-audit pass on their own work. This mirrors the discipline carried from the supervisor's other projects.

### Hostile-audit checklist

For every claimed result in the thesis:

- [ ] **Look-ahead audit:** for every feature in the pipeline, can I prove its computation_time ≤ decision_time? If not, fix and re-run.
- [ ] **Universe audit:** is the dataset universe point-in-time, or am I implicitly using today's constituents? If implicit, disclose.
- [ ] **Multiple-testing audit:** how many configurations did I try? Is the reported result the best-of-many or a pre-registered single config? If best-of-many, apply correction.
- [ ] **Random-CV audit:** did any step use random CV instead of purged? If yes, fix and re-run.
- [ ] **Cost audit:** does the headline result use realistic costs, or did I forget bid-ask spread? If frictionless, the headline must be relabeled "frictionless" and the realistic version must be in the headline.
- [ ] **Period audit:** does the result depend on a specific historical window? Re-run on a different window; if the result changes, disclose.
- [ ] **Sensitivity audit:** does the result change qualitatively when I shift thresholds by ±10%? If yes, report the sensitivity.

### "Too good to be true" red-line

If any of these triggers, assume bias before assuming alpha:

- Sharpe ratio > 3 with realistic costs.
- AUC > 0.90 on next-day price direction.
- Backtest cumulative return / max drawdown > 10.
- Diagnostic score < 0.05 on every diagnostic for a real dataset (likely the diagnostic is broken).

When any of these trigger, *stop the thesis writing*, audit the pipeline thoroughly, document what was found, and only resume once the result is either understood or reframed.

## Statistical-rigor checklist

Per result reported in the thesis:

- [ ] Confidence interval (bootstrap, parametric, or analytical) is reported.
- [ ] Sample size is reported.
- [ ] Statistical-test choice is justified (one-sided vs two-sided, parametric vs non-parametric).
- [ ] Multiple-testing correction is applied where applicable.
- [ ] The reported number is **not** the best of a sweep without correction.

## Reporting templates

### Per-diagnostic table (used in Chapter 3)

```
Diagnostic: <name>
─────────────────────────────────────────
Synthetic sensitivity (severity=1.0):  X.XX  (target ≥ 0.7)
Synthetic specificity (severity=0.0):  X.XX  (target ≤ 0.2)
Monotonicity (Spearman ρ):              X.XX  (target ≥ 0.7)
Robustness (3 mechanisms):              [pass/pass/pass]
Speed (US large-cap, 13 years):         XX s
US large-cap real-data score:           X.XX  ± X.XX (95% bootstrap)
India large-cap real-data score:        X.XX  ± X.XX
Small-cap real-data score:              X.XX  ± X.XX
─────────────────────────────────────────
```

### Per-case-study comparison table (used in Chapters 5, 6, 7)

```
Case study: <market>
                                      Naive         Mitigated     Δ
─────────────────────────────────────────────────────────────────────────
Bias scores:
  Survivorship                         X.XX          X.XX          ↓X.XX
  Look-ahead                           X.XX          X.XX          ↓X.XX
  Temporal leakage                     X.XX          X.XX          ↓X.XX
  Label imbalance                      X.XX          X.XX          ↓X.XX
  Regime split                         X.XX          X.XX          ↓X.XX
  Coverage fairness                    X.XX          X.XX          ↓X.XX
  Multiple testing                     X.XX          X.XX          ↓X.XX

Performance (out-of-sample, 2020–2023):
  Sharpe (frictionless)                X.XX          X.XX
  Sharpe (realistic costs)             X.XX [CI]     X.XX [CI]
  Max drawdown                         XX.X%         XX.X%
  Capacity-adjusted return             X.XX%/yr      X.XX%/yr
  Per-sector hit-rate variance         X.XX          X.XX

Reproducibility:
  `make case-XX` succeeds              [yes/no]      [yes/no]
─────────────────────────────────────────────────────────────────────────
```

## Defense-readiness checklist

Before the thesis defense:

- [ ] Every claim in the thesis has a corresponding script, notebook, or run-output file.
- [ ] All three case studies reproduce from a clean checkout (verified by re-running on a different machine if possible).
- [ ] Defense slides include the hostile-audit pass results explicitly.
- [ ] Limitations section honestly covers: data scope, frequency scope, asset-class scope, regulatory-jurisdiction scope.
- [ ] At least three "what if a reviewer asks X" rebuttals are prepared, including:
  1. "Why didn't you use Bloomberg / Refinitiv?" — open-data requirement, reproducibility argument.
  2. "Why is the bias-aware Sharpe lower than the naive Sharpe?" — naive backtests are inflated; the framing is bias-reduction, not alpha-generation.
  3. "How is this different from Lopez de Prado's PurgedKFold?" — PurgedKFold is one of seven diagnostics; the integrated diagnostic suite + audit trail + per-group calibration is the contribution.
- [ ] A workshop-paper-shaped 4–6 page draft exists, even if not submitted.
- [ ] Open-source release tagged on GitHub.

## Out-of-scope deliverables (do not pursue)

- Live trading.
- Profitable strategy demonstration.
- Regulatory certification.
- Multi-asset-class generalization.
- Intraday signals.
- Deep NLP fine-tuning (unless stretch goal).
