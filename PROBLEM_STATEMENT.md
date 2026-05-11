# Problem Statement (Annexure-I, verbatim from the M.Tech program)

## Title

**Bias in Equity Decision Systems: Analysis and a Mitigation Approach**

## Abstract of Problem Statement

Equity decision systems—spanning research screens, signal generation, portfolio construction, and risk controls—are increasingly powered by machine learning and natural language processing over market data, news, filings, and earnings calls. Despite rapid advances, such systems remain vulnerable to systematic bias that inflates backtested performance, distorts risk estimates, and undermines reproducibility. Bias can enter at multiple stages: data and timing (survivorship and delisting omissions, look-ahead from using information unavailable at decision time, selection effects from today's tradability or liquidity), labeling and domain transfer in financial text (annotation bias, class imbalance, shifting terminology), modeling and validation (temporal leakage from autocorrelation and overlapping labels, optimistic splits, extensive hyperparameter search), evaluation and reporting (metrics that ignore costs, capacity, and slippage), and coverage fairness (signals that appear to work but concentrate risk in particular market-cap buckets, sectors, or liquidity tiers). The consequences are overconfident predictions, fragile live performance, concentrated exposures, compliance challenges, and erosion of stakeholder trust.

This problem is especially relevant in the current environment. Cheap compute and abundant alternative data have accelerated exploratory modeling, increasing the likelihood of multiple testing artifacts. Language models can extract nuanced signals but also amplify dataset and perspective biases when domain specificity and time alignment are weak. Markets themselves are regime-prone, so patterns that look stable in-sample may degrade abruptly out of sample. Meanwhile, regulators and risk committees expect transparency, audit trails, and defensible methodology before models influence capital allocation. For emerging and rapidly evolving markets, public data accessibility invites innovation while magnifying the need for disciplined, bias-aware engineering.

Technological solutions can help by making bias explicit, measurable, and correctable. Useful directions include rigorous bias audits integrated into the research workflow; time-aware validation and testing protocols that respect market chronology; uncertainty-aware inference and reporting that avoid overconfident, brittle decisions; provenance tracking and time-stamping to ensure only information available at trade time is used; calibration, stress testing, and regime-wise robustness checks; capacity- and cost-aware simulation so signals are evaluated under realistic execution; reproducible pipelines with open datasets and clear documentation; and continuous monitoring for drift with alerts and retraining policies. Complementary mechanisms, such as drawing evidence from diverse sources and aggregating judgments across independent models and perspectives, can reduce single-model bias and improve reliability.

This thesis will analyze bias in equity decision systems and present a mitigation approach that demonstrably reduces its impact on inference quality and downstream decisions. The expected outcome is a clearer understanding of where bias arises, practical diagnostics to detect it, and a defensible, implementable method that improves robustness, transparency, and trust in equity decision workflows.

---

## How this thesis answers the problem statement

The problem statement names five bias categories. This thesis operationalizes each as a measurable diagnostic and integrates them into a mitigation pipeline:

| Problem-statement category | Operational diagnostic | Mitigation component |
|---|---|---|
| Data and timing: survivorship, look-ahead, selection | `survivorship.py`, `lookahead.py` | Provenance-tagged feature pipeline; point-in-time dataset construction |
| Labeling and domain transfer in financial text | `label_imbalance.py` (and stretch-goal NLP module) | Class-weighting; per-bucket resampling |
| Modeling and validation: temporal leakage, optimistic splits, hyperparameter search | `temporal_leakage.py`, `multiple_testing.py` | `PurgedKFold` with embargo; Bonferroni/FDR-corrected sweeps |
| Evaluation and reporting: costs, capacity, slippage | (embedded in `EVALUATION_PROTOCOL.md`) | `CapacityAwareBacktester` with realistic costs |
| Coverage fairness: market-cap, sector, liquidity | `coverage_fairness.py`, `regime_split.py` | `PerGroupConformal` (Mondrian-style) with hierarchical fallback |

Beyond the named categories, the thesis adds:

- **Intervention-consistency checks** to test whether a signal is causally robust (`intervention.py`).
- **Audit trail** per signal recording every input timestamp, every assumption checked at runtime, every fallback level used (`audit_trail.py`).
- **Drift detection** as a continuous-monitoring extension (`drift.py`).

---

## Expected outcomes (per the abstract, restated as measurable deliverables)

> "...a clearer understanding of where bias arises..."

Delivered via: Chapter 2 (literature) + Chapter 3 (diagnostics) + Chapter 8 (cross-market synthesis).

> "...practical diagnostics to detect it..."

Delivered via: `equity_bias_diagnostics/` Python package, validated on synthetic and real data.

> "...a defensible, implementable method that improves robustness, transparency, and trust in equity decision workflows."

Delivered via: `equity_bias_mitigation/` Python package + three case studies + audit-trail logging.

---

## Out of scope (explicit)

The problem statement is broad. The thesis explicitly limits scope to:

- Equity cash market only (no derivatives, fixed income, or other asset classes).
- Daily frequency only (no intraday).
- Open / university-licensed data only (no paid feeds).
- Three case studies (no exhaustive market sweep).
- Static published thesis (no live deployment, no continuous-monitoring service).

These limits are stated in Chapter 8 (Limitations) of the thesis.
