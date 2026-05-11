# Literature Review — Starter Reading List

This is a starter list. The student will extend it during Month 1 to ~60–100 references in the final thesis. Group items below are roughly ordered by importance for the project.

## Core: financial ML bias and validation

### Must-read foundational
1. **Bailey, D. H., Borwein, J., Lopez de Prado, M., & Zhu, Q. J. (2014).** *Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance.* Notices of the AMS, 61(5), 458–471.
   - Why: foundational paper on backtest-overfitting probability. Cite in every chapter that mentions hyperparameter sweeps.

2. **Bailey, D. H. & Lopez de Prado, M. (2014).** *The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting and non-normality.* The Journal of Portfolio Management, 40(5), 94–107.
   - Why: directly applicable to the multiple-testing diagnostic. Use the deflated-Sharpe formula in the thesis.

3. **Lopez de Prado, M. (2018).** *Advances in Financial Machine Learning.* Wiley.
   - Why: chapters 4 (labels), 7 (cross-validation), and 14 (backtest statistics) are core to this project. Chapter 7 in particular is the source of PurgedKFold.
   - Note: book chapter; cite specific chapters not the whole book.

### Empirical-properties context
4. **Cont, R. (2001).** *Empirical properties of asset returns: stylized facts and statistical issues.* Quantitative Finance, 1(2), 223–236.
   - Why: foundational survey of stylized facts (fat tails, volatility clustering, leverage effects). Used to justify why naive ML approaches fail on financial time series.

5. **Harvey, C. R., Liu, Y., & Zhu, H. (2016).** *... and the cross-section of expected returns.* Review of Financial Studies, 29(1), 5–68.
   - Why: 316 "discovered" factors, most spurious after multiple-testing correction. Directly motivates the multiple-testing diagnostic.

### Survivorship and selection bias
6. **Brown, S. J., Goetzmann, W., Ibbotson, R. G., & Ross, S. A. (1992).** *Survivorship bias in performance studies.* The Review of Financial Studies, 5(4), 553–580.
   - Why: foundational reference for the survivorship diagnostic.

7. **Elton, E. J., Gruber, M. J., & Blake, C. R. (1996).** *Survivor bias and mutual fund performance.* The Review of Financial Studies, 9(4), 1097–1120.
   - Why: empirical magnitude of survivorship bias on long-run performance estimates.

### Time-series cross-validation
8. **Bergmeir, C., Hyndman, R. J., & Koo, B. (2018).** *A note on the validity of cross-validation for evaluating autoregressive time series prediction.* Computational Statistics & Data Analysis, 120, 70–83.
   - Why: theoretical foundation for time-aware CV protocols.

9. **Cerqueira, V., Torgo, L., & Mozetič, I. (2020).** *Evaluating time series forecasting models: An empirical study on performance estimation methods.* Machine Learning, 109(11), 1997–2028.
   - Why: empirical comparison of CV protocols; useful for the temporal-leakage diagnostic's validation.

## Conformal prediction and uncertainty

10. **Vovk, V., Gammerman, A., & Shafer, G. (2005).** *Algorithmic Learning in a Random World.* Springer.
    - Why: foundational text for conformal prediction. Mondrian conformal (Section 4 of the book) is the basis for per-group calibration.

11. **Tibshirani, R. J., Foygel Barber, R., Candès, E. J., & Ramdas, A. (2019).** *Conformal prediction under covariate shift.* NeurIPS.
    - Why: handles the time-series situation where calibration and test distributions differ. The thesis acknowledges this as an open assumption.

12. **Gibbs, I. & Candès, E. (2021).** *Adaptive conformal inference under distribution shift.* NeurIPS.
    - Why: adaptive variant; if static conformal coverage degrades over time in the case studies, this provides a path to address it.

13. **Romano, Y., Patterson, E., & Candès, E. (2019).** *Conformalized quantile regression.* NeurIPS.
    - Why: width-adaptive intervals. Useful comparison baseline.

## Ensemble methods in finance

14. **Krauss, C., Do, X. A., & Huck, N. (2017).** *Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500.* European Journal of Operational Research, 259(2), 689–702.
    - Why: empirical benchmark for ensembles of diverse architectures on S&P 500. Direct precedent for this thesis's ensemble structure.

15. **Sahu, A., Rooj, S., & Sahoo, A. K. (2023 or later).** Recent ensemble-for-equity papers — student to identify 2–3 contemporary works.

## Algorithmic fairness (general ML)

16. **Hardt, M., Price, E., & Srebro, N. (2016).** *Equality of opportunity in supervised learning.* NeurIPS.
    - Why: foundational fairness definition. Adapt for per-sector / per-cap-bucket fairness in equity systems.

17. **Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., & Galstyan, A. (2021).** *A survey on bias and fairness in machine learning.* ACM Computing Surveys, 54(6), 1–35.
    - Why: comprehensive taxonomy of biases; useful for situating the equity-specific biases in the broader fairness literature.

18. **Barocas, S., Hardt, M., & Narayanan, A. (2019).** *Fairness and Machine Learning.* fairmlbook.org.
    - Why: textbook treatment; reference for the "fairness is not a single quantity" framing.

## Multiple testing and statistical rigor

19. **Benjamini, Y. & Hochberg, Y. (1995).** *Controlling the false discovery rate: A practical and powerful approach to multiple testing.* Journal of the Royal Statistical Society: Series B, 57(1), 289–300.
    - Why: foundation for the multiple-testing diagnostic's FDR option.

20. **White, H. (2000).** *A reality check for data snooping.* Econometrica, 68(5), 1097–1126.
    - Why: directly addresses backtest data-snooping; useful for connecting the multiple-testing diagnostic to the financial-economics literature.

## NLP for finance (for stretch-goal news module)

21. **Loughran, T. & McDonald, B. (2011).** *When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks.* The Journal of Finance, 66(1), 35–65.
    - Why: foundational financial-sentiment dictionary; baseline for any NLP analysis on financial text.

22. **Yang, Y., Uy, M. C. S., & Huang, A. (2020).** *FinBERT: A pretrained language model for financial communications.* arXiv:2006.08097.
    - Why: domain-specific BERT for finance; cite if the stretch-goal NLP module is built.

## Regulatory and audit-trail context

23. **MAS (Monetary Authority of Singapore, 2018).** *Principles to promote fairness, ethics, accountability and transparency (FEAT) in the use of artificial intelligence and data analytics in Singapore's financial sector.*
    - Why: regulatory-context reference for why audit trails matter. Used in the introduction.

24. **European Banking Authority (2021).** *EBA discussion paper on machine learning for IRB models.*
    - Why: European-side regulatory context.

25. **SEBI India guidelines on algorithmic trading** (search for the latest applicable circular).
    - Why: India-specific regulatory context for the NIFTY case study.

## Drift detection

26. **Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014).** *A survey on concept drift adaptation.* ACM Computing Surveys, 46(4), 1–37.
    - Why: foundation for the drift-detection module in Month 10.

## Background — original problem statement source

Cite the original problem statement (Annexure-I provided by the student's M.Tech program) as the source for the thesis's research questions. The exact citation form depends on the program — student to confirm with supervisor.

## Reading discipline

- **Two papers per week, no more.** Quality over quantity.
- For each paper, write 3 bullets in `NOTES.md`:
  1. What is the central claim?
  2. What is the experimental evidence?
  3. What does it imply for *this* thesis?
- If a paper is foundational, read it twice — once for the headline, once for the details.

## Citation discipline (rules carried from supervisor's other projects)

- **Every citation must have a verifiable DOI, arXiv ID, or stable URL.** Run a verification pass before thesis submission.
- **No fabricated authors or venues.** If unsure, don't cite.
- **No citing a paper you haven't read.** "Read" includes at least the abstract, introduction, methods, and main results.

## What to add as the thesis progresses

- For each case study, add 5–10 references specific to that market (US large-cap equity literature, India equity literature, small-cap-specific papers).
- For each diagnostic, add 2–3 references that motivate the bias type addressed.
- For each design choice in the mitigation pipeline, add the reference that motivates it.
- Final bibliography target: 60–100 references.
