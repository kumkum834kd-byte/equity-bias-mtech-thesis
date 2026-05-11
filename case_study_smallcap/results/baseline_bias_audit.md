# Bias Audit Report

**Overall risk score:** 1.00
**Critical flags:** survivorship_bias

| Diagnostic | Score | Severity | Recommendation |
|---|---|---|---|
| survivorship_bias | 1.00 | critical | Augment universe with delisted-security data from CRSP, NSE/BSE archives; if unavailable, disclose survivorship caveat in all results. |
| lookahead_bias | 0.00 | clean | Re-engineer feature pipeline to track computation time per feature; assert comp_time <= decision_time in unit tests. |
| temporal_leakage | 0.21 | clean | Switch all CV to PurgedKFold with embargo = label horizon. |
| label_imbalance | 0.00 | clean | Apply class-weighting or per-bucket resampling; report per-bucket metrics rather than aggregate accuracy. |
| regime_split | 0.01 | clean | Train regime-conditional models or report per-regime metrics. If the strategy works only in one regime, label it appropriately. |
| coverage_fairness | 0.01 | clean | Apply per-group conformal calibration (Mondrian); report per-group metrics; consider rebalancing confidence across groups. |
| multiple_testing | 0.00 | clean | No correction needed for single configuration. |