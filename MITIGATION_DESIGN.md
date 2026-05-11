# Mitigation Pipeline — Design

The secondary contribution: an integrated, bias-aware ensemble pipeline with audit trail. The diagnostics tell you *what* is wrong; the mitigation pipeline *fixes* it.

## Pipeline diagram

```
Raw market data (OHLCV + corporate-actions + sector metadata)
       |
       v
Provenance-tagged feature engineering
       | (every feature timestamped)
       v
PurgedKFold cross-validation (embargo = label horizon)
       |
       v
Diverse ensemble fitting (4 architectures)
       | (Linear, GBM, RF, MLP)
       v
Per-group conformal calibration
       | (sector × cap-bucket × liquidity-tier)
       | hierarchical fallback for sparse groups
       v
Intervention-consistency check
       | (permutation null + time-shuffle null)
       v
Audit-trail logging
       | (per signal: members, group, KS distance, intervention result, timestamps)
       v
Capacity-aware backtest with realistic costs
```

## Component-level design

### 1. PurgedKFold with embargo

```python
class PurgedKFold:
    """Lopez de Prado's time-respecting CV.

    Splits a time-ordered dataset into k folds. For each test fold:
      - Removes training samples whose labels overlap the test period.
      - Adds an embargo gap after the test period to prevent leakage
        from autocorrelated post-test residuals.

    Embargo defaults to 1% of dataset length but should be set to the
    label horizon for serial-correlated labels.
    """

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01,
                 label_horizon: int | None = None):
        self.n_splits = n_splits
        self.embargo = embargo_pct
        self.label_horizon = label_horizon

    def split(self, X, y, t):  # t = timestamp index
        # Per Lopez de Prado, Advances in Financial Machine Learning, Ch. 7
        ...
```

**Key invariant:** for every (i, j) pair where i is a test index and j is a train index, `|t[i] - t[j]| > embargo` AND `t[j] + label_horizon <= t[i]` OR `t[i] + label_horizon <= t[j]` (no label overlap).

### 2. Diverse ensemble

```python
class DiverseEnsemble:
    """Ensemble of architecturally distinct models.

    Diversity rationale: different inductive biases (linear vs tree vs neural)
    produce orthogonal error patterns; ensembling exploits this.

    Self-exclusion: when this ensemble is used to validate a candidate
    signal that was produced by one of its members, that member is
    removed for the validation pass. This is the protocol borrowed from
    the supervisor's ICE-CoT 3-rewriter design and adapted for equity
    signal validation.
    """

    def __init__(self, members: list[tuple[str, Estimator]],
                 aggregation: str = "median"):
        # members default:
        #   [("linear", LogisticRegression(C=1)),
        #    ("gbm",    LGBMClassifier(...)),
        #    ("rf",     RandomForestClassifier(...)),
        #    ("mlp",    MLPClassifier(hidden_layer_sizes=(32,)))]
        ...

    def fit(self, X, y, sample_weight=None):
        for name, est in self.members:
            est.fit(X, y, sample_weight=sample_weight)
        self._check_diversity_or_warn()

    def predict_proba(self, X):
        per_member = np.stack([est.predict_proba(X) for _, est in self.members])
        # axis 0 = members, axis 1 = samples, axis 2 = classes
        return self._aggregate(per_member)

    def predict_proba_self_excluded(self, X, excluded_member: str):
        per_member = np.stack([
            est.predict_proba(X)
            for name, est in self.members if name != excluded_member
        ])
        return self._aggregate(per_member)

    def _check_diversity_or_warn(self):
        # Compute pairwise correlation of OOF residuals across members.
        # If any pair > 0.95, log a warning: ensemble lacks diversity.
        ...
```

**Diversity verification:** out-of-fold residual correlations are computed in the fit method and recorded. If any pair has $|r| > 0.95$, the ensemble warns and recommends member replacement.

**Aggregation choices:**
- `median`: robust to one outlier member.
- `trimmed_mean`: trim top and bottom one before averaging.
- `weighted`: weights proportional to per-fold CV score (with multiple-testing correction on the weights).

Default: `median`.

### 3. Per-group conformal calibration

```python
class PerGroupConformal:
    """Mondrian-style conformal calibration with hierarchical fallback.

    Provides per-group prediction intervals at level (1 - alpha).
    The bound is assumption-dependent:
      P(y in interval | x in group_k) >= (1 - alpha) - L_k * (1 - lambda_k) * |q_k - q_parent|
    under local-Lipschitz CDF regularity. The KS-gate check is run at
    runtime; if KS > threshold for a group, the group falls back to its
    parent in the hierarchy (sector × cap × liquidity -> sector × cap ->
    sector -> global).
    """

    def __init__(self, group_fn, alpha=0.1, min_calibration_size=20,
                 ks_threshold=0.15, parent_fn=None):
        ...

    def fit(self, X_cal, y_cal, predictor):
        # 50/50 fold split: half for partition-validity check, half for
        # calibration quantiles. Borrowed from the supervisor's KSCP design.
        ...

    def predict_interval(self, X_test, predictor):
        for x in X_test:
            group = self.group_fn(x)
            if self._gate_rejects(group):
                group = self.parent_fn(group)
            q = self.quantiles[group]
            yield self._interval(predictor.predict(x), q)
```

**Group hierarchy:**
- Leaf: `(sector, cap_bucket, liquidity_tier)`
- Level 1 parent: `(sector, cap_bucket)`
- Level 2 parent: `(sector,)`
- Root: global

**KS-gate:** for each leaf, compute the KS distance between leaf and parent conformity-score distributions. If KS > 0.15 *AND* leaf has ≥ 15 calibration points, use the leaf's own quantile. Otherwise fall back.

### 4. Intervention-consistency check

```python
class InterventionCheck:
    """ICE-style permutation tests for signal authenticity.

    For each candidate signal, run:
      1. Permutation null on top-k SHAP features: signal should weaken.
      2. Permutation null on bottom-k SHAP features: signal should remain.
      3. Time-shuffle null (30-day rolling window): if signal is robust,
         the model is not exploiting temporal structure (red flag).

    Returns a boolean `is_authentic` and a per-test result dict.
    """

    def __init__(self, model, top_k: int = 10, n_perm: int = 50,
                 alpha: float = 0.05):
        ...

    def check(self, X, baseline_signal):
        ...
```

**Decision rule:** a signal is `is_authentic` iff:
- Top-k permutation null: signal drops by ≥ 2σ.
- Bottom-k permutation null: signal stays within 1σ.
- Time-shuffle: signal drops by ≥ 1σ (less strict because some signals are correctly time-independent).

The thesis reports the rate of `is_authentic` signals before vs after mitigation. Unauthentic signals are flagged in the audit trail, not filtered (the user / portfolio manager makes the inclusion decision).

### 5. Audit trail

```python
@dataclass
class SignalAuditRecord:
    """One row per generated signal."""
    timestamp: pd.Timestamp
    ticker: str
    signal_value: float
    signal_class: int                       # -1, 0, +1 for short/neutral/long
    ensemble_members_fired: list[str]
    ensemble_disagreement: float            # std across members
    calibration_group: tuple[str, str, str]
    calibration_group_fallback_level: int   # 0 if leaf used, 1/2/3 for fallback
    ks_distance: float
    intervention_authentic: bool
    intervention_details: dict
    feature_timestamps: dict[str, pd.Timestamp]
    model_version_hash: str
    pipeline_config_hash: str
```

Audit records are written to a Parquet file per backtest run, with one record per (date, ticker) signal. The supplementary materials of the thesis include a sample audit record walkthrough.

### 6. Capacity-aware backtesting

```python
class CapacityAwareBacktester:
    """Walk-forward backtester with realistic costs and capacity.

    Costs:
      - Round-trip transaction cost in basis points (configurable).
      - Slippage proportional to position size relative to ADV.
      - Bid-ask spread approximation based on liquidity tier.

    Capacity:
      - Max position size as a fraction of trailing ADV.
      - Portfolio-level gross exposure cap.

    Default config (US large-caps):
      - cost: 5 bps + 0.5 * (position / ADV_30d) * 100 bps
      - max_position: 5% of ADV_30d
      - gross_exposure_cap: 1.5x

    Default config (India large-caps, NIFTY 50):
      - cost: 10 bps + 1.0 * (position / ADV_30d) * 100 bps  (higher than US)
      - max_position: 3% of ADV_30d
      - gross_exposure_cap: 1.2x
    """

    def __init__(self, cost_bps: float, slippage_fn: Callable,
                 max_position_pct_adv: float, gross_cap: float):
        ...

    def run(self, signals_df: pd.DataFrame) -> BacktestResult:
        ...
```

**Reporting:** every backtest result includes:
- Cumulative return with bootstrap CI
- Sharpe with bootstrap CI
- Max drawdown
- Capacity-adjusted return (return × min(1, capacity_used))
- Per-sector hit rate
- Number of trades, average holding period
- **Frictionless counterpart** for comparison (in the appendix only; never in the headline result)

## Composition theorem (the formal core)

The thesis includes an informal theorem connecting the mitigation pipeline's error to its inputs:

**Theorem (Pipeline error decomposition).** Let $\hat{y}$ be the pipeline's predicted signal and $y$ the true future outcome. Then
$$|\hat{y} - y| \leq \underbrace{|\hat{y} - \bar{y}_{\text{ensemble}}|}_{\text{aggregation error}} + \underbrace{|\bar{y}_{\text{ensemble}} - y_{\text{cal}}|}_{\text{calibration error}} + \underbrace{|y_{\text{cal}} - y|}_{\text{coverage error}}.$$

Each term is independently bounded:
- Aggregation error: bounded by the ensemble's pairwise diversity and aggregation method.
- Calibration error: bounded by the per-group conformal quantile, *under the local-Lipschitz CDF assumption*.
- Coverage error: bounded by $(1 - \alpha) - L_k(1 - \lambda_k)|\hat{q}_k - \hat{q}_{\text{parent}}|$.

**Assumption transparency.** Each bound depends on at least one empirically-testable assumption (diversity, KS-gate, local Lipschitz). The audit trail records which assumptions were verified at runtime.

This is *not* a distribution-free guarantee. The thesis is explicit about this — the precedent in the supervisor's program is that overclaiming distribution-free guarantees has cost prior papers in review; the same discipline applies here.

## Hierarchical fallback specifics

When a leaf group has too few calibration samples or fails the KS-gate:

```
leaf (sector, cap_bucket, liquidity_tier)
    if n_cal >= 20 AND ks_to_parent < 0.15:
        use leaf
    else:
        cap_level (sector, cap_bucket)
        if n_cal >= 50 AND ks_to_parent < 0.20:
            use cap_level
        else:
            sector_level (sector,)
            if n_cal >= 100:
                use sector_level
            else:
                use global
```

The audit trail records which level was used per prediction.

## What this pipeline does NOT do

- Does not generate alpha. The pipeline is bias-aware infrastructure; the *signal source* is whatever model the user supplies.
- Does not certify regulatory compliance. The audit trail supports auditability; certification is out of scope.
- Does not handle intraday signals. Daily frequency only.
- Does not handle derivatives, fixed-income, or alternative assets. Equity cash market only.
- Does not provide live execution. The backtester is for evaluation; live deployment requires integration with broker APIs (out of scope; mentioned in "future work").

## Cross-references to other supervisor projects

For the student who wants to understand where these patterns come from:

- **PurgedKFold:** Lopez de Prado, "Advances in Financial Machine Learning," chapter 7. Standard in the field.
- **Diverse ensemble with self-exclusion:** adapted from the supervisor's ICE-CoT 3-rewriter design. The principle is identical: when validating output of model $M$, exclude $M$ from the validating ensemble.
- **Per-group conformal with KS gate:** adapted from the supervisor's KSCP (KG-Structured Conformal Prediction) project. The mathematical structure is identical; only the partition definition changes (chemistry knowledge graph → sector/cap/liquidity grouping).
- **Audit trail with testable axioms:** adapted from the supervisor's HSE06 Architecture B project. The discipline is identical: every decision logs its inputs, the assumptions checked at runtime, and the fallback level used.

The student does not need to read the supervisor's papers to build this pipeline. Each pattern is self-contained in this directory. The cross-references are for context and possible future thesis references.
