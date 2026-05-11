"""Integration test for the full bias-aware pipeline."""

from equity_bias_diagnostics.synthetic import synthetic_dataset
from equity_bias_mitigation.pipeline import BiasAwarePipeline, NaiveBaselinePipeline


def test_full_pipeline_runs_on_synthetic():
    ds = synthetic_dataset("clean", severity=0.0, n_tickers=20, n_days=500, seed=0)
    pipeline = BiasAwarePipeline(
        n_splits=3, cost_bps=10, run_intervention=False, random_state=0
    )
    result = pipeline.run(ds)
    assert result.backtest_result is not None
    assert result.bias_report is not None
    assert len(result.audit_records) > 0
    assert result.signals is not None


def test_naive_baseline_runs():
    ds = synthetic_dataset("clean", severity=0.0, n_tickers=20, n_days=500, seed=0)
    pipeline = NaiveBaselinePipeline(random_state=0)
    result = pipeline.run(ds)
    assert result.backtest_result is not None
    assert result.bias_report is not None
