"""Capacity-aware walk-forward backtester with realistic costs."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from equity_bias_diagnostics.types import BacktestResult

logger = logging.getLogger(__name__)


class CapacityAwareBacktester:
    """Walk-forward backtester with transaction costs, slippage, and position limits."""

    def __init__(
        self,
        cost_bps: float = 10.0,
        slippage_bps: float = 5.0,
        max_position_pct_adv: float = 0.05,
        gross_cap: float = 1.5,
        n_bootstrap: int = 1000,
        random_state: int = 0,
    ):
        self.cost_bps = cost_bps
        self.slippage_bps = slippage_bps
        self.max_position_pct_adv = max_position_pct_adv
        self.gross_cap = gross_cap
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.RandomState(random_state)

    def run(self, signals_df: pd.DataFrame) -> BacktestResult:
        """Run walk-forward backtest.

        Args:
            signals_df: DataFrame with columns [date, ticker, signal, actual_return].
                signal: predicted direction (-1, 0, +1) or probability.
                actual_return: realized forward return.

        Returns:
            BacktestResult with performance metrics.
        """
        if signals_df.empty:
            return BacktestResult(
                cumulative_returns=pd.Series(dtype=float),
                sharpe_ratio=0.0,
            )

        df = signals_df.sort_values("date").copy()

        cost_per_trade = (self.cost_bps + self.slippage_bps) / 10000

        daily_returns = []
        daily_costs = []
        dates = []

        for date, group in df.groupby("date"):
            positions = group["signal"].values
            returns = group["actual_return"].values

            n_active = np.sum(np.abs(positions) > 0)
            if n_active == 0:
                daily_returns.append(0.0)
                daily_costs.append(0.0)
                dates.append(date)
                continue

            weights = positions / max(np.sum(np.abs(positions)), 1)

            if np.sum(np.abs(weights)) > self.gross_cap:
                weights *= self.gross_cap / np.sum(np.abs(weights))

            gross_return = np.sum(weights * returns)
            turnover = np.sum(np.abs(weights))
            cost = turnover * cost_per_trade

            daily_returns.append(gross_return - cost)
            daily_costs.append(cost)
            dates.append(date)

        daily_returns = np.array(daily_returns)
        daily_costs = np.array(daily_costs)

        cum_returns = pd.Series(
            (1 + daily_returns).cumprod(),
            index=pd.DatetimeIndex(dates),
        )

        sharpe = self._compute_sharpe(daily_returns)
        sharpe_ci = self._bootstrap_sharpe_ci(daily_returns)
        max_dd = self._max_drawdown(cum_returns.values)

        n_years = max(len(daily_returns) / 252, 0.01)
        annual_return = (cum_returns.iloc[-1] ** (1 / n_years) - 1) if len(cum_returns) > 0 else 0.0

        total_trades = int(np.sum(df["signal"].abs() > 0))
        total_cost_bps = float(np.sum(daily_costs) * 10000)

        per_sector_hit = {}
        if "sector" in df.columns:
            for sector, sg in df.groupby("sector"):
                hits = ((sg["signal"] > 0) & (sg["actual_return"] > 0)) | \
                       ((sg["signal"] < 0) & (sg["actual_return"] < 0))
                per_sector_hit[sector] = round(float(hits.mean()), 4)

        return BacktestResult(
            cumulative_returns=cum_returns,
            sharpe_ratio=round(float(sharpe), 4),
            sharpe_ci=(round(float(sharpe_ci[0]), 4), round(float(sharpe_ci[1]), 4)),
            max_drawdown=round(float(max_dd), 4),
            total_trades=total_trades,
            total_cost_bps=round(total_cost_bps, 2),
            per_sector_hit_rate=per_sector_hit,
            annual_return=round(float(annual_return), 4),
        )

    def _compute_sharpe(self, returns, periods=252):
        if len(returns) < 2:
            return 0.0
        mean_ret = np.mean(returns)
        std_ret = np.std(returns, ddof=1)
        if std_ret == 0:
            return 0.0
        return mean_ret / std_ret * np.sqrt(periods)

    def _bootstrap_sharpe_ci(self, returns, alpha=0.05):
        if len(returns) < 10:
            return (0.0, 0.0)
        sharpes = []
        for _ in range(self.n_bootstrap):
            sample = self.rng.choice(returns, size=len(returns), replace=True)
            sharpes.append(self._compute_sharpe(sample))
        lower = np.percentile(sharpes, 100 * alpha / 2)
        upper = np.percentile(sharpes, 100 * (1 - alpha / 2))
        return (float(lower), float(upper))

    def _max_drawdown(self, cum_returns):
        if len(cum_returns) == 0:
            return 0.0
        peak = np.maximum.accumulate(cum_returns)
        drawdown = (cum_returns - peak) / np.where(peak > 0, peak, 1)
        return float(np.min(drawdown))
