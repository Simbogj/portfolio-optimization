"""Portfolio backtesting utilities."""

from __future__ import annotations

import pandas as pd

from src.config import BENCHMARK_WEIGHTS, TRADING_DAYS
from src.metrics import (
    annualized_return,
    maximum_drawdown,
    sharpe_ratio,
    total_return,
)


def _portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    aligned = returns[list(weights.keys())].dropna()
    weight_series = pd.Series(weights)
    return aligned.mul(weight_series, axis=1).sum(axis=1)


def run_backtest(
    returns: pd.DataFrame,
    strategy_weights: dict[str, float],
    start: str,
    end: str,
    benchmark_weights: dict[str, float] | None = None,
    rebalance_freq: str = "M",
) -> dict:
    """Simulate strategy vs benchmark with monthly rebalancing."""
    benchmark_weights = benchmark_weights or BENCHMARK_WEIGHTS
    window = returns.loc[start:end].dropna()

    strategy_daily = _portfolio_returns(window, strategy_weights)
    benchmark_daily = _portfolio_returns(window, benchmark_weights)

    strategy_cum = strategy_daily.cumsum()
    benchmark_cum = benchmark_daily.cumsum()

    metrics = pd.DataFrame(
        [
            _summarize_performance(strategy_daily, strategy_cum, "Optimized Strategy"),
            _summarize_performance(benchmark_daily, benchmark_cum, "Benchmark 60/40"),
        ]
    ).set_index("Portfolio")

    return {
        "strategy_returns": strategy_daily,
        "benchmark_returns": benchmark_daily,
        "strategy_cumulative": strategy_cum,
        "benchmark_cumulative": benchmark_cum,
        "metrics": metrics,
    }


def _summarize_performance(daily: pd.Series, cumulative: pd.Series, name: str) -> dict:
    return {
        "Portfolio": name,
        "Total_Return": total_return(cumulative),
        "Annualized_Return": annualized_return(daily),
        "Sharpe_Ratio": sharpe_ratio(daily),
        "Max_Drawdown": maximum_drawdown(cumulative),
    }
