"""Modern Portfolio Theory optimization utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models

from src.config import TICKERS, TRADING_DAYS
from src.metrics import annualized_return, annualized_volatility, sharpe_ratio


def _historical_expected_returns(returns: pd.DataFrame) -> pd.Series:
    return returns.mean() * TRADING_DAYS


def build_efficient_frontier(
    returns: pd.DataFrame,
    tsla_forecast_return: float,
    tickers: list[str] | None = None,
) -> dict:
    """Build efficient frontier using forecast-informed TSLA expected return."""
    tickers = tickers or TICKERS
    aligned = returns[tickers].dropna()

    mu = _historical_expected_returns(aligned)
    mu["TSLA"] = tsla_forecast_return
    sigma = risk_models.sample_cov(aligned)

    ef = EfficientFrontier(mu, sigma)
    max_sharpe_weights = ef.max_sharpe()
    max_sharpe_perf = ef.portfolio_performance(verbose=False)

    ef_min = EfficientFrontier(mu, sigma)
    min_vol_weights = ef_min.min_volatility()
    min_vol_perf = ef_min.portfolio_performance(verbose=False)

    frontier_vols, frontier_rets = [], []
    for target in np.linspace(min_vol_perf[1], max_sharpe_perf[0] * 1.1, 25):
        try:
            ef_target = EfficientFrontier(mu, sigma)
            ef_target.efficient_return(target)
            perf = ef_target.portfolio_performance(verbose=False)
            frontier_rets.append(perf[0])
            frontier_vols.append(perf[1])
        except Exception:
            continue

    return {
        "expected_returns": mu,
        "covariance": sigma,
        "volatility": frontier_vols,
        "returns": frontier_rets,
        "max_sharpe": {
            "weights": max_sharpe_weights,
            "return": max_sharpe_perf[0],
            "volatility": max_sharpe_perf[1],
            "sharpe": max_sharpe_perf[2],
        },
        "min_volatility": {
            "weights": min_vol_weights,
            "return": min_vol_perf[0],
            "volatility": min_vol_perf[1],
            "sharpe": min_vol_perf[2],
        },
    }


def recommend_portfolio(frontier: dict, strategy: str = "max_sharpe") -> dict:
    """Select and summarize the recommended portfolio."""
    selected = frontier[strategy]
    weights = {k: round(v, 4) for k, v in selected["weights"].items() if abs(v) > 1e-4}
    return {
        "strategy": strategy,
        "weights": weights,
        "expected_return": selected["return"],
        "volatility": selected["volatility"],
        "sharpe_ratio": selected["sharpe"],
    }
