"""Exploratory data analysis helpers."""

import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src.metrics import annualized_return, annualized_volatility, sharpe_ratio, value_at_risk


def run_adf_test(series: pd.Series, name: str = "series") -> dict:
    """Run Augmented Dickey-Fuller test and return structured results."""
    clean = series.dropna()
    result = adfuller(clean, autolag="AIC")
    return {
        "series": name,
        "adf_statistic": result[0],
        "p_value": result[1],
        "used_lag": result[2],
        "n_obs": result[3],
        "critical_values": result[4],
        "is_stationary": result[1] < 0.05,
    }


def interpret_adf(result: dict) -> str:
    status = "stationary" if result["is_stationary"] else "non-stationary"
    return (
        f"{result['series']}: ADF={result['adf_statistic']:.4f}, "
        f"p-value={result['p_value']:.4f} → {status} at 5% significance."
    )


def detect_return_outliers(
    returns: pd.Series, z_threshold: float = 3.0
) -> pd.DataFrame:
    """Flag unusually large daily moves using z-scores."""
    clean = returns.dropna()
    z_scores = (clean - clean.mean()) / clean.std()
    outliers = clean[z_scores.abs() >= z_threshold]
    return pd.DataFrame(
        {
            "Date": outliers.index,
            "Daily_Return": outliers.values,
            "Z_Score": z_scores.loc[outliers.index].values,
        }
    )


def summarize_risk_metrics(returns: pd.Series, ticker: str) -> dict:
    return {
        "Ticker": ticker,
        "Annualized_Return": annualized_return(returns),
        "Annualized_Volatility": annualized_volatility(returns),
        "Sharpe_Ratio": sharpe_ratio(returns),
        "VaR_95": value_at_risk(returns, 0.95),
        "VaR_99": value_at_risk(returns, 0.99),
    }


def data_quality_report(df: pd.DataFrame, ticker: str) -> dict:
    return {
        "Ticker": ticker,
        "Rows": len(df),
        "Missing_Values": int(df.isnull().sum().sum()),
        "Duplicate_Dates": int(df.index.duplicated().sum()),
        "Start_Date": str(df.index.min().date()),
        "End_Date": str(df.index.max().date()),
    }
