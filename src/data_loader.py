"""Data extraction and preprocessing utilities."""

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import END_DATE, START_DATE, TICKERS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def fetch_historical_data(
    tickers: list[str] | None = None,
    start: str = START_DATE,
    end: str = END_DATE,
) -> dict[str, pd.DataFrame]:
    """Download OHLCV data for each ticker via yfinance."""
    tickers = tickers or TICKERS
    data: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=False,
            progress=False,
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        data[ticker] = df

    return data


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a single asset DataFrame."""
    cleaned = df.copy()
    cleaned = cleaned[~cleaned.index.duplicated(keep="first")]
    cleaned = cleaned.sort_index()

    numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.ffill().bfill()
    cleaned["Daily_Return"] = cleaned["Close"].pct_change()
    cleaned["Rolling_Mean_30"] = cleaned["Close"].rolling(30).mean()
    cleaned["Rolling_Std_30"] = cleaned["Close"].rolling(30).std()
    cleaned["Rolling_Vol_30"] = cleaned["Daily_Return"].rolling(30).std()

    return cleaned


def build_combined_close(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge adjusted close prices into a single wide DataFrame."""
    closes = {
        ticker: df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
        for ticker, df in data.items()
    }
    return pd.DataFrame(closes).dropna()


def build_returns_matrix(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build aligned daily returns for all assets."""
    returns = {ticker: df["Daily_Return"] for ticker, df in data.items()}
    return pd.DataFrame(returns).dropna()


def save_raw_data(data: dict[str, pd.DataFrame], output_dir: Path = RAW_DATA_DIR) -> None:
    """Persist raw ticker DataFrames as CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for ticker, df in data.items():
        df.to_csv(output_dir / f"{ticker}.csv")


def save_processed_data(
    data: dict[str, pd.DataFrame], output_dir: Path = PROCESSED_DATA_DIR
) -> None:
    """Persist cleaned ticker DataFrames and combined matrices."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for ticker, df in data.items():
        df.to_csv(output_dir / f"{ticker}_processed.csv")

    combined_close = build_combined_close(data)
    returns = build_returns_matrix(data)
    combined_close.to_csv(output_dir / "combined_close.csv")
    returns.to_csv(output_dir / "daily_returns.csv")


def load_processed_data(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load cleaned per-ticker DataFrames from disk."""
    data: dict[str, pd.DataFrame] = {}
    for ticker in TICKERS:
        path = processed_dir / f"{ticker}_processed.csv"
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            data[ticker] = df
    return data


def load_returns_matrix(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Load the combined daily returns matrix."""
    path = processed_dir / "daily_returns.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)
