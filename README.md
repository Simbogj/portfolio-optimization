# Time Series Forecasting for Portfolio Management Optimization

GMF Investments portfolio optimization project using TSLA, BND, and SPY data (Jan 2015 – Jun 2026).

## Project Structure

```
portfolio-optimization/
├── data/raw/              # Raw yfinance downloads
├── data/processed/        # Cleaned datasets
├── notebooks/             # Task notebooks (01–05)
├── src/                   # Reusable Python modules
├── scripts/               # Data fetch and utility scripts
├── tests/                 # Unit tests
└── models/                # Saved model artifacts
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Tasks by Branch

| Branch   | Task | Deliverables |
|----------|------|--------------|
| `task-1` | Data preprocessing & EDA | `01_EDA.ipynb`, data pipeline |
| `task-2` | Forecasting models | `02_forecasting_models.ipynb`, ARIMA + LSTM |
| `task-3` | Future forecasts | `03_future_forecasts.ipynb`, confidence intervals |
| `task-4` | Portfolio optimization | `04_portfolio_optimization.ipynb`, efficient frontier |
| `task-5` | Backtesting | `05_backtesting.ipynb`, strategy vs benchmark |

## Assets

- **TSLA** — High-growth, high-volatility equity
- **BND** — U.S. investment-grade bond ETF (stability)
- **SPY** — S&P 500 ETF (diversified market exposure)

## Notes

- Train period: 2015–2024; test/backtest: 2025–2026
- Chronological splits preserve temporal order
- Forecasts inform TSLA expected return; BND/SPY use historical averages
