"""Time series forecasting models for TSLA."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from pmdarima import auto_arima
except ImportError:  # pragma: no cover - depends on optional dependency availability
    auto_arima = None

try:
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, LSTM
except ImportError:  # pragma: no cover - depends on optional dependency availability
    tf = None
    Sequential = None
    Dense = None
    LSTM = None

from src.config import FORECAST_HORIZON_DAYS, LSTM_WINDOW, TRADING_DAYS
from src.metrics import annualized_return, evaluate_forecast

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def prepare_tsla_splits(
    df: pd.DataFrame, train_end: str, test_start: str
) -> dict[str, pd.DataFrame]:
    """Chronological train/test split preserving temporal order."""
    train = df.loc[:train_end].copy()
    test = df.loc[test_start:].copy()
    return {"train": train, "test": test, "full": df}


def _forecast_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    aligned = pd.concat([actual, predicted], axis=1, join="inner").dropna()
    if aligned.empty:
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")}
    return evaluate_forecast(aligned.iloc[:, 0].values, aligned.iloc[:, 1].values)


def fit_arima_model(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit SARIMA via auto_arima and forecast the test period."""
    if auto_arima is None:
        raise ImportError("pmdarima is required to fit the ARIMA model. Install it from requirements.txt.")

    series = train["Close"].astype(float)
    model = auto_arima(
        series,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        max_p=5,
        max_q=5,
        d=None,
        trace=False,
    )
    order = model.order
    fitted = SARIMAX(series, order=order).fit(disp=False)
    forecast = fitted.get_forecast(steps=len(test))
    forecast_series = pd.Series(forecast.predicted_mean.values, index=test.index, name="Close")

    metrics = _forecast_metrics(test["Close"], forecast_series)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "arima_order.json", "w", encoding="utf-8") as f:
        json.dump({"order": order}, f)

    return {
        "model_name": "ARIMA",
        "order": order,
        "model": fitted,
        "forecast": forecast_series,
        "metrics": metrics,
    }


def _build_sequences(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for i in range(window, len(values)):
        x.append(values[i - window : i])
        y.append(values[i])
    return np.array(x), np.array(y)


def fit_lstm_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    window: int = LSTM_WINDOW,
    epochs: int = 25,
    batch_size: int = 32,
) -> dict:
    """Train an LSTM on scaled TSLA close prices and forecast the test period."""
    if tf is None or Sequential is None or Dense is None or LSTM is None:
        raise ImportError("tensorflow is required to fit the LSTM model. Install it from requirements.txt.")

    tf.random.set_seed(42)
    np.random.seed(42)

    train_values = train["Close"].astype(float).values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled_train = scaler.fit_transform(train_values).flatten()

    x_train, y_train = _build_sequences(scaled_train, window)
    x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))

    architecture = {"window": window, "layers": [50, 25], "epochs": epochs, "batch_size": batch_size}
    model = Sequential(
        [
            LSTM(50, return_sequences=True, input_shape=(window, 1)),
            LSTM(25),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    history = np.concatenate([scaled_train, np.zeros(len(test))])
    predictions = []
    start_idx = len(scaled_train)

    for i in range(len(test)):
        seq = history[start_idx - window + i : start_idx + i]
        if len(seq) < window:
            seq = scaled_train[-window:]
        else:
            seq = seq[-window:]
        pred_scaled = model.predict(seq.reshape(1, window, 1), verbose=0)[0, 0]
        predictions.append(pred_scaled)
        history[start_idx + i] = pred_scaled

    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    forecast_series = pd.Series(predictions, index=test.index, name="Close")
    metrics = _forecast_metrics(test["Close"], forecast_series)

    model.save(MODELS_DIR / "lstm_tsla.keras")
    return {
        "model_name": "LSTM",
        "architecture": architecture,
        "model": model,
        "scaler": scaler,
        "forecast": forecast_series,
        "metrics": metrics,
    }


def compare_models(arima_result: dict, lstm_result: dict) -> pd.DataFrame:
    rows = [
        {"Model": "ARIMA", **arima_result["metrics"], "Parameters": str(arima_result["order"])},
        {"Model": "LSTM", **lstm_result["metrics"], "Parameters": str(lstm_result["architecture"])},
    ]
    return pd.DataFrame(rows)


def choose_best_model(arima_result: dict, lstm_result: dict) -> tuple[str, dict]:
    comparison = compare_models(arima_result, lstm_result)
    best_idx = comparison["RMSE"].astype(float).idxmin()
    best_name = comparison.loc[best_idx, "Model"]
    return best_name, arima_result if best_name == "ARIMA" else lstm_result


def generate_future_forecast(
    full_df: pd.DataFrame, model_result: dict, horizon: int = FORECAST_HORIZON_DAYS
) -> pd.DataFrame:
    """Generate multi-step forecast with approximate confidence intervals."""
    if model_result["model_name"] == "ARIMA":
        fitted = SARIMAX(full_df["Close"].astype(float), order=model_result["order"]).fit(disp=False)
        forecast = fitted.get_forecast(steps=horizon)
        mean = forecast.predicted_mean
        ci = forecast.conf_int(alpha=0.05)
        future_index = pd.bdate_range(full_df.index[-1] + pd.Timedelta(days=1), periods=horizon)
        return pd.DataFrame(
            {"forecast": mean.values, "lower": ci.iloc[:, 0].values, "upper": ci.iloc[:, 1].values},
            index=future_index,
        )

    # LSTM iterative forecast
    scaler = model_result["scaler"]
    model = model_result["model"]
    window = model_result["architecture"]["window"]
    values = full_df["Close"].astype(float).values.reshape(-1, 1)
    scaled = scaler.transform(values).flatten()

    preds = []
    rolling = scaled.tolist()
    for _ in range(horizon):
        seq = np.array(rolling[-window:]).reshape(1, window, 1)
        next_scaled = model.predict(seq, verbose=0)[0, 0]
        rolling.append(next_scaled)
        preds.append(next_scaled)

    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    future_index = pd.bdate_range(full_df.index[-1] + pd.Timedelta(days=1), periods=horizon)
    resid_std = (full_df["Close"] - model_result.get("forecast", full_df["Close"])).std()
    if np.isnan(resid_std) or resid_std == 0:
        resid_std = full_df["Close"].pct_change().std() * full_df["Close"].iloc[-1]

    return pd.DataFrame(
        {
            "forecast": preds,
            "lower": preds - 1.96 * resid_std,
            "upper": preds + 1.96 * resid_std,
        },
        index=future_index,
    )


def forecast_expected_return(model_result: dict) -> float:
    """Annualize implied return from the model's test-period forecast."""
    forecast = model_result["forecast"]
    if len(forecast) < 2:
        return 0.0
    daily_returns = forecast.pct_change().dropna()
    return annualized_return(daily_returns)
