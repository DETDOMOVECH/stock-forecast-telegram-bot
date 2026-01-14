from src.features import make_lag_features
from src.models_ml import train_ridge
from src.forecast import forecast_n_days
from src.models_stats import train_arima, forecast_arima_n_days
from src.evaluate import ModelResult
from src.models_nn import train_lstm, forecast_lstm_n_days

def run_lstm(prices):
    model, rmse, norm_params = train_lstm(prices, seq_len=30, epochs=20)
    forecast_30 = forecast_lstm_n_days(model, prices, norm_params, n_days=30)

    return ModelResult(
        name="LSTM",
        rmse=rmse,
        forecast_30=forecast_30,
        model=(model, norm_params)  # чтобы потом можно было использовать при необходимости
    )


def run_ridge(prices):
    df = make_lag_features(prices, max_lag=14)
    model, rmse = train_ridge(df)

    forecast_30 = forecast_n_days(
        model=model,
        history=prices,
        n_days=30,
        max_lag=14
    )

    return ModelResult(
        name="Ridge Regression",
        rmse=rmse,
        forecast_30=forecast_30,
        model=model
    )


def run_arima(prices):
    model, rmse = train_arima(prices)

    forecast_30 = forecast_arima_n_days(
        model=model,
        n_days=30
    )

    return ModelResult(
        name="ARIMA",
        rmse=rmse,
        forecast_30=forecast_30,
        model=model
    )
