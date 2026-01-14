import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error


import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error


def train_arima(
    series: pd.Series,
    order: tuple = (5, 1, 0),
    test_size: float = 0.2
):
    """
    Обучает ARIMA и возвращает модель и RMSE на тесте.
    """
    # Явно задаём частоту и заполняем пропуски
    series = (
        series
        .asfreq("B")
        .ffill()
    )

    split_idx = int(len(series) * (1 - test_size))
    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    model = ARIMA(train, order=order)
    fitted = model.fit()

    forecast = fitted.forecast(steps=len(test))
    rmse = np.sqrt(mean_squared_error(test, forecast))

    return fitted, rmse


def forecast_arima_n_days(model, n_days: int = 30) -> list[float]:
    forecast = model.forecast(steps=n_days)
    return forecast.tolist()

