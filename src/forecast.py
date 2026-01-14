import pandas as pd
from typing import List


def forecast_next(model, last_features: pd.Series) -> float:
    X = pd.DataFrame([last_features])
    return float(model.predict(X)[0])


def forecast_n_days(
    model,
    history: pd.Series,
    n_days: int = 30,
    max_lag: int = 14
) -> List[float]:
    """
    Autoregressive прогноз на n_days вперёд.
    """
    values = history.tolist()
    forecasts = []

    for _ in range(n_days):
        last_window = values[-max_lag:]
        features = pd.Series(
            last_window[::-1],
            index=[f"lag_{i}" for i in range(1, max_lag + 1)]
        )

        next_value = forecast_next(model, features)
        forecasts.append(next_value)
        values.append(next_value)

    return forecasts

