import pandas as pd


def make_lag_features(series: pd.Series, max_lag: int = 14) -> pd.DataFrame:
    """
    Преобразует временной ряд в таблицу с лагами.
    y = close(t)
    X = close(t-1), close(t-2), ..., close(t-max_lag)
    """
    df = pd.DataFrame({"y": series})

    for lag in range(1, max_lag + 1):
        df[f"lag_{lag}"] = series.shift(lag)

    df = df.dropna()
    return df
