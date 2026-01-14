import yfinance as yf
import pandas as pd


def load_prices(ticker: str, period: str = "2y") -> pd.Series:
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        progress=False,
        auto_adjust=False,
        group_by="column"
    )

    if df is None or df.empty:
        raise ValueError("Не удалось загрузить данные.")

    # Если вернулся DataFrame с MultiIndex
    if isinstance(df.columns, pd.MultiIndex):
        df = df["Close"][ticker]
    else:
        df = df["Close"]

    series = df.dropna().copy()
    series.name = "close"

    if len(series) < 120:
        raise ValueError("Недостаточно данных для обучения моделей.")

    return series

