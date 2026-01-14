import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast(
    history: pd.Series,
    forecast: list[float],
    title: str,
    path: str = "forecast.png"
):
    """
    Строит график истории и прогноза и сохраняет в PNG.
    """
    plt.figure(figsize=(10, 5))

    history.plot(label="История", linewidth=2)

    forecast_index = pd.date_range(
        start=history.index[-1] + pd.Timedelta(days=1),
        periods=len(forecast),
        freq="B"
    )

    forecast_series = pd.Series(forecast, index=forecast_index)
    forecast_series.plot(
        label="Прогноз (30 дней)",
        linestyle="--",
        linewidth=2
    )

    plt.title(title)
    plt.xlabel("Дата")
    plt.ylabel("Цена")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
