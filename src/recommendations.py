def find_local_extrema(series: list[float]):
    """
    Возвращает индексы локальных минимумов и максимумов.
    """
    minima = []
    maxima = []

    for i in range(1, len(series) - 1):
        if series[i] < series[i - 1] and series[i] < series[i + 1]:
            minima.append(i)
        if series[i] > series[i - 1] and series[i] > series[i + 1]:
            maxima.append(i)

    return minima, maxima


def simulate_strategy(
    forecast: list[float],
    investment: float
):
    """
    Простая стратегия:
    BUY на локальном минимуме,
    SELL на следующем локальном максимуме.
    """
    minima, maxima = find_local_extrema(forecast)

    cash = investment
    trades = []

    for buy_idx in minima:
        sell_candidates = [i for i in maxima if i > buy_idx]
        if not sell_candidates:
            continue

        sell_idx = sell_candidates[0]

        buy_price = forecast[buy_idx]
        sell_price = forecast[sell_idx]

        shares = cash / buy_price
        cash = shares * sell_price

        trades.append({
            "buy_day": buy_idx + 1,
            "sell_day": sell_idx + 1,
            "buy_price": buy_price,
            "sell_price": sell_price,
        })

    profit = cash - investment

    return {
        "profit": profit,
        "final_value": cash,
        "trades": trades
    }
