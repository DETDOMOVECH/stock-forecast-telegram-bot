from src.data import load_prices
from src.model_wrappers import run_ridge, run_arima, run_lstm
from src.model_selector import select_best_model

prices = load_prices("AAPL")

results = [
    run_ridge(prices),
    run_arima(prices),
    run_lstm(prices),
]

best = select_best_model(results)

for r in results:
    print(f"{r.name}: RMSE={r.rmse:.3f}")

print("Best:", best.name)
