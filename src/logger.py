import csv
from datetime import datetime
from pathlib import Path


LOG_PATH = Path("logs.csv")


def log_request(
    user_id: int,
    ticker: str,
    amount: float,
    model_name: str,
    rmse: float,
    profit: float
):
    """
    Логирует запрос пользователя в CSV.
    """
    file_exists = LOG_PATH.exists()

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "user_id",
                "ticker",
                "amount",
                "model",
                "rmse",
                "profit"
            ])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            user_id,
            ticker,
            round(amount, 2),
            model_name,
            round(rmse, 4),
            round(profit, 2),
        ])
