import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error


class LSTMRegressor(nn.Module):
    def __init__(self, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


def _make_windows(values: np.ndarray, seq_len: int):
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i - seq_len:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def train_lstm(
    series: pd.Series,
    seq_len: int = 30,
    test_size: float = 0.2,
    epochs: int = 20,
    lr: float = 1e-3,
    hidden_size: int = 64,
    device: str | None = None,
):
    """
    Обучает LSTM и возвращает (model, rmse, norm_params)
    norm_params нужны для обратного преобразования прогнозов.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    values = series.values.astype(np.float32)

    split_idx = int(len(values) * (1 - test_size))
    train_vals = values[:split_idx]
    test_vals = values[split_idx - seq_len:]  # чтобы окна на тесте строились корректно

    # Нормализация по train
    mean = train_vals.mean()
    std = train_vals.std() if train_vals.std() > 1e-8 else 1.0

    train_norm = (train_vals - mean) / std
    test_norm = (test_vals - mean) / std

    X_train, y_train = _make_windows(train_norm, seq_len)
    X_test, y_test = _make_windows(test_norm, seq_len)

    # (N, seq_len) -> (N, seq_len, 1)
    X_train = torch.tensor(X_train).unsqueeze(-1).to(device)
    y_train = torch.tensor(y_train).unsqueeze(-1).to(device)

    X_test_t = torch.tensor(X_test).unsqueeze(-1).to(device)

    model = LSTMRegressor(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        optimizer.step()

    # RMSE на тесте (в исходном масштабе)
    model.eval()
    with torch.no_grad():
        pred_test = model(X_test_t).cpu().numpy().reshape(-1)

    pred_test_real = pred_test * std + mean
    y_test_real = y_test * std + mean
    rmse = np.sqrt(mean_squared_error(y_test_real, pred_test_real))

    norm_params = {"mean": float(mean), "std": float(std), "seq_len": int(seq_len), "device": device}
    return model, rmse, norm_params


def forecast_lstm_n_days(
    model: nn.Module,
    history: pd.Series,
    norm_params: dict,
    n_days: int = 30
) -> list[float]:
    """
    Autoregressive прогноз LSTM на n дней.
    """
    mean = norm_params["mean"]
    std = norm_params["std"]
    seq_len = norm_params["seq_len"]
    device = norm_params["device"]

    values = history.values.astype(np.float32).tolist()
    forecasts = []

    model.eval()
    with torch.no_grad():
        for _ in range(n_days):
            window = np.array(values[-seq_len:], dtype=np.float32)
            window_norm = (window - mean) / std
            x = torch.tensor(window_norm).unsqueeze(0).unsqueeze(-1).to(device)  # (1, seq_len, 1)
            pred_norm = model(x).cpu().numpy().item()
            pred_real = pred_norm * std + mean

            forecasts.append(float(pred_real))
            values.append(float(pred_real))

    return forecasts
