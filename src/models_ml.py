import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import numpy as np


def train_ridge(df: pd.DataFrame, test_size: float = 0.2):
    """
    Обучает Ridge Regression на лаговых признаках.
    Возвращает модель и RMSE на тесте.
    """
    X = df.drop(columns=["y"])
    y = df["y"]

    split_idx = int(len(df) * (1 - test_size))

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    return model, rmse
