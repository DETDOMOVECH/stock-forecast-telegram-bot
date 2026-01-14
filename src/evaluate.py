from dataclasses import dataclass


@dataclass
class ModelResult:
    name: str
    rmse: float
    forecast_30: list[float]
    model: object
