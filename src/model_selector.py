from src.evaluate import ModelResult


def select_best_model(results: list[ModelResult]) -> ModelResult:
    return min(results, key=lambda r: r.rmse)
