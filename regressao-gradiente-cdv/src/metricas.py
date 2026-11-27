"""Métricas de avaliação do modelo de regressão linear."""

import numpy as np


def calcular_metricas(y_real: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula MSE, RMSE, MAE e R² comparando valores reais e previstos."""
    erro = y_real - y_pred
    mse = float(np.mean(erro ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(erro)))

    ss_res = float(np.sum(erro ** 2))
    ss_tot = float(np.sum((y_real - np.mean(y_real)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }
