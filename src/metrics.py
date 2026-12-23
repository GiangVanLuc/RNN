from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    error = y_pred - y_true
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    nonzero = np.abs(y_true) > 1e-12
    mape = float(np.mean(np.abs(error[nonzero]) / np.abs(y_true[nonzero])) * 100) if nonzero.any() else float("nan")
    denom = np.sum(np.abs(y_true))
    wape = float(np.sum(np.abs(error)) / denom * 100) if denom > 0 else float("nan")
    smape_denom = np.abs(y_true) + np.abs(y_pred)
    smape_terms = np.divide(2 * np.abs(error), smape_denom, out=np.zeros_like(error), where=smape_denom > 0)
    smape = float(np.mean(smape_terms) * 100)
    bias = float(np.mean(error))
    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": rmse,
        "MAPE_percent": mape,
        "R2": float(r2_score(y_true, y_pred)),
        "WAPE_percent": wape,
        "sMAPE_percent": smape,
        "Bias": bias,
    }


def persistence_from_raw(test_raw, sequence_length: int, target_idx: int):
    raw = np.asarray(test_raw, dtype=np.float64)
    return raw[sequence_length - 1:-1, target_idx].copy()
