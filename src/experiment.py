from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd

from .config import HIDDEN_SIZE, LEARNING_RATE, MAX_EPOCHS, PATIENCE
from .metrics import persistence_from_raw, regression_metrics
from .models_pytorch import train_pytorch, predict_pytorch, save_pytorch
from .models_keras import train_keras, predict_keras, save_keras
from .plotting import plot_loss, plot_prediction, plot_error
from .utils import save_json


def inverse_target(prepared, y_scaled):
    return prepared.target_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).reshape(-1)


def run_pytorch(prepared, output_root: str | Path):
    output_root = Path(output_root)
    t0 = time.time()
    result = train_pytorch(
        prepared.X_train, prepared.y_train,
        prepared.X_val, prepared.y_val,
        input_size=len(prepared.feature_cols),
        batch_size=prepared.batch_size,
        hidden_size=HIDDEN_SIZE,
        lr=LEARNING_RATE,
        epochs=MAX_EPOCHS,
    )
    pred_scaled = predict_pytorch(result.model, prepared.X_test)
    pred = inverse_target(prepared, pred_scaled)
    actual = prepared.y_test_original
    baseline = persistence_from_raw(prepared.test_raw, prepared.sequence_length, prepared.target_idx)

    model_metrics = regression_metrics(actual, pred)
    baseline_metrics = regression_metrics(actual, baseline)
    elapsed = time.time() - t0
    model_metrics.update({"best_epoch": result.best_epoch, "best_val_loss": result.best_val_loss, "seconds": elapsed})

    prefix = f"{prepared.name.lower().replace(' ', '_')}_pytorch"
    save_pytorch(result.model, output_root / "artifacts" / f"{prefix}.pt")
    plot_loss(result.train_loss, result.val_loss, f"{prepared.name} - PyTorch RNN loss",
              output_root / "figures" / f"{prefix}_loss.png", result.best_epoch)
    plot_prediction(prepared.test_target_dates, actual, pred, baseline,
                    f"{prepared.name} - PyTorch RNN: Actual vs Prediction", prepared.unit,
                    output_root / "figures" / f"{prefix}_prediction.png")
    plot_error(prepared.test_target_dates, actual, pred,
               f"{prepared.name} - PyTorch RNN residual", prepared.unit,
               output_root / "figures" / f"{prefix}_residual.png")

    detail = pd.DataFrame({
        "date": prepared.test_target_dates,
        "actual": actual,
        "prediction": pred,
        "baseline": baseline,
        "absolute_error": np.abs(pred - actual),
        "residual": pred - actual,
    })
    detail.to_csv(output_root / "results" / f"{prefix}_predictions.csv", index=False)
    return {"metrics": model_metrics, "baseline": baseline_metrics, "prefix": prefix}


def run_keras(prepared, output_root: str | Path):
    output_root = Path(output_root)
    t0 = time.time()
    result = train_keras(
        prepared.X_train, prepared.y_train,
        prepared.X_val, prepared.y_val,
        sequence_length=prepared.sequence_length,
        input_size=len(prepared.feature_cols),
        batch_size=prepared.batch_size,
        hidden_size=HIDDEN_SIZE,
        lr=LEARNING_RATE,
        epochs=MAX_EPOCHS,
        patience=PATIENCE,
    )
    pred_scaled = predict_keras(result.model, prepared.X_test)
    pred = inverse_target(prepared, pred_scaled)
    actual = prepared.y_test_original
    baseline = persistence_from_raw(prepared.test_raw, prepared.sequence_length, prepared.target_idx)

    model_metrics = regression_metrics(actual, pred)
    baseline_metrics = regression_metrics(actual, baseline)
    elapsed = time.time() - t0
    model_metrics.update({"best_epoch": result.best_epoch, "best_val_loss": result.best_val_loss, "seconds": elapsed})

    prefix = f"{prepared.name.lower().replace(' ', '_')}_keras"
    save_keras(result.model, output_root / "artifacts" / f"{prefix}.keras")
    plot_loss(result.train_loss, result.val_loss, f"{prepared.name} - Keras SimpleRNN loss",
              output_root / "figures" / f"{prefix}_loss.png", result.best_epoch)
    plot_prediction(prepared.test_target_dates, actual, pred, baseline,
                    f"{prepared.name} - Keras SimpleRNN: Actual vs Prediction", prepared.unit,
                    output_root / "figures" / f"{prefix}_prediction.png")
    plot_error(prepared.test_target_dates, actual, pred,
               f"{prepared.name} - Keras SimpleRNN residual", prepared.unit,
               output_root / "figures" / f"{prefix}_residual.png")

    detail = pd.DataFrame({
        "date": prepared.test_target_dates,
        "actual": actual,
        "prediction": pred,
        "baseline": baseline,
        "absolute_error": np.abs(pred - actual),
        "residual": pred - actual,
    })
    detail.to_csv(output_root / "results" / f"{prefix}_predictions.csv", index=False)
    return {"metrics": model_metrics, "baseline": baseline_metrics, "prefix": prefix}
