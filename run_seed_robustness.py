"""Measure RNN initialization sensitivity on the fixed chronological test split.

The source datasets, chronological split, preprocessing and test windows are
held fixed. Only the model initialization seed varies; results are written to
separate robustness artifacts and do not overwrite the primary run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data_utils import load_stock, load_retail
from src.experiment import inverse_target
from src.metrics import persistence_from_raw, regression_metrics
from src.models_keras import _keras_modules, train_keras, predict_keras
from src.models_pytorch import train_pytorch, predict_pytorch
from src.utils import set_seed

ROOT = Path(__file__).resolve().parent


def run_seed(prepared, seed: int) -> list[dict]:
    rows = []
    actual = prepared.y_test_original
    persistence = regression_metrics(
        actual,
        persistence_from_raw(prepared.test_raw, prepared.sequence_length, prepared.target_idx),
    )
    for backend in ("pytorch", "keras3_torch"):
        set_seed(seed)
        if backend == "keras3_torch":
            keras, _ = _keras_modules()
            # Keras and the PyTorch backend have their own random state helper.
            keras.utils.set_random_seed(seed)
            result = train_keras(
                prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val,
                sequence_length=prepared.sequence_length,
                input_size=len(prepared.feature_cols), batch_size=prepared.batch_size,
                hidden_size=32, lr=1e-3, epochs=100, patience=15,
            )
            pred_scaled = predict_keras(result.model, prepared.X_test)
        else:
            result = train_pytorch(
                prepared.X_train, prepared.y_train, prepared.X_val, prepared.y_val,
                input_size=len(prepared.feature_cols), batch_size=prepared.batch_size,
                hidden_size=32, lr=1e-3, epochs=100,
            )
            pred_scaled = predict_pytorch(result.model, prepared.X_test)
        pred = inverse_target(prepared, pred_scaled)
        metrics = regression_metrics(actual, pred)
        rows.append({
            "dataset": prepared.name,
            "backend": backend,
            "seed": seed,
            **metrics,
            "best_epoch": int(result.best_epoch),
            "best_val_loss": float(result.best_val_loss),
            "persistence_MAE": persistence["MAE"],
            "persistence_RMSE": persistence["RMSE"],
            "persistence_R2": persistence["R2"],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "seed_robustness.csv")
    args = parser.parse_args()
    stock = load_stock(ROOT / "dataset" / "all_stocks_5yr.csv")
    retail = load_retail(ROOT / "dataset" / "online_retail_II.xlsx")
    rows = []
    for seed in args.seeds:
        for prepared in (stock, retail):
            rows.extend(run_seed(prepared, seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["backend"]), []).append(row)
    summary = []
    for (dataset, backend), values in grouped.items():
        record = {"dataset": dataset, "backend": backend, "n_seeds": len(values)}
        for metric in ("MAE", "RMSE", "R2", "WAPE_percent", "sMAPE_percent", "Bias"):
            nums = np.asarray([v[metric] for v in values], dtype=float)
            record[f"{metric}_mean"] = float(nums.mean())
            record[f"{metric}_sd"] = float(nums.std(ddof=1)) if len(nums) > 1 else 0.0
        record["best_epoch_mean"] = float(np.mean([v["best_epoch"] for v in values]))
        summary.append(record)
    json_path = args.output.with_name("seed_robustness_summary.json")
    json_path.write_text(json.dumps({
        "protocol": {
            "seeds": args.seeds,
            "data_split": "Fixed chronological 70/15/15; scaler fit on train only.",
            "varying_factor": "Model initialization/training randomness only; same test dates for all seeds.",
            "baseline": "Persistence is deterministic and shared across the runs.",
        },
        "summary": summary,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
