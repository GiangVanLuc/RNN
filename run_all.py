from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from src.data_utils import load_stock, load_retail, find_retail_dataset
from src.experiment import run_pytorch, run_keras
from src.plotting import plot_stock_eda, plot_retail_eda, plot_split
from src.utils import ensure_dirs, save_json, set_seed

ROOT = Path(__file__).resolve().parent


def dataset_summary(prepared):
    n = len(prepared.frame)
    train_n = len(prepared.train_raw)
    val_n = len(prepared.val_raw)
    test_n = len(prepared.test_raw)
    return {
        "name": prepared.name,
        "rows": n,
        "features": prepared.feature_cols,
        "target": prepared.target_col,
        "sequence_length": prepared.sequence_length,
        "batch_size": prepared.batch_size,
        "train_rows": train_n,
        "val_rows": val_n,
        "test_rows": test_n,
        "train_windows": len(prepared.X_train),
        "val_windows": len(prepared.X_val),
        "test_windows": len(prepared.X_test),
        "date_start": str(prepared.dates.iloc[0]),
        "date_end": str(prepared.dates.iloc[-1]),
    }


def main():
    ap = argparse.ArgumentParser(description="Run RNN experiments")
    ap.add_argument("--skip-keras", action="store_true")
    ap.add_argument("--skip-pytorch", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    ensure_dirs(ROOT / "figures", ROOT / "results", ROOT / "artifacts")

    stock_path = ROOT / "dataset" / "all_stocks_5yr.csv"
    if not stock_path.exists():
        raise FileNotFoundError("Thiếu dataset/all_stocks_5yr.csv. Chạy: python download_datasets.py")
    retail_path = find_retail_dataset(ROOT / "dataset")

    stock = load_stock(stock_path)
    retail = load_retail(retail_path)

    plot_stock_eda(stock, ROOT / "figures")
    plot_retail_eda(retail, ROOT / "figures")
    plot_split(stock, "date", "close", ROOT / "figures" / "stock_split.png")
    plot_split(retail, "Date", "daily_revenue", ROOT / "figures" / "retail_split.png")

    summary = {"datasets": {"stock": dataset_summary(stock), "retail": dataset_summary(retail)}, "experiments": {}}

    for key, prepared in [("stock", stock), ("retail", retail)]:
        if not args.skip_pytorch:
            print(f"\n[{key}] PyTorch...")
            summary["experiments"][f"{key}_pytorch"] = run_pytorch(prepared, ROOT)
        if not args.skip_keras:
            print(f"\n[{key}] Keras...")
            try:
                summary["experiments"][f"{key}_keras"] = run_keras(prepared, ROOT)
            except ModuleNotFoundError as e:
                if "tensorflow" in str(e):
                    raise RuntimeError("TensorFlow chưa được cài. Chạy: pip install -r requirements.txt") from e
                raise

    save_json(summary, ROOT / "results" / "summary.json")
    print("\nHoàn tất. Kết quả ở figures/, results/, artifacts/.")
    print("Tiếp theo: python scripts/build_report.py")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
