from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_stock_eda(prepared, out_dir):
    out = Path(out_dir)
    df = prepared.frame

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(df["date"], df["close"])
    ax.set_title("AAPL - Giá đóng cửa theo thời gian")
    ax.set_xlabel("Ngày")
    ax.set_ylabel("Close (USD)")
    ax.grid(alpha=0.25)
    _save(fig, out / "stock_close_timeseries.png")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.hist(df["close"], bins=35)
    ax.set_title("AAPL - Phân bố giá đóng cửa")
    ax.set_xlabel("Close (USD)")
    ax.set_ylabel("Tần suất")
    _save(fig, out / "stock_close_distribution.png")

    corr = df[prepared.feature_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("AAPL - Ma trận tương quan Pearson")
    _save(fig, out / "stock_correlation.png")


def plot_retail_eda(prepared, out_dir):
    out = Path(out_dir)
    df = prepared.frame

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(df["Date"], df["daily_revenue"], label="Daily revenue")
    ax.plot(df["Date"], df["daily_revenue"].rolling(7).mean(), label="SMA 7")
    ax.plot(df["Date"], df["daily_revenue"].rolling(30).mean(), label="SMA 30")
    ax.set_title("Online Retail II - Doanh số dương theo ngày")
    ax.set_xlabel("Ngày")
    ax.set_ylabel("Revenue (GBP)")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out / "retail_revenue_timeseries.png")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.hist(df["daily_revenue"], bins=40)
    ax.set_title("Online Retail II - Phân bố doanh số ngày")
    ax.set_xlabel("Revenue (GBP)")
    ax.set_ylabel("Tần suất")
    _save(fig, out / "retail_revenue_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(df["Date"], df["daily_quantity"], label="Daily quantity")
    ax.plot(df["Date"], df["transaction_count"], label="Transaction count")
    ax.set_title("Online Retail II - Số lượng và số hóa đơn theo ngày")
    ax.set_xlabel("Ngày")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out / "retail_activity_timeseries.png")


def plot_split(prepared, date_col, value_col, out_path):
    n = len(prepared.frame)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)
    df = prepared.frame
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(df[date_col].iloc[:train_end], df[value_col].iloc[:train_end], label="Train")
    ax.plot(df[date_col].iloc[train_end:val_end], df[value_col].iloc[train_end:val_end], label="Validation")
    ax.plot(df[date_col].iloc[val_end:], df[value_col].iloc[val_end:], label="Test")
    ax.set_title(f"{prepared.name} - Chia dữ liệu theo thời gian")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out_path)


def plot_loss(train_loss, val_loss, title, out_path, best_epoch=None):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    epochs = np.arange(1, len(train_loss) + 1)
    ax.plot(epochs, train_loss, label="Train MSE")
    ax.plot(epochs, val_loss, label="Validation MSE")
    if best_epoch:
        ax.axvline(best_epoch, linestyle="--", linewidth=1.2, label=f"Best epoch={best_epoch}")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (scaled)")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out_path)


def plot_prediction(dates, actual, pred, baseline, title, unit, out_path):
    dates = pd.to_datetime(dates)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(dates, actual, label="Actual")
    ax.plot(dates, pred, label="RNN prediction")
    ax.plot(dates, baseline, label="Persistence baseline", alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Ngày")
    ax.set_ylabel(unit)
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out_path)


def plot_error(dates, actual, pred, title, unit, out_path):
    dates = pd.to_datetime(dates)
    error = np.asarray(pred).reshape(-1) - np.asarray(actual).reshape(-1)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(dates, error)
    ax.axhline(0, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Ngày")
    ax.set_ylabel(f"Prediction - Actual ({unit})")
    ax.grid(alpha=0.25)
    _save(fig, out_path)
