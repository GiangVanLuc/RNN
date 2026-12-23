from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .config import TRAIN_RATIO, VAL_RATIO, STOCK_CONFIG, RETAIL_CONFIG


@dataclass
class PreparedSeries:
    name: str
    dates: pd.Series
    frame: pd.DataFrame
    feature_cols: list[str]
    target_col: str
    target_idx: int
    sequence_length: int
    batch_size: int
    unit: str
    train_raw: np.ndarray
    val_raw: np.ndarray
    test_raw: np.ndarray
    train_scaled: np.ndarray
    val_scaled: np.ndarray
    test_scaled: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    y_test_original: np.ndarray
    test_target_dates: pd.Series
    feature_scaler: MinMaxScaler
    target_scaler: MinMaxScaler


def _split_chronologically(values: np.ndarray):
    n = len(values)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    return values[:train_end], values[train_end:val_end], values[val_end:], train_end, val_end


def make_windows(data: np.ndarray, sequence_length: int, target_idx: int):
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(data[i + sequence_length, target_idx])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32).reshape(-1, 1)


def _fit_transform_segments(train_raw, val_raw, test_raw, target_idx):
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    train_scaled = feature_scaler.fit_transform(train_raw)
    val_scaled = feature_scaler.transform(val_raw)
    test_scaled = feature_scaler.transform(test_raw)
    target_scaler.fit(train_raw[:, [target_idx]])
    return feature_scaler, target_scaler, train_scaled, val_scaled, test_scaled


def _finalize(name: str, frame: pd.DataFrame, date_col: str, feature_cols: Iterable[str], target_col: str,
              sequence_length: int, batch_size: int, unit: str) -> PreparedSeries:
    feature_cols = list(feature_cols)
    frame = frame.sort_values(date_col).reset_index(drop=True)
    values = frame[feature_cols].to_numpy(dtype=np.float64)
    target_idx = feature_cols.index(target_col)

    train_raw, val_raw, test_raw, train_end, val_end = _split_chronologically(values)
    feature_scaler, target_scaler, train_scaled, val_scaled, test_scaled = _fit_transform_segments(
        train_raw, val_raw, test_raw, target_idx
    )

    X_train, y_train = make_windows(train_scaled, sequence_length, target_idx)
    X_val, y_val = make_windows(val_scaled, sequence_length, target_idx)
    X_test, y_test = make_windows(test_scaled, sequence_length, target_idx)

    test_original_target = test_raw[sequence_length:, target_idx].astype(np.float64)
    test_dates = frame[date_col].iloc[val_end + sequence_length:].reset_index(drop=True)

    assert len(test_original_target) == len(X_test) == len(test_dates)
    return PreparedSeries(
        name=name,
        dates=frame[date_col],
        frame=frame,
        feature_cols=feature_cols,
        target_col=target_col,
        target_idx=target_idx,
        sequence_length=sequence_length,
        batch_size=batch_size,
        unit=unit,
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        train_scaled=train_scaled,
        val_scaled=val_scaled,
        test_scaled=test_scaled,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        y_test_original=test_original_target,
        test_target_dates=test_dates,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )


def load_stock(path: str | Path) -> PreparedSeries:
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    required = {"date", "open", "high", "low", "close", "volume", "Name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong stock CSV: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    aapl = df.loc[df["Name"].astype(str).str.upper().eq("AAPL")].copy()
    aapl = aapl.dropna(subset=["date", *STOCK_CONFIG.feature_cols])
    if aapl.empty:
        raise ValueError("Không tìm thấy AAPL trong all_stocks_5yr.csv")
    return _finalize(
        name="AAPL",
        frame=aapl[["date", *STOCK_CONFIG.feature_cols]].copy(),
        date_col="date",
        feature_cols=STOCK_CONFIG.feature_cols,
        target_col=STOCK_CONFIG.target_col,
        sequence_length=STOCK_CONFIG.sequence_length,
        batch_size=STOCK_CONFIG.batch_size,
        unit=STOCK_CONFIG.unit,
    )


def _read_retail_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        return pd.concat(sheets.values(), ignore_index=True)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Định dạng retail không hỗ trợ: {path.suffix}")


def _normalize_retail_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "InvoiceNo": "Invoice",
        "Invoice": "Invoice",
        "StockCode": "StockCode",
        "Description": "Description",
        "Quantity": "Quantity",
        "InvoiceDate": "InvoiceDate",
        "UnitPrice": "Price",
        "Price": "Price",
        "CustomerID": "Customer ID",
        "Customer ID": "Customer ID",
        "Country": "Country",
    }
    rename = {c: aliases[c] for c in df.columns if c in aliases}
    df = df.rename(columns=rename)
    required = {"Invoice", "Quantity", "InvoiceDate", "Price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong Online Retail II: {sorted(missing)}")
    return df


def load_retail(path: str | Path) -> PreparedSeries:
    path = Path(path)
    df = _normalize_retail_columns(_read_retail_file(path))
    df = df.drop_duplicates().copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    invoice_str = df["Invoice"].astype(str)
    mask = (~invoice_str.str.upper().str.startswith("C")) & (df["Quantity"] > 0) & (df["Price"] > 0)
    clean = df.loc[mask].dropna(subset=["InvoiceDate", "Quantity", "Price"]).copy()
    clean["Date"] = clean["InvoiceDate"].dt.normalize()
    clean["Revenue"] = clean["Quantity"] * clean["Price"]

    daily = (
        clean.groupby("Date", as_index=False)
        .agg(
            daily_revenue=("Revenue", "sum"),
            daily_quantity=("Quantity", "sum"),
            transaction_count=("Invoice", "nunique"),
        )
        .sort_values("Date")
    )
    # Preserve calendar spacing: days without transactions are zero-sales days,
    # not one-step jumps between the nearest active dates.
    calendar = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    daily = (
        daily.set_index("Date")
        .reindex(calendar, fill_value=0)
        .rename_axis("Date")
        .reset_index()
    )
    daily["avg_order_value"] = daily["daily_revenue"].div(
        daily["transaction_count"].replace(0, np.nan)
    ).fillna(0)
    return _finalize(
        name="Online Retail II",
        frame=daily,
        date_col="Date",
        feature_cols=RETAIL_CONFIG.feature_cols,
        target_col=RETAIL_CONFIG.target_col,
        sequence_length=RETAIL_CONFIG.sequence_length,
        batch_size=RETAIL_CONFIG.batch_size,
        unit=RETAIL_CONFIG.unit,
    )


def find_retail_dataset(dataset_dir: str | Path) -> Path:
    dataset_dir = Path(dataset_dir)
    candidates = [
        dataset_dir / "online_retail_II.xlsx",
        dataset_dir / "online_retail_II.csv",
        dataset_dir / "Online Retail II.xlsx",
        dataset_dir / "Online Retail II.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    for c in dataset_dir.glob("*retail*.*"):
        if c.suffix.lower() in {".xlsx", ".xls", ".csv"}:
            return c
    raise FileNotFoundError("Không tìm thấy Online Retail II trong thư mục dataset/")
