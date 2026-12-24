"""Đặt lại bài toán dự báo và so sánh Simple RNN, GRU, LSTM với các phương pháp đối chứng.

  * AAPL            : dự báo lợi suất logarit của phiên kế tiếp rồi khôi phục giá, để không phải ngoại suy mức giá
  * Online Retail II: thêm thứ trong tuần của ngày hiện tại và ngày cần dự báo (thông tin luôn biết trước)

Mẫu đầu của tập kiểm thử được dùng các quan sát thuộc giai đoạn trước, nên số mẫu là 189 và 111.
Mô hình tuyến tính là Ridge trên cùng cửa sổ, hệ số điều chuẩn chọn trên tập xác thực.

Chạy: python run_upgrade.py [aapl] [retail]   ->  results/upgrade_aapl.json, results/upgrade_retail.json
AAPL cần dataset/all_stocks_5yr.csv (python download_datasets.py); Retail dùng data_small/retail_daily.csv.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 2026)
TRAIN, VAL = 0.70, 0.15
EPOCHS, PATIENCE, LR, BATCH = 150, 15, 1e-3, 32
# LSTM 6 tầng rất nhạy với sai số làm tròn: đổi số luồng CPU là đổi kết quả (results/stacked_lstm_threads.json).
# Cố định 8 luồng để tái lập số liệu đã công bố; các mạng một tầng không bị ảnh hưởng.
torch.set_num_threads(8)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------ dữ liệu
def load_aapl():
    df = pd.read_csv(ROOT / "dataset" / "all_stocks_5yr.csv", parse_dates=["date"])
    df = df[df["Name"] == "AAPL"].sort_values("date").reset_index(drop=True)
    df["ret"] = np.log(df["close"]).diff()
    df["range"] = np.log(df["high"] / df["low"])
    df["vol_chg"] = np.log(df["volume"]).diff()
    df = df.dropna().reset_index(drop=True)
    return {"features": df[["ret", "range", "vol_chg"]].to_numpy(float), "target": df["ret"].to_numpy(float),
            "level": df["close"].to_numpy(float), "window": 20, "is_return": True}


def load_retail():
    df = pd.read_csv(ROOT / "data_small" / "retail_daily.csv", parse_dates=["Date"])
    revenue, day = df["daily_revenue"].to_numpy(float), df["Date"].dt.dayofweek.to_numpy()
    angle, next_angle = 2 * np.pi * day / 7, 2 * np.pi * np.roll(day, -1) / 7
    features = np.column_stack([revenue, df["daily_quantity"], df["transaction_count"], df["avg_order_value"],
                                np.sin(angle), np.cos(angle), np.sin(next_angle), np.cos(next_angle)])
    return {"features": features, "target": revenue, "level": revenue, "window": 14, "is_return": False}


def make_split(ds):
    """Mẫu i gồm cửa sổ kết thúc ở i và nhãn ở i + 1; tập của mẫu do thời điểm của nhãn quyết định."""
    n, w = len(ds["target"]), ds["window"]
    i = np.arange(w - 1, n - 1)
    train_end, val_end = int(n * TRAIN), int(n * (TRAIN + VAL))
    parts = {"train": i[i + 1 < train_end], "val": i[(i + 1 >= train_end) & (i + 1 < val_end)], "test": i[i + 1 >= val_end]}
    mu, sd = ds["features"][:train_end].mean(0), ds["features"][:train_end].std(0) + 1e-8
    z = (ds["features"] - mu) / sd
    t_mu, t_sd = ds["target"][:train_end].mean(), ds["target"][:train_end].std() + 1e-8
    out = {k: (np.stack([z[j - w + 1:j + 1] for j in idx]).astype(np.float32),
               ((ds["target"][idx + 1] - t_mu) / t_sd).astype(np.float32), idx) for k, idx in parts.items()}
    return out, t_mu, t_sd


def to_level(ds, idx, pred, t_mu, t_sd):
    y = pred * t_sd + t_mu
    return ds["level"][idx] * np.exp(y) if ds["is_return"] else y.clip(min=0)


def metrics(truth, pred, last):
    e = pred - truth
    return {"MAE": float(abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((truth - truth.mean()) ** 2).sum()),
            "direction_%": float(100 * np.mean(np.sign(pred - last) == np.sign(truth - last)))}


# ------------------------------------------------------------------ mô hình
class Recurrent(nn.Module):
    def __init__(self, cell, d_in, hidden=32):
        super().__init__()
        self.rnn = cell(d_in, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1]).squeeze(-1)


class StackedLSTM(nn.Module):
    """Năm tầng LSTM(64) và một tầng LSTM(32), dropout 0,2 giữa các tầng."""

    def __init__(self, d_in):
        super().__init__()
        self.rnns = nn.ModuleList([nn.LSTM(d_in if i == 0 else 64, 64, batch_first=True) for i in range(5)]
                                  + [nn.LSTM(64, 32, batch_first=True)])
        self.drop = nn.Dropout(0.2)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        for i, rnn in enumerate(self.rnns):
            x, _ = rnn(x)
            if i < len(self.rnns) - 1:
                x = self.drop(x)
        return self.head(x[:, -1]).squeeze(-1)


MODELS = {"Simple RNN": lambda d: Recurrent(nn.RNN, d), "GRU": lambda d: Recurrent(nn.GRU, d),
          "LSTM": lambda d: Recurrent(nn.LSTM, d), "LSTM xếp chồng 6 tầng": StackedLSTM}


def train(model, tr, va, seed):
    set_seed(seed)
    optimizer, loss_fn = torch.optim.Adam(model.parameters(), lr=LR), nn.MSELoss()
    X, y, Xv, yv = map(torch.tensor, (*tr[:2], *va[:2]))
    order = torch.Generator().manual_seed(seed)
    best, state, bad = np.inf, None, 0
    for _ in range(EPOCHS):
        model.train()
        for batch in torch.randperm(len(y), generator=order).split(BATCH):
            optimizer.zero_grad()
            loss_fn(model(X[batch]), y[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(Xv), yv))
        if val < best - 1e-6:
            best, bad, state = val, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model.eval()


def best_ridge(split):
    flat = lambda part: split[part][0].reshape(len(split[part][0]), -1)
    fits = [Ridge(alpha=a).fit(flat("train"), split["train"][1]) for a in (0.01, 0.1, 1, 10, 100, 1000, 10000)]
    best = min(fits, key=lambda m: ((m.predict(flat("val")) - split["val"][1]) ** 2).mean())
    return best.predict(flat("test"))


def run(ds):
    split, t_mu, t_sd = make_split(ds)
    X_test, _, idx = split["test"]
    truth, last = ds["level"][idx + 1], ds["level"][idx]
    out = {"test_samples": len(idx), "Giá trị gần nhất": metrics(truth, last, last)}
    if not ds["is_return"]:
        out["Cùng thứ tuần trước"] = metrics(truth, ds["level"][idx - 6], last)
    out["Mô hình tuyến tính"] = metrics(truth, to_level(ds, idx, best_ridge(split), t_mu, t_sd), last)
    for name, build in MODELS.items():
        runs = []
        for seed in SEEDS:
            set_seed(seed)
            model = train(build(X_test.shape[2]), split["train"], split["val"], seed)
            with torch.no_grad():
                pred = model(torch.tensor(X_test)).numpy().astype(float)
            runs.append(metrics(truth, to_level(ds, idx, pred, t_mu, t_sd), last))
        out[name] = {k: {"mean": float(np.mean([r[k] for r in runs])), "sd": float(np.std([r[k] for r in runs], ddof=1))} for k in runs[0]}
        print(name, {k: f"{v['mean']:.3f} ± {v['sd']:.3f}" for k, v in out[name].items()}, flush=True)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or ("aapl", "retail"):
        result = run({"aapl": load_aapl, "retail": load_retail}[name]())
        print(name, {k: v for k, v in result.items() if k in ("test_samples", "Giá trị gần nhất", "Cùng thứ tuần trước", "Mô hình tuyến tính")})
        (ROOT / "results" / f"upgrade_{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
