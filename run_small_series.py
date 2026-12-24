"""RNN so với mô hình tuyến tính trên ba chuỗi nhỏ, và hiện tượng gradient tiêu biến.

1. Nile, Sunspots, GDP: giá trị gần nhất, AR(10) tuyến tính và RNN (10 giá trị khởi tạo).
2. GDP: dự báo mức so với dự báo tốc độ tăng trưởng logarit.
3. Kiểm tra gradient của BPTT cài đặt bằng NumPy.
4. Độ lớn gradient theo khoảng cách thời gian: Simple RNN, LSTM, LSTM có cổng quên mở.

Chạy: python run_small_series.py   ->  results/small_series.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SERIES = {"Nile": ("nile.csv", "volume"), "Sunspots": ("sunspots.csv", "SUNACTIVITY"), "GDP": ("us_real_gdp.csv", "realgdp")}
WINDOW, HIDDEN, EPOCHS, LR, SEEDS = 10, 10, 65, 0.016, range(10)


def metrics(y, pred):
    e = pred - y
    return np.array([abs(e).mean(), np.sqrt((e ** 2).mean()), 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()])


def make_windows(series, train_end):
    """Chuẩn hóa theo đoạn huấn luyện rồi tạo cửa sổ; t là vị trí của nhãn."""
    mu, sd = series[:train_end].mean(), series[:train_end].std()
    z = (series - mu) / sd
    t = np.arange(WINDOW, len(series))
    return np.stack([z[i - WINDOW:i] for i in t]), z[t], t, mu, sd


def fit_rnn(X, y, t, train_end, val_end, seed):
    """Huấn luyện cả batch, giữ dự báo ở epoch có mất mát xác thực thấp nhất."""
    torch.manual_seed(seed)
    rnn, head = nn.RNN(1, HIDDEN, batch_first=True), nn.Linear(HIDDEN, 1)
    params = [*rnn.parameters(), *head.parameters()]
    optimizer = torch.optim.Adam(params, lr=LR)
    tensor = lambda a: torch.tensor(a, dtype=torch.float32)
    predict = lambda a: head(rnn(tensor(a)[..., None])[0][:, -1])[:, 0]
    train, val, test = t < train_end, (t >= train_end) & (t < val_end), t >= val_end
    best, kept = np.inf, None
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        ((predict(X[train]) - tensor(y[train])) ** 2).mean().backward()
        nn.utils.clip_grad_norm_(params, 5)
        optimizer.step()
        with torch.no_grad():
            loss = ((predict(X[val]) - tensor(y[val])) ** 2).mean().item()
            if loss < best:
                best, kept = loss, predict(X[test]).numpy()
    return kept


def summary(runs):
    runs = np.array(runs)
    return {k: [round(float(m), 4), round(float(s), 4)] for k, m, s in zip(("MAE", "RMSE", "R2"), runs.mean(0), runs.std(0, ddof=1))}


def single(values):
    return {k: round(float(v), 4) for k, v in zip(("MAE", "RMSE", "R2"), values)}


def compare(series):
    train_end, val_end = int(0.65 * len(series)), int(0.8 * len(series))
    X, y, t, mu, sd = make_windows(series, train_end)
    test = t >= val_end
    truth, last = series[t[test]], series[t[test] - 1]
    A = np.c_[X, np.ones(len(X))]
    w = np.linalg.lstsq(A[t < train_end], y[t < train_end], rcond=None)[0]
    out = {"train_max": float(series[:train_end].max()), "test_range": [float(truth.min()), float(truth.max())],
           "persistence": single(metrics(truth, last)), "linear_AR10": single(metrics(truth, A[test] @ w * sd + mu)),
           "RNN": summary([metrics(truth, fit_rnn(X, y, t, train_end, val_end, s) * sd + mu) for s in SEEDS])}
    return out, train_end, val_end


def growth(series, train_end, val_end):
    """Dự báo ln(y[t+1]/y[t]) rồi khôi phục mức."""
    g = np.r_[0, np.diff(np.log(series))]
    X, y, t, mu, sd = make_windows(g, train_end)
    test = t >= val_end
    truth, last = series[t[test]], series[t[test] - 1]
    return {"RNN_growth": summary([metrics(truth, last * np.exp(fit_rnn(X, y, t, train_end, val_end, s) * sd + mu)) for s in SEEDS]),
            "mean_growth": single(metrics(truth, last * np.exp(g[1:train_end].mean())))}


def bptt_gradient_check():
    rng = np.random.default_rng(0)
    N, T, H = 6, 10, 10
    X, y = rng.normal(size=(N, T, 1)), rng.normal(size=(N, 1))
    Wx, Wh = rng.normal(size=(1, H)) * 0.4, rng.normal(size=(H, H)) * 0.2
    Wy = rng.normal(size=(H, 1)) * 0.4

    def forward(Wx, Wh):
        states = [np.zeros((N, H))]
        for t in range(T):
            states.append(np.tanh(X[:, t] @ Wx + states[-1] @ Wh))
        return states, states[-1] @ Wy

    states, pred = forward(Wx, Wh)
    dh, grads = 2 * (pred - y) / N @ Wy.T, [np.zeros_like(Wx), np.zeros_like(Wh)]
    for t in reversed(range(T)):
        dz = dh * (1 - states[t + 1] ** 2)
        grads[0] += X[:, t].T @ dz
        grads[1] += states[t].T @ dz
        dh = dz @ Wh.T
    loss = lambda a, b: ((forward(a, b)[1] - y) ** 2).mean()
    worst = 0.0
    for k, W in enumerate((Wx, Wh)):
        for i in np.ndindex(W.shape):
            plus, minus = W.copy(), W.copy()
            plus[i] += 1e-5
            minus[i] -= 1e-5
            num = (loss(plus, Wh) - loss(minus, Wh) if k == 0 else loss(Wx, plus) - loss(Wx, minus)) / 2e-5
            worst = max(worst, abs(num - grads[k][i]) / (abs(num) + abs(grads[k][i]) + 1e-12))
    return float(worst)


def gradient_by_lag(cell, open_forget_gate=False, hidden=32, length=40, repeats=20):
    """|d h_T / d x_(T-lag)| so với lag 0, trung bình trên nhiều mạng vừa khởi tạo."""
    total = []
    for seed in range(repeats):
        torch.manual_seed(seed)
        net = cell(1, hidden, batch_first=True)
        if open_forget_gate:
            with torch.no_grad():
                net.bias_ih_l0[hidden:2 * hidden] = 1
                net.bias_hh_l0[hidden:2 * hidden] = 0
        x = torch.randn(16, length, 1, requires_grad=True)
        net(x)[0][:, -1].sum().backward()
        total.append(x.grad.abs().mean((0, 2)).numpy())
    g = np.mean(total, 0)[::-1]
    return {str(lag): float(f"{g[lag] / g[0]:.3g}") for lag in (0, 5, 10, 20, 30)}


def main():
    out = {"series": {}}
    for name, (file, column) in SERIES.items():
        series = pd.read_csv(ROOT / "data_small" / file)[column].to_numpy(float)
        result, train_end, val_end = compare(series)
        if name == "GDP":
            result.update(growth(series, train_end, val_end))
        out["series"][name] = result
        print(name, json.dumps(result), flush=True)
    out["bptt_gradient_check_max_relative_error"] = bptt_gradient_check()
    out["gradient_by_lag"] = {"Simple RNN": gradient_by_lag(nn.RNN), "LSTM": gradient_by_lag(nn.LSTM),
                              "LSTM, cổng quên mở": gradient_by_lag(nn.LSTM, open_forget_gate=True)}
    print(out["bptt_gradient_check_max_relative_error"], out["gradient_by_lag"])
    (ROOT / "results" / "small_series.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
