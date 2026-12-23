from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class VanillaRNNRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True, nonlinearity="tanh")
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


@dataclass
class TorchTrainResult:
    model: VanillaRNNRegressor
    train_loss: list[float]
    val_loss: list[float]
    best_epoch: int
    best_val_loss: float


def _loader(X, y, batch_size, shuffle=False):
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_pytorch(X_train, y_train, X_val, y_val, input_size: int, batch_size: int,
                  hidden_size: int = 32, lr: float = 1e-3, epochs: int = 100, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = VanillaRNNRegressor(input_size, hidden_size).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = _loader(X_train, y_train, batch_size, shuffle=False)
    val_loader = _loader(X_val, y_val, batch_size, shuffle=False)

    train_hist, val_hist = [], []
    best_state = deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)
        train_loss = total / max(count, 1)

        model.eval()
        total, count = 0.0, 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = criterion(model(xb), yb)
                total += loss.item() * len(xb)
                count += len(xb)
        val_loss = total / max(count, 1)
        train_hist.append(train_loss)
        val_hist.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return TorchTrainResult(model, train_hist, val_hist, best_epoch, best_val)


def predict_pytorch(model, X, batch_size=128, device=None):
    device = device or next(model.parameters()).device
    loader = DataLoader(torch.from_numpy(X).float(), batch_size=batch_size, shuffle=False)
    preds = []
    model.eval()
    with torch.inference_mode():
        for xb in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
    return np.vstack(preds)


def save_pytorch(model, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
