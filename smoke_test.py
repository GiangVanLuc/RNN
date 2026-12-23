"""Offline smoke test for data-window/model code using synthetic time series.
This does NOT replace the required real-dataset experiments.
"""
import numpy as np
from src.models_pytorch import train_pytorch, predict_pytorch
from src.metrics import regression_metrics
from src.utils import set_seed

set_seed(42)
rng = np.random.default_rng(42)
n, L, D = 180, 20, 5
raw = np.cumsum(rng.normal(size=(n, D)), axis=0)
mins = raw[:120].min(axis=0)
maxs = raw[:120].max(axis=0)
scaled = (raw - mins) / (maxs - mins + 1e-8)
X, y = [], []
for i in range(n-L):
    X.append(scaled[i:i+L]); y.append(scaled[i+L,3])
X = np.asarray(X, np.float32); y = np.asarray(y, np.float32).reshape(-1,1)
res = train_pytorch(X[:110], y[:110], X[110:135], y[110:135], input_size=D, batch_size=16, epochs=3)
pred = predict_pytorch(res.model, X[135:])
print("smoke metrics:", regression_metrics(y[135:], pred))
print("PASS")
