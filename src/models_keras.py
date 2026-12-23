from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class KerasTrainResult:
    model: object
    train_loss: list[float]
    val_loss: list[float]
    best_epoch: int
    best_val_loss: float


def _keras_modules():
    # Keras 3 supports multiple numerical backends. Prefer TensorFlow when it is
    # installed; otherwise use PyTorch when available, then JAX.
    import os
    import importlib.util
    if importlib.util.find_spec("tensorflow") is not None:
        backend = "tensorflow"
    elif importlib.util.find_spec("torch") is not None:
        backend = "torch"
    else:
        backend = "jax"
    os.environ.setdefault("KERAS_BACKEND", backend)
    import keras
    return keras, keras.layers


def build_keras_model(sequence_length: int, input_size: int, hidden_size: int = 32, lr: float = 1e-3):
    keras, layers = _keras_modules()

    model = keras.Sequential([
        layers.Input(shape=(sequence_length, input_size)),
        layers.SimpleRNN(hidden_size, activation="tanh", return_sequences=False, name="rnn"),
        layers.Dense(1, name="output"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.MeanSquaredError(),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def train_keras(X_train, y_train, X_val, y_val, sequence_length: int, input_size: int,
                batch_size: int, hidden_size: int = 32, lr: float = 1e-3,
                epochs: int = 100, patience: int = 15):
    keras, _ = _keras_modules()

    model = build_keras_model(sequence_length, input_size, hidden_size, lr)
    early = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True, mode="min"
    )
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=0,
        callbacks=[early],
    )
    train_hist = [float(v) for v in history.history["loss"]]
    val_hist = [float(v) for v in history.history["val_loss"]]
    best_epoch = int(np.argmin(val_hist) + 1)
    return KerasTrainResult(model, train_hist, val_hist, best_epoch, float(min(val_hist)))


def predict_keras(model, X):
    return model.predict(X, verbose=0)


def save_keras(model, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
