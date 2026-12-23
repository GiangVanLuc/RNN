from dataclasses import dataclass

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
HIDDEN_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 15

@dataclass(frozen=True)
class DatasetConfig:
    name: str
    feature_cols: tuple[str, ...]
    target_col: str
    sequence_length: int
    batch_size: int
    unit: str

STOCK_CONFIG = DatasetConfig(
    name="stock",
    feature_cols=("open", "high", "low", "close", "volume"),
    target_col="close",
    sequence_length=20,
    batch_size=32,
    unit="USD",
)

RETAIL_CONFIG = DatasetConfig(
    name="retail",
    feature_cols=("daily_revenue", "daily_quantity", "transaction_count", "avg_order_value"),
    target_col="daily_revenue",
    sequence_length=14,
    batch_size=16,
    unit="GBP",
)
