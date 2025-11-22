"""
Configuration for the time series Transformer project.

Edit these values to match your chosen dataset and experiment setup.
"""

from dataclasses import dataclass

@dataclass
class Config:
    # Data
    data_path: str = "data/your_timeseries.csv"  # TODO: set your real file
    datetime_column: str = "date"               # TODO: change if needed
    target_column: str = "target"               # TODO: set your target
    feature_columns: list | None = None         # None => use all non-datetime columns
    train_ratio: float = 0.7
    val_ratio: float = 0.15  # rest is test

    # Windowing
    input_length: int = 48        # number of past time steps
    forecast_horizon: int = 1     # predict next 1 step (or more if you like)

    # Model
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1

    # Training
    batch_size: int = 64
    num_epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0

    # Misc
    device: str = "cuda"  # will fall back to cpu if not available
    seed: int = 42

cfg = Config()
