"""
Utilities to load a multivariate time series and create supervised learning
windows (input sequence, forecast target).

You must adapt the loading logic to your chosen dataset.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from .config import cfg

class TimeSeriesWindowDataset(Dataset):
    def __init__(self, X, y, input_length: int, forecast_horizon: int):
        self.X = X
        self.y = y
        self.input_length = input_length
        self.forecast_horizon = forecast_horizon

    def __len__(self):
        return len(self.X) - self.input_length - self.forecast_horizon + 1

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.input_length]
        y_seq = self.y[idx + self.input_length : idx + self.input_length + self.forecast_horizon]
        return x_seq.astype("float32"), y_seq.astype("float32")

def load_raw_dataframe() -> pd.DataFrame:
    """
    TODO:
    - Replace this simple loader with logic for your real dataset.
    - Ensure the dataframe is sorted by time in ascending order.
    """
    df = pd.read_csv(cfg.data_path)
    if cfg.datetime_column in df.columns:
        df[cfg.datetime_column] = pd.to_datetime(df[cfg.datetime_column])
        df = df.sort_values(cfg.datetime_column)
        df = df.set_index(cfg.datetime_column)
    return df

def prepare_datasets():
    df = load_raw_dataframe()

    if cfg.feature_columns is None:
        feature_cols = [c for c in df.columns if c != cfg.target_column]
    else:
        feature_cols = cfg.feature_columns

    features = df[feature_cols].values
    target = df[cfg.target_column].values.reshape(-1, 1)

    # Normalize
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    features_scaled = feature_scaler.fit_transform(features)
    target_scaled = target_scaler.fit_transform(target)

    # Train/val/test split (time-based)
    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    def make_splits(arr):
        return arr[:train_end], arr[train_end:val_end], arr[val_end:]

    X_train, X_val, X_test = make_splits(features_scaled)
    y_train, y_val, y_test = make_splits(target_scaled)

    train_ds = TimeSeriesWindowDataset(X_train, y_train, cfg.input_length, cfg.forecast_horizon)
    val_ds = TimeSeriesWindowDataset(X_val, y_val, cfg.input_length, cfg.forecast_horizon)
    test_ds = TimeSeriesWindowDataset(X_test, y_test, cfg.input_length, cfg.forecast_horizon)

    return (
        train_ds,
        val_ds,
        test_ds,
        feature_scaler,
        target_scaler,
    )

def create_dataloaders(train_ds, val_ds, test_ds):
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
