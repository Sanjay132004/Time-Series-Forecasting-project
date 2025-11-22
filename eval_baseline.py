"""
Skeleton script for a baseline model (e.g., SARIMA, basic LSTM, or naive).

You MUST fill this in with your own chosen baseline and compare its
performance (RMSE/MAE) to the Transformer model.

For simplicity and to avoid heavy dependencies, here we provide a simple
"naive last value" baseline as an example. You can keep it AND/OR add
more sophisticated baselines like:
- ARIMA/SARIMA (via statsmodels)
- Simple LSTM (via PyTorch)
"""

from __future__ import annotations
import numpy as np
from .dataset import prepare_datasets, create_dataloaders
from .utils import rmse, mae

def naive_last_value_baseline():
    train_ds, val_ds, test_ds, _, _ = prepare_datasets()
    # We only evaluate on the test set
    _, _, test_loader = create_dataloaders(train_ds, val_ds, test_ds)

    all_y = []
    all_preds = []
    for X, y in test_loader:
        # y: (batch, horizon, 1)
        # naive prediction: repeat last input target value (approximate using last feature dim 0)
        # TODO: adapt this logic if your target is not the first feature.
        last_values = X[:, -1, 0].unsqueeze(1).repeat(1, y.shape[1])
        all_preds.append(last_values.numpy())
        all_y.append(y.squeeze(-1).numpy())

    all_y = np.concatenate(all_y, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    print("Naive baseline RMSE:", rmse(all_y, all_preds))
    print("Naive baseline MAE:", mae(all_y, all_preds))

if __name__ == "__main__":
    naive_last_value_baseline()
