"""
Utility functions: metrics, device selection, seeding, etc.
"""

from __future__ import annotations
import torch
import numpy as np
import random
from sklearn.metrics import mean_squared_error, mean_absolute_error

from .config import cfg

def get_device():
    if torch.cuda.is_available() and cfg.device == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)

def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)
