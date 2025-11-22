"""
Basic Transformer encoder model for time series forecasting.

This is intentionally simple so you can understand and extend it.
You are encouraged to:
- Experiment with variants (Informer, Autoformer, etc.).
- Tune hyperparameters.
- Try different positional encodings.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from .config import cfg

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(0, max_len).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int, n_heads: int, num_layers: int,
                 dim_feedforward: int, dropout: float, forecast_horizon: int):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, forecast_horizon)

    def forward(self, src):
        """
        src: (batch, seq_len, input_dim)
        returns: (batch, forecast_horizon)
        """
        x = self.input_projection(src)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        # use representation at final time step
        last_step = x[:, -1, :]
        out = self.fc_out(last_step)
        return out

def build_model(input_dim: int, forecast_horizon: int) -> TimeSeriesTransformer:
    return TimeSeriesTransformer(
        input_dim=input_dim,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        forecast_horizon=forecast_horizon,
    )
