"""
Example training script for the Transformer model.

You should:
- Run this after adapting `dataset.py` to your dataset.
- Log metrics, save the best model, and possibly implement learning rate
  schedulers and gradient clipping more elaborately if you wish.
"""

from __future__ import annotations
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR

from .config import cfg
from .dataset import prepare_datasets, create_dataloaders
from .model import build_model
from .utils import get_device, set_seed, rmse, mae

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X = X.to(device)
        y = y.to(device).squeeze(-1)  # (batch, horizon)
        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        total_loss += loss.item() * X.size(0)
    return total_loss / len(loader.dataset)

def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_y = []
    all_preds = []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device).squeeze(-1)
            preds = model(X)
            loss = criterion(preds, y)
            total_loss += loss.item() * X.size(0)
            all_y.append(y.cpu())
            all_preds.append(preds.cpu())
    all_y = torch.cat(all_y).numpy()
    all_preds = torch.cat(all_preds).numpy()
    return total_loss / len(loader.dataset), rmse(all_y, all_preds), mae(all_y, all_preds)

def main():
    set_seed(cfg.seed)
    device = get_device()
    print("Using device:", device)

    train_ds, val_ds, test_ds, feature_scaler, target_scaler = prepare_datasets()
    train_loader, val_loader, test_loader = create_dataloaders(train_ds, val_ds, test_ds)

    input_dim = train_ds.X.shape[1]
    forecast_horizon = cfg.forecast_horizon

    model = build_model(input_dim, forecast_horizon).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, cfg.num_epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_rmse, val_mae = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_RMSE={val_rmse:.4f} | val_MAE={val_mae:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()

    # Evaluate on test set with best model
    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_rmse, test_mae = eval_epoch(model, test_loader, criterion, device)
    print(f"TEST | loss={test_loss:.4f} | RMSE={test_rmse:.4f} | MAE={test_mae:.4f}")

    # Save model and scalers
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_scaler_mean": feature_scaler.mean_,
        "feature_scaler_scale": feature_scaler.scale_,
        "target_scaler_mean": target_scaler.mean_,
        "target_scaler_scale": target_scaler.scale_,
        "config": cfg.__dict__,
    }, "transformer_timeseries_checkpoint.pt")
    print("Saved checkpoint to transformer_timeseries_checkpoint.pt")

if __name__ == "__main__":
    main()
