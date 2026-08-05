"""AdamW training, validation-best checkpointing, and metric evaluation."""
from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import MODEL, TRAIN, TrainConfig
from .data import Scaler


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = np.asarray(y_pred) - np.asarray(y_true)
    rmse = float(np.sqrt(np.mean(error**2)))
    mae = float(np.mean(np.abs(error)))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(error**2) / denominator)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def persistence_skill(model_rmse: float, persistence_rmse: float) -> float:
    return float(1.0 - model_rmse / persistence_rmse)


def predict_scaled(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    dtype = next(model.parameters()).dtype
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X, dtype=dtype)),
        batch_size=batch_size,
        shuffle=False,
    )
    model.eval()
    output = []
    with torch.no_grad():
        for (xb,) in loader:
            output.append(model(xb).squeeze(-1).cpu().numpy())
    return np.concatenate(output)


def evaluate(
    model: nn.Module,
    X_scaled: np.ndarray,
    y: np.ndarray,
    persistence: np.ndarray,
    scaler: Scaler,
) -> tuple[dict[str, float], np.ndarray]:
    prediction = np.maximum(scaler.inverse_y(predict_scaled(model, X_scaled)), 0.0)
    result = regression_metrics(y, prediction)
    p_rmse = regression_metrics(y, persistence)["RMSE"]
    result["Skill"] = persistence_skill(result["RMSE"], p_rmse)
    return result, prediction


def fit_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train_scaled: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scaler: Scaler,
    seed: int,
    checkpoint_path: str | Path,
    config: TrainConfig = TRAIN,
) -> dict:
    """Train once and restore the validation-best state.

    Validation RMSE is calculated in physical units. The loss is MSE on the
    standardised target, as stated in the manuscript.
    """
    seed_everything(seed)
    dtype = next(model.parameters()).dtype
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.as_tensor(X_train, dtype=dtype),
            torch.as_tensor(y_train_scaled, dtype=dtype),
        ),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_factor,
        patience=config.lr_patience,
        min_lr=config.min_lr,
        threshold=config.lr_threshold,
    )
    criterion = nn.MSELoss()
    best_rmse, best_epoch, best_state, wait = float("inf"), 0, None, 0
    history = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            losses.append(float(loss.item()))

        val_scaled = predict_scaled(model, X_val)
        val_prediction = scaler.inverse_y(val_scaled)
        val_rmse = regression_metrics(y_val, val_prediction)["RMSE"]
        scheduler.step(val_rmse)
        history.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(losses)),
                "val_rmse": val_rmse,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if val_rmse < best_rmse:
            best_rmse, best_epoch = val_rmse, epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if wait >= config.early_stop_patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_rmse": best_rmse,
            "model_config": asdict(MODEL),
            "train_config": asdict(config),
            "scaler": {
                "x_mean": scaler.x_mean,
                "x_scale": scaler.x_scale,
                "y_mean": scaler.y_mean,
                "y_scale": scaler.y_scale,
            },
        },
        path,
    )
    path.with_suffix(".history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    return {"best_epoch": best_epoch, "best_val_rmse": best_rmse, "history": history}

