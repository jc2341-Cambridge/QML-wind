"""Leakage-safe ERA5 loading, windowing, and 2024 rolling-origin splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ANCHOR_LAT, ANCHOR_LON, FEATURES, LOOKBACK, TARGET


@dataclass
class Windows:
    X: np.ndarray
    y: np.ndarray
    persistence: np.ndarray
    input_start: np.ndarray
    target_time: np.ndarray

    def subset(self, mask: np.ndarray) -> "Windows":
        return Windows(*(v[mask] for v in vars(self).values()))


@dataclass
class Scaler:
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    y_scale: float

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "Scaler":
        flat = X.reshape(-1, X.shape[-1])
        x_mean = flat.mean(axis=0)
        x_scale = flat.std(axis=0)
        x_scale[x_scale == 0] = 1.0
        y_scale = float(y.std())
        return cls(x_mean, x_scale, float(y.mean()), y_scale or 1.0)

    def transform_X(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.x_mean) / self.x_scale).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_scale).astype(np.float32)

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y) * self.y_scale + self.y_mean


def load_anchor_csvs(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = []
    required = {"valid_time", "latitude", "longitude", *FEATURES}
    for path in paths:
        df = pd.read_csv(path, parse_dates=["valid_time"])
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        mask = np.isclose(df.latitude, ANCHOR_LAT) & np.isclose(df.longitude, ANCHOR_LON)
        frames.append(df.loc[mask].copy())
    out = pd.concat(frames, ignore_index=True).sort_values("valid_time")
    out[TARGET] = np.hypot(out["u10"], out["v10"])
    out = out.set_index("valid_time")
    if out.empty or out[[*FEATURES, TARGET]].isna().any().any():
        raise ValueError("Anchor data are empty or contain missing values")
    return out


def build_windows(df: pd.DataFrame, horizon: int) -> Windows:
    """Build windows without crossing temporal gaps."""
    cols = [*FEATURES, TARGET]
    Xs, ys, ps, starts, targets = [], [], [], [], []
    group = (df.index.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
    for _, block in df.groupby(group):
        values = block[cols].to_numpy(np.float32)
        n = len(block) - LOOKBACK - horizon + 1
        for i in range(max(0, n)):
            last_input = i + LOOKBACK - 1
            target = last_input + horizon
            Xs.append(values[i : i + LOOKBACK])
            ys.append(values[target, -1])
            ps.append(values[last_input, -1])
            starts.append(block.index[i].to_datetime64())
            targets.append(block.index[target].to_datetime64())
    return Windows(
        np.asarray(Xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(ps, dtype=np.float32),
        np.asarray(starts),
        np.asarray(targets),
    )


def validation_blocks_2024() -> tuple[tuple[np.datetime64, np.datetime64], ...]:
    """Four fixed nine-day blocks in February, May, August, and November."""
    return tuple(
        (
            np.datetime64(f"2024-{month:02d}-10T00"),
            np.datetime64(f"2024-{month:02d}-18T23"),
        )
        for month in (2, 5, 8, 11)
    )


def overlap_mask(windows: Windows, start: np.datetime64, end: np.datetime64) -> np.ndarray:
    """True when an input window or its target intersects a validation block."""
    return (windows.input_start <= end) & (windows.target_time >= start)


def rolling_origin_folds(windows: Windows) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = []
    for start, end in validation_blocks_2024():
        val = (windows.target_time >= start) & (windows.target_time <= end)
        train = (windows.target_time < start) & ~overlap_mask(windows, start, end)
        if not train.any() or not val.any() or np.any(train & val):
            raise RuntimeError("Invalid rolling-origin fold")
        folds.append((train, val))
    return folds


def final_train_validation_masks(windows: Windows) -> tuple[np.ndarray, np.ndarray]:
    """Final training excludes every validation block and all overlapping windows."""
    val = np.zeros(len(windows.y), dtype=bool)
    excluded = np.zeros(len(windows.y), dtype=bool)
    for start, end in validation_blocks_2024():
        val |= (windows.target_time >= start) & (windows.target_time <= end)
        excluded |= overlap_mask(windows, start, end)
    train = ~excluded
    if np.any(train & val):
        raise RuntimeError("Final train/validation leakage")
    return train, val

