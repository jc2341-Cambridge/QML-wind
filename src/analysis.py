"""Stratified hardware-index selection and temporal evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEPLOYED_SEED
from .training import persistence_skill, regression_metrics


def quantile_stratified_indices(
    targets: np.ndarray,
    sample_count: int,
    *,
    n_bins: int = 10,
    seed: int = DEPLOYED_SEED,
) -> np.ndarray:
    """Proportionally sample every empirical wind-speed quantile bin.

    Selection uses targets only, never model residuals. At least one sample is
    taken from each non-empty bin when the requested budget permits.
    """
    targets = np.asarray(targets)
    if sample_count <= 0 or sample_count > len(targets):
        raise ValueError("sample_count must be between one and the test-set size")
    edges = np.unique(np.quantile(targets, np.linspace(0.0, 1.0, n_bins + 1)))
    bins = np.clip(np.digitize(targets, edges[1:-1], right=True), 0, len(edges) - 2)
    groups = [np.flatnonzero(bins == value) for value in range(len(edges) - 1)]
    groups = [group for group in groups if len(group)]
    ideal = np.array([len(group) / len(targets) * sample_count for group in groups])
    allocation = np.floor(ideal).astype(int)
    if sample_count >= len(groups):
        allocation = np.maximum(allocation, 1)
    while allocation.sum() > sample_count:
        candidates = np.flatnonzero(allocation > 1)
        allocation[candidates[np.argmax(allocation[candidates] - ideal[candidates])]] -= 1
    while allocation.sum() < sample_count:
        capacity = np.array([len(group) for group in groups]) - allocation
        candidates = np.flatnonzero(capacity > 0)
        score = ideal[candidates] - allocation[candidates]
        allocation[candidates[np.argmax(score)]] += 1

    rng = np.random.default_rng(seed)
    selected = [
        rng.choice(group, size=count, replace=False)
        for group, count in zip(groups, allocation)
        if count
    ]
    return np.sort(np.concatenate(selected).astype(int))


def metrics_with_skill(
    actual: np.ndarray, prediction: np.ndarray, persistence: np.ndarray
) -> dict[str, float]:
    result = regression_metrics(actual, prediction)
    baseline = regression_metrics(actual, persistence)
    result["Skill"] = persistence_skill(result["RMSE"], baseline["RMSE"])
    return result


def temporal_breakdown(
    times: pd.DatetimeIndex,
    actual: np.ndarray,
    prediction: np.ndarray,
    persistence: np.ndarray,
) -> dict:
    times = pd.DatetimeIndex(times)
    actual, prediction, persistence = map(
        np.asarray, (actual, prediction, persistence)
    )
    if not (len(times) == len(actual) == len(prediction) == len(persistence)):
        raise ValueError("times and prediction arrays must have equal length")

    output = {"full": metrics_with_skill(actual, prediction, persistence)}
    output["monthly"] = {
        str(month): metrics_with_skill(
            actual[times.month == month],
            prediction[times.month == month],
            persistence[times.month == month],
        )
        for month in range(1, 13)
    }
    seasons = {
        "winter": (12, 1, 2),
        "spring": (3, 4, 5),
        "summer": (6, 7, 8),
        "autumn": (9, 10, 11),
    }
    output["seasonal"] = {}
    for name, months in seasons.items():
        mask = np.isin(times.month, months)
        output["seasonal"][name] = metrics_with_skill(
            actual[mask], prediction[mask], persistence[mask]
        )
    high_wind = actual >= np.quantile(actual, 0.9)
    ramps = np.abs(actual - persistence) > 1.0
    output["high_wind"] = metrics_with_skill(
        actual[high_wind], prediction[high_wind], persistence[high_wind]
    )
    output["ramps"] = metrics_with_skill(
        actual[ramps], prediction[ramps], persistence[ramps]
    )
    return output

