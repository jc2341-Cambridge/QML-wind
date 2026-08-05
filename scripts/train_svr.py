"""Train and evaluate the deterministic RBF-SVR baseline."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import svr_rbf  # noqa: E402
from src.data import (  # noqa: E402
    build_windows,
    final_train_validation_masks,
    load_anchor_csvs,
)
from src.training import persistence_skill, regression_metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-2022", required=True)
    parser.add_argument("--train-2023", required=True)
    parser.add_argument("--train-2024", required=True)
    parser.add_argument("--test-2025", required=True)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "svr"))
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    train_windows = build_windows(
        load_anchor_csvs((args.train_2022, args.train_2023, args.train_2024)), 1
    )
    train_mask, _ = final_train_validation_masks(train_windows)
    X_train = train_windows.X[train_mask].reshape(train_mask.sum(), -1)
    y_train = train_windows.y[train_mask]
    scaler = StandardScaler().fit(X_train)
    model = svr_rbf()
    model.fit(scaler.transform(X_train), y_train)

    test = build_windows(load_anchor_csvs((args.test_2025,)), 1)
    prediction = np.maximum(
        model.predict(scaler.transform(test.X.reshape(len(test.y), -1))), 0.0
    )
    metrics = regression_metrics(test.y, prediction)
    p_rmse = regression_metrics(test.y, test.persistence)["RMSE"]
    metrics["Skill"] = persistence_skill(metrics["RMSE"], p_rmse)
    metrics["dual_degrees_of_freedom"] = int(len(model.support_) + 1)
    with (out / "svr.pkl").open("wb") as handle:
        pickle.dump({"model": model, "scaler": scaler}, handle)
    np.save(out / "test_prediction.npy", prediction)
    (out / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

