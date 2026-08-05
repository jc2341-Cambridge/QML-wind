"""Train classical baselines with the same validation-only seed budget."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import CNNLSTM, CNNMLP, CNNPatchTST, LSTM, MLP, PatchTST  # noqa: E402
from src.config import COARSE_SEEDS  # noqa: E402
from src.data import (  # noqa: E402
    Scaler,
    build_windows,
    final_train_validation_masks,
    load_anchor_csvs,
    rolling_origin_folds,
)
from src.training import evaluate, fit_model, seed_everything  # noqa: E402


FACTORIES = {
    "mlp": MLP,
    "lstm": LSTM,
    "patchtst": PatchTST,
    "cnn-mlp": CNNMLP,
    "cnn-lstm": CNNLSTM,
    "cnn-patchtst": CNNPatchTST,
}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-2022", required=True)
    parser.add_argument("--train-2023", required=True)
    parser.add_argument("--train-2024", required=True)
    parser.add_argument("--test-2025", required=True)
    parser.add_argument("--model", required=True, choices=tuple(FACTORIES))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "baselines"))
    return parser.parse_args()


def prepare(windows, train_mask, val_mask):
    scaler = Scaler.fit(windows.X[train_mask], windows.y[train_mask])
    return (
        scaler,
        scaler.transform_X(windows.X[train_mask]),
        scaler.transform_y(windows.y[train_mask]),
        scaler.transform_X(windows.X[val_mask]),
        windows.y[val_mask],
    )


def main():
    args = arguments()
    out = Path(args.output) / args.model
    out.mkdir(parents=True, exist_ok=True)
    windows = build_windows(
        load_anchor_csvs((args.train_2022, args.train_2023, args.train_2024)), 1
    )
    scores = {}
    for seed in COARSE_SEEDS:
        fold_rmse = []
        for fold, (train_mask, val_mask) in enumerate(
            rolling_origin_folds(windows), start=1
        ):
            scaler, Xtr, ytr, Xval, yval = prepare(
                windows, train_mask, val_mask
            )
            seed_everything(seed)
            model = FACTORIES[args.model]()
            result = fit_model(
                model,
                Xtr,
                ytr,
                Xval,
                yval,
                scaler,
                seed,
                out / "selection" / f"seed{seed}_fold{fold}.pt",
            )
            fold_rmse.append(result["best_val_rmse"])
        scores[str(seed)] = {
            "fold_rmse": fold_rmse,
            "macro_rmse": float(np.mean(fold_rmse)),
        }

    selected = min(COARSE_SEEDS, key=lambda seed: scores[str(seed)]["macro_rmse"])
    train_mask, val_mask = final_train_validation_masks(windows)
    scaler, Xtr, ytr, Xval, yval = prepare(windows, train_mask, val_mask)
    seed_everything(selected)
    model = FACTORIES[args.model]()
    fit_model(
        model,
        Xtr,
        ytr,
        Xval,
        yval,
        scaler,
        selected,
        out / f"{args.model}_seed{selected}.pt",
    )
    test = build_windows(load_anchor_csvs((args.test_2025,)), 1)
    metrics, prediction = evaluate(
        model, scaler.transform_X(test.X), test.y, test.persistence, scaler
    )
    np.save(out / "test_prediction.npy", prediction)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "selection_metric": "2024 rolling-origin validation RMSE",
                "candidates": list(COARSE_SEEDS),
                "selected_seed": selected,
                "selection": scores,
                "test_metrics": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

