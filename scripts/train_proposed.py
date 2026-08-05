"""Run the manuscript's validation-only seed screen and freeze seed 40."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import COARSE_SEEDS, DEPLOYED_SEED  # noqa: E402
from src.data import (  # noqa: E402
    Scaler,
    build_windows,
    final_train_validation_masks,
    load_anchor_csvs,
)
from src.models import CNNFCQNN, assert_manuscript_architecture  # noqa: E402
from src.training import evaluate, fit_model, seed_everything  # noqa: E402


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-2022", required=True)
    parser.add_argument("--train-2023", required=True)
    parser.add_argument("--train-2024", required=True)
    parser.add_argument("--test-2025", required=True)
    parser.add_argument("--output", default=str(ROOT / "artifacts"))
    parser.add_argument("--horizon", type=int, default=1, choices=(1, 3))
    parser.add_argument("--expected-seed", type=int, default=DEPLOYED_SEED)
    return parser.parse_args()


def scaled_split(windows, train_mask, val_mask):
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
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    selection = build_windows(
        load_anchor_csvs((args.train_2022, args.train_2023, args.train_2024)),
        args.horizon,
    )

    train_mask, val_mask = final_train_validation_masks(selection)
    scaler, Xtr, ytr, Xval, yval = scaled_split(
        selection, train_mask, val_mask
    )
    scores = {}
    for seed in COARSE_SEEDS:
        seed_everything(seed)
        model = CNNFCQNN()
        assert_manuscript_architecture(model)
        run = fit_model(
            model,
            Xtr,
            ytr,
            Xval,
            yval,
            scaler,
            seed,
            output / "selection" / f"seed{seed}.pt",
        )
        scores[str(seed)] = {
            "validation_rmse": run["best_val_rmse"],
            "best_epoch": run["best_epoch"],
        }

    selected = min(
        COARSE_SEEDS, key=lambda value: scores[str(value)]["validation_rmse"]
    )
    (output / "seed_selection.json").write_text(
        json.dumps(
            {
                "criterion": "purged 2024 seasonal blocked-holdout RMSE",
                "test_used_for_selection": False,
                "candidates": list(COARSE_SEEDS),
                "selected": selected,
                "scores": scores,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if selected != args.expected_seed:
        raise RuntimeError(
            f"Validation selected seed {selected}, not expected seed {args.expected_seed}; "
            "the 2025 test set has not been loaded or evaluated."
        )

    selected_blob = torch.load(
        output / "selection" / f"seed{selected}.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = CNNFCQNN()
    assert_manuscript_architecture(model)
    model.load_state_dict(selected_blob["state_dict"])
    model.eval()
    checkpoint = output / f"cnn_fcqnn_h{args.horizon}_seed{selected}.pt"
    torch.save(selected_blob, checkpoint)

    test = build_windows(load_anchor_csvs((args.test_2025,)), args.horizon)
    metrics, prediction = evaluate(
        model, scaler.transform_X(test.X), test.y, test.persistence, scaler
    )
    np.save(output / f"test_prediction_h{args.horizon}.npy", prediction)
    (output / f"test_metrics_h{args.horizon}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

