"""Generate full-year, monthly, seasonal, high-wind, and ramp metrics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import temporal_breakdown  # noqa: E402
from src.data import build_windows, load_anchor_csvs  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-2025", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--horizon", type=int, default=1, choices=(1, 3))
    parser.add_argument(
        "--output", default=str(ROOT / "artifacts" / "temporal_metrics.json")
    )
    args = parser.parse_args()
    frame = load_anchor_csvs((args.test_2025,))
    test = build_windows(frame, args.horizon)
    prediction = np.load(args.prediction)
    target_times = frame.index[23 + args.horizon :].to_numpy()
    metrics = temporal_breakdown(
        target_times, test.y, prediction, test.persistence
    )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

