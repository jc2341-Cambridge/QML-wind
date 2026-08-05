"""Create residual-independent quantile-stratified hardware indices."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import quantile_stratified_indices  # noqa: E402
from src.data import build_windows, load_anchor_csvs  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-2025", required=True)
    parser.add_argument("--sample-count", type=int, required=True)
    parser.add_argument(
        "--output", default=str(ROOT / "artifacts" / "hardware_indices.json")
    )
    args = parser.parse_args()
    test = build_windows(load_anchor_csvs((args.test_2025,)), 1)
    indices = quantile_stratified_indices(test.y, args.sample_count)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(indices.tolist(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

