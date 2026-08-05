"""Calibrate the four-wire Rigetti tensor-product readout model."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import HARDWARE  # noqa: E402
from src.rem import assignment_matrix, calibrate_inverse  # noqa: E402


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        help="Defaults to artifacts/rigetti_calibration_<shots>shots.json",
    )
    parser.add_argument("--shots", type=int, choices=(100, 1000), default=1000)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--confirm-tasks",
        type=int,
        default=0,
        help="Must equal the number of paid calibration tasks",
    )
    return parser.parse_args()


def build_circuit(wire: int, prepared: int):
    """Use the same native Braket calibration circuit as the executed protocol."""
    from braket.circuits import Circuit

    circuit = Circuit()
    circuit = circuit.x(wire) if prepared else circuit.i(wire)
    return circuit.probability([wire])


def probability_counts(result, shots: int) -> dict[str, int]:
    probabilities = np.asarray(result.values[0], dtype=float)
    counts = np.rint(probabilities * shots).astype(int)
    counts[np.argmax(counts)] += shots - int(counts.sum())
    return {"0": int(counts[0]), "1": int(counts[1])}


def main():
    args = arguments()
    task_count = 2 * len(HARDWARE.rigetti_wires)
    print(
        json.dumps(
            {
                "backend": "Rigetti Cepheus-1-108Q",
                "wires": list(HARDWARE.rigetti_wires),
                "shots_per_task": args.shots,
                "protocol": (
                    "manuscript-1000-shot"
                    if args.shots == 1000
                    else "pilot-100-shot"
                ),
                "tasks": task_count,
                "mode": "execute" if args.execute else "dry-run",
            },
            indent=2,
        )
    )
    if not args.execute:
        return
    if args.confirm_tasks != task_count:
        raise RuntimeError(f"Pass --confirm-tasks {task_count} to submit calibration")

    from braket.aws import AwsDevice

    bucket = os.environ.get("BRAKET_S3_BUCKET")
    prefix = os.environ.get("BRAKET_S3_PREFIX", "cnn-fcqnn-paper") + "-rem-cal"
    if not bucket:
        raise RuntimeError("Set BRAKET_S3_BUCKET before calibration")
    device = AwsDevice(HARDWARE.rigetti_arn)
    if device.status != "ONLINE":
        raise RuntimeError(f"Rigetti device is {device.status}, not ONLINE")

    tasks = {}
    for wire in HARDWARE.rigetti_wires:
        for prepared in (0, 1):
            task = device.run(
                build_circuit(wire, prepared),
                shots=args.shots,
                s3_destination_folder=(bucket, prefix),
                disable_qubit_rewiring=HARDWARE.disable_qubit_rewiring,
            )
            tasks[(wire, prepared)] = task
            print(f"submitted wire={wire} prepared={prepared}: {task.id}", flush=True)

    per_wire, raw = [], []
    for wire in HARDWARE.rigetti_wires:
        wire_counts = []
        for prepared in (0, 1):
            wire_counts.append(
                probability_counts(tasks[(wire, prepared)].result(), args.shots)
            )
        block = assignment_matrix(*wire_counts)
        per_wire.append(block)
        raw.append({"wire": wire, "prepared_0": wire_counts[0], "prepared_1": wire_counts[1]})

    confusion, inverse, condition = calibrate_inverse(per_wire)
    payload = {
        "device_arn": HARDWARE.rigetti_arn,
        "region": HARDWARE.rigetti_region,
        "protocol": (
            "manuscript-1000-shot" if args.shots == 1000 else "pilot-100-shot"
        ),
        "shots": args.shots,
        "wires": list(HARDWARE.rigetti_wires),
        "disable_qubit_rewiring": HARDWARE.disable_qubit_rewiring,
        "per_wire_assignment": [matrix.tolist() for matrix in per_wire],
        "confusion": confusion.tolist(),
        "pseudoinverse": inverse.tolist(),
        "C_inv": inverse.tolist(),
        "condition_number_2": condition,
        "regularisation": "none",
        "simplex_projection": "clip negatives to zero, then renormalise",
        "raw_counts": raw,
    }
    path = (
        Path(args.output)
        if args.output
        else ROOT / "artifacts" / f"rigetti_calibration_{args.shots}shots.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

