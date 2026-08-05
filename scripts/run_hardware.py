"""Execute the frozen seed-40 quantum block on IonQ or Rigetti.

The default is a dry run. Real QPU submission requires both ``--execute`` and an
explicit ``--max-tasks`` guard at least as large as the requested task count.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DEPLOYED_SEED, HARDWARE  # noqa: E402
from src.data import Scaler, build_windows, load_anchor_csvs  # noqa: E402
from src.hardware import check_device, make_count_executor  # noqa: E402
from src.models import CNNFCQNN, assert_manuscript_architecture  # noqa: E402
from src.rem import (  # noqa: E402
    counts_to_probabilities,
    raw_and_mitigated_expectations,
    z_expectations,
)
from src.training import regression_metrics  # noqa: E402


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=("ionq", "rigetti"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--test-2025")
    parser.add_argument("--indices", help="Optional JSON list of matched test indices")
    parser.add_argument("--confusion-inverse", help="Rigetti C+ stored as JSON")
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "hardware"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--shots",
        type=int,
        choices=(100, 1000),
        default=HARDWARE.shots,
        help="Use 100 for a pilot or 1000 for the manuscript protocol",
    )
    parser.add_argument(
        "--check-device",
        action="store_true",
        help="Check AWS access and QPU status without submitting a task",
    )
    parser.add_argument("--max-tasks", type=int, default=0)
    return parser.parse_args()


def main():
    args = arguments()
    if args.check_device:
        print(json.dumps(check_device(args.backend), indent=2))
        return
    if not args.checkpoint or not args.test_2025:
        raise RuntimeError("--checkpoint and --test-2025 are required")
    hardware = replace(HARDWARE, shots=args.shots)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if int(checkpoint["seed"]) != DEPLOYED_SEED:
        raise RuntimeError(
            f"Hardware protocol requires seed {DEPLOYED_SEED}; "
            f"checkpoint records seed {checkpoint['seed']}"
        )
    model = CNNFCQNN(hardware_only=True)
    assert_manuscript_architecture(model)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    scale = checkpoint["scaler"]
    scaler = Scaler(
        np.asarray(scale["x_mean"]),
        np.asarray(scale["x_scale"]),
        float(scale["y_mean"]),
        float(scale["y_scale"]),
    )
    test = build_windows(load_anchor_csvs((args.test_2025,)), horizon=1)
    indices = (
        np.asarray(json.loads(Path(args.indices).read_text()), dtype=int)
        if args.indices
        else np.arange(len(test.y))
    )
    if (
        indices.ndim != 1
        or len(indices) == 0
        or len(np.unique(indices)) != len(indices)
        or indices.min() < 0
        or indices.max() >= len(test.y)
    ):
        raise RuntimeError("Hardware indices must be non-empty, unique, and in range")
    X = scaler.transform_X(test.X[indices])
    with torch.no_grad():
        angles = model.hardware_angles(
            torch.as_tensor(X, dtype=next(model.parameters()).dtype)
        ).cpu().numpy()
    weights = model.qnn.q_weights.detach().cpu().numpy()
    if not np.isfinite(angles).all() or not np.isfinite(weights).all():
        raise RuntimeError("Checkpoint produced non-finite hardware parameters")

    inverse = None
    calibration = None
    if args.backend == "rigetti":
        if not args.confusion_inverse:
            raise RuntimeError("Rigetti protocol requires --confusion-inverse")
        calibration = json.loads(
            Path(args.confusion_inverse).read_text(encoding="utf-8")
        )
        if int(calibration.get("shots", -1)) != hardware.shots:
            raise RuntimeError(
                "Rigetti calibration shots must match forecast shots exactly"
            )
        if tuple(calibration.get("wires", ())) != hardware.rigetti_wires:
            raise RuntimeError(
                "Rigetti calibration wire order must match the forecast wire order"
            )
        if calibration.get("disable_qubit_rewiring") is not True:
            raise RuntimeError("Rigetti calibration must disable qubit rewiring")
        inverse = np.asarray(
            calibration.get(
                "pseudoinverse", calibration.get("C_inv", calibration)
            ),
            dtype=float,
        )
        if inverse.shape != (16, 16) or not np.isfinite(inverse).all():
            raise RuntimeError("Rigetti calibration inverse must be finite and 16x16")
    elif args.confusion_inverse:
        raise RuntimeError("IonQ protocol is raw-only; do not pass Rigetti calibration")

    summary = {
        "backend": args.backend,
        "device_arn": (
            hardware.rigetti_arn if args.backend == "rigetti" else hardware.ionq_arn
        ),
        "region": (
            hardware.rigetti_region
            if args.backend == "rigetti"
            else hardware.ionq_region
        ),
        "wires": list(
            hardware.rigetti_wires
            if args.backend == "rigetti"
            else hardware.ionq_wires
        ),
        "disable_qubit_rewiring": (
            hardware.disable_qubit_rewiring if args.backend == "rigetti" else False
        ),
        "readout_mitigation": (
            "tensor-product pseudoinverse plus simplex projection"
            if args.backend == "rigetti"
            else "none"
        ),
        "circuit": "4-qubit, 2-layer RY-RZ with nearest-neighbour CNOT chain",
        "checkpoint_seed": int(checkpoint["seed"]),
        "tasks": int(len(indices)),
        "shots": hardware.shots,
        "protocol": (
            "manuscript-1000-shot" if hardware.shots == 1000 else "pilot-100-shot"
        ),
        "mode": "execute" if args.execute else "dry-run",
        "calibration_condition_number_2": (
            calibration.get("condition_number_2") if calibration else None
        ),
    }
    print(json.dumps(summary, indent=2))
    if not args.execute:
        return
    if args.max_tasks < len(indices):
        raise RuntimeError(
            f"Refusing {len(indices)} paid tasks: pass --max-tasks with an explicit "
            "limit at least this large"
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.backend}_{hardware.shots}shots"
    partial_path = output / f"{stem}_partial_counts.json"
    counts = [None] * len(indices)
    if partial_path.exists():
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        compatible = (
            partial.get("backend") == args.backend
            and partial.get("checkpoint_seed") == int(checkpoint["seed"])
            and partial.get("shots") == hardware.shots
            and partial.get("indices") == indices.tolist()
        )
        if compatible:
            counts = partial["counts"]
    execute_one = make_count_executor(args.backend, weights, hardware)
    for position, angle in enumerate(angles):
        if counts[position] is not None:
            continue
        counts[position] = execute_one(angle)
        partial_path.write_text(
            json.dumps(
                {
                    "backend": args.backend,
                    "checkpoint_seed": int(checkpoint["seed"]),
                    "shots": hardware.shots,
                    "indices": indices.tolist(),
                    "counts": counts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"completed {position + 1}/{len(indices)}", flush=True)
    raw_expectations, rem_expectations = [], []
    for item in counts:
        if inverse is None:
            probabilities = counts_to_probabilities(item, model.qnn.n_qubits)
            raw_expectations.append(z_expectations(probabilities, model.qnn.n_qubits))
        else:
            raw, mitigated = raw_and_mitigated_expectations(
                item, inverse, model.qnn.n_qubits
            )
            raw_expectations.append(raw)
            rem_expectations.append(mitigated)

    def readout(expectations):
        with torch.no_grad():
            standardised = model.hardware_readout(
                torch.as_tensor(
                    np.asarray(expectations), dtype=next(model.parameters()).dtype
                )
            ).squeeze(-1).cpu().numpy()
        return np.maximum(scaler.inverse_y(standardised), 0.0)

    raw_prediction = readout(raw_expectations)
    payload = {
        **summary,
        "indices": indices.tolist(),
        "counts": counts,
        "raw_metrics": regression_metrics(test.y[indices], raw_prediction),
    }
    np.save(output / f"{stem}_raw_prediction.npy", raw_prediction)
    if rem_expectations:
        rem_prediction = readout(rem_expectations)
        np.save(output / f"rigetti_{hardware.shots}shots_rem_prediction.npy", rem_prediction)
        payload["rem_metrics"] = regression_metrics(test.y[indices], rem_prediction)
    (output / f"{stem}_metadata.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    partial_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

