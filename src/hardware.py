"""Finite-shot IonQ/Rigetti execution for a frozen CNN--FC-QNN checkpoint."""
from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable

import numpy as np
import pennylane as qml

from .config import HARDWARE, HardwareConfig


def _destination() -> tuple[str, str]:
    bucket = os.environ.get("BRAKET_S3_BUCKET")
    prefix = os.environ.get("BRAKET_S3_PREFIX", "cnn-fcqnn-paper")
    if not bucket:
        raise RuntimeError("Set BRAKET_S3_BUCKET before creating a hardware device")
    return bucket, prefix


def make_device(backend: str, config: HardwareConfig = HARDWARE):
    if backend == "rigetti":
        return qml.device(
            "braket.aws.qubit",
            wires=list(config.rigetti_wires),
            device_arn=config.rigetti_arn,
            aws_region=config.rigetti_region,
            s3_destination_folder=_destination(),
            shots=config.shots,
            poll_timeout_seconds=config.rigetti_poll_timeout_seconds,
            disable_qubit_rewiring=config.disable_qubit_rewiring,
        )
    if backend == "ionq":
        return qml.device(
            "braket.aws.qubit",
            wires=list(config.ionq_wires),
            device_arn=config.ionq_arn,
            aws_region=config.ionq_region,
            s3_destination_folder=_destination(),
            shots=config.shots,
            poll_timeout_seconds=config.ionq_poll_timeout_seconds,
        )
    raise ValueError("backend must be 'rigetti' or 'ionq'")


def sample_qnode(device, wires: tuple[int, ...], n_layers: int):
    @qml.qnode(device)
    def circuit(angles, weights):
        for i, wire in enumerate(wires):
            qml.RY(angles[i], wires=wire)
        for layer in range(n_layers):
            for i, wire in enumerate(wires):
                qml.RY(weights[layer, i, 0], wires=wire)
                qml.RZ(weights[layer, i, 1], wires=wire)
            for left, right in zip(wires[:-1], wires[1:]):
                qml.CNOT(wires=(left, right))
        return qml.sample(wires=wires)

    return circuit


def samples_to_counts(samples: np.ndarray) -> dict[str, int]:
    return dict(
        Counter("".join(str(int(bit)) for bit in row) for row in np.asarray(samples))
    )


def execute_counts(
    backend: str,
    angles: Iterable[np.ndarray],
    weights: np.ndarray,
    config: HardwareConfig = HARDWARE,
) -> list[dict[str, int]]:
    """Execute only when explicitly called by the CLI's ``--execute`` path."""
    execute = make_count_executor(backend, weights, config)
    return [execute(a) for a in angles]


def make_count_executor(
    backend: str,
    weights: np.ndarray,
    config: HardwareConfig = HARDWARE,
):
    """Create one persistent QPU device/QNode for resumable sequential tasks."""
    wires = config.rigetti_wires if backend == "rigetti" else config.ionq_wires
    device = make_device(backend, config)
    circuit = sample_qnode(device, wires, weights.shape[0])

    def execute_one(angle: np.ndarray) -> dict[str, int]:
        return samples_to_counts(circuit(angle, weights))

    return execute_one


def check_device(backend: str, config: HardwareConfig = HARDWARE) -> dict[str, str]:
    """Check AWS credentials, region access, device identity, and availability."""
    from braket.aws import AwsDevice

    arn = config.rigetti_arn if backend == "rigetti" else config.ionq_arn
    device = AwsDevice(arn)
    return {"name": device.name, "arn": device.arn, "status": device.status}

