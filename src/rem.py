"""Tensor-product readout-error mitigation used for Rigetti."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def counts_to_probabilities(counts: Mapping[str, int], n_qubits: int) -> np.ndarray:
    probabilities = np.zeros(2**n_qubits, dtype=float)
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("Measurement counts are empty")
    for bitstring, count in counts.items():
        probabilities[int(bitstring, 2)] = count / total
    return probabilities


def assignment_matrix(counts_zero: Mapping[str, int], counts_one: Mapping[str, int]) -> np.ndarray:
    """Columns are prepared states; rows are measured states."""
    n0, n1 = sum(counts_zero.values()), sum(counts_one.values())
    return np.array(
        [
            [counts_zero.get("0", 0) / n0, counts_one.get("0", 0) / n1],
            [counts_zero.get("1", 0) / n0, counts_one.get("1", 0) / n1],
        ],
        dtype=float,
    )


def tensor_confusion(per_wire: Sequence[np.ndarray]) -> np.ndarray:
    if not per_wire:
        raise ValueError("At least one assignment matrix is required")
    matrix = np.asarray(per_wire[0], dtype=float)
    for block in per_wire[1:]:
        matrix = np.kron(matrix, np.asarray(block, dtype=float))
    return matrix


def calibrate_inverse(per_wire: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    confusion = tensor_confusion(per_wire)
    inverse = np.linalg.pinv(confusion)
    return confusion, inverse, float(np.linalg.cond(confusion))


def simplex_projection(values: np.ndarray) -> np.ndarray:
    """Manuscript protocol: clip negative entries and renormalise."""
    projected = np.clip(np.asarray(values, dtype=float), 0.0, None)
    total = projected.sum()
    if total <= 0:
        raise ValueError("Pseudoinverse output cannot be normalised")
    return projected / total


def mitigate_probabilities(measured: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    return simplex_projection(np.asarray(inverse) @ np.asarray(measured))


def z_expectations(probabilities: np.ndarray, n_qubits: int) -> np.ndarray:
    indices = np.arange(2**n_qubits)
    output = np.empty(n_qubits, dtype=float)
    for wire in range(n_qubits):
        bit = (indices >> (n_qubits - 1 - wire)) & 1
        output[wire] = np.dot(1.0 - 2.0 * bit, probabilities)
    return output


def raw_and_mitigated_expectations(
    counts: Mapping[str, int], inverse: np.ndarray, n_qubits: int
) -> tuple[np.ndarray, np.ndarray]:
    measured = counts_to_probabilities(counts, n_qubits)
    corrected = mitigate_probabilities(measured, inverse)
    return z_expectations(measured, n_qubits), z_expectations(corrected, n_qubits)

