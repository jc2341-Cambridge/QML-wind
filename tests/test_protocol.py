from __future__ import annotations

import numpy as np
import pennylane as qml

from src.analysis import quantile_stratified_indices
from src.config import COARSE_SEEDS, DEPLOYED_SEED, HARDWARE
from src.hardware import sample_qnode, samples_to_counts
from src.models import CNNFCQNN, count_parameters
from src.rem import calibrate_inverse, mitigate_probabilities, z_expectations


def test_manuscript_model_has_681_parameters():
    assert count_parameters(CNNFCQNN()) == 681


def test_seed_protocol():
    assert COARSE_SEEDS == (10, 20, 40, 80, 160)
    assert DEPLOYED_SEED == 40


def test_hardware_protocol():
    assert HARDWARE.shots == 1000
    assert HARDWARE.rigetti_wires == (100, 99, 90, 81)
    assert HARDWARE.disable_qubit_rewiring is True


def test_rem_identity():
    confusion, inverse, condition = calibrate_inverse([np.eye(2)] * 4)
    measured = np.zeros(16)
    measured[0] = 1.0
    corrected = mitigate_probabilities(measured, inverse)
    assert np.allclose(confusion, np.eye(16))
    assert condition == 1.0
    assert np.allclose(corrected, measured)
    assert np.allclose(z_expectations(corrected, 4), np.ones(4))


def test_quantile_selection_is_fixed_and_unique():
    target = np.linspace(0.0, 10.0, 100)
    first = quantile_stratified_indices(target, 20)
    second = quantile_stratified_indices(target, 20)
    assert np.array_equal(first, second)
    assert len(first) == len(np.unique(first)) == 20


def test_hardware_sample_circuit_on_local_device():
    weights = np.zeros((2, 4, 2))
    angles = np.zeros(4)
    for wires in (HARDWARE.rigetti_wires, HARDWARE.ionq_wires):
        device = qml.device("default.qubit", wires=list(wires), shots=100)
        circuit = sample_qnode(device, wires, n_layers=2)
        counts = samples_to_counts(circuit(angles, weights))
        assert sum(counts.values()) == 100
        assert set(counts).issubset({format(i, "04b") for i in range(16)})

