"""Configuration matching the manuscript protocol.

No paths, credentials, data, checkpoints, or result values are stored here.
"""
from __future__ import annotations

from dataclasses import dataclass


FEATURES = ("u10", "v10", "t2m", "d2m", "msl", "sp", "blh", "ssrd", "tp")
TARGET = "ws10"
ANCHOR_LAT = 51.75
ANCHOR_LON = -3.25
LOOKBACK = 24
HORIZONS = (1, 3)
COARSE_SEEDS = (10, 20, 40, 80, 160)
DEPLOYED_SEED = 40


@dataclass(frozen=True)
class ModelConfig:
    n_features: int = 10
    cnn_channels: int = 8
    latent_dim: int = 16
    n_qubits: int = 4
    n_layers: int = 2


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    max_epochs: int = 80
    early_stop_patience: int = 12
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    gradient_clip: float = 1.0
    lr_factor: float = 0.5
    lr_patience: int = 3
    min_lr: float = 1e-5
    lr_threshold: float = 1e-4


@dataclass(frozen=True)
class HardwareConfig:
    shots: int = 1000
    rigetti_poll_timeout_seconds: int = 3600
    ionq_poll_timeout_seconds: int = 7200
    rigetti_arn: str = (
        "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q"
    )
    ionq_arn: str = "arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1"
    rigetti_region: str = "us-west-1"
    ionq_region: str = "us-east-1"
    rigetti_wires: tuple[int, ...] = (100, 99, 90, 81)
    ionq_wires: tuple[int, ...] = (0, 1, 2, 3)
    disable_qubit_rewiring: bool = True


MODEL = ModelConfig()
TRAIN = TrainConfig()
HARDWARE = HardwareConfig()

