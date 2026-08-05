"""The 681-parameter CNN--FC-QNN used in the manuscript."""
from __future__ import annotations

import pennylane as qml
import torch
from torch import nn

from .config import MODEL, ModelConfig


def _analytic_device(n_qubits: int):
    try:
        import pennylane_lightning  # noqa: F401

        return qml.device("lightning.qubit", wires=n_qubits), "adjoint", torch.float64
    except (ImportError, qml.DeviceError):
        return qml.device("default.qubit", wires=n_qubits), "backprop", torch.float32


def _circuit(n_qubits: int, n_layers: int, entangle: bool = True):
    def circuit(inputs, weights):
        for wire in range(n_qubits):
            qml.RY(inputs[..., wire], wires=wire)
        for layer in range(n_layers):
            for wire in range(n_qubits):
                qml.RY(weights[layer, wire, 0], wires=wire)
                qml.RZ(weights[layer, wire, 1], wires=wire)
            if entangle:
                for wire in range(n_qubits - 1):
                    qml.CNOT(wires=(wire, wire + 1))
        return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

    return circuit


class FCQNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_qubits: int,
        n_layers: int,
        entangle: bool = True,
        hardware_only: bool = False,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        if hardware_only:
            self.device, self.diff_method, self.dtype = None, None, torch.float64
        else:
            self.device, self.diff_method, self.dtype = _analytic_device(n_qubits)
        self.encoder = nn.Linear(in_dim, n_qubits, dtype=self.dtype)
        self.q_weights = nn.Parameter(
            torch.randn(n_layers, n_qubits, 2, dtype=self.dtype)
        )
        self.head = nn.Linear(n_qubits, 1, dtype=self.dtype)
        self.qnode = (
            None
            if hardware_only
            else qml.QNode(
                _circuit(n_qubits, n_layers, entangle),
                self.device,
                interface="torch",
                diff_method=self.diff_method,
            )
        )

    def angles(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.encoder(latent.to(self.dtype)))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self.qnode is None:
            raise RuntimeError("hardware-only model cannot run analytic forward")
        measured = self.qnode(self.angles(latent), self.q_weights)
        expectations = torch.stack(measured, dim=-1).to(self.dtype)
        return self.head(expectations)

    def readout(self, expectations: torch.Tensor) -> torch.Tensor:
        return self.head(expectations.to(self.dtype))


class CNNFCQNN(nn.Module):
    def __init__(
        self,
        config: ModelConfig = MODEL,
        entangle: bool = True,
        hardware_only: bool = False,
    ):
        super().__init__()
        self.config = config
        self.qnn = FCQNN(
            config.latent_dim,
            config.n_qubits,
            config.n_layers,
            entangle=entangle,
            hardware_only=hardware_only,
        )
        dtype = self.qnn.dtype
        self.compressor = nn.Sequential(
            nn.Conv1d(
                config.n_features,
                config.cnn_channels,
                kernel_size=3,
                padding=1,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.Conv1d(
                config.cnn_channels,
                config.cnn_channels,
                kernel_size=3,
                padding=1,
                dtype=dtype,
            ),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.projection = nn.Linear(
            config.cnn_channels, config.latent_dim, dtype=dtype
        )

    def latent(self, X: torch.Tensor) -> torch.Tensor:
        h = self.compressor(X.to(self.qnn.dtype).transpose(1, 2)).squeeze(-1)
        return torch.tanh(self.projection(h))

    def hardware_angles(self, X: torch.Tensor) -> torch.Tensor:
        return self.qnn.angles(self.latent(X))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.qnn(self.latent(X))

    def hardware_readout(self, expectations: torch.Tensor) -> torch.Tensor:
        return self.qnn.readout(expectations)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_manuscript_architecture(model: CNNFCQNN) -> None:
    count = count_parameters(model)
    if count != 681:
        raise RuntimeError(f"Expected 681 trainable parameters, found {count}")

