"""Classical and matched-CNN model definitions used by the comparisons."""
from __future__ import annotations

import torch
from sklearn.svm import SVR
from torch import nn


class MLP(nn.Module):
    """Flattened-window MLP: 240 -> 64 -> 32 -> 1 (17,537 parameters)."""

    def __init__(self, input_dim: int = 240):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X.flatten(1))


class LSTM(nn.Module):
    """Two-layer LSTM baseline (52,801 parameters for ten input channels)."""

    def __init__(self, n_features: int = 10):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_size=64, num_layers=2, batch_first=True, dropout=0.1
        )
        self.head = nn.Linear(64, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(X)
        return self.head(sequence[:, -1])


class CNNCompressor(nn.Module):
    def __init__(self, n_features: int = 10, latent_dim: int = 16):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(n_features, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 8, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.projection = nn.Linear(8, latent_dim)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = self.temporal(X.transpose(1, 2)).squeeze(-1)
        return torch.tanh(self.projection(h))


class CNNMLP(nn.Module):
    def __init__(self, n_features: int = 10):
        super().__init__()
        self.cnn = CNNCompressor(n_features)
        self.head = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.head(self.cnn(X))


class CNNLSTM(nn.Module):
    """Independently initialised temporal CNN followed by an LSTM head."""

    def __init__(self, n_features: int = 10):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 8, 3, padding=1),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(8, hidden_size=32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = self.cnn(X.transpose(1, 2)).transpose(1, 2)
        sequence, _ = self.lstm(h)
        return self.head(sequence[:, -1])


class CNNPatchTST(nn.Module):
    """CNN front end retaining time, followed by the manuscript PatchTST head."""

    def __init__(self, n_features: int = 10):
        super().__init__()
        try:
            from transformers import PatchTSTConfig, PatchTSTForPrediction
        except ImportError as exc:
            raise ImportError("Install transformers to use CNNPatchTST") from exc
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 8, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 8, 3, padding=1),
            nn.GELU(),
        )
        config = PatchTSTConfig(
            context_length=24,
            prediction_length=1,
            num_input_channels=8,
            patch_length=4,
            patch_stride=4,
            d_model=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            ffn_dim=128,
            attention_dropout=0.1,
            ff_dropout=0.1,
            head_dropout=0.1,
            path_dropout=0.1,
            scaling=None,
            loss="mse",
        )
        self.patchtst = PatchTSTForPrediction(config)
        self.head = nn.Linear(8, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = self.cnn(X.transpose(1, 2)).transpose(1, 2)
        prediction = self.patchtst(past_values=h).prediction_outputs[:, 0]
        return self.head(prediction)


def svr_rbf() -> SVR:
    return SVR(kernel="rbf")


class PatchTST(nn.Module):
    """Univariate PatchTST baseline used on the historical wind-speed channel."""

    def __init__(self):
        super().__init__()
        try:
            from transformers import PatchTSTConfig, PatchTSTForPrediction
        except ImportError as exc:
            raise ImportError("Install transformers to use PatchTST") from exc
        config = PatchTSTConfig(
            context_length=24,
            prediction_length=1,
            num_input_channels=1,
            patch_length=4,
            patch_stride=4,
            d_model=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            ffn_dim=128,
            attention_dropout=0.1,
            ff_dropout=0.1,
            head_dropout=0.1,
            path_dropout=0.1,
            scaling=None,
            loss="mse",
        )
        self.patchtst = PatchTSTForPrediction(config)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        wind_history = X[:, :, -1:]
        return self.patchtst(past_values=wind_history).prediction_outputs[:, 0, :]

