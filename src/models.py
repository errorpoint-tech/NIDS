"""Phase 4 classifier architectures (PyTorch + scikit-learn).

- DNN:  input -> 32 -> 16 -> num_classes (ReLU)
- CNN:  two Conv1d(32, k=5), MaxPool1d(3) after first, BatchNorm1d after each, Dense 16
- LSTM: two layers of 64 units, Dense 32 (seq_len=1; NSL-KDD is NOT a true time series)
- SVM:  plain LinearSVC for ALL metrics; separate CalibratedClassifierCV ONLY for Detect probabilities
- DT:   DecisionTreeClassifier(criterion="entropy") — sklearn CART, NOT C4.5
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


class DNNClassifier(nn.Module):
    """Feed-forward DNN with hidden layers [32, 16] and ReLU activations."""

    def __init__(self, input_dim: int, num_classes: int, hidden: list[int] | None = None) -> None:
        super().__init__()
        h_dims = hidden if hidden is not None else [32, 16]
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h in h_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN1DClassifier(nn.Module):
    """1-D CNN: Conv1d(32, k=5) -> BN -> ReLU -> MaxPool1d(3) -> Conv1d(32, k=5) -> BN -> ReLU -> Dense 16."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        conv_channels: int = 32,
        kernel_size: int = 5,
        pool_size: int = 3,
        dense_dim: int = 16,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=kernel_size),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=pool_size),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=kernel_size),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
        )
        # Compute flattened size dynamically so both raw (122-D) and encoded (50-D) work cleanly
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_dim)
            flat_dim = int(self.features(dummy).numel())
        self.head = nn.Sequential(
            nn.Linear(flat_dim, dense_dim),
            nn.ReLU(),
            nn.Linear(dense_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.features(x)
        h = torch.flatten(h, start_dim=1)
        return self.head(h)


class LSTMClassifier(nn.Module):
    """Two-layer LSTM (64 units each) -> Dense 32 -> num_classes.

    NOTE: NSL-KDD rows are independent connection records, NOT a true time series.
    Input is reshaped to (batch, seq_len=1, input_dim). No autoencoder is attached.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dense_dim: int = 32,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, dense_dim),
            nn.ReLU(),
            nn.Linear(dense_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # seq_len = 1
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def build_torch_classifier(
    arch: str,
    input_dim: int,
    num_classes: int,
    cfg_clf: dict[str, Any],
) -> nn.Module:
    """Instantiate a PyTorch classifier by architecture tag ('dnn', 'cnn', 'lstm')."""
    if arch == "dnn":
        return DNNClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden=list(cfg_clf["dnn"]["hidden"]),
        )
    if arch == "cnn":
        c = cfg_clf["cnn"]
        return CNN1DClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            conv_channels=int(c["conv_channels"]),
            kernel_size=int(c["kernel_size"]),
            pool_size=int(c["pool_size"]),
            dense_dim=int(c["dense_dim"]),
        )
    if arch == "lstm":
        l = cfg_clf["lstm"]
        return LSTMClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_size=int(l["hidden_size"]),
            num_layers=int(l["num_layers"]),
            dense_dim=int(l["dense_dim"]),
        )
    raise ValueError(f"Unknown torch classifier architecture: {arch!r}")


def build_linear_svm(cfg_svm: dict[str, Any], seed: int) -> LinearSVC:
    """Plain LinearSVC used for ALL reported SVM metrics."""
    return LinearSVC(
        C=float(cfg_svm["c"]),
        max_iter=int(cfg_svm["max_iter"]),
        random_state=seed,
    )


def build_calibrated_svm(cfg_svm: dict[str, Any], seed: int) -> CalibratedClassifierCV:
    """Calibrated LinearSVC wrapper used ONLY for probabilities on the Detect page."""
    base = LinearSVC(
        C=float(cfg_svm["c"]),
        max_iter=int(cfg_svm["max_iter"]),
        random_state=seed,
    )
    return CalibratedClassifierCV(estimator=base, cv=int(cfg_svm["calibration_cv"]))


def build_decision_tree(cfg_dt: dict[str, Any], seed: int) -> DecisionTreeClassifier:
    """Entropy-based CART Decision Tree (sklearn implements CART, NOT C4.5)."""
    return DecisionTreeClassifier(
        criterion=str(cfg_dt["criterion"]),
        random_state=seed,
    )


def predict_torch_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    """Run batched softmax inference on a PyTorch classifier."""
    model.eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32)).to(device)
            logits = model(xb)
            p = torch.softmax(logits, dim=1).cpu().numpy()
            probs.append(p)
    return np.vstack(probs)
