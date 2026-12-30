"""Tests for Phase 2 BEGAN math, snapping, min update steps, and Phase 3 frozen AE."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.autoencoder import FeatureAutoencoder
from src.began import (
    _train_single_began,
    convergence_measure,
    snap_synthetic,
    update_k,
)
from src.data import BINARY_COLUMNS, FEATURE_COLUMNS, NUMERIC_COLUMNS
from src.preprocess import NSLKDDPreprocessor


def _fitted_prep() -> NSLKDDPreprocessor:
    rng = np.random.default_rng(7)
    data: dict[str, object] = {}
    for col in NUMERIC_COLUMNS:
        data[col] = rng.uniform(0.0, 10.0, size=20)
    for col in BINARY_COLUMNS:
        data[col] = rng.integers(0, 2, size=20)
    data["protocol_type"] = ["tcp", "udp", "icmp"] * 6 + ["tcp", "udp"]
    data["service"] = (["http", "dns", "private", "ftp"] * 5)[:20]
    data["flag"] = (["SF", "S0", "REJ", "RSTO"] * 5)[:20]
    df = pd.DataFrame(data)[FEATURE_COLUMNS]
    return NSLKDDPreprocessor().fit(df)


def test_k_always_stays_in_unit_interval() -> None:
    k = 0.0
    # Extreme negative balance must clip to 0
    k = update_k(k, l_real=0.0, l_fake=100.0, gamma=0.5, lambda_k=0.5)
    assert k == 0.0
    # Extreme positive balance must clip to 1
    k = update_k(k, l_real=100.0, l_fake=0.0, gamma=0.5, lambda_k=0.5)
    assert k == 1.0
    # Normal update stays inside [0, 1]
    k2 = update_k(0.3, l_real=0.2, l_fake=0.05, gamma=0.5, lambda_k=0.001)
    assert 0.0 <= k2 <= 1.0


def test_convergence_measure_formula() -> None:
    m = convergence_measure(l_real=0.10, l_fake=0.02, gamma=0.5)
    expected = 0.10 + abs(0.5 * 0.10 - 0.02)
    assert np.isclose(m, expected)


def test_snap_synthetic_produces_valid_onehot_binary_numeric() -> None:
    prep = _fitted_prep()
    rng = np.random.default_rng(123)
    raw = rng.uniform(-0.2, 1.3, size=(50, prep.n_features_out_))
    snapped = snap_synthetic(raw, prep)

    n_s, n_e = prep.numeric_slice_
    assert snapped[:, n_s:n_e].min() >= 0.0
    assert snapped[:, n_s:n_e].max() <= 1.0

    b_s, b_e = prep.binary_slice_
    assert set(np.unique(snapped[:, b_s:b_e])).issubset({0.0, 1.0})

    for col, (g_s, g_e) in prep.onehot_groups_.items():
        grp = snapped[:, g_s:g_e]
        assert set(np.unique(grp)).issubset({0.0, 1.0}), f"{col} not binary"
        np.testing.assert_array_equal(grp.sum(axis=1), np.ones(50, dtype=np.float32))


def test_began_enforces_min_update_steps_for_tiny_class() -> None:
    rng = np.random.default_rng(0)
    X_tiny = rng.uniform(0.0, 1.0, size=(12, 20)).astype(np.float32)
    cfg_began = {
        "latent_dim": 10,
        "d_hidden": [16, 10, 16],
        "g_hidden": [16],
        "loss_type": "l1",
        "gamma": 0.5,
        "lambda_k": 0.001,
        "lr": 1e-3,
        "batch_size": 64,
        "min_batch_size": 8,
        "convergence_threshold": 10.0,  # trivially satisfied on epoch 1
        "k_init": 0.0,
    }
    _, meta = _train_single_began(
        X_class=X_tiny,
        cfg_began=cfg_began,
        device=torch.device("cpu"),
        seed=42,
        max_epochs=10,
        min_steps_per_epoch=5,
        min_total_steps=20,
    )
    assert meta["total_steps"] >= 20
    assert 0.0 <= meta["final_k"] <= 1.0


def test_autoencoder_freeze_encoder() -> None:
    ae = FeatureAutoencoder(input_dim=32, hidden=[80, 50, 80])
    ae.freeze_encoder()
    assert ae.encoder_frozen is True
    assert all(not p.requires_grad for p in ae.encoder.parameters())
    assert all(p.requires_grad for p in ae.decoder.parameters())
