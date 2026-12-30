"""Tests for Phase 4 classifiers, shapes, and reloaded-model prediction equivalence."""

from __future__ import annotations

import joblib
import numpy as np
import torch

from src.autoencoder import FeatureAutoencoder
from src.config import load_config
from src.models import (
    build_decision_tree,
    build_linear_svm,
    build_torch_classifier,
    predict_torch_proba,
)


def test_torch_classifier_output_shapes() -> None:
    cfg = load_config()
    for input_dim in (50, 122):
        x = torch.randn(8, input_dim)
        for arch in ("dnn", "cnn", "lstm"):
            model = build_torch_classifier(arch, input_dim=input_dim, num_classes=5, cfg_clf=cfg["classifiers"])
            out = model(x)
            assert out.shape == (8, 5), f"{arch} shape mismatch for input_dim={input_dim}"


def test_reloaded_torch_ae_and_classifier_identical_predictions(tmp_path) -> None:
    cfg = load_config()
    rng = np.random.default_rng(11)
    X = rng.uniform(0.0, 1.0, size=(16, 122)).astype(np.float32)

    ae = FeatureAutoencoder(input_dim=122, hidden=[80, 50, 80])
    ae.freeze_encoder()
    ae_path = tmp_path / "ae.pt"
    torch.save(ae.state_dict(), ae_path)

    ae_reloaded = FeatureAutoencoder(input_dim=122, hidden=[80, 50, 80])
    ae_reloaded.load_state_dict(torch.load(ae_path, map_location="cpu", weights_only=True))
    ae_reloaded.freeze_encoder()
    ae_reloaded.eval()

    with torch.no_grad():
        Z_mem = ae.encode(torch.from_numpy(X)).numpy()
        Z_rel = ae_reloaded.encode(torch.from_numpy(X)).numpy()
    np.testing.assert_array_equal(Z_mem, Z_rel)

    for arch in ("dnn", "cnn", "lstm"):
        clf = build_torch_classifier(arch, input_dim=50, num_classes=5, cfg_clf=cfg["classifiers"])
        clf.eval()
        p_mem = predict_torch_proba(clf, Z_mem, torch.device("cpu"))
        clf_path = tmp_path / f"{arch}.pt"
        torch.save(clf.state_dict(), clf_path)

        clf_rel = build_torch_classifier(arch, input_dim=50, num_classes=5, cfg_clf=cfg["classifiers"])
        clf_rel.load_state_dict(torch.load(clf_path, map_location="cpu", weights_only=True))
        clf_rel.eval()
        p_rel = predict_torch_proba(clf_rel, Z_rel, torch.device("cpu"))
        np.testing.assert_array_equal(p_mem, p_rel)
        np.testing.assert_array_equal(p_mem.argmax(axis=1), p_rel.argmax(axis=1))


def test_reloaded_svm_and_dt_identical_predictions(tmp_path) -> None:
    cfg = load_config()
    rng = np.random.default_rng(7)
    X = rng.normal(size=(80, 12)).astype(np.float32)
    y = rng.integers(0, 3, size=80)

    svm = build_linear_svm(cfg["classifiers"]["svm"], seed=42).fit(X, y)
    svm_path = tmp_path / "svm.joblib"
    joblib.dump(svm, svm_path)
    svm_rel = joblib.load(svm_path)
    np.testing.assert_array_equal(svm.predict(X), svm_rel.predict(X))

    dt = build_decision_tree(cfg["classifiers"]["dt"], seed=42).fit(X, y)
    dt_path = tmp_path / "dt.joblib"
    joblib.dump(dt, dt_path)
    dt_rel = joblib.load(dt_path)
    np.testing.assert_array_equal(dt.predict(X), dt_rel.predict(X))
    np.testing.assert_array_equal(dt.predict_proba(X), dt_rel.predict_proba(X))
