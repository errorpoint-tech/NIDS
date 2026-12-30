"""End-to-end inference tests for all 4 hand-written examples + calibrated SVM note."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.inference import (
    ALERT_LEVELS,
    PRESET_EXAMPLES,
    build_presets_dataframe,
    predict_records,
)


def test_four_preset_examples_end_to_end_multiclass_and_binary() -> None:
    cfg = load_config()
    df = build_presets_dataframe()
    assert len(df) == 4
    assert [e["intended_class"] for e in PRESET_EXAMPLES] == ["Normal", "DoS", "Probe", "R2L"]

    for task, model_name in [
        ("multiclass", "G-CNN-AE (tuned)"),
        ("multiclass", "DNN"),
        ("binary", "G-LSTM (tuned)"),
        ("binary", "CNN-AE (SMOTE)"),
    ]:
        preds, meta = predict_records(df, task=task, model_name=model_name, cfg=cfg, mode="full")
        assert len(preds) == 4
        assert set(preds["predicted_class"]).issubset(set(meta["class_names"]))
        assert set(preds["alert_level"]).issubset(set(ALERT_LEVELS.values()))
        pcols = [f"prob_{c}" for c in meta["class_names"]]
        prob_sums = preds[pcols].sum(axis=1).to_numpy()
        np.testing.assert_allclose(prob_sums, np.ones(4), atol=1e-2)
        assert np.all(np.isfinite(preds[pcols].to_numpy()))


def test_svm_detect_uses_calibrated_wrapper_and_labels_it() -> None:
    cfg = load_config()
    df = build_presets_dataframe()
    preds, meta = predict_records(df, task="multiclass", model_name="SVM", cfg=cfg, mode="full")
    assert len(preds) == 4
    assert "CalibratedClassifierCV" in meta["probability_source"]
    pcols = [f"prob_{c}" for c in meta["class_names"]]
    np.testing.assert_allclose(preds[pcols].sum(axis=1).to_numpy(), np.ones(4), atol=1e-2)
