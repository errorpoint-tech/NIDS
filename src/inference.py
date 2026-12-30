"""Offline inference helpers for the Detect page and end-to-end tests.

Uses ONLY saved preprocessor, saved frozen encoders, and saved best-val classifiers.
For SVM, probability estimates come strictly from the CalibratedClassifierCV wrapper
and are explicitly labelled as calibrated (metrics always come from plain LinearSVC).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from src.autoencoder import load_frozen_encoder
from src.config import get_device, load_config, resolve_path
from src.data import FEATURE_COLUMNS, NOMINAL_COLUMNS
from src.models import build_torch_classifier, predict_torch_proba
from src.preprocess import NSLKDDPreprocessor

# Four hand-written illustrative examples from the specification (unlisted fields = 0).
PRESET_EXAMPLES: list[dict[str, Any]] = [
    {
        "name": "Web browsing",
        "intended_class": "Normal",
        "intended_binary": "Normal",
        "fields": {
            "protocol_type": "tcp",
            "service": "http",
            "flag": "SF",
            "src_bytes": 230,
            "dst_bytes": 4500,
            "logged_in": 1,
            "count": 5,
            "srv_count": 5,
            "same_srv_rate": 1.0,
        },
    },
    {
        "name": "SYN flood pattern",
        "intended_class": "DoS",
        "intended_binary": "Abnormal",
        "fields": {
            "protocol_type": "tcp",
            "service": "private",
            "flag": "S0",
            "count": 250,
            "srv_count": 10,
            "serror_rate": 1.0,
            "srv_serror_rate": 1.0,
            "dst_host_count": 255,
        },
    },
    {
        "name": "Port scan pattern",
        "intended_class": "Probe",
        "intended_binary": "Abnormal",
        "fields": {
            "protocol_type": "tcp",
            "service": "private",
            "flag": "REJ",
            "count": 200,
            "srv_count": 5,
            "rerror_rate": 1.0,
            "diff_srv_rate": 0.9,
            "dst_host_count": 255,
        },
    },
    {
        "name": "Password guessing",
        "intended_class": "R2L",
        "intended_binary": "Abnormal",
        "fields": {
            "protocol_type": "tcp",
            "service": "telnet",
            "flag": "SF",
            "src_bytes": 125,
            "dst_bytes": 180,
            "num_failed_logins": 1,
            "count": 1,
            "srv_count": 1,
        },
    },
]

ALERT_LEVELS: dict[str, str] = {
    "Normal": "LOW — Normal traffic",
    "Probe": "MEDIUM — Reconnaissance / port scanning pattern",
    "DoS": "HIGH — Availability / denial-of-service pattern",
    "R2L": "CRITICAL — Unauthorized remote access attempt",
    "U2R": "CRITICAL — Privilege escalation attempt",
    "Abnormal": "HIGH — Anomalous traffic detected",
}


def build_record_dataframe(fields: dict[str, Any]) -> pd.DataFrame:
    """Build a 1-row NSL-KDD DataFrame filling unlisted fields with 0 (or empty string)."""
    row: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        if col in fields:
            row[col] = fields[col]
        elif col in NOMINAL_COLUMNS:
            row[col] = "unknown"
        else:
            row[col] = 0
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def build_presets_dataframe() -> pd.DataFrame:
    """Return a 4-row DataFrame of all hand-written examples plus metadata."""
    rows = []
    for ex in PRESET_EXAMPLES:
        df_row = build_record_dataframe(ex["fields"]).iloc[0].to_dict()
        df_row["example_name"] = ex["name"]
        df_row["intended_class"] = ex["intended_class"]
        df_row["intended_binary"] = ex["intended_binary"]
        rows.append(df_row)
    return pd.DataFrame(rows)


def load_detect_registry(cfg: dict[str, Any] | None = None, mode: str = "full") -> dict[str, Any]:
    """Load saved detect registry JSON (falls back to quick if full missing)."""
    if cfg is None:
        cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    p = models_dir / f"detect_registry_{mode}.json"
    if not p.exists() and mode == "full":
        p = models_dir / "detect_registry_quick.json"
    if not p.exists():
        raise FileNotFoundError(f"No detect registry found under {models_dir}. Run training first.")
    return json.loads(p.read_text(encoding="utf-8"))


def load_real_test_samples(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load the saved small KDDTest+ sample rows (with true labels) for Detect inspection."""
    if cfg is None:
        cfg = load_config()
    summary_path = resolve_path(cfg["paths"]["processed_dir"]) / "phase1_summary.json"
    if not summary_path.exists():
        return pd.DataFrame()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = data.get("detect_test_samples", [])
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def predict_records(
    df: pd.DataFrame,
    task: str,
    model_name: str,
    cfg: dict[str, Any] | None = None,
    mode: str = "full",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run offline inference on a DataFrame containing the 41 NSL-KDD feature columns.

    Returns (predictions_df, metadata_dict).
    """
    if cfg is None:
        cfg = load_config()
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required NSL-KDD feature column(s): {missing}")

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    prep = NSLKDDPreprocessor.load(models_dir / "preprocessor.joblib")
    X_raw, clip_stats = prep.transform_with_stats(df[FEATURE_COLUMNS])

    reg = load_detect_registry(cfg, mode=mode)
    if task not in reg or model_name not in reg[task]:
        raise KeyError(f"Model {model_name!r} not found in detect registry for task {task!r}.")
    entry = reg[task][model_name]
    class_names: list[str] = list(entry["class_names"])
    device = get_device(cfg["project"]["device"])

    # Encode with saved frozen encoder if applicable
    enc_path = entry.get("encoder_path")
    if enc_path:
        enc_js = str(Path(enc_path).with_suffix(".json"))
        ae, _ = load_frozen_encoder(enc_path, enc_js, device)
        with torch.no_grad():
            X_in = ae.encode(torch.from_numpy(X_raw).to(device)).cpu().numpy().astype(np.float32)
    else:
        X_in = X_raw

    prob_source = "model softmax / native probabilities"
    if entry["kind"] == "svm":
        # Plain LinearSVC for exact class prediction; CalibratedClassifierCV ONLY for probabilities
        svm = joblib.load(entry["model_path"])
        pred_idx = svm.predict(X_in).astype(int)
        cal = joblib.load(entry["calibrated_detect_path"])
        proba = cal.predict_proba(X_in)
        prob_source = "CalibratedClassifierCV wrapper (plain LinearSVC is used for metrics & predicted class)"
    elif entry["kind"] == "dt":
        dt = joblib.load(entry["model_path"])
        pred_idx = dt.predict(X_in).astype(int)
        proba = dt.predict_proba(X_in)
        prob_source = "sklearn CART (criterion='entropy') leaf class probabilities"
    else:
        clf = build_torch_classifier(
            arch=entry["arch"],
            input_dim=int(entry["input_dim"]),
            num_classes=int(entry["num_classes"]),
            cfg_clf=cfg["classifiers"],
        ).to(device)
        clf.load_state_dict(torch.load(entry["model_path"], map_location=device, weights_only=True))
        clf.eval()
        proba = predict_torch_proba(clf, X_in, device)
        pred_idx = proba.argmax(axis=1).astype(int)

    pred_labels = [class_names[i] for i in pred_idx]
    alerts = [ALERT_LEVELS.get(lbl, "UNKNOWN") for lbl in pred_labels]
    confidences = [float(proba[r, pred_idx[r]]) for r in range(len(pred_idx))]

    out = pd.DataFrame(
        {
            "predicted_class": pred_labels,
            "confidence": [round(c, 4) for c in confidences],
            "alert_level": alerts,
        }
    )
    for i, cname in enumerate(class_names):
        out[f"prob_{cname}"] = np.round(proba[:, i], 4)

    meta = {
        "task": task,
        "model": model_name,
        "best_val_seed": entry.get("best_val_seed"),
        "note": entry.get("note", ""),
        "probability_source": prob_source,
        "clipping_stats": clip_stats,
        "class_names": class_names,
    }
    return out, meta
