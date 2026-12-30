"""Phase 4 training, evaluation, resumable checkpoints, and aggregation.

Strict protocol:
  - Neural classifiers: Adam lr=1e-3, batch_size=256, max_epochs=300, early stop on val loss ONLY.
  - SVM metrics strictly from plain LinearSVC. Calibrated LinearSVC saved ONLY for Detect page.
  - DT is entropy-based CART (NOT C4.5).
  - LSTM uses seq_len=1 (NSL-KDD rows are not a true time series).
  - Model selection never touches KDDTest+. KDDTest+ evaluated once per finished seed checkpoint.
  - Carries forward BEGAN-default, BEGAN-tuned, class-weighted loss, and fair input-space SMOTE-AE.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.autoencoder import load_frozen_encoder
from src.config import ensure_dirs, get_device, load_config, resolve_path, set_seed
from src.data import BINARY_ORDER, CLASS_ORDER
from src.models import (
    build_calibrated_svm,
    build_decision_tree,
    build_linear_svm,
    build_torch_classifier,
    predict_torch_proba,
)

# Ordered list of all models evaluated in Phase 4
MODEL_SPECS: list[dict[str, str]] = [
    {"name": "SVM", "kind": "svm", "features": "raw", "note": "Plain LinearSVC (metrics); calibrated wrapper for Detect only"},
    {"name": "DT", "kind": "dt", "features": "raw", "note": "sklearn CART (criterion='entropy'), NOT C4.5"},
    {"name": "DNN", "kind": "torch", "arch": "dnn", "features": "raw", "note": "Hidden 32-16"},
    {"name": "CNN", "kind": "torch", "arch": "cnn", "features": "raw", "note": "2x Conv1d(32,k=5), MaxPool(3) after 1st, BN, Dense 16"},
    {"name": "LSTM", "kind": "torch", "arch": "lstm", "features": "raw", "note": "2x64 + Dense 32, seq_len=1 (no encoder)"},
    {"name": "DNN-AE", "kind": "torch", "arch": "dnn", "features": "ae_real", "note": "Frozen AE (real only)"},
    {"name": "CNN-AE", "kind": "torch", "arch": "cnn", "features": "ae_real", "note": "Frozen AE (real only)"},
    {"name": "G-LSTM (default)", "kind": "torch", "arch": "lstm", "features": "raw_began_default", "note": "BEGAN-default (gamma=0.5), seq_len=1, no encoder"},
    {"name": "G-DNN-AE (default)", "kind": "torch", "arch": "dnn", "features": "ae_began_default", "note": "Frozen G-AE on BEGAN-default (gamma=0.5)"},
    {"name": "G-CNN-AE (default)", "kind": "torch", "arch": "cnn", "features": "ae_began_default", "note": "Frozen G-AE on BEGAN-default (gamma=0.5)"},
    {"name": "G-LSTM (tuned)", "kind": "torch", "arch": "lstm", "features": "raw_began_tuned", "note": "BEGAN-tuned (gamma=1.0), seq_len=1, no encoder"},
    {"name": "G-DNN-AE (tuned)", "kind": "torch", "arch": "dnn", "features": "ae_began_tuned", "note": "Frozen G-AE on BEGAN-tuned (gamma=1.0)"},
    {"name": "G-CNN-AE (tuned)", "kind": "torch", "arch": "cnn", "features": "ae_began_tuned", "note": "Frozen G-AE on BEGAN-tuned (gamma=1.0)"},
    {"name": "DNN-AE (ClassWeight)", "kind": "torch", "arch": "dnn", "features": "ae_real", "weight": "balanced", "note": "Frozen AE (real) + balanced CE loss"},
    {"name": "CNN-AE (ClassWeight)", "kind": "torch", "arch": "cnn", "features": "ae_real", "weight": "balanced", "note": "Frozen AE (real) + balanced CE loss"},
    {"name": "DNN-AE (SMOTE)", "kind": "torch", "arch": "dnn", "features": "ae_smote", "note": "Frozen SMOTE-AE (input-space SMOTE matching BEGAN counts)"},
    {"name": "CNN-AE (SMOTE)", "kind": "torch", "arch": "cnn", "features": "ae_smote", "note": "Frozen SMOTE-AE (input-space SMOTE matching BEGAN counts)"},
]

# Map model display name -> paper reference key in config.yaml
PAPER_REF_KEY: dict[str, str] = {
    "SVM": "SVM",
    "DT": "DT",
    "DNN": "DNN",
    "CNN": "CNN",
    "LSTM": "LSTM",
    "DNN-AE": "DNN-AE",
    "CNN-AE": "CNN-AE",
    "G-LSTM (default)": "G-LSTM",
    "G-DNN-AE (default)": "G-DNN-AE",
    "G-CNN-AE (default)": "G-CNN-AE",
    "G-LSTM (tuned)": "G-LSTM",
    "G-DNN-AE (tuned)": "G-DNN-AE",
    "G-CNN-AE (tuned)": "G-CNN-AE",
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, per-class P/R/F1, FPR, and Confusion Matrix."""
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = int(cm.sum())

    per_class: dict[str, dict[str, float | int]] = {}
    ovr_fprs: list[float] = []
    for i, cname in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)
        fpr_i = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        ovr_fprs.append(fpr_i)
        per_class[cname] = {
            "precision": round(float(prec[i]), 6),
            "recall": round(float(rec[i]), 6),
            "f1": round(float(f1[i]), 6),
            "fpr": round(fpr_i, 6),
            "support": int(sup[i]),
        }

    # For binary: Attack-vs-Normal FPR = Normal predicted as Abnormal / all Normal
    # For multiclass: also report Normal-as-Attack FPR alongside macro OvR FPR
    normal_total = int(cm[0, :].sum())
    normal_fp = int(cm[0, :].sum() - cm[0, 0])
    normal_fpr = float(normal_fp / normal_total) if normal_total > 0 else 0.0

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "fpr_normal_as_attack": round(normal_fpr, 6),
        "fpr_macro_ovr": round(float(np.mean(ovr_fprs)), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _encode_numpy(ae_model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    """Encode array in eval mode with frozen encoder (no gradients)."""
    ae_model.eval()
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32)).to(device)
            z = ae_model.encode(xb).cpu().numpy()
            parts.append(z)
    return np.vstack(parts).astype(np.float32)


def _train_torch_classifier(
    arch: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    cfg_clf: dict[str, Any],
    device: torch.device,
    seed: int,
    max_epochs: int,
    class_weighted: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train PyTorch classifier with Adam 1e-3, batch 256, early stopping on VAL LOSS ONLY."""
    set_seed(seed, include_torch=True)
    model = build_torch_classifier(arch, input_dim=X_train.shape[1], num_classes=num_classes, cfg_clf=cfg_clf).to(device)
    use_fused = device.type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg_clf["lr"]), fused=use_fused)

    if class_weighted:
        classes = np.arange(num_classes)
        present = np.unique(y_train)
        w = np.ones(num_classes, dtype=np.float32)
        if len(present) > 0:
            cw = compute_class_weight(class_weight="balanced", classes=present, y=y_train)
            for c_idx, val in zip(present, cw):
                w[int(c_idx)] = float(val)
        weight_t = torch.tensor(w, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_t)
    else:
        criterion = nn.CrossEntropyLoss()

    batch_size = int(cfg_clf["batch_size"])
    patience = int(cfg_clf["patience"])

    # Keep full training tensor resident on device (NSL-KDD is ~50-90 MB) to eliminate DataLoader bottleneck
    X_tr_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_train.astype(np.int64)).to(device)
    n_train = len(X_train)
    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
    y_val_t = torch.from_numpy(y_val.astype(np.int64)).to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epochs_run = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(n_train, device=device)
        X_shuf = X_tr_t[perm]
        y_shuf = y_tr_t[perm]
        for start in range(0, n_train, batch_size):
            xb = X_shuf[start : start + batch_size]
            if len(xb) < 2:
                continue  # BatchNorm1d guard in CNN
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), y_shuf[start : start + batch_size])
            loss.backward()
            optimizer.step()

        # Validation loss ONLY (unweighted CE on real validation set for apples-to-apples stopping)
        model.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.cross_entropy(model(X_val_t), y_val_t).item())

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, {
        "stop_epoch": int(epochs_run),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "train_time_seconds": round(elapsed, 2),
    }


def _safe_slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
    )


def _load_feature_bundles(
    task: str,
    cfg: dict[str, Any],
    mode: str,
    device: torch.device,
    base_seed: int,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare raw and frozen-AE-encoded feature sets once for fast multi-seed training."""
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    splits = np.load(processed_dir / "nsl_kdd_splits.npz")
    X_tr_real = splits["X_train"]
    X_val = splits["X_val"]
    X_test = splits["X_test"]
    y_tr_real = splits["y_train_multi"] if task == "multiclass" else splits["y_train_bin"]
    y_val = splits["y_val_multi"] if task == "multiclass" else splits["y_val_bin"]
    y_test = splits["y_test_multi"] if task == "multiclass" else splits["y_test_bin"]

    if mode == "quick":
        qcfg = cfg["quick_mode"]
        rng = np.random.default_rng(base_seed)
        tr_idx = rng.choice(len(X_tr_real), size=min(int(qcfg["train_sample_size"]), len(X_tr_real)), replace=False)
        val_idx = rng.choice(len(X_val), size=min(int(qcfg["val_sample_size"]), len(X_val)), replace=False)
        X_tr_real, y_tr_real = X_tr_real[tr_idx], y_tr_real[tr_idx]
        X_val, y_val = X_val[val_idx], y_val[val_idx]

    # Load BEGAN-default, BEGAN-tuned, and fair input-space SMOTE synthetic pools
    def _load_synth(prefix: str) -> tuple[np.ndarray, np.ndarray]:
        p = processed_dir / f"{prefix}_{task}_seed{base_seed}.npz"
        if not p.exists():
            # Fallback to full seed42 if quick synthetic doesn't exist
            alt = processed_dir / f"{prefix}_{task}_seed42.npz"
            if alt.exists():
                p = alt
            else:
                raise FileNotFoundError(f"Missing synthetic pool: {p}")
        d = np.load(p)
        Xs, ys = d["X_synth"], d["y_synth"]
        if mode == "quick" and len(Xs) > 2000:
            rng_s = np.random.default_rng(base_seed)
            idx = rng_s.choice(len(Xs), size=2000, replace=False)
            Xs, ys = Xs[idx], ys[idx]
        return Xs, ys

    X_b_def, y_b_def = _load_synth("began_default")
    X_b_tun, y_b_tun = _load_synth("began_tuned")
    X_smote, y_smote = _load_synth("smote_full")

    X_tr_bdef = np.vstack([X_tr_real, X_b_def])
    y_tr_bdef = np.concatenate([y_tr_real, y_b_def])

    X_tr_btun = np.vstack([X_tr_real, X_b_tun])
    y_tr_btun = np.concatenate([y_tr_real, y_b_tun])

    X_tr_smote = np.vstack([X_tr_real, X_smote])
    y_tr_smote = np.concatenate([y_tr_real, y_smote])

    # Load frozen encoders (seed42 checkpoints)
    ae_dir = models_dir / "autoencoders" / "full"
    ae_map = {
        "ae_real": ae_dir / "AE_shared_seed42",
        "ae_began_default": ae_dir / f"G-AE_default_{task}_seed42",
        "ae_began_tuned": ae_dir / f"G-AE_tuned_{task}_seed42",
        "ae_smote": ae_dir / f"SMOTE-AE_{task}_seed42",
    }

    bundles: dict[str, dict[str, np.ndarray]] = {
        "raw": {"X_tr": X_tr_real, "y_tr": y_tr_real, "X_val": X_val, "X_test": X_test},
        "raw_began_default": {"X_tr": X_tr_bdef, "y_tr": y_tr_bdef, "X_val": X_val, "X_test": X_test},
        "raw_began_tuned": {"X_tr": X_tr_btun, "y_tr": y_tr_btun, "X_val": X_val, "X_test": X_test},
    }
    encoder_paths: dict[str, str] = {}

    raw_src = {
        "ae_real": (X_tr_real, y_tr_real),
        "ae_began_default": (X_tr_bdef, y_tr_bdef),
        "ae_began_tuned": (X_tr_btun, y_tr_btun),
        "ae_smote": (X_tr_smote, y_tr_smote),
    }

    for key, stem in ae_map.items():
        pt_path = stem.with_suffix(".pt")
        js_path = stem.with_suffix(".json")
        ae, _ = load_frozen_encoder(pt_path, js_path, device)
        X_tr_src, y_tr_src = raw_src[key]
        bundles[key] = {
            "X_tr": _encode_numpy(ae, X_tr_src, device),
            "y_tr": y_tr_src,
            "X_val": _encode_numpy(ae, X_val, device),
            "X_test": _encode_numpy(ae, X_test, device),
        }
        encoder_paths[key] = str(pt_path)

    return bundles, encoder_paths, y_val, y_test, y_tr_real, y_tr_real


def _write_progress(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _save_phase4_charts(task: str, summary_rows: list[dict[str, Any]], out_dir: Path, class_names: list[str], best_cm: dict[str, Any]) -> dict[str, str]:
    """Save accuracy & macro-F1 comparison bar chart + rare-class F1 chart + confusion matrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [r["model"] for r in summary_rows]
    accs = [r["accuracy_mean"] * 100 for r in summary_rows]
    acc_stds = [r["accuracy_std"] * 100 for r in summary_rows]
    mf1s = [r["macro_f1_mean"] * 100 for r in summary_rows]
    mf1_stds = [r["macro_f1_std"] * 100 for r in summary_rows]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.bar(x - 0.19, accs, width=0.38, yerr=acc_stds, capsize=3, label="Accuracy (%)")
    ax.bar(x + 0.19, mf1s, width=0.38, yerr=mf1_stds, capsize=3, label="Macro-F1 (%)")
    maj = summary_rows[0]["majority_baseline_test"] * 100
    ax.axhline(maj, color="#d62728", linestyle="--", lw=1.2, label=f"Majority baseline ({maj:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=38, ha="right", fontsize=8.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{task.capitalize()} Comparison on KDDTest+ (mean ± std across seeds, selected on val loss)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    bar_path = out_dir / f"comparison_{task}.png"
    fig.savefig(bar_path, dpi=130)
    plt.close(fig)

    # Confusion matrix for top model by validation loss / macro-F1 (we plot G-CNN-AE (tuned) and CNN-AE (SMOTE) if present)
    cm_paths: dict[str, str] = {}
    for mname, cm_list in best_cm.items():
        cm = np.asarray(cm_list, dtype=np.float64)
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{task} | {mname} Confusion Matrix")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=8)
        fig.tight_layout()
        p = out_dir / f"cm_{task}_{_safe_slug(mname)}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        cm_paths[mname] = str(p)

    return {"comparison_chart": str(bar_path), "confusion_matrices": json.dumps(cm_paths)}


def run_evaluation(
    cfg: dict[str, Any] | None = None,
    tasks: tuple[str, ...] = ("multiclass", "binary"),
    mode: str = "full",
    seeds: list[int] | None = None,
    force: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run Phase 4 end-to-end with resumable checkpoints and per-seed JSON records."""
    if cfg is None:
        cfg = load_config()
    ensure_dirs(cfg)
    device = get_device(cfg["project"]["device"])

    eff_seeds = seeds if seeds is not None else (
        list(cfg["quick_mode"]["seeds"]) if mode == "quick" else list(cfg["project"]["seeds"])
    )
    max_epochs = int(cfg["quick_mode"]["clf_max_epochs"]) if mode == "quick" else int(cfg["classifiers"]["max_epochs"])
    base_seed = int(cfg["project"]["seeds"][0])

    rid = run_id or f"{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    run_dir = runs_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    progress_path = runs_dir / "latest_progress.json"

    total_jobs = len(tasks) * len(MODEL_SPECS) * len(eff_seeds)
    done_jobs = 0
    _write_progress(progress_path, {"status": "running", "run_id": rid, "mode": mode, "done": 0, "total": total_jobs, "current": "initializing"})

    all_tasks_output: dict[str, Any] = {}
    detect_registry: dict[str, dict[str, Any]] = {"binary": {}, "multiclass": {}}

    for task in tasks:
        class_names = CLASS_ORDER if task == "multiclass" else BINARY_ORDER
        num_classes = len(class_names)
        print(f"\n=== PHASE 4: {task.upper()} | mode={mode} | seeds={eff_seeds} | device={device} ===")

        bundles, encoder_paths, y_val, y_test, y_tr_real, _ = _load_feature_bundles(
            task=task, cfg=cfg, mode=mode, device=device, base_seed=base_seed
        )
        # Majority-class baseline accuracies
        tr_maj_cls = int(np.bincount(y_tr_real, minlength=num_classes).argmax())
        maj_acc_train_rule = float((y_test == tr_maj_cls).mean())
        maj_acc_test_freq = float(np.bincount(y_test, minlength=num_classes).max() / len(y_test))

        ckpt_dir = resolve_path(cfg["paths"]["models_dir"]) / "classifiers" / mode / task
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        paper_ref_map = cfg["paper_reference"].get(f"{task}_accuracy", {})
        task_model_rows: list[dict[str, Any]] = []
        task_per_model_detail: dict[str, Any] = {}
        cm_to_plot: dict[str, Any] = {}

        for spec in MODEL_SPECS:
            mname = spec["name"]
            slug = _safe_slug(mname)
            feat_key = spec["features"]
            bundle = bundles[feat_key]
            X_tr, y_tr = bundle["X_tr"], bundle["y_tr"]
            X_v, X_te = bundle["X_val"], bundle["X_test"]

            seed_results: list[dict[str, Any]] = []
            best_seed_entry: dict[str, Any] | None = None

            for seed in eff_seeds:
                res_path = ckpt_dir / f"{slug}_seed{seed}.json"
                _write_progress(
                    progress_path,
                    {"status": "running", "run_id": rid, "mode": mode, "done": done_jobs, "total": total_jobs, "current": f"{task} | {mname} | seed={seed}"},
                )

                if not force and res_path.exists():
                    entry = json.loads(res_path.read_text(encoding="utf-8"))
                    seed_results.append(entry)
                    done_jobs += 1
                else:
                    if spec["kind"] == "svm":
                        t0 = time.perf_counter()
                        svm = build_linear_svm(cfg["classifiers"]["svm"], seed=seed)
                        svm.fit(X_tr, y_tr)
                        train_time = round(time.perf_counter() - t0, 2)
                        # Plain LinearSVC metrics (strictly NO calibration)
                        y_pred_test = svm.predict(X_te)
                        y_pred_val = svm.predict(X_v)
                        test_metrics = compute_metrics(y_test, y_pred_test, class_names)
                        val_metrics = compute_metrics(y_val, y_pred_val, class_names)

                        model_path = ckpt_dir / f"{slug}_seed{seed}.joblib"
                        joblib.dump(svm, model_path)

                        # Calibrated wrapper ONLY for probabilities on Detect page
                        cal_path = ckpt_dir / f"{slug}_calibrated_seed{seed}.joblib"
                        cal = build_calibrated_svm(cfg["classifiers"]["svm"], seed=seed)
                        cal.fit(X_tr, y_tr)
                        joblib.dump(cal, cal_path)

                        entry = {
                            "model": mname,
                            "task": task,
                            "seed": seed,
                            "features": feat_key,
                            "encoder_path": encoder_paths.get(feat_key),
                            "model_path": str(model_path),
                            "calibrated_detect_path": str(cal_path),
                            "train_time_seconds": train_time,
                            "stop_epoch": None,
                            "best_epoch": None,
                            "best_val_loss": None,
                            "val_accuracy": val_metrics["accuracy"],
                            "val_macro_f1": val_metrics["macro_f1"],
                            "test_metrics": test_metrics,
                        }
                    elif spec["kind"] == "dt":
                        t0 = time.perf_counter()
                        dt = build_decision_tree(cfg["classifiers"]["dt"], seed=seed)
                        dt.fit(X_tr, y_tr)
                        train_time = round(time.perf_counter() - t0, 2)
                        y_pred_test = dt.predict(X_te)
                        y_pred_val = dt.predict(X_v)
                        test_metrics = compute_metrics(y_test, y_pred_test, class_names)
                        val_metrics = compute_metrics(y_val, y_pred_val, class_names)

                        model_path = ckpt_dir / f"{slug}_seed{seed}.joblib"
                        joblib.dump(dt, model_path)
                        entry = {
                            "model": mname,
                            "task": task,
                            "seed": seed,
                            "features": feat_key,
                            "encoder_path": encoder_paths.get(feat_key),
                            "model_path": str(model_path),
                            "train_time_seconds": train_time,
                            "stop_epoch": None,
                            "best_epoch": None,
                            "best_val_loss": None,
                            "val_accuracy": val_metrics["accuracy"],
                            "val_macro_f1": val_metrics["macro_f1"],
                            "test_metrics": test_metrics,
                        }
                    else:
                        model, info = _train_torch_classifier(
                            arch=spec["arch"],
                            X_train=X_tr,
                            y_train=y_tr,
                            X_val=X_v,
                            y_val=y_val,
                            num_classes=num_classes,
                            cfg_clf=cfg["classifiers"],
                            device=device,
                            seed=seed,
                            max_epochs=max_epochs,
                            class_weighted=(spec.get("weight") == "balanced"),
                        )
                        model_path = ckpt_dir / f"{slug}_seed{seed}.pt"
                        torch.save(model.state_dict(), model_path)

                        val_proba = predict_torch_proba(model, X_v, device)
                        test_proba = predict_torch_proba(model, X_te, device)
                        val_metrics = compute_metrics(y_val, val_proba.argmax(axis=1), class_names)
                        test_metrics = compute_metrics(y_test, test_proba.argmax(axis=1), class_names)

                        entry = {
                            "model": mname,
                            "task": task,
                            "seed": seed,
                            "arch": spec["arch"],
                            "input_dim": int(X_tr.shape[1]),
                            "num_classes": int(num_classes),
                            "features": feat_key,
                            "encoder_path": encoder_paths.get(feat_key),
                            "model_path": str(model_path),
                            "train_time_seconds": info["train_time_seconds"],
                            "stop_epoch": info["stop_epoch"],
                            "best_epoch": info["best_epoch"],
                            "best_val_loss": info["best_val_loss"],
                            "val_accuracy": val_metrics["accuracy"],
                            "val_macro_f1": val_metrics["macro_f1"],
                            "test_metrics": test_metrics,
                        }

                    res_path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
                    seed_results.append(entry)
                    done_jobs += 1

                # Choose best seed checkpoint strictly on VALIDATION metric (never test!)
                if best_seed_entry is None:
                    best_seed_entry = entry
                elif entry.get("best_val_loss") is not None and best_seed_entry.get("best_val_loss") is not None:
                    if entry["best_val_loss"] < best_seed_entry["best_val_loss"]:
                        best_seed_entry = entry
                elif entry["val_macro_f1"] > best_seed_entry["val_macro_f1"]:
                    best_seed_entry = entry

            accs = [r["test_metrics"]["accuracy"] for r in seed_results]
            mf1s = [r["test_metrics"]["macro_f1"] for r in seed_results]
            fpr_n = [r["test_metrics"]["fpr_normal_as_attack"] for r in seed_results]
            fpr_m = [r["test_metrics"]["fpr_macro_ovr"] for r in seed_results]
            times = [r["train_time_seconds"] for r in seed_results]

            per_class_agg: dict[str, dict[str, float]] = {}
            for cname in class_names:
                ps = [r["test_metrics"]["per_class"][cname]["precision"] for r in seed_results]
                rs = [r["test_metrics"]["per_class"][cname]["recall"] for r in seed_results]
                fs = [r["test_metrics"]["per_class"][cname]["f1"] for r in seed_results]
                fps = [r["test_metrics"]["per_class"][cname]["fpr"] for r in seed_results]
                per_class_agg[cname] = {
                    "precision_mean": round(float(np.mean(ps)), 6),
                    "precision_std": round(float(np.std(ps)), 6),
                    "recall_mean": round(float(np.mean(rs)), 6),
                    "recall_std": round(float(np.std(rs)), 6),
                    "f1_mean": round(float(np.mean(fs)), 6),
                    "f1_std": round(float(np.std(fs)), 6),
                    "fpr_mean": round(float(np.mean(fps)), 6),
                    "support": int(seed_results[0]["test_metrics"]["per_class"][cname]["support"]),
                }

            ref_key = PAPER_REF_KEY.get(mname)
            paper_acc = paper_ref_map.get(ref_key) if ref_key else None

            row = {
                "model": mname,
                "note": spec["note"],
                "seeds": len(seed_results),
                "accuracy_mean": round(float(np.mean(accs)), 6),
                "accuracy_std": round(float(np.std(accs)), 6),
                "macro_f1_mean": round(float(np.mean(mf1s)), 6),
                "macro_f1_std": round(float(np.std(mf1s)), 6),
                "fpr_normal_mean": round(float(np.mean(fpr_n)), 6),
                "fpr_macro_ovr_mean": round(float(np.mean(fpr_m)), 6),
                "train_time_mean_s": round(float(np.mean(times)), 2),
                "train_time_total_s": round(float(np.sum(times)), 2),
                "majority_baseline_test": round(maj_acc_train_rule, 6),
                "majority_baseline_test_freq": round(maj_acc_test_freq, 6),
                "paper_ref_accuracy_pct": paper_acc,
                "best_val_seed": int(best_seed_entry["seed"]) if best_seed_entry else eff_seeds[0],
            }
            for cname in class_names:
                row[f"{cname}_recall_mean"] = per_class_agg[cname]["recall_mean"]
                row[f"{cname}_f1_mean"] = per_class_agg[cname]["f1_mean"]
                row[f"{cname}_f1_std"] = per_class_agg[cname]["f1_std"]

            task_model_rows.append(row)
            task_per_model_detail[mname] = {
                "summary": row,
                "per_class": per_class_agg,
                "best_val_confusion_matrix": best_seed_entry["test_metrics"]["confusion_matrix"],
                "seed_runs": [
                    {
                        "seed": r["seed"],
                        "accuracy": r["test_metrics"]["accuracy"],
                        "macro_f1": r["test_metrics"]["macro_f1"],
                        "val_loss": r["best_val_loss"],
                        "val_macro_f1": r["val_macro_f1"],
                        "stop_epoch": r["stop_epoch"],
                        "best_epoch": r["best_epoch"],
                        "train_time_seconds": r["train_time_seconds"],
                    }
                    for r in seed_results
                ],
            }

            detect_registry[task][mname] = {
                "kind": spec["kind"],
                "arch": spec.get("arch"),
                "features": feat_key,
                "model_path": best_seed_entry["model_path"],
                "calibrated_detect_path": best_seed_entry.get("calibrated_detect_path"),
                "encoder_path": best_seed_entry.get("encoder_path"),
                "input_dim": best_seed_entry.get("input_dim", int(X_tr.shape[1])),
                "num_classes": num_classes,
                "class_names": class_names,
                "best_val_seed": int(best_seed_entry["seed"]),
                "note": spec["note"],
            }

            if mname in ("CNN-AE", "G-CNN-AE (default)", "G-CNN-AE (tuned)", "CNN-AE (SMOTE)", "CNN-AE (ClassWeight)"):
                cm_to_plot[mname] = best_seed_entry["test_metrics"]["confusion_matrix"]

            print(
                f"  {mname:22s} | Acc={row['accuracy_mean']*100:5.2f}±{row['accuracy_std']*100:4.2f}% | "
                f"MacroF1={row['macro_f1_mean']*100:5.2f}±{row['macro_f1_std']*100:4.2f}% | "
                f"FPR={row['fpr_normal_mean']*100:5.2f}% | t={row['train_time_mean_s']:5.1f}s/seed | "
                f"paper={paper_acc if paper_acc is not None else '-'}"
            )

        # Save CSV summary and charts
        df_rows = pd.DataFrame(task_model_rows)
        csv_path = run_dir / f"results_{task}.csv"
        df_rows.to_csv(csv_path, index=False)
        plots = _save_phase4_charts(task, task_model_rows, run_dir, class_names, cm_to_plot)

        all_tasks_output[task] = {
            "class_names": class_names,
            "majority_baseline_train_class_on_test": round(maj_acc_train_rule, 6),
            "majority_baseline_test_most_frequent": round(maj_acc_test_freq, 6),
            "summary_rows": task_model_rows,
            "models": task_per_model_detail,
            "csv_path": str(csv_path),
            "plots": plots,
        }

    # Save detect registry pointing to best-val-loss checkpoints
    reg_path = resolve_path(cfg["paths"]["models_dir"]) / f"detect_registry_{mode}.json"
    reg_path.write_text(json.dumps(detect_registry, indent=2), encoding="utf-8")

    # Save complete run JSON
    run_payload = {
        "run_id": rid,
        "dataset": cfg["data"]["dataset"],
        "mode": mode,
        "seeds": eff_seeds,
        "device": str(device),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "classifier_config": {
            "lr": cfg["classifiers"]["lr"],
            "batch_size": cfg["classifiers"]["batch_size"],
            "max_epochs": max_epochs,
            "patience": cfg["classifiers"]["patience"],
            "early_stopping_metric": "real validation cross-entropy loss only",
        },
        "notes": [
            "5 seeds vary classifier initialization, mini-batch order, and SVM/DT randomness while reusing fixed seed-42 splits, BEGAN/SMOTE synthetic pools, and frozen autoencoders.",
            "SVM metrics come strictly from plain LinearSVC; CalibratedClassifierCV is saved solely for Detect page probabilities.",
            "DT is sklearn CART (criterion='entropy'), NOT C4.5.",
            "LSTM uses seq_len=1 because NSL-KDD rows are independent connection records, not a true time series.",
            "Paper reference figures (Park et al., 2023 Tables IV–V) report best of 100 runs on KDDTest+ and are shown solely for reference.",
        ],
        "detect_registry_path": str(reg_path),
        "tasks": all_tasks_output,
    }
    run_json_path = run_dir / "results.json"
    run_json_path.write_text(json.dumps(run_payload, indent=2), encoding="utf-8")

    _write_progress(
        progress_path,
        {"status": "completed", "run_id": rid, "mode": mode, "done": total_jobs, "total": total_jobs, "current": "done", "results_path": str(run_json_path)},
    )
    print(f"\nSaved Phase 4 results to: {run_json_path}")
    return run_payload
