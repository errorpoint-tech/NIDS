"""Phase 3: Autoencoder training (AE, G-AE, SMOTE-AE) and frozen encoder export.

All three variants share the exact same architecture (matching BEGAN discriminator:
input -> 80 -> 50 -> 80 -> input, BatchNorm + ReLU hidden, Sigmoid output), optimizer,
batch size, loss function, and early stopping on the SAME REAL validation set.
Zero synthetic rows ever enter validation or test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import ensure_dirs, get_device, load_config, resolve_path, set_seed
from src.data import BINARY_ORDER, CLASS_ORDER


class FeatureAutoencoder(nn.Module):
    """Symmetric 5-layer AE matching BEGAN discriminator: input -> 80 -> 50 -> 80 -> input."""

    def __init__(self, input_dim: int, hidden: list[int] | None = None) -> None:
        super().__init__()
        h1, z_dim, h2 = hidden if hidden is not None else [80, 50, 80]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Linear(h1, z_dim),
            nn.BatchNorm1d(z_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Linear(h2, input_dim),
            nn.Sigmoid(),
        )
        self.encoder_frozen = False

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def freeze_encoder(self) -> None:
        """Freeze encoder weights permanently for downstream classifier training."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.encoder_frozen = True


def _per_class_val_recon_error(
    model: FeatureAutoencoder,
    X_val: np.ndarray,
    y_val_multi: np.ndarray,
    y_val_bin: np.ndarray,
    device: torch.device,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute per-class MSE and MAE on real validation split for 5-class and binary labels."""
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
        x_hat = model(x_t).cpu().numpy()

    sq_err = ((X_val - x_hat) ** 2).mean(axis=1)
    abs_err = np.abs(X_val - x_hat).mean(axis=1)

    multi_stats: dict[str, dict[str, float]] = {}
    for idx, cls_name in enumerate(CLASS_ORDER):
        mask = y_val_multi == idx
        if mask.any():
            multi_stats[cls_name] = {
                "count": int(mask.sum()),
                "mse": round(float(sq_err[mask].mean()), 6),
                "mae": round(float(abs_err[mask].mean()), 6),
            }

    bin_stats: dict[str, dict[str, float]] = {}
    for idx, cls_name in enumerate(BINARY_ORDER):
        mask = y_val_bin == idx
        if mask.any():
            bin_stats[cls_name] = {
                "count": int(mask.sum()),
                "mse": round(float(sq_err[mask].mean()), 6),
                "mae": round(float(abs_err[mask].mean()), 6),
            }

    return {"multiclass": multi_stats, "binary": bin_stats}


def train_single_autoencoder(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val_multi: np.ndarray,
    y_val_bin: np.ndarray,
    cfg_ae: dict[str, Any],
    device: torch.device,
    seed: int,
    variant: str,
    task: str,
    max_epochs: int | None = None,
) -> tuple[FeatureAutoencoder, dict[str, Any]]:
    """Train one AE variant with early stopping strictly on real validation loss."""
    set_seed(seed, include_torch=True)
    hidden = list(cfg_ae["hidden"])
    lr = float(cfg_ae["lr"])
    batch_size = int(cfg_ae["batch_size"])
    eff_max_epochs = int(max_epochs if max_epochs is not None else cfg_ae["max_epochs"])
    patience = int(cfg_ae["patience"])

    model = FeatureAutoencoder(X_train.shape[1], hidden=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    t0 = time.perf_counter()
    for epoch in range(1, eff_max_epochs + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for (xb,) in train_loader:
            xb = xb.to(device)
            if len(xb) < 2:
                continue  # BatchNorm1d guard
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
            n_seen += len(xb)
        tr_loss = running / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), X_val_t).item())

        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - 1e-8:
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
    model.freeze_encoder()

    val_per_class = _per_class_val_recon_error(model, X_val, y_val_multi, y_val_bin, device)
    meta = {
        "variant": variant,
        "task": task,
        "seed": seed,
        "device": str(device),
        "architecture": [X_train.shape[1]] + hidden + [X_train.shape[1]],
        "loss_type": "mse",
        "optimizer": "Adam",
        "lr": lr,
        "batch_size": batch_size,
        "max_epochs": eff_max_epochs,
        "patience": patience,
        "train_rows": int(len(X_train)),
        "val_rows_real_only": int(len(X_val)),
        "stop_epoch": len(train_losses),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "final_train_loss": round(float(train_losses[-1]), 6),
        "encoder_frozen": bool(model.encoder_frozen),
        "train_time_seconds": round(elapsed, 2),
        "per_class_val_recon": val_per_class,
        "train_losses": [round(v, 6) for v in train_losses],
        "val_losses": [round(v, 6) for v in val_losses],
    }
    return model, meta


def save_ae_plots(summaries: dict[str, dict[str, Any]], out_dir: Path) -> dict[str, str]:
    """Save AE train/val loss curves and per-class validation reconstruction MSE chart."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items = list(summaries.items())
    n = len(items)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    # 1. Train & Val loss curves
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (key, meta) in zip(axes.flat, items):
        ax.axis("on")
        ep = range(1, len(meta["train_losses"]) + 1)
        ax.plot(ep, meta["train_losses"], label="Train MSE", lw=1.6)
        ax.plot(ep, meta["val_losses"], label="Val MSE (real)", lw=1.6)
        ax.axvline(meta["best_epoch"], color="#d62728", linestyle="--", lw=1.1, label=f"Best ep {meta['best_epoch']}")
        ax.set_title(f"{key}\nbest val={meta['best_val_loss']:.5f} (stop ep {meta['stop_epoch']})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    loss_path = out_dir / "ae_loss_curves.png"
    fig.savefig(loss_path, dpi=130)
    plt.close(fig)

    # 2. Per-class validation MSE (5-class breakdown for all variants)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(CLASS_ORDER))
    width = 0.8 / max(n, 1)
    for i, (key, meta) in enumerate(items):
        mses = [meta["per_class_val_recon"]["multiclass"].get(c, {}).get("mse", 0.0) for c in CLASS_ORDER]
        ax.bar(x + (i - (n - 1) / 2) * width, mses, width=width, label=key)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_ylabel("Validation Reconstruction MSE")
    ax.set_title("Per-Class Reconstruction Error on Real Validation Split")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    cls_path = out_dir / "ae_val_recon_per_class.png"
    fig.savefig(cls_path, dpi=130)
    plt.close(fig)

    return {"loss_curves_plot": str(loss_path), "per_class_val_plot": str(cls_path)}


def load_frozen_encoder(ckpt_path: str | Path, meta_path: str | Path, device: torch.device) -> tuple[FeatureAutoencoder, dict[str, Any]]:
    """Reload a saved AE checkpoint and ensure its encoder is frozen in eval mode."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    input_dim = int(meta["architecture"][0])
    hidden = [int(h) for h in meta["architecture"][1:-1]]
    model = FeatureAutoencoder(input_dim=input_dim, hidden=hidden).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.freeze_encoder()
    model.eval()
    return model, meta


def run_phase3(
    cfg: dict[str, Any] | None = None,
    mode: str = "full",
    seed: int | None = None,
    tasks: tuple[str, ...] = ("multiclass", "binary"),
    force: bool = False,
) -> dict[str, Any]:
    """Train AE (real), G-AE (real+BEGAN), and SMOTE-AE (real+SMOTE) with frozen encoders."""
    if cfg is None:
        cfg = load_config()
    ensure_dirs(cfg)
    device = get_device(cfg["project"]["device"])
    eff_seed = int(seed if seed is not None else cfg["project"]["seeds"][0])

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"]) / "autoencoders" / mode
    runs_dir = resolve_path(cfg["paths"]["runs_dir"]) / "phase3"
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    splits = np.load(processed_dir / "nsl_kdd_splits.npz")
    X_train_real = splits["X_train"]
    X_val_real = splits["X_val"]
    y_val_multi = splits["y_val_multi"]
    y_val_bin = splits["y_val_bin"]

    if mode == "quick":
        max_epochs = int(cfg["quick_mode"]["ae_max_epochs"])
    else:
        max_epochs = int(cfg["autoencoder"]["max_epochs"])

    # Build list of (key, variant_label, task_label, X_train_variant)
    jobs: list[tuple[str, str, str, np.ndarray]] = [
        (f"AE_shared_seed{eff_seed}", "AE", "shared", X_train_real)
    ]
    for task in tasks:
        began_npz = processed_dir / f"began_{mode}_{task}_seed{eff_seed}.npz"
        smote_npz = processed_dir / f"smote_{mode}_{task}_seed{eff_seed}.npz"
        if not began_npz.exists() or not smote_npz.exists():
            raise FileNotFoundError(
                f"Missing Phase 2 synthetic data for {mode}/{task} seed={eff_seed}: "
                f"{began_npz.name} / {smote_npz.name}. Run Phase 2 first."
            )
        X_began = np.load(began_npz)["X_synth"]
        X_smote = np.load(smote_npz)["X_synth"]
        jobs.append((f"G-AE_{task}_seed{eff_seed}", "G-AE", task, np.vstack([X_train_real, X_began])))
        jobs.append((f"SMOTE-AE_{task}_seed{eff_seed}", "SMOTE-AE", task, np.vstack([X_train_real, X_smote])))

    summaries: dict[str, dict[str, Any]] = {}
    for key, variant, task, X_tr in jobs:
        ckpt_path = models_dir / f"{key}.pt"
        meta_path = models_dir / f"{key}.json"
        if not force and ckpt_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            print(f"[Phase 3] Resumed {key}: best_ep={meta['best_epoch']}, best_val={meta['best_val_loss']:.6f}")
        else:
            print(
                f"[Phase 3] Training {key} on {len(X_tr):,} rows (val={len(X_val_real):,} real, "
                f"device={device}, max_ep={max_epochs})..."
            )
            model, meta = train_single_autoencoder(
                X_train=X_tr,
                X_val=X_val_real,
                y_val_multi=y_val_multi,
                y_val_bin=y_val_bin,
                cfg_ae=cfg["autoencoder"],
                device=device,
                seed=eff_seed,
                variant=variant,
                task=task,
                max_epochs=max_epochs,
            )
            torch.save(model.state_dict(), ckpt_path)
            meta["checkpoint_path"] = str(ckpt_path)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"  done in {meta['train_time_seconds']:.1f}s | stop_ep={meta['stop_epoch']} | "
                f"best_ep={meta['best_epoch']} | best_val_mse={meta['best_val_loss']:.6f} | "
                f"encoder_frozen={meta['encoder_frozen']}"
            )
        summaries[key] = meta

    plots = save_ae_plots(summaries, runs_dir)
    out_summary = {
        "mode": mode,
        "seed": eff_seed,
        "device": str(device),
        "models": {k: {mk: mv for mk, mv in v.items() if mk not in ("train_losses", "val_losses")} for k, v in summaries.items()},
        "plots": plots,
    }
    summary_path = runs_dir / f"phase3_{mode}_seed{eff_seed}.json"
    summary_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def main() -> None:
    # Ensure Phase 2 synthetic artifacts exist (run BEGAN + SMOTE if not cached)
    from src.began import run_phase2_for_task

    cfg = load_config()
    for task in ("multiclass", "binary"):
        run_phase2_for_task(task=task, cfg=cfg, mode="full")

    summary = run_phase3(cfg=cfg, mode="full")
    print("\n=== PHASE 3 SUMMARY: AUTOENCODERS (REAL, G-AE, SMOTE-AE) ===")
    for key, meta in summary["models"].items():
        print(
            f"  {key:28s} | rows={meta['train_rows']:7,d} | stop_ep={meta['stop_epoch']:3d} | "
            f"best_ep={meta['best_epoch']:3d} | best_val_mse={meta['best_val_loss']:.6f} | "
            f"time={meta['train_time_seconds']:5.1f}s | frozen={meta['encoder_frozen']}"
        )
        mc = meta["per_class_val_recon"]["multiclass"]
        print("    val MSE (5-class): " + ", ".join(f"{c}={mc[c]['mse']:.6f}" for c in CLASS_ORDER if c in mc))
    print(f"Plots: {summary['plots']}")


if __name__ == "__main__":
    main()
