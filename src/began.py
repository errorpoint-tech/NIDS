"""Phase 2: Per-class BEGAN synthetic generator + fair input-space SMOTE helper.

Implements Park et al. (IEEE IoT Journal 10(3), 2023):
  - Discriminator D (AE): input -> 80 -> 50 -> 80 -> input (BatchNorm + ReLU, Sigmoid out)
  - Generator G:          50 -> 80 -> input (BatchNorm + ReLU, Sigmoid out)
  - L_D = L(x) - k * L(G(z)), L_G = L(G(z))
  - k   = clip(k + lambda_k * (gamma * L(x) - L(G(z))), 0, 1)
  - M   = L(x) + |gamma * L(x) - L(G(z))|
  - Stops when M < 0.058 (after min_total_steps) or at max_epochs (250).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA

from src.config import ensure_dirs, get_device, load_config, resolve_path, set_seed
from src.data import BINARY_ORDER, CLASS_ORDER, CLASS_TO_IDX
from src.preprocess import NSLKDDPreprocessor


class BEGANDiscriminator(nn.Module):
    """Symmetric autoencoder discriminator: input -> 80 -> 50 -> 80 -> input."""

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

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class BEGANGenerator(nn.Module):
    """Generator mirroring discriminator decoder: latent_dim -> 80 -> input."""

    def __init__(self, latent_dim: int, output_dim: int, hidden: list[int] | None = None) -> None:
        super().__init__()
        h_dims = hidden if hidden is not None else [80]
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for h in h_dims:
            layers.extend([nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU()])
            in_dim = h
        layers.extend([nn.Linear(in_dim, output_dim), nn.Sigmoid()])
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def reconstruction_error(x: torch.Tensor, x_hat: torch.Tensor, loss_type: str = "l1") -> torch.Tensor:
    """Mean per-sample reconstruction error averaged across the batch."""
    if loss_type == "l1":
        return torch.abs(x - x_hat).mean()
    if loss_type == "mse":
        return ((x - x_hat) ** 2).mean()
    raise ValueError(f"Unsupported loss_type: {loss_type!r} (expected 'l1' or 'mse').")


def update_k(k: float, l_real: float, l_fake: float, gamma: float, lambda_k: float) -> float:
    """BEGAN proportional control update with strict clipping to [0, 1]."""
    balance = gamma * l_real - l_fake
    return float(np.clip(k + lambda_k * balance, 0.0, 1.0))


def convergence_measure(l_real: float, l_fake: float, gamma: float) -> float:
    """BEGAN global convergence measure M = L(x) + |gamma * L(x) - L(G(z))|."""
    return float(l_real + abs(gamma * l_real - l_fake))


def snap_synthetic(X_synth: np.ndarray, prep: NSLKDDPreprocessor) -> np.ndarray:
    """Snap continuous synthetic outputs to valid tabular domains.

    - Numeric slice clipped to [scaler_min, scaler_max] (default [0, 1]).
    - Binary slice thresholded at >= 0.5 to {0, 1}.
    - Each one-hot group snapped via argmax to an exact one-hot vector.
    """
    out = np.asarray(X_synth, dtype=np.float32).copy()

    n_s, n_e = prep.numeric_slice_
    out[:, n_s:n_e] = np.clip(out[:, n_s:n_e], prep.scaler_min, prep.scaler_max)

    b_s, b_e = prep.binary_slice_
    out[:, b_s:b_e] = (out[:, b_s:b_e] >= 0.5).astype(np.float32)

    for _, (g_s, g_e) in prep.onehot_groups_.items():
        group = out[:, g_s:g_e]
        snapped = np.zeros_like(group, dtype=np.float32)
        idx = np.argmax(group, axis=1)
        snapped[np.arange(len(out)), idx] = 1.0
        out[:, g_s:g_e] = snapped

    return out


def check_mode_collapse(
    X_real: np.ndarray,
    X_synth: np.ndarray,
    prep: NSLKDDPreprocessor,
    std_ratio_warn: float = 0.15,
    unique_ratio_warn: float = 0.10,
) -> dict[str, Any]:
    """Compute simple mode-collapse diagnostics comparing real vs snapped synthetic data."""
    n_s, n_e = prep.numeric_slice_
    real_std = X_real[:, n_s:n_e].std(axis=0)
    synth_std = X_synth[:, n_s:n_e].std(axis=0)
    active = real_std > 1e-6
    mean_std_ratio = float((synth_std[active] / real_std[active]).mean()) if active.any() else 1.0

    # Unique row fraction (rounded to 4 decimals on numeric + exact bin/ohe)
    rounded = np.round(X_synth, decimals=4)
    n_unique = len(np.unique(rounded, axis=0))
    unique_ratio = float(n_unique / max(len(X_synth), 1))

    # Categorical diversity per one-hot group
    cat_diversity: dict[str, dict[str, int]] = {}
    for col, (g_s, g_e) in prep.onehot_groups_.items():
        real_cats = int(len(np.unique(np.argmax(X_real[:, g_s:g_e], axis=1))))
        synth_cats = int(len(np.unique(np.argmax(X_synth[:, g_s:g_e], axis=1))))
        cat_diversity[col] = {"real_unique": real_cats, "synth_unique": synth_cats}

    warnings: list[str] = []
    if mean_std_ratio < std_ratio_warn:
        warnings.append(
            f"LOW VARIANCE: mean numeric std ratio {mean_std_ratio:.3f} < {std_ratio_warn:.2f} (possible mode collapse)"
        )
    if unique_ratio < unique_ratio_warn:
        warnings.append(
            f"LOW UNIQUENESS: unique synthetic row ratio {unique_ratio:.3f} < {unique_ratio_warn:.2f} (possible mode collapse)"
        )
    for col, info in cat_diversity.items():
        if info["real_unique"] >= 2 and info["synth_unique"] == 1:
            warnings.append(
                f"CATEGORICAL COLLAPSE: {col!r} has only 1 unique synthetic value (real has {info['real_unique']})"
            )

    return {
        "mean_numeric_std_ratio": round(mean_std_ratio, 4),
        "unique_rows": int(n_unique),
        "total_synth_rows": int(len(X_synth)),
        "unique_ratio": round(unique_ratio, 4),
        "categorical_diversity": cat_diversity,
        "warnings": warnings,
        "collapsed_warning": len(warnings) > 0,
    }


def _train_single_began(
    X_class: np.ndarray,
    cfg_began: dict[str, Any],
    device: torch.device,
    seed: int,
    max_epochs: int,
    min_steps_per_epoch: int,
    min_total_steps: int,
) -> tuple[BEGANGenerator, dict[str, Any]]:
    """Train one class-specific BEGAN with minimum update steps enforced."""
    set_seed(seed, include_torch=True)
    input_dim = X_class.shape[1]
    latent_dim = int(cfg_began["latent_dim"])
    d_hidden = list(cfg_began["d_hidden"])
    g_hidden = list(cfg_began["g_hidden"])
    loss_type = str(cfg_began["loss_type"])
    gamma = float(cfg_began["gamma"])
    lambda_k = float(cfg_began["lambda_k"])
    lr = float(cfg_began["lr"])
    threshold = float(cfg_began["convergence_threshold"])
    k = float(cfg_began.get("k_init", 0.0))

    n_samples = len(X_class)
    batch_size = min(int(cfg_began["batch_size"]), n_samples)
    batch_size = max(batch_size, min(int(cfg_began.get("min_batch_size", 8)), n_samples))
    if batch_size < 2:
        raise ValueError(f"Cannot train BEGAN with BatchNorm on fewer than 2 samples (got {n_samples}).")

    steps_per_epoch = max(math.ceil(n_samples / batch_size), min_steps_per_epoch)

    D = BEGANDiscriminator(input_dim, hidden=d_hidden).to(device)
    G = BEGANGenerator(latent_dim, input_dim, hidden=g_hidden).to(device)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr)

    X_tensor = torch.from_numpy(X_class.astype(np.float32)).to(device)
    rng = np.random.default_rng(seed)

    history_m: list[float] = []
    history_lx: list[float] = []
    history_lg: list[float] = []
    history_k: list[float] = []

    total_steps = 0
    stopped_early = False
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        D.train()
        G.train()
        epoch_lx = 0.0
        epoch_lg = 0.0
        epoch_m = 0.0

        for _ in range(steps_per_epoch):
            # Sample mini-batch (with replacement when resampling tiny classes)
            if n_samples >= batch_size:
                idx = rng.choice(n_samples, size=batch_size, replace=False)
            else:
                idx = rng.choice(n_samples, size=batch_size, replace=True)
            real_batch = X_tensor[idx]

            # --- Discriminator step ---
            opt_d.zero_grad()
            z = torch.empty(batch_size, latent_dim, device=device).uniform_(-1.0, 1.0)
            fake_batch = G(z).detach()
            l_real = reconstruction_error(real_batch, D(real_batch), loss_type=loss_type)
            l_fake = reconstruction_error(fake_batch, D(fake_batch), loss_type=loss_type)
            loss_d = l_real - k * l_fake
            loss_d.backward()
            opt_d.step()

            # --- Generator step ---
            opt_g.zero_grad()
            z_g = torch.empty(batch_size, latent_dim, device=device).uniform_(-1.0, 1.0)
            gen_batch = G(z_g)
            l_gen = reconstruction_error(gen_batch, D(gen_batch), loss_type=loss_type)
            l_gen.backward()
            opt_g.step()

            # --- Control parameter k and convergence M ---
            lx_val = float(l_real.detach().item())
            lg_val = float(l_gen.detach().item())
            k = update_k(k, lx_val, lg_val, gamma=gamma, lambda_k=lambda_k)
            m_val = convergence_measure(lx_val, lg_val, gamma=gamma)

            epoch_lx += lx_val
            epoch_lg += lg_val
            epoch_m += m_val
            total_steps += 1

        epoch_lx /= steps_per_epoch
        epoch_lg /= steps_per_epoch
        epoch_m /= steps_per_epoch
        history_lx.append(epoch_lx)
        history_lg.append(epoch_lg)
        history_m.append(epoch_m)
        history_k.append(k)

        if epoch_m < threshold and total_steps >= min_total_steps:
            stopped_early = True
            break

    elapsed = time.perf_counter() - t0
    meta = {
        "seed": seed,
        "real_samples": int(n_samples),
        "batch_size": int(batch_size),
        "steps_per_epoch": int(steps_per_epoch),
        "epochs_run": len(history_m),
        "total_steps": int(total_steps),
        "min_total_steps_required": int(min_total_steps),
        "stopped_early_on_M": stopped_early,
        "convergence_threshold": threshold,
        "final_M": round(history_m[-1], 6),
        "min_M": round(min(history_m), 6),
        "final_lx": round(history_lx[-1], 6),
        "final_lg": round(history_lg[-1], 6),
        "final_k": round(k, 6),
        "train_time_seconds": round(elapsed, 2),
        "history_M": [round(v, 6) for v in history_m],
        "history_lx": [round(v, 6) for v in history_lx],
        "history_lg": [round(v, 6) for v in history_lg],
        "history_k": [round(v, 6) for v in history_k],
    }
    return G, meta


def generate_from_generator(
    G: BEGANGenerator,
    n_rows: int,
    latent_dim: int,
    prep: NSLKDDPreprocessor,
    device: torch.device,
    seed: int,
    batch_size: int = 1024,
) -> np.ndarray:
    """Sample n_rows synthetic records from G and snap categorical/binary/numeric domains."""
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed)
    G.eval()
    chunks: list[np.ndarray] = []
    remaining = n_rows
    with torch.no_grad():
        while remaining > 0:
            cur = min(batch_size, remaining)
            z = torch.empty(cur, latent_dim, device=device).uniform_(-1.0, 1.0, generator=gen_rng)
            out = G(z).cpu().numpy()
            chunks.append(out)
            remaining -= cur
    raw_synth = np.vstack(chunks)
    return snap_synthetic(raw_synth, prep)


def generate_smote_synthetic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    targets: dict[str, int],
    class_to_idx: dict[str, int],
    prep: NSLKDDPreprocessor,
    seed: int = 42,
    k_neighbors: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate fair input-space SMOTE synthetic rows matching BEGAN per-class additions.

    Uses imblearn.over_sampling.SMOTE for every target class (pairing each target class
    with a dummy majority array when oversampling a majority class like binary Normal).
    Snaps one-hot, binary, and numeric domains identically to BEGAN outputs.
    """
    t0 = time.perf_counter()
    synth_X_parts: list[np.ndarray] = []
    synth_y_parts: list[np.ndarray] = []
    per_class_counts: dict[str, int] = {}

    for cls_name, n_add in targets.items():
        if n_add <= 0:
            continue
        cls_idx = class_to_idx[cls_name]
        X_pos = X_train[y_train == cls_idx]
        n_pos = len(X_pos)
        if n_pos < 2:
            raise ValueError(f"SMOTE requires at least 2 real samples for {cls_name!r}, got {n_pos}.")

        eff_k = min(k_neighbors, n_pos - 1)
        # Construct minimal binary problem where positive class is strictly minority
        # so imblearn SMOTE generates exact target n_add synthetic samples for cls_name.
        n_dummy = n_pos + n_add
        X_dummy = np.zeros((n_dummy, X_pos.shape[1]), dtype=np.float32)
        X_pair = np.vstack([X_pos, X_dummy])
        y_pair = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_dummy, dtype=np.int64)])

        smote = SMOTE(
            sampling_strategy={1: n_pos + n_add},
            k_neighbors=eff_k,
            random_state=seed + cls_idx,
        )
        X_res, y_res = smote.fit_resample(X_pair, y_pair)
        # Newly generated rows are appended after the original n_pos + n_dummy rows
        X_new_raw = X_res[len(X_pair) :]
        assert len(X_new_raw) == n_add, f"Expected {n_add} SMOTE rows for {cls_name}, got {len(X_new_raw)}"
        X_new = snap_synthetic(X_new_raw, prep)

        synth_X_parts.append(X_new)
        synth_y_parts.append(np.full(n_add, cls_idx, dtype=np.int64))
        per_class_counts[cls_name] = int(n_add)

    elapsed = time.perf_counter() - t0
    X_synth = np.vstack(synth_X_parts).astype(np.float32)
    y_synth = np.concatenate(synth_y_parts).astype(np.int64)
    meta = {
        "seed": seed,
        "k_neighbors": k_neighbors,
        "per_class_added": per_class_counts,
        "total_added": int(len(X_synth)),
        "train_time_seconds": round(elapsed, 2),
    }
    return X_synth, y_synth, meta


def _save_began_plots(
    task: str,
    class_plots_data: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]],
    out_dir: Path,
    threshold: float,
) -> dict[str, str]:
    """Save convergence M-per-epoch curves and real-vs-synthetic PCA scatter plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cls = len(class_plots_data)

    # 1. Convergence M per epoch
    fig, axes = plt.subplots(1, n_cls, figsize=(5 * n_cls, 4), squeeze=False)
    for ax, (cls_name, _, _, meta) in zip(axes[0], class_plots_data):
        epochs = range(1, len(meta["history_M"]) + 1)
        ax.plot(epochs, meta["history_M"], label="M (convergence)", color="#1f77b4", lw=1.8)
        ax.plot(epochs, meta["history_lx"], label="L(x) real", color="#2ca02c", lw=1.2, alpha=0.8)
        ax.plot(epochs, meta["history_lg"], label="L(G(z)) fake", color="#ff7f0e", lw=1.2, alpha=0.8)
        ax.axhline(threshold, color="#d62728", linestyle="--", lw=1.2, label=f"Target {threshold}")
        ax.set_title(f"{task} | {cls_name} (M={meta['final_M']:.4f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    m_path = out_dir / f"began_convergence_{task}.png"
    fig.savefig(m_path, dpi=130)
    plt.close(fig)

    # 2. Real vs Synthetic PCA 2D scatter
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, n_cls, figsize=(5 * n_cls, 4), squeeze=False)
    for ax, (cls_name, X_real, X_synth, meta) in zip(axes[0], class_plots_data):
        n_r = min(1500, len(X_real))
        n_s = min(1500, len(X_synth))
        r_idx = rng.choice(len(X_real), size=n_r, replace=False)
        s_idx = rng.choice(len(X_synth), size=n_s, replace=False)
        pca = PCA(n_components=2, random_state=42)
        real_2d = pca.fit_transform(X_real[r_idx])
        synth_2d = pca.transform(X_synth[s_idx])
        ax.scatter(real_2d[:, 0], real_2d[:, 1], s=10, alpha=0.45, label=f"Real (n={len(X_real):,})", color="#1f77b4")
        ax.scatter(synth_2d[:, 0], synth_2d[:, 1], s=10, alpha=0.35, label=f"Synthetic (n={len(X_synth):,})", color="#ff7f0e")
        warn_tag = " [WARN]" if meta["collapse"]["collapsed_warning"] else ""
        ax.set_title(f"PCA: {task} | {cls_name}{warn_tag}")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pca_path = out_dir / f"began_pca_{task}.png"
    fig.savefig(pca_path, dpi=130)
    plt.close(fig)

    return {"convergence_plot": str(m_path), "pca_plot": str(pca_path)}


def run_phase2_for_task(
    task: str,
    cfg: dict[str, Any],
    mode: str = "full",
    seed: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Train per-class BEGANs (resumable), generate synthetic data, AND generate fair SMOTE data."""
    if task not in ("multiclass", "binary"):
        raise ValueError(f"Unsupported task: {task!r}")
    ensure_dirs(cfg)
    device = get_device(cfg["project"]["device"])
    eff_seed = int(seed if seed is not None else cfg["project"]["seeds"][0])

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    runs_dir = resolve_path(cfg["paths"]["runs_dir"]) / "phase2"

    prep = NSLKDDPreprocessor.load(models_dir / "preprocessor.joblib")
    splits = np.load(processed_dir / "nsl_kdd_splits.npz")
    X_train = splits["X_train"]
    y_train = splits["y_train_multi"] if task == "multiclass" else splits["y_train_bin"]

    if mode == "quick":
        qcfg = cfg["quick_mode"]
        rng = np.random.default_rng(eff_seed)
        n_sub = min(int(qcfg["train_sample_size"]), len(X_train))
        # Stratified-ish guarantee: keep all U2R if present in multiclass
        if task == "multiclass":
            u2r_idx = np.where(y_train == CLASS_TO_IDX["U2R"])[0]
            other_idx = np.where(y_train != CLASS_TO_IDX["U2R"])[0]
            pick_other = rng.choice(other_idx, size=max(0, n_sub - len(u2r_idx)), replace=False)
            keep_idx = np.concatenate([u2r_idx, pick_other])
        else:
            keep_idx = rng.choice(len(X_train), size=n_sub, replace=False)
        X_train = X_train[keep_idx]
        y_train = y_train[keep_idx]
        targets = dict(qcfg[f"began_{task}_synthetic"])
        max_epochs = int(qcfg["began_max_epochs"])
        min_steps_per_epoch = int(qcfg["began_min_steps_per_epoch"])
        min_total_steps = int(qcfg["began_min_total_steps"])
    else:
        targets = dict(cfg["began"][f"{task}_synthetic"])
        max_epochs = int(cfg["began"]["max_epochs"])
        min_steps_per_epoch = int(cfg["began"]["min_steps_per_epoch"])
        min_total_steps = int(cfg["began"]["min_total_steps"])

    class_to_idx = CLASS_TO_IDX if task == "multiclass" else {"Normal": 0, "Abnormal": 1}
    latent_dim = int(cfg["began"]["latent_dim"])
    g_hidden = list(cfg["began"]["g_hidden"])

    began_out_npz = processed_dir / f"began_{mode}_{task}_seed{eff_seed}.npz"
    smote_out_npz = processed_dir / f"smote_{mode}_{task}_seed{eff_seed}.npz"
    summary_path = runs_dir / f"phase2_{mode}_{task}_seed{eff_seed}.json"

    if not force and began_out_npz.exists() and smote_out_npz.exists() and summary_path.exists():
        print(f"[Phase 2] Resuming from cached artifacts for {mode}/{task} seed={eff_seed}")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    synth_X_parts: list[np.ndarray] = []
    synth_y_parts: list[np.ndarray] = []
    class_summaries: dict[str, Any] = {}
    plot_items: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]] = []

    began_ckpt_dir = models_dir / "began" / mode / task
    began_ckpt_dir.mkdir(parents=True, exist_ok=True)

    for cls_name, n_add in targets.items():
        cls_idx = class_to_idx[cls_name]
        X_real_cls = X_train[y_train == cls_idx]
        ckpt_path = began_ckpt_dir / f"{cls_name}_seed{eff_seed}.pt"
        meta_path = began_ckpt_dir / f"{cls_name}_seed{eff_seed}.json"

        if not force and ckpt_path.exists() and meta_path.exists():
            G = BEGANGenerator(latent_dim, X_train.shape[1], hidden=g_hidden).to(device)
            G.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            print(f"[BEGAN {task}/{cls_name}] Loaded checkpoint ({meta['epochs_run']} ep, M={meta['final_M']:.4f})")
        else:
            print(
                f"[BEGAN {task}/{cls_name}] Training on {len(X_real_cls):,} real rows -> "
                f"+{n_add:,} synthetic (device={device}, max_ep={max_epochs}, min_steps={min_total_steps})..."
            )
            G, meta = _train_single_began(
                X_class=X_real_cls,
                cfg_began=cfg["began"],
                device=device,
                seed=eff_seed + cls_idx,
                max_epochs=max_epochs,
                min_steps_per_epoch=min_steps_per_epoch,
                min_total_steps=min_total_steps,
            )
            torch.save(G.state_dict(), ckpt_path)
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"  done in {meta['train_time_seconds']:.1f}s | epochs={meta['epochs_run']} | "
                f"steps={meta['total_steps']:,} | M={meta['final_M']:.4f} | early_stop={meta['stopped_early_on_M']}"
            )

        X_synth_cls = generate_from_generator(
            G=G,
            n_rows=int(n_add),
            latent_dim=latent_dim,
            prep=prep,
            device=device,
            seed=eff_seed + 1000 + cls_idx,
        )
        collapse = check_mode_collapse(
            X_real=X_real_cls,
            X_synth=X_synth_cls,
            prep=prep,
            std_ratio_warn=float(cfg["began"]["collapse_std_ratio_warn"]),
            unique_ratio_warn=float(cfg["began"]["collapse_unique_ratio_warn"]),
        )
        meta["collapse"] = collapse
        for w in collapse["warnings"]:
            print(f"  WARNING [{task}/{cls_name}]: {w}")

        synth_X_parts.append(X_synth_cls)
        synth_y_parts.append(np.full(int(n_add), cls_idx, dtype=np.int64))
        class_summaries[cls_name] = {k: v for k, v in meta.items() if not k.startswith("history_")}
        plot_items.append((cls_name, X_real_cls, X_synth_cls, meta))

    X_began_synth = np.vstack(synth_X_parts).astype(np.float32)
    y_began_synth = np.concatenate(synth_y_parts).astype(np.int64)
    np.savez_compressed(began_out_npz, X_synth=X_began_synth, y_synth=y_began_synth)

    # Save PCA and convergence plots
    plots = _save_began_plots(task, plot_items, runs_dir, float(cfg["began"]["convergence_threshold"]))

    # Fair input-space SMOTE with exact same per-class counts & snapping
    print(f"[SMOTE {task}] Generating input-space SMOTE matching BEGAN additions: {targets}...")
    X_smote_synth, y_smote_synth, smote_meta = generate_smote_synthetic(
        X_train=X_train,
        y_train=y_train,
        targets=targets,
        class_to_idx=class_to_idx,
        prep=prep,
        seed=eff_seed,
        k_neighbors=int(cfg["classifiers"]["smote"]["k_neighbors"]),
    )
    np.savez_compressed(smote_out_npz, X_synth=X_smote_synth, y_synth=y_smote_synth)
    print(f"  SMOTE done in {smote_meta['train_time_seconds']:.2f}s | added={smote_meta['total_added']:,}")

    summary = {
        "task": task,
        "mode": mode,
        "seed": eff_seed,
        "device": str(device),
        "targets": targets,
        "began_classes": class_summaries,
        "smote": smote_meta,
        "plots": plots,
        "artifacts": {
            "began_npz": str(began_out_npz),
            "smote_npz": str(smote_out_npz),
        },
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    cfg = load_config()
    for task in ("multiclass", "binary"):
        summary = run_phase2_for_task(task=task, cfg=cfg, mode="full")
        print(f"\n=== PHASE 2 COMPLETE: {task.upper()} ===")
        for cls_name, info in summary["began_classes"].items():
            print(
                f"  {cls_name:8s} | real={info['real_samples']:6,d} | +{summary['targets'][cls_name]:6,d} | "
                f"ep={info['epochs_run']:3d} | steps={info['total_steps']:6,d} | M={info['final_M']:.4f} | "
                f"std_ratio={info['collapse']['mean_numeric_std_ratio']:.3f} | "
                f"uniq_ratio={info['collapse']['unique_ratio']:.3f} | "
                f"time={info['train_time_seconds']:.1f}s | warn={info['collapse']['collapsed_warning']}"
            )
        print(f"  Plots: {summary['plots']}")


if __name__ == "__main__":
    main()
