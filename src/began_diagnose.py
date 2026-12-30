"""BEGAN diagnosis, per-step verification, BatchNorm check, and controlled ablations.

Does NOT touch KDDTest+ anywhere. All selection uses training-data quality metrics
and real validation reconstruction error only.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from src.autoencoder import train_single_autoencoder
from src.began import (
    BEGANDiscriminator,
    BEGANGenerator,
    convergence_measure,
    generate_from_generator,
    reconstruction_error,
    update_k,
)
from src.config import get_device, load_config, resolve_path, set_seed
from src.data import CLASS_TO_IDX
from src.preprocess import NSLKDDPreprocessor


def compute_quality_metrics(
    X_real: np.ndarray,
    X_synth: np.ndarray,
    prep: NSLKDDPreprocessor,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute category coverage, near-duplicate fraction, and numeric mean/std differences."""
    n_s, n_e = prep.numeric_slice_
    real_num = X_real[:, n_s:n_e]
    synth_num = X_synth[:, n_s:n_e]

    mean_abs_diff = float(np.abs(synth_num.mean(axis=0) - real_num.mean(axis=0)).mean())
    max_mean_diff = float(np.abs(synth_num.mean(axis=0) - real_num.mean(axis=0)).max())
    std_abs_diff = float(np.abs(synth_num.std(axis=0) - real_num.std(axis=0)).mean())
    max_std_diff = float(np.abs(synth_num.std(axis=0) - real_num.std(axis=0)).max())

    # Exact duplicate fraction among snapped synthetic rows
    rounded = np.round(X_synth, decimals=4)
    n_unique = len(np.unique(rounded, axis=0))
    exact_dup_frac = float(1.0 - n_unique / max(len(X_synth), 1))

    # Near-duplicate fraction (nearest other synthetic row L2 distance < 0.01 on sample of up to 2000)
    rng = np.random.default_rng(seed)
    n_eval = min(2000, len(X_synth))
    sample = X_synth[rng.choice(len(X_synth), size=n_eval, replace=False)]
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(sample)
    dists, _ = nn.kneighbors(sample)
    nn_dist = dists[:, 1]
    near_dup_frac_001 = float((nn_dist < 0.01).mean())
    near_dup_frac_005 = float((nn_dist < 0.05).mean())

    # Category coverage per nominal one-hot group
    cat_cov: dict[str, dict[str, Any]] = {}
    collapsed_groups = 0
    for col, (g_s, g_e) in prep.onehot_groups_.items():
        real_set = set(np.unique(np.argmax(X_real[:, g_s:g_e], axis=1)).tolist())
        synth_set = set(np.unique(np.argmax(X_synth[:, g_s:g_e], axis=1)).tolist())
        ratio = len(synth_set) / max(len(real_set), 1)
        is_collapsed = len(real_set) >= 2 and len(synth_set) == 1
        if is_collapsed:
            collapsed_groups += 1
        cat_cov[col] = {
            "real_unique": len(real_set),
            "synth_unique": len(synth_set),
            "coverage_ratio": round(ratio, 4),
            "collapsed_to_1": is_collapsed,
        }

    avg_cov = float(np.mean([v["coverage_ratio"] for v in cat_cov.values()]))

    return {
        "n_real": int(len(X_real)),
        "n_synth": int(len(X_synth)),
        "categories": cat_cov,
        "avg_category_coverage": round(avg_cov, 4),
        "collapsed_cat_groups": int(collapsed_groups),
        "exact_duplicate_frac": round(exact_dup_frac, 4),
        "near_dup_frac_l2_0_01": round(near_dup_frac_001, 4),
        "near_dup_frac_l2_0_05": round(near_dup_frac_005, 4),
        "median_nn_l2": round(float(np.median(nn_dist)), 5),
        "numeric_mean_abs_diff": round(mean_abs_diff, 5),
        "numeric_max_mean_diff": round(max_mean_diff, 5),
        "numeric_std_abs_diff": round(std_abs_diff, 5),
        "numeric_max_std_diff": round(max_std_diff, 5),
    }


def _train_began_instrumented(
    X_class: np.ndarray,
    cfg_began: dict[str, Any],
    device: torch.device,
    seed: int,
    gamma: float,
    stop_mode: str,
    max_epochs: int = 250,
    min_total_steps: int = 2000,
    fixed_steps: int = 6000,
    bn_probe_every: int = 500,
) -> tuple[BEGANGenerator, dict[str, Any]]:
    """Train BEGAN recording per-step L(x), L(G(z)), gamma*L(x), k, M, and BatchNorm probes."""
    set_seed(seed, include_torch=True)
    input_dim = X_class.shape[1]
    latent_dim = int(cfg_began["latent_dim"])
    d_hidden = list(cfg_began["d_hidden"])
    g_hidden = list(cfg_began["g_hidden"])
    loss_type = str(cfg_began["loss_type"])
    lambda_k = float(cfg_began["lambda_k"])
    lr = float(cfg_began["lr"])
    threshold = float(cfg_began["convergence_threshold"])
    k = float(cfg_began.get("k_init", 0.0))

    n_samples = len(X_class)
    batch_size = min(int(cfg_began["batch_size"]), n_samples)
    batch_size = max(batch_size, min(int(cfg_began.get("min_batch_size", 8)), n_samples))

    D = BEGANDiscriminator(input_dim, hidden=d_hidden).to(device)
    G = BEGANGenerator(latent_dim, input_dim, hidden=g_hidden).to(device)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr)

    X_tensor = torch.from_numpy(X_class.astype(np.float32)).to(device)
    rng = np.random.default_rng(seed)

    step_lx: list[float] = []
    step_lg: list[float] = []
    step_glx: list[float] = []
    step_k: list[float] = []
    step_m: list[float] = []
    max_k_err = 0.0
    bn_probes: list[dict[str, float]] = []

    steps_per_epoch = max((n_samples + batch_size - 1) // batch_size, int(cfg_began["min_steps_per_epoch"]))
    max_total_steps = fixed_steps if stop_mode == "fixed" else max_epochs * steps_per_epoch

    t0 = time.perf_counter()
    step = 0
    stopped_early = False
    epoch_m_accum = 0.0
    epoch_steps = 0

    while step < max_total_steps:
        step += 1
        D.train()
        G.train()

        idx = rng.choice(n_samples, size=batch_size, replace=(n_samples < batch_size))
        real_batch = X_tensor[idx]

        # D step
        opt_d.zero_grad()
        z = torch.empty(batch_size, latent_dim, device=device).uniform_(-1.0, 1.0)
        fake_batch = G(z).detach()
        l_real = reconstruction_error(real_batch, D(real_batch), loss_type=loss_type)
        l_fake = reconstruction_error(fake_batch, D(fake_batch), loss_type=loss_type)
        loss_d = l_real - k * l_fake
        loss_d.backward()
        opt_d.step()

        # G step
        opt_g.zero_grad()
        z_g = torch.empty(batch_size, latent_dim, device=device).uniform_(-1.0, 1.0)
        gen_batch = G(z_g)
        l_gen = reconstruction_error(gen_batch, D(gen_batch), loss_type=loss_type)
        l_gen.backward()
        opt_g.step()

        lx_val = float(l_real.detach().item())
        lg_val = float(l_gen.detach().item())
        glx_val = gamma * lx_val
        k_prev = k
        k = update_k(k_prev, lx_val, lg_val, gamma=gamma, lambda_k=lambda_k)
        k_expected = float(np.clip(k_prev + lambda_k * (glx_val - lg_val), 0.0, 1.0))
        max_k_err = max(max_k_err, abs(k - k_expected))
        m_val = convergence_measure(lx_val, lg_val, gamma=gamma)

        step_lx.append(lx_val)
        step_lg.append(lg_val)
        step_glx.append(glx_val)
        step_k.append(k)
        step_m.append(m_val)

        # BatchNorm diagnostic probe (train mode vs eval mode vs concatenated shared BN)
        if step == 1 or step % bn_probe_every == 0 or step == max_total_steps:
            with torch.no_grad():
                D.train()
                lx_tr = float(reconstruction_error(real_batch, D(real_batch), loss_type).item())
                lg_tr = float(reconstruction_error(fake_batch, D(fake_batch), loss_type).item())
                # Reset running stats not altered by eval below; measure eval mode
                D.eval()
                lx_ev = float(reconstruction_error(real_batch, D(real_batch), loss_type).item())
                lg_ev = float(reconstruction_error(fake_batch, D(fake_batch), loss_type).item())
                # Shared BN batch over concat([real, fake])
                D.train()
                cat = torch.cat([real_batch, fake_batch], dim=0)
                rec_cat = D(cat)
                lx_cat = float(reconstruction_error(real_batch, rec_cat[:batch_size], loss_type).item())
                lg_cat = float(reconstruction_error(fake_batch, rec_cat[batch_size:], loss_type).item())
                # Compare first Linear output stats of real vs fake vs BN running_mean
                h_real = D.encoder[0](real_batch)
                h_fake = D.encoder[0](fake_batch)
                bn_layer = D.encoder[1]
                rm_diff_real = float((bn_layer.running_mean - h_real.mean(dim=0)).abs().mean().item())
                rm_diff_fake = float((bn_layer.running_mean - h_fake.mean(dim=0)).abs().mean().item())
                D.train()
            bn_probes.append(
                {
                    "step": step,
                    "lx_train_bn": round(lx_tr, 6),
                    "lx_eval_bn": round(lx_ev, 6),
                    "lx_shared_bn": round(lx_cat, 6),
                    "lg_train_bn": round(lg_tr, 6),
                    "lg_eval_bn": round(lg_ev, 6),
                    "lg_shared_bn": round(lg_cat, 6),
                    "bn1_running_vs_real_mean_mae": round(rm_diff_real, 5),
                    "bn1_running_vs_fake_mean_mae": round(rm_diff_fake, 5),
                }
            )

        epoch_m_accum += m_val
        epoch_steps += 1
        if stop_mode == "m_stop" and epoch_steps == steps_per_epoch:
            avg_m = epoch_m_accum / epoch_steps
            epoch_m_accum = 0.0
            epoch_steps = 0
            if avg_m < threshold and step >= min_total_steps:
                stopped_early = True
                break

    elapsed = time.perf_counter() - t0
    meta = {
        "gamma": gamma,
        "stop_mode": stop_mode,
        "steps_run": step,
        "epochs_equiv": round(step / max(steps_per_epoch, 1), 2),
        "stopped_early_on_M": stopped_early,
        "final_lx": round(step_lx[-1], 6),
        "final_lg": round(step_lg[-1], 6),
        "final_glx": round(step_glx[-1], 6),
        "final_k": round(step_k[-1], 6),
        "max_k": round(max(step_k), 6),
        "frac_steps_k_zero": round(float(np.mean(np.array(step_k) == 0.0)), 4),
        "final_M": round(step_m[-1], 6),
        "max_k_update_error": float(max_k_err),
        "train_time_seconds": round(elapsed, 2),
        "bn_probes": bn_probes,
    }
    curves = {
        "lx": step_lx,
        "lg": step_lg,
        "glx": step_glx,
        "k": step_k,
        "m": step_m,
    }
    return G, {"meta": meta, "curves": curves}


def _plot_step_diagnostics(
    title: str,
    curves: dict[str, list[float]],
    threshold: float,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(1, len(curves["lx"]) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(steps, curves["lx"], label="L(x) real", lw=1.0, alpha=0.85)
    axes[0].plot(steps, curves["lg"], label="L(G(z)) fake", lw=1.0, alpha=0.85)
    axes[0].plot(steps, curves["glx"], label="gamma * L(x)", lw=1.2, linestyle="--", color="#2ca02c")
    axes[0].set_ylabel("Recon Error")
    axes[0].set_title(title)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, curves["k"], label="k (equilibrium ctrl)", color="#9467bd", lw=1.2)
    axes[1].set_ylim(-0.02, max(0.2, max(curves["k"]) * 1.15))
    axes[1].set_ylabel("k")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, curves["m"], label="M = L(x) + |gamma*L(x) - L(G(z))|", color="#1f77b4", lw=1.0, alpha=0.9)
    axes[2].axhline(threshold, color="#d62728", linestyle="--", lw=1.2, label=f"Threshold {threshold}")
    axes[2].set_xlabel("Optimizer Step")
    axes[2].set_ylabel("M")
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _plot_pca_grid(
    variant_name: str,
    task: str,
    items: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, len(items), figsize=(5 * len(items), 4), squeeze=False)
    for ax, (cls_name, X_real, X_synth, qm) in zip(axes[0], items):
        r_idx = rng.choice(len(X_real), size=min(1500, len(X_real)), replace=False)
        s_idx = rng.choice(len(X_synth), size=min(1500, len(X_synth)), replace=False)
        pca = PCA(n_components=2, random_state=42)
        r2 = pca.fit_transform(X_real[r_idx])
        s2 = pca.transform(X_synth[s_idx])
        ax.scatter(r2[:, 0], r2[:, 1], s=10, alpha=0.45, label=f"Real ({len(X_real):,})")
        ax.scatter(s2[:, 0], s2[:, 1], s=10, alpha=0.35, label=f"Synth ({len(X_synth):,})")
        ax.set_title(
            f"{variant_name} | {cls_name}\n"
            f"cov={qm['avg_category_coverage']:.2f}, coll={qm['collapsed_cat_groups']}, "
            f"ndup={qm['near_dup_frac_l2_0_01']:.2f}"
        )
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def archive_default_began(cfg: dict[str, Any], seed: int = 42) -> None:
    """Copy existing Phase 2/3 BEGAN + G-AE artifacts under explicit 'default' names."""
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    for task in ("multiclass", "binary"):
        src = processed_dir / f"began_full_{task}_seed{seed}.npz"
        dst = processed_dir / f"began_default_{task}_seed{seed}.npz"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

        src_ae_pt = models_dir / "autoencoders" / "full" / f"G-AE_{task}_seed{seed}.pt"
        src_ae_js = models_dir / "autoencoders" / "full" / f"G-AE_{task}_seed{seed}.json"
        dst_ae_pt = models_dir / "autoencoders" / "full" / f"G-AE_default_{task}_seed{seed}.pt"
        dst_ae_js = models_dir / "autoencoders" / "full" / f"G-AE_default_{task}_seed{seed}.json"
        if src_ae_pt.exists() and not dst_ae_pt.exists():
            shutil.copy2(src_ae_pt, dst_ae_pt)
        if src_ae_js.exists() and not dst_ae_js.exists():
            shutil.copy2(src_ae_js, dst_ae_js)


def main() -> None:
    cfg = load_config()
    device = get_device(cfg["project"]["device"])
    seed = int(cfg["project"]["seeds"][0])

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    diag_dir = resolve_path(cfg["paths"]["runs_dir"]) / "began_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)

    archive_default_began(cfg, seed=seed)

    prep = NSLKDDPreprocessor.load(models_dir / "preprocessor.joblib")
    splits = np.load(processed_dir / "nsl_kdd_splits.npz")
    X_train_all = splits["X_train"]
    y_train_multi = splits["y_train_multi"]
    y_train_bin = splits["y_train_bin"]
    X_val = splits["X_val"]
    y_val_multi = splits["y_val_multi"]
    y_val_bin = splits["y_val_bin"]

    # Variants: change ONE thing at a time relative to BEGAN-default
    variants = [
        {"name": "BEGAN-default", "gamma": 0.5, "stop_mode": "m_stop", "fixed_steps": 6000},
        {"name": "BEGAN-gamma0.7", "gamma": 0.7, "stop_mode": "m_stop", "fixed_steps": 6000},
        {"name": "BEGAN-gamma1.0", "gamma": 1.0, "stop_mode": "m_stop", "fixed_steps": 6000},
        {"name": "BEGAN-fixed6000", "gamma": 0.5, "stop_mode": "fixed", "fixed_steps": 6000},
    ]

    full_results: dict[str, Any] = {
        "seed": seed,
        "device": str(device),
        "note": "KDDTest+ was NEVER read or used during diagnosis or selection.",
        "variants": {},
    }

    latent_dim = int(cfg["began"]["latent_dim"])
    threshold = float(cfg["began"]["convergence_threshold"])

    for var in variants:
        vname = var["name"]
        print(f"\n=== RUNNING VARIANT: {vname} (gamma={var['gamma']}, stop={var['stop_mode']}) ===")
        var_out: dict[str, Any] = {"config": var, "tasks": {}}

        for task in ("multiclass", "binary"):
            targets = dict(cfg["began"][f"{task}_synthetic"])
            y_train = y_train_multi if task == "multiclass" else y_train_bin
            class_to_idx = CLASS_TO_IDX if task == "multiclass" else {"Normal": 0, "Abnormal": 1}

            task_out: dict[str, Any] = {"classes": {}}
            pca_items: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]] = []
            synth_X_parts: list[np.ndarray] = []
            synth_y_parts: list[np.ndarray] = []

            for cls_name, n_add in targets.items():
                cls_idx = class_to_idx[cls_name]
                X_real = X_train_all[y_train == cls_idx]

                G, diag = _train_began_instrumented(
                    X_class=X_real,
                    cfg_began=cfg["began"],
                    device=device,
                    seed=seed + cls_idx,
                    gamma=float(var["gamma"]),
                    stop_mode=str(var["stop_mode"]),
                    max_epochs=int(cfg["began"]["max_epochs"]),
                    min_total_steps=int(cfg["began"]["min_total_steps"]),
                    fixed_steps=int(var["fixed_steps"]),
                    bn_probe_every=500,
                )
                X_synth = generate_from_generator(
                    G=G,
                    n_rows=int(n_add),
                    latent_dim=latent_dim,
                    prep=prep,
                    device=device,
                    seed=seed + 1000 + cls_idx,
                )
                qm = compute_quality_metrics(X_real, X_synth, prep, seed=seed + cls_idx)
                m = diag["meta"]
                print(
                    f"  {task:10s}/{cls_name:8s} | steps={m['steps_run']:5d} | k_end={m['final_k']:.4f} "
                    f"(k_max={m['max_k']:.4f}, k==0:{m['frac_steps_k_zero']*100:5.1f}%) | "
                    f"M={m['final_M']:.4f} | cov={qm['avg_category_coverage']:.3f} | "
                    f"coll_grp={qm['collapsed_cat_groups']} | ndup={qm['near_dup_frac_l2_0_01']:.3f} | "
                    f"mean_d={qm['numeric_mean_abs_diff']:.4f} | std_d={qm['numeric_std_abs_diff']:.4f} | "
                    f"k_err={m['max_k_update_error']:.1e} | {m['train_time_seconds']:.1f}s"
                )

                # Save per-step curves plot for BEGAN-default + tuned diagnostics (all variants for R2L/Normal/etc.)
                curve_path = diag_dir / f"steps_{vname}_{task}_{cls_name}.png"
                _plot_step_diagnostics(
                    title=f"{vname} | {task}/{cls_name} (gamma={var['gamma']}, stop={var['stop_mode']}, steps={m['steps_run']})",
                    curves=diag["curves"],
                    threshold=threshold,
                    out_path=curve_path,
                )

                task_out["classes"][cls_name] = {
                    "train_diag": m,
                    "quality": qm,
                    "step_plot": str(curve_path),
                }
                pca_items.append((cls_name, X_real, X_synth, qm))
                synth_X_parts.append(X_synth)
                synth_y_parts.append(np.full(int(n_add), cls_idx, dtype=np.int64))

            pca_path = diag_dir / f"pca_{vname}_{task}.png"
            _plot_pca_grid(vname, task, pca_items, pca_path)
            task_out["pca_plot"] = str(pca_path)

            # Save synthetic arrays for every variant so chosen tuned variant can be copied cleanly
            var_npz = processed_dir / f"began_{vname}_{task}_seed{seed}.npz"
            np.savez_compressed(
                var_npz,
                X_synth=np.vstack(synth_X_parts).astype(np.float32),
                y_synth=np.concatenate(synth_y_parts).astype(np.int64),
            )
            task_out["npz_path"] = str(var_npz)
            var_out["tasks"][task] = task_out

        # Aggregate selection score (STRICTLY train quality: fewer collapsed groups, higher cat coverage, lower mean/std diff & near-dups)
        all_q = [c["quality"] for t in var_out["tasks"].values() for c in t["classes"].values()]
        var_out["aggregate"] = {
            "total_collapsed_cat_groups": int(sum(q["collapsed_cat_groups"] for q in all_q)),
            "avg_category_coverage": round(float(np.mean([q["avg_category_coverage"] for q in all_q])), 4),
            "avg_near_dup_l2_0_01": round(float(np.mean([q["near_dup_frac_l2_0_01"] for q in all_q])), 4),
            "avg_exact_dup": round(float(np.mean([q["exact_duplicate_frac"] for q in all_q])), 4),
            "avg_numeric_mean_abs_diff": round(float(np.mean([q["numeric_mean_abs_diff"] for q in all_q])), 5),
            "avg_numeric_std_abs_diff": round(float(np.mean([q["numeric_std_abs_diff"] for q in all_q])), 5),
        }
        full_results["variants"][vname] = var_out

    # Rank variants purely on training-data diagnostics (lower collapsed groups first, then higher coverage, then lower mean+std diff)
    ranked = sorted(
        full_results["variants"].items(),
        key=lambda kv: (
            kv[1]["aggregate"]["total_collapsed_cat_groups"],
            -kv[1]["aggregate"]["avg_category_coverage"],
            kv[1]["aggregate"]["avg_numeric_mean_abs_diff"] + kv[1]["aggregate"]["avg_numeric_std_abs_diff"],
        ),
    )
    chosen_name = ranked[0][0]
    all_still_collapsed = all(v["aggregate"]["total_collapsed_cat_groups"] > 0 for v in full_results["variants"].values())
    full_results["selection"] = {
        "chosen_tuned_variant": chosen_name,
        "ranking": [k for k, _ in ranked],
        "any_variant_eliminated_collapse": not all_still_collapsed,
        "note": (
            "No tested variant eliminated categorical collapse completely across all 5 classes."
            if all_still_collapsed
            else f"{chosen_name} eliminated categorical collapse across all 5 classes."
        ),
    }
    print(f"\n=== SELECTED BEGAN-TUNED (train-only diagnostics): {chosen_name} ===")
    print(f"Note: {full_results['selection']['note']}")

    # Save chosen tuned synthetic data under canonical began_tuned_* names & retrain G-AE_tuned
    ae_out_dir = models_dir / "autoencoders" / "full"
    ae_out_dir.mkdir(parents=True, exist_ok=True)
    tuned_ae_summaries: dict[str, Any] = {}
    for task in ("multiclass", "binary"):
        src_npz = processed_dir / f"began_{chosen_name}_{task}_seed{seed}.npz"
        dst_npz = processed_dir / f"began_tuned_{task}_seed{seed}.npz"
        shutil.copy2(src_npz, dst_npz)

        X_began_tuned = np.load(dst_npz)["X_synth"]
        X_tr_aug = np.vstack([X_train_all, X_began_tuned])
        print(f"\n[G-AE_tuned/{task}] Training on {len(X_tr_aug):,} rows (real val={len(X_val):,})...")
        ae_model, ae_meta = train_single_autoencoder(
            X_train=X_tr_aug,
            X_val=X_val,
            y_val_multi=y_val_multi,
            y_val_bin=y_val_bin,
            cfg_ae=cfg["autoencoder"],
            device=device,
            seed=seed,
            variant="G-AE-tuned",
            task=task,
            max_epochs=int(cfg["autoencoder"]["max_epochs"]),
        )
        ae_meta["chosen_began_variant"] = chosen_name
        ckpt_path = ae_out_dir / f"G-AE_tuned_{task}_seed{seed}.pt"
        meta_path = ae_out_dir / f"G-AE_tuned_{task}_seed{seed}.json"
        torch.save(ae_model.state_dict(), ckpt_path)
        meta_path.write_text(json.dumps(ae_meta, indent=2), encoding="utf-8")
        print(
            f"  done in {ae_meta['train_time_seconds']:.1f}s | stop_ep={ae_meta['stop_epoch']} | "
            f"best_ep={ae_meta['best_epoch']} | best_val_mse={ae_meta['best_val_loss']:.6f}"
        )
        tuned_ae_summaries[task] = {k: v for k, v in ae_meta.items() if k not in ("train_losses", "val_losses")}

    full_results["tuned_autoencoders"] = tuned_ae_summaries
    out_json = diag_dir / "began_diagnosis_summary.json"
    out_json.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    print(f"\nSaved full diagnosis summary to: {out_json}")


if __name__ == "__main__":
    main()
