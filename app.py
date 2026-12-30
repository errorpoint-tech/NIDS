"""Streamlit UI for BEGAN-Enhanced NIDS (Park et al., IEEE IoT Journal 10(3), 2023).

Offline analysis demo ONLY — no live packet capture and no traffic generation.
Every metric displayed in this app is read directly from saved run artifacts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.data import BINARY_COLUMNS, CLASS_ORDER, FEATURE_COLUMNS, NOMINAL_COLUMNS
from src.inference import (
    PRESET_EXAMPLES,
    build_presets_dataframe,
    build_record_dataframe,
    load_detect_registry,
    load_real_test_samples,
    predict_records,
)

st.set_page_config(
    page_title="BEGAN-Enhanced NIDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=5)
def _load_json(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _list_saved_runs(runs_dir: Path) -> list[str]:
    if not runs_dir.exists():   
        return []
    out = []
    for child in sorted(runs_dir.iterdir(), reverse=True):
        if child.is_dir() and (child / "results.json").exists():
            out.append(child.name)
    return out


def _render_overview(cfg: dict[str, Any], runs_dir: Path) -> None:
    st.title("🛡️ BEGAN-Enhanced Network Intrusion Detection System")
    st.caption(
        "Offline reproduction & critical evaluation of Park et al., "
        '"An Enhanced AI-Based Network Intrusion Detection System Using Generative Adversarial Networks" '
        "(IEEE IoT Journal 10(3), Feb 2023) on **NSL-KDD**."
    )

    st.info(
        "**Offline analysis demo only.** No live packet capture and no traffic generation. "
        "Every number shown in this app comes directly from saved run files under `artifacts/runs/`."
    )

    col1, col2, col3, col4 = st.columns(4)
    p1 = _load_json(str(resolve_path(cfg["paths"]["processed_dir"]) / "phase1_summary.json"))
    runs = _list_saved_runs(runs_dir)
    if p1:
        col1.metric("KDDTrain+ Rows", f"{p1['raw_counts']['KDDTrain+']:,}")
        col2.metric("KDDTest+ Rows", f"{p1['raw_counts']['KDDTest+']:,}")
        col3.metric("Encoded Features", f"{p1['preprocessor']['n_features_out']}")
    else:
        col1.metric("KDDTrain+ Rows", "—")
        col2.metric("KDDTest+ Rows", "—")
        col3.metric("Encoded Features", "—")
    col4.metric("Saved Runs", str(len(runs)))

    st.subheader("Pipeline Architecture")
    st.code(
        "NSL-KDD (41 features -> drop difficulty -> worm->DoS -> su_attempted 2->0)\n"
        "   │\n"
        "   ├─ Stratified 85/15 Split of KDDTrain+ (KDDTest+ quarantined for final eval)\n"
        "   ├─ Phase 1: MAD Outlier Filter (train only, 5% cap) -> OHE -> MinMax [0,1] + Clip\n"
        "   ├─ Phase 2: Per-Class BEGAN (default γ=0.5 & tuned γ=1.0) + Fair Input-Space SMOTE\n"
        "   ├─ Phase 3: Autoencoders (122->80->50->80->122), val-loss early stop -> Freeze Encoders\n"
        "   └─ Phase 4: 17 Models × 2 Tasks × 5 Seeds (val-loss selection ONLY, plain LinearSVC metrics)",
        language="text",
    )

    if runs:
        latest = _load_json(str(runs_dir / runs[0] / "results.json"))
        if latest:
            st.subheader(f"Headline Findings from Latest Run (`{runs[0]}`)")
            for task in ("binary", "multiclass"):
                if task not in latest["tasks"]:
                    continue
                rows = latest["tasks"][task]["summary_rows"]
                best_acc = max(rows, key=lambda r: r["accuracy_mean"])
                best_mf1 = max(rows, key=lambda r: r["macro_f1_mean"])
                c1, c2, c3 = st.columns(3)
                c1.metric(
                    f"{task.capitalize()} Top Accuracy",
                    f"{best_acc['accuracy_mean']*100:.2f}%",
                    best_acc["model"],
                )
                c2.metric(
                    f"{task.capitalize()} Top Macro-F1",
                    f"{best_mf1['macro_f1_mean']*100:.2f}%",
                    best_mf1["model"],
                )
                maj = latest["tasks"][task]["majority_baseline_train_class_on_test"] * 100
                c3.metric(f"{task.capitalize()} Majority Baseline", f"{maj:.2f}%")

    st.subheader("Key Methodology & Honesty Notes")
    st.markdown(
        """
- **Paper selection bias verified in `NIDS.pdf` (p. 2338):** Park et al. trained each model 100 times and reported the **best test-set accuracy**. We evaluate **5 fixed seeds (`mean ± std`)** and select checkpoints on **real validation loss only**.
- **Fair SMOTE comparison:** Applied in **input space** (before AE encoding) with the **exact same per-class counts** as BEGAN and its own `SMOTE-AE`.
- **LinearSVC vs calibrated probabilities:** All reported SVM metrics come from **plain `LinearSVC`**. `CalibratedClassifierCV` is used **only** for Detect page probabilities.
- **Decision Tree:** `sklearn` entropy-based **CART**, not C4.5.
- **LSTM:** Sequence length `1` (NSL-KDD rows are independent connection records, not a true time series).
- **BEGAN diagnosis:** With `γ=0.5`, `k` pinned to `0.0` on 65–88% of steps and caused categorical collapse. Raising to `γ=1.0` (`BEGAN-tuned`) reduced collapsed groups from **7 → 3**, though no variant eliminated collapse across all 5 classes.
        """
    )


def _render_data(cfg: dict[str, Any], runs_dir: Path) -> None:
    st.title("📊 Data, Augmentation & BEGAN Diagnostics")
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    p1 = _load_json(str(processed_dir / "phase1_summary.json"))
    if not p1:
        st.warning("No Phase 1 summary found. Run `python -m src.preprocess` first.")
        return

    st.subheader("1. Split Counts & Preprocessing Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train (85%)", f"{p1['split_counts']['train_after_outliers']:,}")
    c2.metric("Validation (15%)", f"{p1['split_counts']['val']:,}")
    c3.metric("Test (KDDTest+)", f"{p1['split_counts']['test']:,}")
    su = p1["su_attempted_2_mapped_to_0"]
    c4.metric("su_attempted 2→0", f"tr={su['train']}, val={su['val']}, te={su['test']}")

    st.subheader("2. Class Distribution Before & After Augmentation (Training Split Only)")
    dist_df = pd.DataFrame(p1["class_distribution"]).loc[CLASS_ORDER]
    mc_aug = dict(cfg["began"]["multiclass_synthetic"])
    dist_df["train_plus_BEGAN_or_SMOTE"] = [
        dist_df.loc[c, "train_after_outliers"] + int(mc_aug.get(c, 0)) for c in CLASS_ORDER
    ]
    st.dataframe(dist_df, width="stretch")

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CLASS_ORDER))
    w = 0.28
    ax.bar(x - w, dist_df["train_after_outliers"], w, label="Train (real)")
    ax.bar(x, dist_df["train_plus_BEGAN_or_SMOTE"], w, label="Train + BEGAN / SMOTE (+10k Probe/R2L/U2R)")
    ax.bar(x + w, dist_df["test"], w, label="KDDTest+ (untouched)")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_ylabel("Row Count")
    ax.set_title("5-Class Distribution Before & After Training Augmentation")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    bin_df = pd.DataFrame(p1["binary_distribution"])
    bin_aug = dict(cfg["began"]["binary_synthetic"])
    bin_df["train_plus_BEGAN_or_SMOTE"] = [
        bin_df.loc[c, "train_after_outliers"] + int(bin_aug.get(c, 0)) for c in bin_df.index
    ]
    st.write("**Binary Distribution:**")
    st.dataframe(bin_df, width="stretch")

    st.subheader("3. MAD Outlier Filtering Report & `[0, 1]` Clipping")
    st.caption(
        f"Enabled={p1['outlier_filtering']['enabled']} | "
        f"Threshold=`{p1['outlier_filtering']['mad_multiplier']} * {p1['outlier_filtering']['consistency_constant']} * MAD` | "
        f"Max removal cap=`{p1['outlier_filtering']['max_removal_fraction']*100:.0f}%`"
    )
    st.dataframe(pd.DataFrame(p1["outlier_filtering"]["per_class"]), width="stretch")

    cs = p1.get("clipping_stats", {})
    if cs:
        st.write("**Clipping to `[0, 1]` (using training-fitted MinMaxScaler only):**")
        clip_rows = [{"split": s, **cs[s]} for s in ("train", "val", "test") if s in cs]
        st.dataframe(pd.DataFrame(clip_rows), width="stretch")

    st.subheader("4. BEGAN Diagnosis: PCA & Per-Step Convergence")
    diag_dir = runs_dir / "began_diag"
    diag_json = _load_json(str(diag_dir / "began_diagnosis_summary.json"))
    if diag_json:
        agg_rows = [{"variant": k, **v["aggregate"]} for k, v in diag_json["variants"].items()]
        st.dataframe(pd.DataFrame(agg_rows), width="stretch")
        st.info(
            f"Selected `BEGAN-tuned`: **{diag_json['selection']['chosen_tuned_variant']}** "
            f"(train/val only). {diag_json['selection']['note']}"
        )
        variant = st.selectbox("Inspect BEGAN variant plots", list(diag_json["variants"].keys()))
        task = st.selectbox("Task", ["multiclass", "binary"])
        pca_p = diag_dir / f"pca_{variant}_{task}.png"
        if pca_p.exists():
            st.image(str(pca_p), caption=f"PCA: {variant} ({task})", width="stretch")
        cls_names = list(diag_json["variants"][variant]["tasks"][task]["classes"].keys())
        cls_pick = st.selectbox("Inspect per-step L(x), L(G(z)), γ·L(x), k, M", cls_names)
        step_p = diag_dir / f"steps_{variant}_{task}_{cls_pick}.png"
        if step_p.exists():
            st.image(str(step_p), caption=f"Per-step diagnostics: {variant} | {task}/{cls_pick}", width="stretch")
    else:
        st.info("No BEGAN diagnosis artifacts found under `artifacts/runs/began_diag/`.")


def _render_train(cfg: dict[str, Any], runs_dir: Path) -> None:
    st.title("⚙️ Train (Non-Blocking Background Job)")
    st.caption(
        "Launches `python -m src.cli` as a separate background process so the Streamlit UI **never freezes**. "
        "Checkpoints are resumable — re-running skips completed models/seeds unless **Force retrain** is enabled."
    )

    progress_path = runs_dir / "latest_progress.json"
    log_path = runs_dir / "ui_train.log"

    col_a, col_b, col_c = st.columns(3)
    mode = col_a.radio(
        "Mode",
        ["quick", "full"],
        format_func=lambda m: "Quick mode (small sample, few epochs — smoke test only)" if m == "quick" else "Full mode (config.yaml full dataset & epochs)",
    )
    task = col_b.selectbox("Task", ["all", "multiclass", "binary"])
    default_seeds = ",".join(str(s) for s in (cfg["quick_mode"]["seeds"] if mode == "quick" else cfg["project"]["seeds"]))
    seeds_str = col_c.text_input("Seeds (comma-separated)", value=default_seeds)
    run_id = st.text_input("Run ID (optional)", value=f"ui_{mode}")
    force = st.checkbox("Force retrain (ignore saved checkpoints)", value=False)

    # Check active background process stored in session state
    proc: subprocess.Popen | None = st.session_state.get("train_proc")
    is_running = proc is not None and proc.poll() is None

    b1, b2, b3 = st.columns([1, 1, 2])
    if b1.button("▶️ Start Training", disabled=is_running, type="primary"):
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "src.cli",
            "--dataset",
            "nsl-kdd",
            "--task",
            task,
            "--mode",
            mode,
            "--seeds",
            seeds_str,
        ]
        if run_id.strip():
            cmd.extend(["--run-id", run_id.strip()])
        if force:
            cmd.append("--force")

        runs_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8")
        new_proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        st.session_state["train_proc"] = new_proc
        st.session_state["train_cmd"] = " ".join(cmd)
        st.rerun()

    if b2.button("⏹ Stop Job", disabled=not is_running):
        if proc is not None:
            proc.terminate()
        st.session_state["train_proc"] = None
        st.warning("Training job terminated.")

    if b3.button("🔄 Refresh Status"):
        st.rerun()

    if mode == "quick":
        st.warning("Quick mode uses a small subset and few epochs for pipeline verification only. Do not compare quick metrics against the paper.")

    st.subheader("Live Progress")
    if is_running:
        st.success(f"Running PID `{proc.pid}`: `{st.session_state.get('train_cmd', '')}`")
    prog = _load_json(str(progress_path))
    if prog:
        done = int(prog.get("done", 0))
        total = max(int(prog.get("total", 1)), 1)
        st.progress(min(done / total, 1.0), text=f"{prog.get('status', '').upper()} — {done}/{total} | {prog.get('current', '')}")
    else:
        st.info("No training progress recorded yet.")

    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        st.text_area("Log tail (last 40 lines)", value="\n".join(lines[-40:]), height=260)


def _render_results(runs_dir: Path) -> None:
    st.title("📈 Results & Comparison")
    runs = _list_saved_runs(runs_dir)
    if not runs:
        st.warning("No saved runs found under `artifacts/runs/`. Run Phase 4 or use the Train page first.")
        return

    chosen_run = st.selectbox("Saved Run", runs)
    payload = _load_json(str(runs_dir / chosen_run / "results.json"))
    if not payload:
        st.error("Failed to read results.json.")
        return

    st.caption(
        f"Mode: **`{payload['mode']}`** | Seeds: `{payload['seeds']}` | Device: `{payload['device']}` | "
        f"Created: `{payload['created_at']}`"
    )
    if payload["mode"] == "quick":
        st.warning("This is a **QUICK MODE** smoke run — not full benchmark results.")

    available_tasks = list(payload["tasks"].keys())
    tabs = st.tabs([t.capitalize() for t in available_tasks])
    for tab, task in zip(tabs, available_tasks):
        with tab:
            td = payload["tasks"][task]
            maj_tr = td["majority_baseline_train_class_on_test"] * 100
            maj_te = td["majority_baseline_test_most_frequent"] * 100
            st.markdown(
                f"**Majority-class baseline:** train-majority on test = **`{maj_tr:.2f}%`** | "
                f"test most-frequent = **`{maj_te:.2f}%`**"
            )

            rows = td["summary_rows"]
            disp = []
            for r in rows:
                item = {
                    "Model": r["model"],
                    "Accuracy (%)": f"{r['accuracy_mean']*100:.2f} ± {r['accuracy_std']*100:.2f}",
                    "Macro-F1 (%)": f"{r['macro_f1_mean']*100:.2f} ± {r['macro_f1_std']*100:.2f}",
                    "FPR Normal (%)": round(r["fpr_normal_mean"] * 100, 2),
                    "FPR Macro OvR (%)": round(r["fpr_macro_ovr_mean"] * 100, 2),
                    "Time/seed (s)": r["train_time_mean_s"],
                    "Paper Ref Acc (%) [best of 100]": f"{r['paper_ref_accuracy_pct']:.1f}" if r["paper_ref_accuracy_pct"] is not None else "—",
                }
                if task == "multiclass":
                    for c in ("Probe", "R2L", "U2R"):
                        item[f"{c} R/F1 (%)"] = f"{r[f'{c}_recall_mean']*100:.1f} / {r[f'{c}_f1_mean']*100:.1f}"
                disp.append(item)

            df_disp = pd.DataFrame(disp)
            st.dataframe(df_disp, width="stretch", hide_index=True)

            # CSV export of full numeric summary table
            df_raw = pd.DataFrame(rows)
            st.download_button(
                label=f"⬇️ Export {task} results CSV",
                data=df_raw.to_csv(index=False).encode("utf-8"),
                file_name=f"{chosen_run}_{task}_results.csv",
                mime="text/csv",
            )

            comp_plot = td.get("plots", {}).get("comparison_chart")
            if comp_plot and Path(comp_plot).exists():
                st.image(comp_plot, width="stretch")

            st.subheader("Per-Class Breakdown & Confusion Matrix")
            model_pick = st.selectbox("Select model", list(td["models"].keys()), key=f"res_m_{task}")
            md = td["models"][model_pick]
            pc_df = pd.DataFrame.from_dict(md["per_class"], orient="index")
            pc_df.index.name = "class"
            st.dataframe(pc_df.reset_index(), width="stretch", hide_index=True)

            cm = np.asarray(md["best_val_confusion_matrix"])
            cnames = td["class_names"]
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            im = ax.imshow(cm, cmap="Blues")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_xticks(range(len(cnames)))
            ax.set_yticks(range(len(cnames)))
            ax.set_xticklabels(cnames, rotation=25, ha="right")
            ax.set_yticklabels(cnames)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"{task} | {model_pick} (best val seed={md['summary']['best_val_seed']})")
            th = cm.max() / 2.0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="white" if cm[i, j] > th else "black", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with st.expander("Run Notes & Assumptions"):
        for n in payload.get("notes", []):
            st.markdown(f"- {n}")


def _render_detect(cfg: dict[str, Any]) -> None:
    st.title("🔍 Detect (Offline Single-Record, Examples & CSV)")
    st.caption("Predictions always show what the model **actually predicts**, even if it differs from the intended/true class.")

    try:
        reg = load_detect_registry(cfg, mode="full")
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    c1, c2 = st.columns(2)
    task = c1.selectbox("Task", ["multiclass", "binary"])
    model_names = list(reg[task].keys())
    default_idx = model_names.index("G-CNN-AE (tuned)") if "G-CNN-AE (tuned)" in model_names else 0
    model_name = c2.selectbox("Model (best validation-loss checkpoint)", model_names, index=default_idx)

    source = st.radio(
        "Input source",
        ["Hand-written examples (all 4)", "Single hand-written example", "Real KDDTest+ rows", "Enter a record manually", "Upload CSV"],
        horizontal=True,
    )

    df_in: pd.DataFrame | None = None
    ref_cols: pd.DataFrame | None = None

    if source == "Hand-written examples (all 4)":
        preset_df = build_presets_dataframe()
        df_in = preset_df[FEATURE_COLUMNS]
        ref_cols = preset_df[["example_name", "intended_class", "intended_binary"]]
        st.dataframe(preset_df[["example_name", "intended_class", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "logged_in", "num_failed_logins", "count", "srv_count"]], width="stretch", hide_index=True)

    elif source == "Single hand-written example":
        names = [e["name"] for e in PRESET_EXAMPLES]
        pick = st.selectbox("Example", names)
        ex = next(e for e in PRESET_EXAMPLES if e["name"] == pick)
        st.json(ex["fields"])
        df_in = build_record_dataframe(ex["fields"])
        ref_cols = pd.DataFrame([{"example_name": ex["name"], "intended_class": ex["intended_class"], "intended_binary": ex["intended_binary"]}])

    elif source == "Real KDDTest+ rows":
        samp = load_real_test_samples(cfg)
        if samp.empty:
            st.warning("No saved KDDTest+ sample rows found.")
        else:
            df_in = samp[FEATURE_COLUMNS]
            ref_cols = samp[["raw_label", "true_multi", "true_binary"]]
            st.dataframe(samp[["raw_label", "true_multi", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "count", "srv_count"]], width="stretch", hide_index=True)

    elif source == "Enter a record manually":
        with st.form("manual_record"):
            m1, m2, m3 = st.columns(3)
            protocol = m1.text_input("protocol_type", "tcp")
            service = m2.text_input("service", "http")
            flag = m3.text_input("flag", "SF")
            m4, m5, m6 = st.columns(3)
            src_bytes = m4.number_input("src_bytes", value=230, min_value=0)
            dst_bytes = m5.number_input("dst_bytes", value=4500, min_value=0)
            logged_in = m6.selectbox("logged_in", [0, 1], index=1)
            m7, m8, m9 = st.columns(3)
            count = m7.number_input("count", value=5, min_value=0)
            srv_count = m8.number_input("srv_count", value=5, min_value=0)
            num_failed_logins = m9.number_input("num_failed_logins", value=0, min_value=0)
            m10, m11, m12 = st.columns(3)
            serror_rate = m10.slider("serror_rate", 0.0, 1.0, 0.0)
            rerror_rate = m11.slider("rerror_rate", 0.0, 1.0, 0.0)
            same_srv_rate = m12.slider("same_srv_rate", 0.0, 1.0, 1.0)
            m13, m14, m15 = st.columns(3)
            diff_srv_rate = m13.slider("diff_srv_rate", 0.0, 1.0, 0.0)
            srv_serror_rate = m14.slider("srv_serror_rate", 0.0, 1.0, 0.0)
            dst_host_count = m15.number_input("dst_host_count", value=10, min_value=0, max_value=255)
            submitted = st.form_submit_button("Run Prediction", type="primary")
        if submitted:
            df_in = build_record_dataframe(
                {
                    "protocol_type": protocol,
                    "service": service,
                    "flag": flag,
                    "src_bytes": src_bytes,
                    "dst_bytes": dst_bytes,
                    "logged_in": logged_in,
                    "count": count,
                    "srv_count": srv_count,
                    "num_failed_logins": num_failed_logins,
                    "serror_rate": serror_rate,
                    "rerror_rate": rerror_rate,
                    "same_srv_rate": same_srv_rate,
                    "diff_srv_rate": diff_srv_rate,
                    "srv_serror_rate": srv_serror_rate,
                    "dst_host_count": dst_host_count,
                }
            )

    else:
        up = st.file_uploader("Upload CSV containing the 41 NSL-KDD feature columns", type=["csv"])
        if up is not None:
            df_in = pd.read_csv(up)

    if df_in is not None:
        run_now = source != "Enter a record manually"
        if not run_now or st.button("🔎 Predict", type="primary") or source in ("Hand-written examples (all 4)", "Single hand-written example"):
            try:
                preds, meta = predict_records(df_in, task=task, model_name=model_name, cfg=cfg, mode="full")
                combined = pd.concat([ref_cols.reset_index(drop=True), preds.reset_index(drop=True)], axis=1) if ref_cols is not None else preds

                st.subheader("Predictions")
                if "SVM" in model_name:
                    st.info(f"**Note:** {meta['probability_source']}")
                cs = meta["clipping_stats"]
                if cs["clipped_values"] > 0:
                    st.caption(f"Input clipping applied (`[0, 1]`): {cs['clipped_values']} value(s) across {cs['clipped_rows']} row(s).")

                st.dataframe(combined, width="stretch", hide_index=True)

                # Show probability bar chart for single record
                if len(preds) == 1:
                    pcols = [f"prob_{c}" for c in meta["class_names"]]
                    pvals = [float(preds.iloc[0][pc]) for pc in pcols]
                    fig, ax = plt.subplots(figsize=(6, 2.8))
                    ax.barh(meta["class_names"], pvals, color="#1f77b4")
                    ax.set_xlim(0, 1)
                    ax.set_xlabel("Probability")
                    ax.set_title(f"Predicted: {preds.iloc[0]['predicted_class']} ({preds.iloc[0]['alert_level']})")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                st.download_button(
                    label="⬇️ Export predictions CSV",
                    data=combined.to_csv(index=False).encode("utf-8"),
                    file_name=f"predictions_{task}_{model_name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Prediction error: {exc}")


def main() -> None:
    cfg = load_config()
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])

    st.sidebar.title("🛡️ NIDS-BEGAN")
    st.sidebar.caption("Park et al. (IEEE IoT J. 2023) · NSL-KDD")
    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Data", "Train", "Results", "Detect"],
    )
    st.sidebar.divider()
    st.sidebar.caption("Offline analysis demo · No live packet capture")

    if page == "Overview":
        _render_overview(cfg, runs_dir)
    elif page == "Data":
        _render_data(cfg, runs_dir)
    elif page == "Train":
        _render_train(cfg, runs_dir)
    elif page == "Results":
        _render_results(runs_dir)
    else:
        _render_detect(cfg)


if __name__ == "__main__":
    main()
