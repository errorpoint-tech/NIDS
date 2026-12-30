# BEGAN-Enhanced Network Intrusion Detection System

Offline reproduction and critical evaluation of **Park et al., "An Enhanced AI-Based Network Intrusion Detection System Using Generative Adversarial Networks" (IEEE IoT Journal 10(3), pp. 2330–2345, Feb 2023)** on **NSL-KDD**.

> **Offline analysis demo only.** No live packet capture and no traffic generation. Every metric in the Streamlit UI, `README.md`, and `REPORT.md` comes directly from saved run files under `artifacts/runs/`.

## Quick Start (Fresh Clone)

### 1. Create virtual environment & install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```
*(For CUDA PyTorch on Windows RTX GPUs, install `torch` with `--index-url https://download.pytorch.org/whl/cu128`. On CPU-only machines, install standard `torch` from PyPI or `--index-url https://download.pytorch.org/whl/cpu`. Note: on Windows machines with Application Control policies blocking freshly downloaded `scikit-learn`/`matplotlib` wheels inside `.venv`, use `python -m venv --system-site-packages .venv` if those packages already work globally.)*

### 2. Run preprocessing (Phase 1 — zero PyTorch required)
Downloads `KDDTrain+` (`125,973` rows) and `KDDTest+` (`22,544` rows) if missing, verifies counts, maps `worm -> DoS` and `su_attempted 2 -> 0`, applies train-only MAD outlier filtering (5% cap), fits `OneHotEncoder` + `MinMaxScaler([0, 1])` with clipping, and saves splits + preprocessor:
```powershell
.\.venv\Scripts\python.exe -m src.preprocess
```

### 3. Run BEGAN diagnosis & ablations (optional, reproduces `BEGAN-default` vs `BEGAN-tuned`)
```powershell
.\.venv\Scripts\python.exe -u -m src.began_diagnose
```

### 4. Run training & evaluation CLI (resumable checkpoints)
```powershell
# Quick smoke test (small subset, few epochs)
.\.venv\Scripts\python.exe -u -m src.cli --dataset nsl-kdd --task all --mode quick --seeds 42

# Full 5-seed benchmark (resumes automatically; pass --force to retrain)
.\.venv\Scripts\python.exe -u -m src.cli --dataset nsl-kdd --task all --mode full --seeds 42,123,2023,7,99 --run-id full_5seed
```

### 5. Run tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
*(24 tests covering schema/unmapped labels, zero-torch Phase 1, `su_attempted 2->0`, `MAD=0`, 5% cap, outlier switch, no test leakage, clipping, BEGAN `k` bounds, snapping, min update steps, frozen AE, reloaded-model prediction equivalence, calibrated SVM labelling, and all 4 Detect examples end-to-end.)*

### 6. Launch Streamlit app
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Pages: **Overview** · **Data** · **Train** (non-blocking background subprocess) · **Results** (CSV export, confusion matrices, separate paper reference column) · **Detect** (4 preset examples, real `KDDTest+` rows, manual entry, CSV upload, CSV export).

## Saved Full 5-Seed Results (`artifacts/runs/full_5seed/results.json`)

- **Binary (`KDDTest+`, `n=22,544`; majority baseline train-class=`43.08%`, test-freq=`56.92%`):**
  - `G-LSTM (tuned)`: **`82.04 ± 0.27%`** Acc, `82.04%` Macro-F1, `3.22%` FPR
  - `DNN-AE (SMOTE)`: **`81.66 ± 2.23%`** Acc, `81.63%` Macro-F1, `2.81%` FPR
  - `CNN-AE (SMOTE)`: **`81.62 ± 1.03%`** Acc, `81.61%` Macro-F1, **`2.63%`** FPR
  - `G-DNN-AE (tuned)`: `80.10 ± 0.39%` Acc (paper ref: `89.8%`)
  - `G-CNN-AE (tuned)`: `79.76 ± 1.07%` Acc (paper ref: `90.3%`)
  - `CNN-AE`: `77.22 ± 0.46%` Acc (paper ref: `86.4%`)
  - `DNN`: `79.87 ± 1.50%` Acc (paper ref: `79.5%`)
- **Multiclass 5-class (`KDDTest+`, `n=22,544`; majority baseline=`43.08%`):**
  - `G-CNN-AE (tuned)`: **`78.16 ± 1.67%`** Acc, `58.67%` Macro-F1, `U2R` R/F1 `17.0/24.4%` (paper ref: `93.2%`)
  - `DNN` *(no AE, no GAN)*: `77.52 ± 0.86%` Acc, **`61.67%` Macro-F1**, `U2R` R/F1 `28.4/41.4%` (paper ref: `79.6%`)
  - `LSTM` *(seq_len=1)*: `76.79 ± 1.02%` Acc, `61.11%` Macro-F1, `U2R` R/F1 `27.8/`**`41.5%`** (paper ref: `82.6%`)
  - `DNN-AE (ClassWeight)`: `75.01 ± 1.31%` Acc, `56.91%` Macro-F1, `U2R` R/F1 **`40.0`**`/26.9%`
  - `DNN-AE (SMOTE)`: `76.08 ± 0.76%` Acc, `57.93%` Macro-F1, `U2R` R/F1 `35.8/35.7%`
  - `G-DNN-AE (tuned)`: `77.03 ± 1.25%` Acc, `57.96%` Macro-F1, `Probe` F1 **`78.3%`** (paper ref: `92.7%`)
  - `CNN-AE`: `75.19 ± 0.99%` Acc, `55.00%` Macro-F1 (paper ref: `88.5%`)

See [REPORT.md](REPORT.md) for the complete tables, rare-attack analysis, and verdict on BEGAN vs Class Weighting vs SMOTE, and [ASSUMPTIONS.md](ASSUMPTIONS.md) for every engineering default.

## Why Results Differ From Park et al. (2023)
1. **Evaluation selection bias (verified in `NIDS.pdf`, p. 2338):** The paper explicitly reports *"the model with the best detection rate in the test data set"* across **100 independent runs**. We report **5-seed mean ± std** with checkpoint selection strictly on **real validation loss** (`KDDTest+` evaluated once).
2. **Unspecified paper details:** `NIDS.pdf` omits `gamma`, `lambda_k`, `lr`, `batch_size`, exact BEGAN loss norm, and the formula for AE "reconstruction accuracy > 0.97".
3. **BEGAN equilibrium & categorical collapse:** Under default `gamma=0.5`, `k` pinned to `0.0` for 65–88% of steps on sparse tabular data, causing categorical collapse across 7/15 one-hot groups. Tuning to `gamma=1.0` improved results across every paired model, though 3 groups remained collapsed and `U2R` leaked invalid `service` categories.
4. **Implementation notes:** `DT` is `sklearn` entropy-based CART (not C4.5); `LSTM` uses `seq_len=1` (NSL-KDD rows are not a true time series).
