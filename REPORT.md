# Final Experimental Report: BEGAN-Enhanced NIDS on NSL-KDD

**Reference paper:** Cheolhee Park et al., *"An Enhanced AI-Based Network Intrusion Detection System Using Generative Adversarial Networks,"* IEEE Internet of Things Journal, Vol. 10, No. 3, pp. 2330–2345, Feb. 2023 (`NIDS.pdf`).  
**Run artifact:** `artifacts/runs/full_5seed/results.json` (`17 models × 2 tasks × 5 seeds = 170 runs`, RTX 4060 GPU, `torch 2.11.0+cu128`).

---

## Executive Verdict: Did BEGAN Beat Class Weighting and SMOTE?

**Short answer: No — not consistently, and not on the rarest attack class (`U2R`).**

- **Binary classification:** Fair input-space **SMOTE beat BEGAN** on both autoencoder models (`DNN-AE (SMOTE)` `81.66%` vs `G-DNN-AE (tuned)` `80.10%`; `CNN-AE (SMOTE)` `81.62%` vs `G-CNN-AE (tuned)` `79.76%`) and achieved the **lowest false positive rate (`2.63%`)**. The top overall binary model was **`G-LSTM (tuned)` (`82.04 ± 0.27%`)**, barely ahead of plain `LSTM` (`81.63%`). Class weighting did not help on binary (because train classes are nearly balanced `53.5% / 46.5%`).
- **Multiclass rare-attack detection (`U2R`, only 44 train / 67 test rows):** Both **Class Weighting** (`DNN-AE (ClassWeight)` **`40.0%` recall**, `CNN-AE (ClassWeight)` `33.1%`) and **SMOTE** (`DNN-AE (SMOTE)` **`35.8%` recall / `35.7%` F1**) substantially beat **`BEGAN-tuned`** (`G-DNN-AE` `19.4%` recall, `G-CNN-AE` `17.0%` recall). Plain **`DNN` (`61.67%` Macro-F1, `41.4%` U2R F1)** and plain **`LSTM` (`61.11%` Macro-F1, `41.5%` U2R F1)** outperformed *every* autoencoder-based model on overall Macro-F1 and `U2R` F1.
- **Where BEGAN *did* help:**
  1. **`BEGAN-tuned` (`γ=1.0`) consistently beat `BEGAN-default` (`γ=0.5`)** across all 6 paired comparisons (`+0.11` to `+1.68` pts Acc, up to `+3.43` pts Macro-F1).
  2. **`G-CNN-AE (tuned)`** achieved the highest multiclass **overall accuracy** (`78.16 ± 1.67%`).
  3. **`G-DNN-AE (tuned)`** achieved the highest **`Probe` F1** (`78.3%`).
  4. **`G-LSTM (tuned)`** achieved the highest **`R2L` recall/F1** (`15.4% / 25.5%`) and highest binary accuracy (`82.04%`).

**Bottom line:** On NSL-KDD under a leak-free, validation-selected, 5-seed protocol, **simpler alternatives (balanced class weights, input-space SMOTE, or a plain DNN without an AE/GAN)** match or beat BEGAN on rare-attack Macro-F1 and `U2R` detection at a fraction of the compute cost and complexity.

---

## 1. Data Audit & Preprocessing Findings

- **Exact verified counts:** `KDDTrain+ = 125,973`, `KDDTest+ = 22,544` (Park et al. Table I sums test rows to `22,543`, a 1-row discrepancy vs the standard file).
- **`worm` mapping fix:** Moving `worm` (`0` train, `2` test) from `R2L` to `DoS` matched standard NSL-KDD totals (`test DoS = 7,460`, `R2L = 2,885`, `Probe = 2,421`, `U2R = 67`, `Normal = 9,711`).
- **`su_attempted == 2 -> 0`:** Mapped `49` train, `10` val, `2` test rows.
- **Stratified 85/15 split:** `train = 107,077`, `val = 18,896`, `test = 22,544` (`KDDTest+` untouched until final evaluation).
- **Encoded dimension:** `122` (`32` numeric + `6` binary + `84` one-hot: `protocol_type=3`, `service=70`, `flag=11`).
- **Clipping to `[0, 1]`:** `train=0`, `val=1` value (`1` row), `test=7` values (`6` rows).
- **MAD outlier filtering (`10 * 1.4826 * MAD`, cap `5%`):** Flagged `13.8%–43.4%` of each class across the 4–7 non-zero-MAD columns (25–28 columns had `MAD=0`), so the 5% cap rightly skipped removal for all 5 classes (`0` rows removed).

---

## 2. BEGAN Diagnosis & Autoencoder Results

- **Exact `k` update check:** `max |k_actual - k_expected| = 0.0` across all steps.
- **Why `k` collapsed to `0.0`:** On sparse tabular features, `L(x)` drops rapidly (`~0.015–0.020`) while raw continuous `L(G(z))` stays higher (`~0.030–0.045`). With `γ=0.5`, `γ·L(x) - L(G(z)) < 0` on `65–88%` of steps, pinning `k=0.0` so `L_D = L(x)` stops penalizing fake samples.
- **BatchNorm asymmetry in `D`:** Separate `train()` calls for `D(real)` and `D(fake)` normalize each batch with its own stats and let `D(fake)` overwrite `running_mean`/`running_var` last every step (at `multiclass/R2L` step `500`, `bn1` running mean MAE was `0.0607` vs fake vs `0.1130` vs real).
- **Controlled ablations (train/val only, zero `KDDTest+` usage):**

| Variant | Collapsed Cat Groups | Avg Cat Coverage | Near-Dup (`L2<0.01`) | Mean Abs Diff | Std Abs Diff |
|---|---:|---:|---:|---:|---:|
| `BEGAN-default` (`γ=0.5`, `M<0.058`) | 7 | 0.360 | 0.000 | 0.0407 | 0.1224 |
| `BEGAN-gamma0.7` (`γ=0.7`, `M<0.058`) | 4 | 0.551 | 0.000 | **0.0368** | 0.1053 |
| **`BEGAN-gamma1.0`** (`γ=1.0`, `M<0.058`) | **3** | **0.698** | 0.000 | 0.0413 | **0.0928** |
| `BEGAN-fixed6000` (`γ=0.5`, 6,000 steps) | 9 | 0.324 | 0.026 | 0.0419 | 0.1178 |

- No variant eliminated categorical collapse completely across all 5 classes (`BEGAN-gamma1.0` still collapsed `R2L` `flag` `1/6`, `U2R` `protocol_type` `1/2`, `Normal` `flag` `1/10`, and hallucinated `16/4` `service` values in `U2R`).
- **Autoencoder validation MSE (real `val`, `n=18,896`, seed `42`):**
  - `AE_shared` (real only): `0.000030` (`U2R` `0.001863`, `143.1s`)
  - `G-AE_default` (multiclass / binary): `0.000040` (`U2R` `0.001648`, `167.4s`) / `0.000048` (`187.0s`)
  - `G-AE_tuned` (multiclass / binary): `0.000038` (`673.0s`) / `0.000056` (`788.3s`)
  - `SMOTE-AE` (multiclass / binary): **`0.000029`** (`U2R` `0.000738`, `180.3s`) / **`0.000023`** (`U2R` `0.000525`, `721.8s`)

---

## 3. Full 5-Seed Evaluation (`KDDTest+`, `n=22,544`)

### Binary (Majority baseline: train-class `43.08%`, test-freq `56.92%`)

| Model | Accuracy (%) | Macro-F1 (%) | FPR (%) | Time/seed (s) | Paper Ref Acc (%) |
|---|---:|---:|---:|---:|---:|
| SVM *(plain LinearSVC)* | 75.17 ± 0.00 | 75.12 ± 0.00 | 7.48 | 1.4 | 72.1 |
| DT *(CART entropy)* | 78.72 ± 0.64 | 78.72 ± 0.64 | 7.29 | 1.3 | 81.5 |
| DNN | 79.87 ± 1.50 | 79.87 ± 1.50 | 7.07 | 68.3 | 79.5 |
| CNN | 77.82 ± 0.86 | 77.81 ± 0.87 | 7.12 | 116.2 | 80.5 |
| LSTM *(seq_len=1)* | 81.63 ± 0.84 | 81.62 ± 0.85 | 3.62 | 85.2 | 82.0 |
| DNN-AE | 77.91 ± 0.86 | 77.90 ± 0.87 | 7.39 | 57.1 | 85.5 |
| CNN-AE | 77.22 ± 0.46 | 77.19 ± 0.46 | 6.11 | 60.7 | 86.4 |
| G-LSTM (default) | 81.29 ± 1.13 | 81.29 ± 1.13 | 4.30 | 193.5 | 85.5 |
| G-DNN-AE (default) | 78.42 ± 1.69 | 78.40 ± 1.70 | 6.68 | 351.3 | 89.8 |
| G-CNN-AE (default) | 79.35 ± 1.04 | 79.33 ± 1.04 | 4.91 | 337.2 | 90.3 |
| **G-LSTM (tuned)** | **82.04 ± 0.27** | **82.04 ± 0.27** | 3.22 | 214.0 | 85.5 |
| G-DNN-AE (tuned) | 80.10 ± 0.39 | 80.09 ± 0.40 | 4.81 | 387.6 | 89.8 |
| G-CNN-AE (tuned) | 79.76 ± 1.07 | 79.75 ± 1.06 | 5.76 | 181.9 | 90.3 |
| DNN-AE (ClassWeight) | 77.34 ± 0.64 | 77.33 ± 0.64 | 7.21 | 76.1 | — |
| CNN-AE (ClassWeight) | 76.67 ± 0.38 | 76.64 ± 0.39 | 7.19 | 66.7 | — |
| DNN-AE (SMOTE) | 81.66 ± 2.23 | 81.63 ± 2.24 | 2.81 | 96.4 | — |
| CNN-AE (SMOTE) | 81.62 ± 1.03 | 81.61 ± 1.04 | **2.63** | 142.7 | — |

### Multiclass 5-Class (Majority baseline: `43.08%`)

| Model | Acc (%) | Macro-F1 (%) | Norm FPR (%) | Probe R/F1 (%) | R2L R/F1 (%) | U2R R/F1 (%) | t/seed (s) | Paper Ref Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM *(plain LinearSVC)* | 74.34 ± 0.00 | 49.77 ± 0.00 | 7.22 | 65.9 / 68.7 | 2.2 / 4.2 | 6.0 / 11.1 | 5.1 | 75.4 |
| DT *(CART entropy)* | 76.21 ± 0.94 | 52.62 ± 1.13 | 5.05 | 72.1 / 73.4 | 2.2 / 4.2 | 11.6 / 18.1 | 1.7 | 80.5 |
| **DNN** | 77.52 ± 0.86 | **61.67 ± 1.33** | 6.47 | 71.0 / 74.2 | 14.9 / 24.8 | 28.4 / 41.4 | 149.0 | 79.6 |
| CNN | 75.81 ± 1.22 | 55.57 ± 1.73 | 5.72 | 58.7 / 66.7 | 14.4 / 22.8 | 14.3 / 22.1 | 134.3 | 80.1 |
| LSTM *(seq_len=1)* | 76.79 ± 1.02 | 61.11 ± 1.47 | 6.44 | 72.9 / 74.1 | 13.7 / 23.7 | 27.8 / **41.5** | 135.1 | 82.6 |
| DNN-AE | 73.97 ± 0.56 | 53.66 ± 2.13 | 7.55 | 65.2 / 72.1 | 11.2 / 19.7 | 10.4 / 17.1 | 64.8 | 88.3 |
| CNN-AE | 75.19 ± 0.99 | 55.00 ± 1.28 | 6.10 | 64.8 / 68.7 | 9.3 / 17.0 | 17.6 / 24.7 | 75.4 | 88.5 |
| G-LSTM (default) | 76.83 ± 1.10 | 59.86 ± 1.57 | 5.77 | 72.1 / 74.7 | 12.9 / 22.5 | 24.8 / 35.8 | 226.3 | 87.3 |
| G-DNN-AE (default) | 76.76 ± 0.55 | 54.95 ± 0.59 | 3.94 | 60.9 / 68.0 | 13.0 / 21.8 | 16.1 / 16.9 | 246.0 | 92.7 |
| G-CNN-AE (default) | 77.43 ± 1.14 | 55.24 ± 2.15 | **3.06** | 72.0 / 76.1 | 8.5 / 14.6 | 10.4 / 16.9 | 339.5 | 93.2 |
| G-LSTM (tuned) | 76.94 ± 1.02 | 60.77 ± 0.31 | 6.92 | 75.4 / 75.1 | **15.4 / 25.5** | 26.6 / 36.9 | 361.1 | 87.3 |
| G-DNN-AE (tuned) | 77.03 ± 1.25 | 57.96 ± 1.93 | 5.39 | **75.8 / 78.3** | 11.2 / 19.5 | 19.4 / 26.4 | 386.1 | 92.7 |
| **G-CNN-AE (tuned)** | **78.16 ± 1.67** | 58.67 ± 2.24 | 4.62 | 73.7 / 76.6 | 14.5 / 23.3 | 17.0 / 24.4 | 204.8 | 93.2 |
| DNN-AE (ClassWeight) | 75.01 ± 1.31 | 56.91 ± 2.00 | 7.11 | 66.4 / 71.2 | 14.0 / 24.4 | **40.0** / 26.9 | 94.8 | — |
| CNN-AE (ClassWeight) | 77.16 ± 0.80 | 58.06 ± 1.15 | 3.49 | 65.9 / 72.7 | 12.7 / 22.4 | 33.1 / 27.7 | 103.5 | — |
| DNN-AE (SMOTE) | 76.08 ± 0.76 | 57.93 ± 0.67 | 4.75 | 64.3 / 69.7 | 10.3 / 18.2 | 35.8 / 35.7 | 74.7 | — |
| CNN-AE (SMOTE) | 75.40 ± 0.64 | 54.73 ± 0.86 | 5.74 | 63.0 / 68.8 | 11.3 / 19.9 | 20.6 / 20.2 | 86.0 | — |

---

## 4. Hand-Written Detect Example Predictions (Actual Model Outputs)

| Example | Intended | `G-CNN-AE (tuned)` | `DNN` | `SVM` *(cal. probs)* | `G-LSTM (tuned)` *(bin)* |
|---|---|---|---|---|---|
| Web browsing | Normal | `Normal` (`1.000`) | `Normal` (`0.985`) | `Normal` (`1.000`) | `Normal` (`1.000`) |
| SYN flood pattern | DoS | `Probe` (`0.773`) | `DoS` (`0.998`) | `DoS` (`0.725`) | `Abnormal` (`1.000`) |
| Port scan pattern | Probe | `Probe` (`1.000`) | `Probe` (`1.000`) | `Normal` (`0.565`) | `Abnormal` (`1.000`) |
| Password guessing | R2L | `Normal` (`0.999`) | `Normal` (`0.873`) | `Normal` (`0.998`) | `Normal` (`0.730`) |

All models miss the sparse `Password guessing` illustration (predicting `Normal`), reflecting the low `R2L` recall (`2%–15%`) across `KDDTest+` under shift between training (`warezclient`-heavy) and test (`guess_passwd`/`warezmaster`/`snmpguess`-heavy) R2L subtypes.

---

## 5. Key Reasons Results Differ From Park et al. (2023)

1. **Test-set best-of-100 selection:** Verbatim from `NIDS.pdf` p. 2338: *"we independently trained each model 100 times and displayed the results for the model with the best detection rate in the test data set."* Our numbers are 5-seed means selected strictly on validation loss.
2. **Unspecified hyperparameters:** The paper omits `gamma`, `lambda_k`, Adam `lr`, `batch_size`, exact BEGAN loss norm, and the definition of AE "reconstruction accuracy > 0.97".
3. **Tabular GAN collapse:** Separate BatchNorm stats in `D` and `k` pinning at `0.0` degrade synthetic categorical fidelity compared to image-domain BEGAN.
4. **Future improvements:** Conditional tabular GANs (e.g., CTGAN / TVAE) with proper discrete Gumbel-Softmax outputs and shared/LayerNorm critics would be a stronger test of generative augmentation than vanilla BEGAN with BatchNorm.
