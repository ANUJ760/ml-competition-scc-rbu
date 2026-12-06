# Competition Pipeline Report (ADS-STE-100 Simplified Technical English)

## 1. Purpose

This document describes the machine learning pipeline, the code changes, and the validation and public leaderboard scores for all three submission files.

---

## 2. Quick Summary of All Three Submissions

| Order | Submission File | Method | Local Validation Score (Macro-F1) | Public Score | Status |
|---|---|---|---:|---:|---|
| **First** | `submissions/submission_cv_ensemble.csv` | Initial 5-fold CV GBDT stacker (`gbdt4` + `nested_mult`, before 100%-data refit; later refreshed as CV backup) | `0.88858` (initial CV stacker) | **0.79000** | Baseline ensemble |
| **Second** | `submissions/submission_final.csv` | Converged 5-model stacker (`ensemble_all` + `StandardScaler` + `LogisticRegression` + `nested_logit`) + 50% 100%-data refit | **`0.88921`** (full CV), `0.87559` (`iw10`), `0.80775` (`D9–D10`) | **0.803** | **Best submission** |
| **Third** | `submissions/submission_testlike_reweighted.csv` | Reweighted probability average (`0.8318 LGB + 0.1605 NN + 0.0077 GBDTs`, `argmax`) + 50% parallel CPU/GPU 100%-data refit | `0.88854` (full CV), `0.87561` (`iw10`), `0.81903` (`D9–D10`) | **0.8002** | Lower than second |

**Recommendation:** Select **`submissions/submission_final.csv`** (**`0.803`** public score) as the final competition entry.

---

## 3. Dataset Findings and Shift Analysis

We inspected `train.csv` (`150,000` rows, `23` columns), `test.csv` (`308,267` rows, `22` columns), and `sample_submission.csv` (`120,000` rows).

1. **Incomplete sample file:** `sample_submission.csv` contains only `120,000` IDs (`500000` to `619999`). The full `test.csv` file contains `308,267` IDs (`500000` to `808266`). Every submission in this project predicts all `308,267` rows in the exact ID order of `test.csv`.
2. **No missing values or duplicates:** Both `train.csv` and `test.csv` have `0` missing values and `0` duplicate feature rows.
3. **Class imbalance:** Classes `0` (`32.32%`) and `1` (`47.88%`) make up `80.20%` of the training rows. Minority Class `3` makes up only `0.74%` (`1,103` rows). Because the competition uses **Macro-F1**, each of the `7` classes has equal weight (`1/7`).
4. **Eight noise features:** Features `f04`, `f08`, `f10`, `f12`, `f15`, `f16`, `f17`, and `f20` match standard normal random noise (mean near `0.00`, standard deviation near `1.00`, mutual information `<= 0.0019`, ANOVA `p > 0.06`).
5. **Categorical features:** Features `f11` (`4` unique values) and `f13` (`36` values in train, `37` values in test) are categorical. `701` test rows have `f13` values (`0, 1, 9, 25`) that do not appear in `train.csv`.
6. **Large train-to-test shift:** A 5-fold domain classifier separated `train.csv` from `test.csv` with **`0.9203` ROC-AUC**:
   - `57.61%` of `test.csv` rows have `f18 > -61.95` (above the maximum `f18` value in `train.csv`).
   - `65.79%` of `test.csv` rows have domain probability `P(test) > 0.7820` (above the `99th` percentile of `train.csv`).
   - Category `f11 = 0` drops `27x` from `9.78%` in train to `0.36%` in test. Nearly all Class `3` rows (`1,079` of `1,103`) live in `f11 = 0`.

---

## 4. Pipeline Architecture and Key Changes Made

### Stage 1 — Noise Removal and Feature Engineering (`src/feature_engineering.py`)

We built a fold-safe `FeatureTransformer` that fits all statistics on training folds only:

- **`signal_13`**: Removed the `8` random noise features (`f04, f08, f10, f12, f15, f16, f17, f20`).
  - *Measured effect (80:20 holdout):* XGBoost Macro-F1 increased from `0.83142` to **`0.86442`** (`+0.03300`). CatBoost Macro-F1 increased from `0.82225` to **`0.85317`** (`+0.03092`).
- **`fe_v1`**: Added cluster differences, sums, and ratios (`f07 - f09`, `f07 + f09`, `f07 / (|f09| + 1)`, `f01 + f14`, `f14 - f19`, `f05 - f14`, `f05 + f06`, `f00 - f02`, `f00 - f09`, `f03 - f18`, `f03 + f18`), fold-fitted linear residual `f07_resid_f09`, and categorical pair `f11_f13`.
  - *Measured effect:* XGBoost Macro-F1 increased from `0.86442` to **`0.87416`**.
- **Group statistics (`gs=True`) & numeric copy (`f13_num`)**: Added within-`f11` and within-`f13` centered deviations for key continuous features, plus an integer copy of `f13`.
  - *Measured effect:* XGBoost Macro-F1 increased to **`0.87772`** (`0.87792` with out-of-fold target encoding).
- **`fe_v2`**: Added `7` additional fold-fitted linear residuals (`f01 ~ f14`, `f14 ~ f19`, `f05 ~ f14`, `f05 ~ f06`, `f00 ~ f02`, `f00 ~ f09`, `f01 ~ f19`) and group z-scores across all `11` continuous signal features.
  - *Measured effect:* XGBoost Macro-F1 increased to **`0.88012`** (at `alpha = 0`).

### Stage 2 — Moderate Class Weighting (`alpha = 0.35`)

We tested class weights `w_c = (N / (7 * N_c)) ** alpha` for `alpha` in `{0.0, 0.25, 0.35, 0.5, 1.0}`:

- Full balanced weights (`alpha = 1.0`) hurt generalization, especially on CatBoost (`0.84043` vs `0.87203`).
- Moderate weights (`alpha = 0.35`) gave the best validation Macro-F1 on both XGBoost (**`0.88424`**) and CatBoost (**`0.87203`**).

### Stage 3 — Five Diverse 5-Fold CV Models (25 Folds on RTX 4060)

We trained five diverse 5-fold Stratified CV models (`seed = 42`) and saved all out-of-fold (`*_oof.npy`) and test (`*_test.npy`) probabilities:

| Model ID | Architecture & Device | Feature Set | Class Weight | 5-Fold OOF Macro-F1 | Accuracy |
|---|---|---|---|---:|---:|
| `LGB5CV_fev1_l127_a035` | LightGBM (`device="gpu"`, OpenCL, `num_leaves=127`) | `fe_v1 + gs + f13_num` | `alpha=0.35` | **0.88691** | 0.91985 |
| `XGB5CV_fev2_d7_a035` | XGBoost (`device="cuda"`, `max_depth=7`) | `fe_v2 + gs + f13_num` | `alpha=0.35` | **0.88463** | 0.91701 |
| `CB5CV_fev2_d8_a035` | CatBoost (`task_type="GPU"`, `depth=8`) | `fe_v2 + gs + f13_num` | `alpha=0.35` | **0.88394** | 0.91383 |
| `XGB5CV_fev1_te_d7_a0` | XGBoost (`device="cuda"`, `max_depth=7`) | `fe_v1 + gs + TE + f13_num` | `alpha=0.0` | **0.87894** | 0.91609 |
| `NN5CV_ResNet_fev2_a025` | PyTorch `TabularResNet` (`CUDA`) | `fe_v2` + embeddings | `alpha=0.25` | **0.87011** | 0.90175 |

**Rejected experiments (validated and discarded):**
- **Removing `f18`:** Dropping `f18` reduced XGBoost Macro-F1 from `0.88424` to `0.84826` (and hurt on an out-of-distribution top-30% `f18` split: `0.48939` vs `0.51200`). We kept `f18`.
- **Pseudo-labeling:** Adding `41,759` high-confidence test rows degraded validation Macro-F1 (`0.88147` to `0.88130`), importance-weighted Macro-F1 (`0.87109` to `0.87017`), and `Q4` test-like Macro-F1 (`0.80986` to `0.80943`). We rejected pseudo-labeling.

### Stage 4 — Stacker Fixes, Full-Data Refit, and Reweighting

1. **First submission (`submissions/submission_cv_ensemble.csv`, Public LB = `0.79000`):**
   - Initially generated from the 5-fold CV GBDT stacker (`gbdt4` + `nested_mult`, `0.88858` CV) using unscaled `LogisticRegression(max_iter=500)` without the neural network or 100%-data refit.
2. **Second submission (`submissions/submission_final.csv`, Public LB = `0.803`):**
   - **Fix 1 (Stacker convergence):** Added `StandardScaler()` before `LogisticRegression(C=0.2, max_iter=1000)` on log-probabilities across all `5` models (`ensemble_all`).
   - **Fix 2 (Leakage-free offset tuning):** Calibrated `nested_logit` offsets (`[0.0, -0.0771, 0.1548, 0.4662, 0.3582, 0.1852, -0.0602]`) strictly on 5-fold out-of-fold stacker probabilities. This achieved **`0.889212`** 5-fold nested CV Macro-F1 (`92.12%` accuracy).
   - **Fix 3 (100%-data refit):** Refitted all `5` ensemble models on all `150,000` training rows across `2` seeds on the RTX 4060 (`1363.854 s`, peak VRAM `5985.0 MiB`) and blended `50%` CV stacker + `50%` full-data refit stacker (`96.37%` pre-blend argmax agreement).
3. **Third submission (`submissions/submission_testlike_reweighted.csv`, Public LB = `0.8002`):**
   - Tested convex log-loss probability weights (`[0.0022, 0.0018, 0.8318, 0.0037, 0.1605]`) with standard `argmax` (no `nested_logit` offsets), blended `50%` CV + `50%` parallel CPU/GPU 100%-data refit (`475.371 s`, `24` CPU threads for LightGBM + RTX 4060 CUDA for NN/CB/XGB).

---

## 5. Why Validation (`0.8892`) Differs from Public Score (`0.803`), and Why Submission 2 Beat Submission 3

1. **Why local CV (`0.8892`) is higher than the public score (`0.803`):**
   - Across `10` domain-similarity deciles (`D1` train-like to `D10` test-like), `submission_final.csv` accuracy stays flat (`92.23%` in `D1`, `92.09%` in `D10`), and log-loss stays stable (`0.2497` in `D1`, `0.2466` in `D10`).
   - However, Macro-F1 drops to **`0.7928` (`D9`)** and **`0.8130` (`D10`)** (`D9–D10` combined = **`0.80775`**) because minority classes become very rare (`Class 3` drops to `6–8` rows per decile in `D9–D10`) and Classes `2, 4, 5` lose F1 under distribution shift. Because `65.79%` of `test.csv` lies past the `99th` percentile of training domain probability, `D9–D10` (`0.8078`) matches the public leaderboard (`0.803`).
2. **Why Submission 2 (`0.803`) beat Submission 3 (`0.8002`):**
   - On the `57.61%` of `test.csv` rows with `f18 > -61.95` (out of training range), `NN5CV_ResNet` alone drifts toward Class `1` (`42.76%` Class `0` / `54.02%` Class `1`).
   - Submission 3 gave `NN5CV_ResNet` a direct `16.05%` weight (and `<0.8%` combined to XGBoost + CatBoost).
   - Submission 2's `LogisticRegression` stacker properly filtered out the neural out-of-range drift (`64.41%` Class `0` on out-of-range test rows, matching GBDTs), gave meaningful weights to XGBoost and CatBoost, achieved lower log-loss in every decile `D1–D10`, and improved Class `4` prediction on `test.csv` (`2,341` vs `2,023` rows).

---

## 6. Predicted Class Distribution and Verification

All three submissions passed all integrity checks: `308,267` rows, exact `id,target` header, exact `test.csv` ID order, zero nulls, zero duplicate IDs, and integer targets strictly in `0..6`.

| Class | Train (`150,000`) | OOF (`150,000`) | `submission_final.csv` (`308,267`) | `submission_testlike_reweighted.csv` (`308,267`) |
|---|---:|---:|---:|---:|
| **0** | 32.316% | 32.106% | 53.593% (`165,211`) | 53.013% (`163,421`) |
| **1** | 47.882% | 48.044% | 39.821% (`122,756`) | 40.142% (`123,743`) |
| **2** | 9.301% | 9.288% | 1.341% (`4,135`) | 1.336% (`4,117`) |
| **3** | 0.735% | 0.733% | 0.035% (`108`) | 0.034% (`105`) |
| **4** | 2.387% | 2.441% | 0.759% (`2,341`) | 0.656% (`2,023`) |
| **5** | 4.537% | 4.554% | 0.793% (`2,444`) | 0.788% (`2,429`) |
| **6** | 2.841% | 2.835% | 3.657% (`11,272`) | 4.032% (`12,429`) |


---

## 7. Sequential Code Explanation and Diagrams

This section explains every Python file in `src/` in the exact order that the pipeline runs.

### 7.1 End-to-End Pipeline Flow

```mermaid
flowchart TD
    S1["Stage 1: Verify GPU and Inspect Data (verify_gpu.py, data_analysis.py, eda_deep.py)"]
    S2["Stage 2: Core Helpers and Features (utils.py, validation.py, feature_engineering.py)"]
    S3["Stage 3: Baseline and Ablations (baseline.py, run_phase_d_ablation.py, run_phase_de_fev2_and_tuning.py)"]
    S4["Stage 4: Train Five 5-Fold Models (run_cv_part1.py, run_cv_part2.py)"]
    S5["Stage 5: Stack, Calibrate, and Audit (run_ensemble_eval.py, update_stacker_summary.py, audit_and_shift_diagnostics.py, audit_pipeline.py)"]
    S6["Stage 6: Full-Data Refit and Verify (finalize_submission.py, refit_testlike_parallel.py, verify_final_submission.py)"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

---

### Stage 1 — Hardware Check and Data Analysis

1. **`src/verify_gpu.py`**: Tests real GPU execution before training begins.
   - `query_nvidia_smi()` and `monitor_during()` read GPU memory and GPU load during a synthetic workload.
   - `main()` verifies CUDA on PyTorch and CatBoost, `device="cuda"` on XGBoost, and OpenCL `device="gpu"` vs `cpu` on LightGBM. It saves the results to `logs/gpu_verification.json`.
2. **`src/data_analysis.py`**: Checks the raw CSV files without changing them.
   - `analyze_datasets()` checks row counts, missing values, duplicates, ID overlap between `test.csv` and `sample_submission.csv`, target counts, KS shift statistics, correlations, and trains a 5-fold adversarial LightGBM classifier (`train` vs `test`). It saves `reports/train_adv_oof_prob.npy` and `reports/eda_summary.json`.
3. **`src/eda_deep.py`**: Runs deeper checks on noise and shift.
   - `main()` computes mutual information (`mutual_info_classif`) and one-way ANOVA tests on the `8` noise features (`f04, f08, f10, f12, f15, f16, f17, f20`), checks `id` vs `target`, compares adversarial AUC with `21` vs `13` features, and draws `reports/eda_distributions.png` and `reports/adversarial_prob_hist.png`.
4. **`src/check_shift_f18.py`**: Measures how `f18`, `f03`, `f07`, `f09`, and `f06` relate to `target` across quantiles, and calculates how much of `test.csv` lies outside the training `[min, max]` range (`57.61%` of test has `f18 > max(train)`).
5. **`src/check_data_patterns.py`**: Prints class-conditional means for `signal_13` features and cluster differences (`f07 - f09`, `f01 + f14`, `f03 - f18`), and checks unseen `(f11, f13)` pairs in `test.csv`.

---

### Stage 2 — Core Utilities, Validation, and Feature Engineering

6. **`src/utils.py`**: Shared tools used by all trainers.
   - `track_resources()`: Measures runtime and peak GPU VRAM using `nvidia-smi`.
   - `compute_class_weights()` and `make_sample_weights()`: Computes `w_c = (N / (7 * N_c)) ** alpha` on training labels only.
   - `evaluate_predictions()` and `fast_macro_f1()`: Computes official `sklearn` Macro-F1, confusion matrices, and a fast `np.bincount` Macro-F1 for threshold search.
   - `optimize_probability_multipliers()`: Searches class multipliers to maximize Macro-F1.
   - `log_experiment()`: Appends every run to `logs/experiments.csv`.
7. **`src/validation.py`**: Defines reproducible splits and shift metrics.
   - `get_holdout_split()` and `get_kfold_splits()`: Create stratified `80:20` and `5-fold` splits (`seed = 42`).
   - `compute_density_ratio_weights()`: Converts domain-classifier probabilities into clipped importance weights `w(x)`.
   - `evaluate_shift_segments()`: Reports `iw_macro_f1` and quartile metrics (`Q1_trainlike` to `Q4_testlike`).
8. **`src/feature_engineering.py`**: Creates features without data leakage.

```mermaid
flowchart LR
    RAW["Raw Fold Data (X_tr, X_va, X_te)"] --> BASE["_base_select (signal_13, fe_v1, or fe_v2)"]
    BASE --> FIT["fit on X_tr only (OLS slopes, group means/stds, TE maps)"]
    FIT --> TR["fit_transform_train (OOF target enc + residuals + z-scores)"]
    FIT --> VAL["transform (apply train stats to X_va and X_te)"]
    TR --> CAST["cast_dtypes_for_model (learn train categories, map unseen test to NaN)"]
    VAL --> CAST
```

- `add_domain_interactions()`: Computes cluster differences, sums, ratios, and `f11_f13`.
- `FeatureTransformer`: Fits OLS linear residuals (`fit`), within-`f11` and within-`f13` group means/stds, and optional 5-fold OOF target encoding (`fit_transform_train`) strictly on training rows, then applies those statistics to validation and test rows (`transform`).
- `cast_dtypes_for_model()`: Casts columns for LightGBM/XGBoost (`category` schema learned on train so unseen test categories become `NaN`), CatBoost (`int32`), or numeric (`float32`).

---

### Stage 3 — Baseline Reproduction and Feature/Weight Ablations

9. **`src/baseline.py`**: Reproduces the preliminary `80:20` LightGBM and CatBoost benchmarks (`run_lgb_holdout`, `run_cb_holdout`) and runs the 5-fold LightGBM GPU baseline (`run_lgb_5fold_baseline`, Macro-F1 `0.84410`).
10. **`src/train_xgboost.py`**: Contains `train_xgb_holdout()` and `train_xgb_kfold()`. Trains XGBoost on RTX 4060 (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`), checks the actual booster device, runs nested-CV multiplier checks, and saves `*_oof.npy` and `*_test.npy`.
11. **`src/train_catboost.py`**: Contains `train_cb_holdout()` and `train_cb_kfold()`. Trains CatBoost on RTX 4060 (`task_type="GPU"`, `gpu_ram_part=0.75`) with native `cat_features`, and saves `*_oof.npy` and `*_test.npy`.
12. **`src/train_lightgbm.py`**: Contains `train_lgb_holdout()` and `train_lgb_kfold()`. Trains LightGBM on OpenCL GPU (`device="gpu"`) or CPU, and saves `*_oof.npy` and `*_test.npy`.
13. **`src/train_mlp.py`**: Trains the PyTorch neural network on RTX 4060 CUDA.
    - `ResBlock` and `TabularResNet`: Uses categorical embeddings (`index 0` reserved for unseen categories), `BatchNorm1d`, `SiLU`, `Dropout`, and residual skip connections.
    - `_encode_cats_and_scale()`: Standardizes numerical features using training-fold mean and std, clipped to `[-10, 10]`.
    - `_fit_one_fold()` and `train_mlp_kfold()`: Trains with weighted `CrossEntropyLoss`, `AdamW`, cosine learning-rate decay, and early stopping on Macro-F1.
14. **`src/run_phase_d_ablation.py`**: Runs feature-set ablations (`all_21`, `signal_13`, `fe_v1`, group stats, target encoding), the class-weight `alpha` sweep (`0.0` to `1.0`), adversarial sample-weight tests, and the out-of-distribution `f18` top-30% split.
15. **`src/run_phase_de_fev2_and_tuning.py`**: Tests `fe_v2` vs `fe_v2_nof18int`, tests LightGBM without noise features, and tunes deeper trees (`max_depth=8/9` for XGBoost, `depth=8` for CatBoost, `num_leaves=127` for LightGBM).

---

### Stage 4 — Full 5-Fold Cross-Validation Training

16. **`src/run_cv_part1.py`**: Trains and saves 5-fold CV OOF/test arrays for `NN5CV_ResNet_fev2_a025`, `CB5CV_fev2_d8_a035`, and `XGB5CV_fev2_d7_a035`.
17. **`src/run_cv_part2.py`**: Trains and saves 5-fold CV OOF/test arrays for `XGB5CV_fev1_te_d7_a0` and `LGB5CV_fev1_l127_a035`.

---

### Stage 5 — Ensembling, Threshold Calibration, and Audits

```mermaid
flowchart TD
    M1["XGB5CV_fev2_d7_a035 (OOF and Test)"] --> LOG["Log-Probabilities (35 columns)"]
    M2["XGB5CV_fev1_te_d7_a0 (OOF and Test)"] --> LOG
    M3["LGB5CV_fev1_l127_a035 (OOF and Test)"] --> LOG
    M4["CB5CV_fev2_d8_a035 (OOF and Test)"] --> LOG
    M5["NN5CV_ResNet_fev2_a025 (OOF and Test)"] --> LOG
    LOG --> STACK["StandardScaler + LogisticRegression (C=0.2)"]
    STACK --> OFF["Add OOF Logit Offsets (nested_logit)"]
    OFF --> CV_SUB["CV Stacker Test Probs (50%)"]
    REFIT["100%-Data RTX 4060 Refit (50%)"] --> BLEND["Final Blend -> submission_final.csv"]
    CV_SUB --> BLEND
```

18. **`src/optimize_thresholds.py`**: Implements `optimize_logit_offsets()`, `optimize_weighted_multipliers()`, and `evaluate_postprocessing_nested()` using strict 5-fold nested CV so thresholds never overfit.
19. **`src/ensemble.py`**: Implements `optimize_blend_weights_logloss()`, `rank_average()`, and `run_ensemble_evaluation()`. Compares equal averaging, geometric mean, weighted log-loss averaging, rank averaging, and `StandardScaler + LogisticRegression` stacking.
20. **`src/run_ensemble_eval.py`**: Evaluates `ensemble_all` and `ensemble_gbdt_only` across all aggregators and creates the initial `submissions/submission_cv_ensemble.csv`.
21. **`src/run_multiseed_and_pseudo.py`**: Runs `run_multiseed_check()` (`seeds = [42, 1024, 2026]`, Macro-F1 `0.88134 +/- 0.00061`) and `evaluate_pseudo_labeling()` (which proved pseudo-labeling slightly degraded validation F1).
22. **`src/update_stacker_summary.py`**: Recomputes the converged `StandardScaler + LogisticRegression(C=0.2, max_iter=1000)` stacker (`0.889212` Macro-F1), updates `reports/phase_ef_summary.json`, and refreshes `submissions/submission_cv_ensemble.csv`.
23. **`src/audit_and_shift_diagnostics.py`**: Runs the 10-decile (`D1..D10`) domain-similarity breakdown, importance-weight clipping diagnostics (`ESS` and `iw_f1`), and conditional concept-drift checks (`reports/shift_decile_diagnostics.json`).
24. **`src/audit_pipeline.py`**: Verifies column alignment, dtypes, zero numerical NaNs, unseen category counts, and `[1.0, 1.0]` probability sums across all `5` models (`reports/pipeline_audit.json`).

---

### Stage 6 — Full-Data Refit and Final Submission Verification

25. **`src/predict.py`**: Contains `verify_submission()` and `write_and_verify_submission()`. Enforces all submission checks (`308,267` rows, exact `id,target` header, exact `test.csv` ID order, zero nulls/duplicates, integer targets in `0..6`, and reload check).
26. **`src/finalize_submission.py`**: Produces **`submissions/submission_final.csv`** (Public LB **`0.803`**).
    - `refit_xgb_full()`, `refit_cb_full()`, `refit_lgb_full()`, and `refit_nn_full()` retrain all `5` models on `100%` of `train.csv` (`150,000` rows, `2` seeds each) on the RTX 4060.
    - Blends `50%` 5-fold CV stacker + `50%` full-data refit stacker, applies OOF `nested_logit` offsets, writes `submissions/submission_final.csv`, and saves `models/final_config.json` and `reports/submission_verification.json`.
27. **`src/run_testlike_reweight.py`**: Tests importance-weighted log-loss blends on `Full`, `iw10`, `D8–D10`, `D9–D10`, and `D10` (`reports/testlike_reweight_summary.json`).
28. **`src/refit_testlike_parallel.py`**: Produces **`submissions/submission_testlike_reweighted.csv`** (Public LB **`0.8002`**). Uses `ProcessPoolExecutor` to run `24`-thread CPU LightGBM (`run_cpu_lgb`) in parallel with RTX 4060 GPU `NN`, `CB`, and `XGB` (`run_gpu_models`), cutting refit time from `1363.9 s` to `475.4 s`.
29. **`src/verify_final_submission.py`**: Runs independent integrity checks on `submissions/submission_final.csv` and compares class distributions across `train.csv`, OOF, `submission_cv_ensemble.csv`, and `submission_final.csv` (`reports/final_integrity_and_distributions.json`).
