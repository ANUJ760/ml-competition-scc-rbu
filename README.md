# ML Competition — GPU-Accelerated Multiclass Classification Pipeline

Reproducible, GPU-accelerated multiclass classification pipeline (`7` classes: `0..6`, evaluated by **Macro-F1**) engineered to handle severe class imbalance, categorical interactions (`f11`, `f13`), random noise feature removal, and strong train-to-test distribution shift (`0.9203` 5-fold adversarial AUC).

---

## Results Summary

| Submission | Pipeline / Method | 5-Fold Nested CV Macro-F1 | Public LB | Status |
|---|---|---:|---:|---|
| `submissions/submission_final.csv` | Converged 5-model `StandardScaler + LogisticRegression` stacker (`ensemble_all`) + `nested_logit` offsets + 50% 100%-data refit | **`0.889212`** | **`0.803`** | **Winning submission** |
| `submissions/submission_testlike_reweighted.csv` | Test-like density-ratio weighted ensemble (`0.8318 LGB + 0.1605 NN + 0.0077 GBDTs`, `argmax`) + 50% 100%-data refit | `0.88854` | `0.8002` | Alternate |
| `submissions/submission_cv_ensemble.csv` | Initial 5-fold CV ensemble backup | `0.88858` | `0.79000` | Baseline ensemble |

For a step-by-step architecture breakdown, diagrams, and file-by-file walkthrough in Simplified Technical English, see [reports/PIPELINE_REPORT_STE.md](reports/PIPELINE_REPORT_STE.md).

---

## Key Technical Decisions

1. **Pure-Noise Removal (`signal_13`)**: Removed `8` standard-normal noise features (`f04`, `f08`, `f10`, `f12`, `f15`, `f16`, `f17`, `f20`), lifting single-split XGBoost Macro-F1 from `0.83142` to `0.86442` (`+0.03300`).
2. **Fold-Safe Domain Features (`fe_v1` & `fe_v2`)**: Added cluster differences/sums/ratios (`f07-f09`, `f01+f14`, `f03-f18`, etc.), fold-fitted OLS residuals, `(f11, f13)` pair interaction, within-group centered deviations/z-scores, and out-of-fold target encoding inside `FeatureTransformer` (`src/feature_engineering.py`).
3. **Moderate Class Weighting (`alpha = 0.35`)**: Tempered inverse-frequency weights `(N / (7 * N_c)) ** alpha` avoided minority-class overfitting compared to balanced `alpha = 1.0`.
4. **5 Diverse Model Families (25 Folds Total)**:
   - `NN5CV_ResNet_fev2_a025` (PyTorch `TabularResNet` with categorical embeddings)
   - `CB5CV_fev2_d8_a035` (CatBoost GPU)
   - `XGB5CV_fev2_d7_a035` (XGBoost CUDA)
   - `XGB5CV_fev1_te_d7_a0` (XGBoost CUDA with `fe_v1` + OOF target encoding)
   - `LGB5CV_fev1_l127_a035` (LightGBM OpenCL GPU)
5. **Converged Stacking & 100%-Data Refit**: A `StandardScaler + LogisticRegression` meta-learner stacked all 5 out-of-fold probability matrices with nested-CV logit-offset optimization, then blended `50%` CV probabilities + `50%` full-data refit probabilities (`src/finalize_submission.py`).

---

## Environment & Hardware

- **Tested GPU / Host**: NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM, CUDA UMD `13.4`), Intel Core i9-14900HX (`32` cores), `15 GiB` RAM, Fedora Linux
- **Python**: `3.14.7`
- **Install dependencies**:

```bash
pip install -r requirements.txt
```

> Place `train.csv` (`150,000` rows) and `test.csv` (`308,267` rows) in the repository root before running any scripts. Note that the competition `sample_submission.csv` only lists `120,000` IDs, while `test.csv` has `308,267` IDs (`500000`–`808266`); every script here predicts all `308,267` rows in exact `test.csv` order.

---

## Quickstart: Reproduce the Winning Submission (`0.803` Public LB)

Run all commands from the repository root:

```bash
# 1. Verify CUDA / OpenCL acceleration across PyTorch, XGBoost, CatBoost, LightGBM
python3 src/verify_gpu.py

# 2. Generate adversarial validation probabilities (reports/train_adv_oof_prob.npy, reports/test_adv_oof_prob.npy)
python3 src/eda_deep.py

# 3. Train all 5 diverse 5-fold CV models (saves OOF/test probabilities under models/)
python3 src/run_cv_part1.py
python3 src/run_cv_part2.py

# 4. Evaluate ensembles & finalize converged StandardScaler+LogReg stacker config
python3 src/run_ensemble_eval.py
python3 src/update_stacker_summary.py

# 5. Refit on 100% of train.csv, blend 50/50 with 5-fold CV, write & verify submissions/submission_final.csv
python3 src/finalize_submission.py
python3 src/verify_final_submission.py
```

---

## Optional Diagnostics, Ablations & Alternate Submissions

```bash
# Exploratory analysis & shift diagnostics
python3 src/data_analysis.py
python3 src/check_shift_f18.py
python3 src/check_data_patterns.py

# Preliminary baselines & systematic Phase D/E ablations
python3 src/baseline.py
python3 src/run_phase_d_ablation.py
python3 src/run_phase_de_fev2_and_tuning.py

# Multi-seed stability, pseudo-labeling check & shift-decile pipeline audit
python3 src/run_multiseed_and_pseudo.py
python3 src/audit_and_shift_diagnostics.py
python3 src/audit_pipeline.py

# Alternate submission: test-like density-ratio reweighted ensemble (Public LB: 0.8002)
python3 src/run_testlike_reweight.py
python3 src/refit_testlike_parallel.py
```

---

## Repository Structure

```text
.
├── README.md                              # Project guide and reproduction commands
├── requirements.txt                       # Exact Python dependencies
├── src/                                   # Clean, modular source code (29 scripts)
│   ├── verify_gpu.py                      # GPU backend sanity check (PyTorch, XGBoost, CatBoost, LightGBM)
│   ├── utils.py                           # Resource monitor (nvidia-smi), Macro-F1 metrics, class weights, logger
│   ├── validation.py                      # Stratified splits, density-ratio weights, shift-segment metrics
│   ├── feature_engineering.py             # Fold-safe FeatureTransformer (signal_13, fe_v1, fe_v2, residuals, TE)
│   ├── data_analysis.py                   # Schema, class imbalance, correlation, and adversarial AUC checks
│   ├── eda_deep.py                        # ANOVA/MI noise diagnosis & adversarial OOF generation
│   ├── check_shift_f18.py                 # Out-of-range shift inspection (f18, f03, f07, f09, f06)
│   ├── check_data_patterns.py             # Class-conditional feature geometry and (f11, f13) pair coverage
│   ├── baseline.py                        # Initial 80:20 benchmarks & 5-fold LightGBM GPU baseline
│   ├── train_lightgbm.py                  # LightGBM OpenCL GPU / CPU trainer
│   ├── train_xgboost.py                   # XGBoost CUDA hist trainer
│   ├── train_catboost.py                  # CatBoost GPU trainer
│   ├── train_mlp.py                       # PyTorch TabularResNet CUDA trainer with embeddings
│   ├── run_phase_d_ablation.py            # Noise removal, class-weight alpha sweep, shift ablations
│   ├── run_phase_de_fev2_and_tuning.py    # fe_v2 evaluation & GBDT hyperparameter tuning
│   ├── run_cv_part1.py                    # 5-fold CV training: TabularResNet, CatBoost GPU, XGBoost fe_v2
│   ├── run_cv_part2.py                    # 5-fold CV training: XGBoost fe_v1+TE, LightGBM fe_v1
│   ├── optimize_thresholds.py             # Nested-CV multiplier and logit-offset optimizers
│   ├── ensemble.py                        # Mean, geometric mean, weighted avg, rank avg, and LogReg stacker
│   ├── run_ensemble_eval.py               # 5-fold ensemble evaluation & CV backup submission
│   ├── run_multiseed_and_pseudo.py        # 3-seed stability check & fold-safe pseudo-labeling test
│   ├── update_stacker_summary.py          # Converged StandardScaler + LogisticRegression nested-CV summary
│   ├── predict.py                         # Strict 7-point submission writer & verifier
│   ├── finalize_submission.py             # 100%-data refit, 50/50 CV blend & submission_final.csv writer
│   ├── verify_final_submission.py         # Class distribution & ID integrity audit across artifacts
│   ├── audit_and_shift_diagnostics.py     # Shift-decile (D1-D10) & importance-weighted evaluation
│   ├── audit_pipeline.py                  # Zero-leakage column/dtype & sample-count audit across all 5 CV models
│   ├── run_testlike_reweight.py           # Test-like density-ratio probability weight optimizer (OOF/CV)
│   └── refit_testlike_parallel.py         # Parallel CPU/GPU full-data refit for submission_testlike_reweighted.csv
├── models/                                # Winning ensemble config (`final_config.json`) & OOF/test arrays (excluded from code zip except config)
├── logs/                                  # `gpu_verification.json`, `experiments.csv`
├── reports/                               # `PIPELINE_REPORT_STE.md`, EDA/ablation/audit JSONs, CSVs, and plots
└── submissions/                           # Competition CSV submissions (excluded from lightweight code zip)
```

---

## Submission Verification Checks

`src/predict.py` and `src/verify_final_submission.py` enforce all required submission invariants:
- Exact header `id,target`
- Exact row count `308,267` matching `test.csv` in identical ID order (`500000`–`808266`)
- Zero missing values, zero duplicate IDs, and integer predictions strictly in `0..6`
