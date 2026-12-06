"""Phase D/F Part 2: Train 5-fold CV LightGBM GPU models and second diverse XGBoost CUDA model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_lightgbm import train_lgb_kfold
from train_xgboost import train_xgb_kfold


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    log_path = root / "logs" / "experiments.csv"

    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    adv_prob = np.load(reports_dir / "train_adv_oof_prob.npy")

    summary = {}

    print("=== 1. XGBoost CUDA 5-Fold CV (fe_v1 + gs + te + catnum, alpha=0.0) ===")
    r_xgb2 = train_xgb_kfold(
        "XGB5CV_fev1_te_d7_a0",
        train,
        test,
        y,
        adv_prob,
        n_splits=5,
        feature_set="fe_v1",
        use_group_stats=True,
        use_target_enc=True,
        keep_cat_as_num=True,
        alpha=0.0,
        xgb_params={"max_depth": 7, "learning_rate": 0.035, "n_estimators": 4500, "min_child_weight": 5.0, "colsample_bytree": 0.8, "reg_lambda": 2.0},
        models_dir=models_dir,
        log_path=log_path,
        seed=42,
    )
    summary["XGB5CV_fev1_te_d7_a0"] = r_xgb2
    print(f"  XGB5CV_fev1_te_d7_a0: macro_f1={r_xgb2['metrics']['macro_f1']:.5f}, nested_mult={r_xgb2['nested_mult_metrics']['macro_f1']:.5f}, "
          f"iw_f1={r_xgb2['shift_metrics']['iw_macro_f1']:.5f}, t={r_xgb2['resources']['duration_s']}s")

    print("\n=== 2. LightGBM GPU 5-Fold CV (fe_v1 + gs + catnum, num_leaves=127, alpha=0.35) ===")
    r_lgb1 = train_lgb_kfold(
        "LGB5CV_fev1_l127_a035",
        train,
        test,
        y,
        adv_prob,
        n_splits=5,
        feature_set="fe_v1",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.35,
        device="gpu",
        lgb_params={"num_leaves": 127, "learning_rate": 0.03, "n_estimators": 4000, "min_child_samples": 25, "colsample_bytree": 0.75, "reg_lambda": 3.0},
        models_dir=models_dir,
        log_path=log_path,
        seed=42,
    )
    summary["LGB5CV_fev1_l127_a035"] = r_lgb1
    print(f"  LGB5CV_fev1_l127_a035: macro_f1={r_lgb1['metrics']['macro_f1']:.5f}, nested_mult={r_lgb1['nested_mult_metrics']['macro_f1']:.5f}, "
          f"iw_f1={r_lgb1['shift_metrics']['iw_macro_f1']:.5f}, t={r_lgb1['resources']['duration_s']}s")

    (reports_dir / "cv_part2_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved reports/cv_part2_summary.json")


if __name__ == "__main__":
    main()
