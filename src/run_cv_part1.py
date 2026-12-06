"""Phase D/F Part 1: Train 5-fold CV XGBoost CUDA, CatBoost GPU, and PyTorch TabularResNet CUDA."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_catboost import train_cb_kfold
from train_mlp import train_mlp_kfold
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

    print("=== 1. PyTorch TabularResNet 5-Fold CV (RTX 4060 CUDA) ===")
    r_nn = train_mlp_kfold(
        "NN5CV_ResNet_fev2_a025",
        train,
        test,
        y,
        adv_prob,
        n_splits=5,
        feature_set="fe_v2",
        alpha=0.25,
        epochs=40,
        batch_size=512,
        lr=2e-3,
        hidden=256,
        n_blocks=3,
        dropout=0.2,
        models_dir=models_dir,
        log_path=log_path,
        seed=42,
    )
    summary["NN5CV_ResNet_fev2_a025"] = r_nn
    print(f"  NN5CV: macro_f1={r_nn['metrics']['macro_f1']:.5f}, nested_mult={r_nn['nested_mult_metrics']['macro_f1']:.5f}, "
          f"iw_f1={r_nn['shift_metrics']['iw_macro_f1']:.5f}, t={r_nn['resources']['duration_s']}s")

    print("\n=== 2. CatBoost GPU 5-Fold CV (depth=8, iter=6000, alpha=0.35) ===")
    r_cb = train_cb_kfold(
        "CB5CV_fev2_d8_a035",
        train,
        test,
        y,
        adv_prob,
        n_splits=5,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.35,
        cb_params={"depth": 8, "iterations": 6000, "learning_rate": 0.065, "l2_leaf_reg": 5.0},
        models_dir=models_dir,
        log_path=log_path,
        seed=42,
    )
    summary["CB5CV_fev2_d8_a035"] = r_cb
    print(f"  CB5CV: macro_f1={r_cb['metrics']['macro_f1']:.5f}, nested_mult={r_cb['nested_mult_metrics']['macro_f1']:.5f}, "
          f"iw_f1={r_cb['shift_metrics']['iw_macro_f1']:.5f}, t={r_cb['resources']['duration_s']}s")

    print("\n=== 3. XGBoost CUDA 5-Fold CV (depth=7, fe_v2, alpha=0.35) ===")
    r_xgb = train_xgb_kfold(
        "XGB5CV_fev2_d7_a035",
        train,
        test,
        y,
        adv_prob,
        n_splits=5,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.35,
        xgb_params={"max_depth": 7, "learning_rate": 0.035, "n_estimators": 4500, "min_child_weight": 5.0, "colsample_bytree": 0.75, "reg_lambda": 2.5},
        models_dir=models_dir,
        log_path=log_path,
        seed=42,
    )
    summary["XGB5CV_fev2_d7_a035"] = r_xgb
    print(f"  XGB5CV: macro_f1={r_xgb['metrics']['macro_f1']:.5f}, nested_mult={r_xgb['nested_mult_metrics']['macro_f1']:.5f}, "
          f"iw_f1={r_xgb['shift_metrics']['iw_macro_f1']:.5f}, t={r_xgb['resources']['duration_s']}s")

    (reports_dir / "cv_part1_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved reports/cv_part1_summary.json")


if __name__ == "__main__":
    main()
