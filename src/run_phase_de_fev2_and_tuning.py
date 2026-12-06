"""Phase D/E follow-up: Test fe_v2, LightGBM without noise features, and tuned GBDT hyperparameters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_catboost import train_cb_holdout
from train_lightgbm import train_lgb_holdout
from train_xgboost import train_xgb_holdout
from validation import get_holdout_split


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    log_path = root / "logs" / "experiments.csv"
    train = pd.read_csv(root / "train.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    adv_prob = np.load(reports_dir / "train_adv_oof_prob.npy")
    tr_idx, va_idx = get_holdout_split(y, test_size=0.2, seed=42)

    results = {}

    print("=== 1. FE_V2 & FE_V2_NOF18INT ABLATION (XGBoost GPU, alpha=0.0) ===")
    for exp_id, fs, gs, te, catnum in [
        ("XGB_FEV2_gs_a0", "fe_v2", True, False, False),
        ("XGB_FEV2_gs_catnum_a0", "fe_v2", True, False, True),
        ("XGB_FEV2_nof18int_gs_catnum_a0", "fe_v2_nof18int", True, False, True),
    ]:
        r = train_xgb_holdout(
            exp_id,
            train,
            y,
            tr_idx,
            va_idx,
            adv_prob,
            feature_set=fs,
            use_group_stats=gs,
            use_target_enc=te,
            keep_cat_as_num=catnum,
            alpha=0.0,
            log_path=log_path,
        )
        results[exp_id] = {
            "macro_f1": r["metrics"]["macro_f1"],
            "accuracy": r["metrics"]["accuracy"],
            "iw_f1": r["shift_metrics"]["iw_macro_f1"],
            "Q4_f1": r["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
            "per_class_f1": r["metrics"]["per_class_f1"],
        }
        print(f"  {exp_id}: f1={r['metrics']['macro_f1']:.5f}, acc={r['metrics']['accuracy']:.5f}, "
              f"iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}, Q4={r['shift_metrics']['segments']['Q4_testlike']['macro_f1_present']:.5f}")

    print("\n=== 2. LIGHTGBM GPU ABLATION (all_21 vs signal_13 vs fe_v1 vs fe_v2) ===")
    for exp_id, fs, gs, catnum in [
        ("LGB_ABL_sig13_a0", "signal_13", False, False),
        ("LGB_ABL_fev1_gs_a0", "fe_v1", True, False),
        ("LGB_ABL_fev2_gs_catnum_a0", "fe_v2", True, True),
        ("LGB_ABL_fev2_gs_catnum_a035", "fe_v2", True, True),
    ]:
        alpha = 0.35 if "a035" in exp_id else 0.0
        r = train_lgb_holdout(
            exp_id,
            train,
            y,
            tr_idx,
            va_idx,
            adv_prob,
            feature_set=fs,
            use_group_stats=gs,
            keep_cat_as_num=catnum,
            alpha=alpha,
            device="gpu",
            log_path=log_path,
        )
        results[exp_id] = {
            "macro_f1": r["metrics"]["macro_f1"],
            "accuracy": r["metrics"]["accuracy"],
            "iw_f1": r["shift_metrics"]["iw_macro_f1"],
            "Q4_f1": r["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
            "per_class_f1": r["metrics"]["per_class_f1"],
        }
        print(f"  {exp_id}: f1={r['metrics']['macro_f1']:.5f}, acc={r['metrics']['accuracy']:.5f}, "
              f"iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}, Q4={r['shift_metrics']['segments']['Q4_testlike']['macro_f1_present']:.5f}")

    print("\n=== 3. TUNED HYPERPARAMETERS (XGBoost, CatBoost, LightGBM on fe_v2) ===")
    r_xgb_d8 = train_xgb_holdout(
        "XGB_TUNE_d8_mcw3_a0",
        train,
        y,
        tr_idx,
        va_idx,
        adv_prob,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.0,
        xgb_params={"max_depth": 8, "min_child_weight": 3.0, "colsample_bytree": 0.7, "learning_rate": 0.03, "n_estimators": 4000, "reg_lambda": 3.0},
        log_path=log_path,
    )
    results["XGB_TUNE_d8_mcw3_a0"] = {
        "macro_f1": r_xgb_d8["metrics"]["macro_f1"],
        "accuracy": r_xgb_d8["metrics"]["accuracy"],
        "iw_f1": r_xgb_d8["shift_metrics"]["iw_macro_f1"],
        "Q4_f1": r_xgb_d8["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
    }
    print(f"  XGB_TUNE_d8_mcw3_a0: f1={r_xgb_d8['metrics']['macro_f1']:.5f}, acc={r_xgb_d8['metrics']['accuracy']:.5f}, iw_f1={r_xgb_d8['shift_metrics']['iw_macro_f1']:.5f}")

    r_xgb_d9 = train_xgb_holdout(
        "XGB_TUNE_d9_mcw5_a0",
        train,
        y,
        tr_idx,
        va_idx,
        adv_prob,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.0,
        xgb_params={"max_depth": 9, "min_child_weight": 5.0, "colsample_bytree": 0.65, "learning_rate": 0.03, "n_estimators": 4000, "reg_lambda": 4.0},
        log_path=log_path,
    )
    results["XGB_TUNE_d9_mcw5_a0"] = {
        "macro_f1": r_xgb_d9["metrics"]["macro_f1"],
        "accuracy": r_xgb_d9["metrics"]["accuracy"],
        "iw_f1": r_xgb_d9["shift_metrics"]["iw_macro_f1"],
        "Q4_f1": r_xgb_d9["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
    }
    print(f"  XGB_TUNE_d9_mcw5_a0: f1={r_xgb_d9['metrics']['macro_f1']:.5f}, acc={r_xgb_d9['metrics']['accuracy']:.5f}, iw_f1={r_xgb_d9['shift_metrics']['iw_macro_f1']:.5f}")

    r_cb_d8 = train_cb_holdout(
        "CB_TUNE_d8_6000_a0",
        train,
        y,
        tr_idx,
        va_idx,
        adv_prob,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.0,
        cb_params={"depth": 8, "iterations": 6000, "learning_rate": 0.05, "l2_leaf_reg": 5.0},
        log_path=log_path,
    )
    results["CB_TUNE_d8_6000_a0"] = {
        "macro_f1": r_cb_d8["metrics"]["macro_f1"],
        "accuracy": r_cb_d8["metrics"]["accuracy"],
        "iw_f1": r_cb_d8["shift_metrics"]["iw_macro_f1"],
        "Q4_f1": r_cb_d8["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
    }
    print(f"  CB_TUNE_d8_6000_a0: f1={r_cb_d8['metrics']['macro_f1']:.5f}, acc={r_cb_d8['metrics']['accuracy']:.5f}, iw_f1={r_cb_d8['shift_metrics']['iw_macro_f1']:.5f}")

    r_lgb_127 = train_lgb_holdout(
        "LGB_TUNE_l127_a0",
        train,
        y,
        tr_idx,
        va_idx,
        adv_prob,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.0,
        device="gpu",
        lgb_params={"num_leaves": 127, "min_child_samples": 25, "colsample_bytree": 0.7, "learning_rate": 0.03, "n_estimators": 4000, "reg_lambda": 3.0},
        log_path=log_path,
    )
    results["LGB_TUNE_l127_a0"] = {
        "macro_f1": r_lgb_127["metrics"]["macro_f1"],
        "accuracy": r_lgb_127["metrics"]["accuracy"],
        "iw_f1": r_lgb_127["shift_metrics"]["iw_macro_f1"],
        "Q4_f1": r_lgb_127["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
    }
    print(f"  LGB_TUNE_l127_a0: f1={r_lgb_127['metrics']['macro_f1']:.5f}, acc={r_lgb_127['metrics']['accuracy']:.5f}, iw_f1={r_lgb_127['shift_metrics']['iw_macro_f1']:.5f}")

    (reports_dir / "phase_de_fev2_tuning.json").write_text(json.dumps(results, indent=2))
    print("Saved reports/phase_de_fev2_tuning.json")


if __name__ == "__main__":
    main()
