"""Phase D & E: Fast GPU ablations for feature engineering, class weights, and distribution shift."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_catboost import train_cb_holdout
from train_xgboost import train_xgb_holdout
from validation import compute_density_ratio_weights, get_holdout_split


def eval_with_multipliers(res: dict, y_va: np.ndarray, adv_va: np.ndarray) -> dict:
    # Note: to avoid optimistic bias on single split, evaluate raw argmax AND report oracle-mult only as reference
    # (nested CV multipliers will be used in 5-fold CV for true out-of-fold selection)
    return {
        "macro_f1": res["metrics"]["macro_f1"],
        "accuracy": res["metrics"]["accuracy"],
        "iw_macro_f1": res["shift_metrics"]["iw_macro_f1"],
        "Q4_f1": res["shift_metrics"]["segments"]["Q4_testlike"]["macro_f1_present"],
        "per_class_f1": res["metrics"]["per_class_f1"],
        "duration_s": res["resources"]["duration_s"],
        "vram_mb": res["resources"]["peak_vram_mb"],
    }


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    log_path = root / "logs" / "experiments.csv"
    train = pd.read_csv(root / "train.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    adv_prob = np.load(reports_dir / "train_adv_oof_prob.npy")

    tr_idx, va_idx = get_holdout_split(y, test_size=0.2, seed=42)
    summary = {"feature_ablation": {}, "alpha_sweep": {}, "shift_ablation": {}, "ood_f18_split": {}}

    print("=== 1. FEATURE ABLATION (XGBoost GPU CUDA, alpha=0.0) ===")
    feat_configs = [
        ("XGB_ABL_all21_a0", dict(feature_set="all_21", use_group_stats=False, use_target_enc=False, keep_cat_as_num=False)),
        ("XGB_ABL_sig13_a0", dict(feature_set="signal_13", use_group_stats=False, use_target_enc=False, keep_cat_as_num=False)),
        ("XGB_ABL_fev1_a0", dict(feature_set="fe_v1", use_group_stats=False, use_target_enc=False, keep_cat_as_num=False)),
        ("XGB_ABL_fev1_catnum_a0", dict(feature_set="fe_v1", use_group_stats=False, use_target_enc=False, keep_cat_as_num=True)),
        ("XGB_ABL_fev1_gs_a0", dict(feature_set="fe_v1", use_group_stats=True, use_target_enc=False, keep_cat_as_num=False)),
        ("XGB_ABL_fev1_te_a0", dict(feature_set="fe_v1", use_group_stats=False, use_target_enc=True, keep_cat_as_num=False)),
        ("XGB_ABL_fev1_gs_te_a0", dict(feature_set="fe_v1", use_group_stats=True, use_target_enc=True, keep_cat_as_num=True)),
    ]
    for exp_id, kw in feat_configs:
        r = train_xgb_holdout(exp_id, train, y, tr_idx, va_idx, adv_prob, alpha=0.0, log_path=log_path, **kw)
        summary["feature_ablation"][exp_id] = eval_with_multipliers(r, y[va_idx], adv_prob[va_idx])
        print(f"  {exp_id}: f1={r['metrics']['macro_f1']:.5f}, acc={r['metrics']['accuracy']:.5f}, "
              f"iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}, Q4={r['shift_metrics']['segments']['Q4_testlike']['macro_f1_present']:.5f}, "
              f"t={r['resources']['duration_s']}s")

    print("\n=== 2. CATBOOST GPU FEATURE ABLATION (alpha=0.0) ===")
    for exp_id, kw in [
        ("CB_ABL_all21_a0", dict(feature_set="all_21", use_group_stats=False, use_target_enc=False)),
        ("CB_ABL_sig13_a0", dict(feature_set="signal_13", use_group_stats=False, use_target_enc=False)),
        ("CB_ABL_fev1_a0", dict(feature_set="fe_v1", use_group_stats=False, use_target_enc=False)),
        ("CB_ABL_fev1_gs_a0", dict(feature_set="fe_v1", use_group_stats=True, use_target_enc=False)),
    ]:
        r = train_cb_holdout(exp_id, train, y, tr_idx, va_idx, adv_prob, alpha=0.0, log_path=log_path, **kw)
        summary["feature_ablation"][exp_id] = eval_with_multipliers(r, y[va_idx], adv_prob[va_idx])
        print(f"  {exp_id}: f1={r['metrics']['macro_f1']:.5f}, acc={r['metrics']['accuracy']:.5f}, "
              f"iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}, Q4={r['shift_metrics']['segments']['Q4_testlike']['macro_f1_present']:.5f}, "
              f"t={r['resources']['duration_s']}s")

    # Select best feature set for XGBoost & CatBoost from above
    best_xgb_feat_id = max([k for k in summary["feature_ablation"] if k.startswith("XGB_")], key=lambda k: summary["feature_ablation"][k]["macro_f1"])
    best_cb_feat_id = max([k for k in summary["feature_ablation"] if k.startswith("CB_")], key=lambda k: summary["feature_ablation"][k]["macro_f1"])
    print(f"\nBest XGB feature config: {best_xgb_feat_id} | Best CB feature config: {best_cb_feat_id}")

    xgb_best_kw = dict(feat_configs)[best_xgb_feat_id]
    cb_best_kw = {
        "CB_ABL_all21_a0": dict(feature_set="all_21", use_group_stats=False, use_target_enc=False),
        "CB_ABL_sig13_a0": dict(feature_set="signal_13", use_group_stats=False, use_target_enc=False),
        "CB_ABL_fev1_a0": dict(feature_set="fe_v1", use_group_stats=False, use_target_enc=False),
        "CB_ABL_fev1_gs_a0": dict(feature_set="fe_v1", use_group_stats=True, use_target_enc=False),
    }[best_cb_feat_id]

    print("\n=== 3. CLASS WEIGHTING SWEEP (alpha in {0, 0.25, 0.35, 0.5, 1.0}) ===")
    for alpha in [0.0, 0.25, 0.35, 0.5, 1.0]:
        eid = f"XGB_ALPHA_{alpha}"
        r = train_xgb_holdout(eid, train, y, tr_idx, va_idx, adv_prob, alpha=alpha, log_path=log_path, **xgb_best_kw)
        summary["alpha_sweep"][eid] = eval_with_multipliers(r, y[va_idx], adv_prob[va_idx])
        print(f"  {eid}: f1={r['metrics']['macro_f1']:.5f}, iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}, c3={r['metrics']['per_class_f1'][3]:.4f}, c4={r['metrics']['per_class_f1'][4]:.4f}")

    for alpha in [0.0, 0.25, 0.35, 0.5, 1.0]:
        eid = f"CB_ALPHA_{alpha}"
        r = train_cb_holdout(eid, train, y, tr_idx, va_idx, adv_prob, alpha=alpha, log_path=log_path, **cb_best_kw)
        summary["alpha_sweep"][eid] = eval_with_multipliers(r, y[va_idx], adv_prob[va_idx])
        print(f"  {eid}: f1={r['metrics']['macro_f1']:.5f}, iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}, c3={r['metrics']['per_class_f1'][3]:.4f}, c4={r['metrics']['per_class_f1'][4]:.4f}")

    print("\n=== 4. DISTRIBUTION SHIFT ABLATIONS (adv sample weights & f18 ablation) ===")
    iw_weights = compute_density_ratio_weights(adv_prob, len(train), 308267, clip_min=0.2, clip_max=5.0)
    r_iw = train_xgb_holdout(
        "XGB_SHIFT_adv_iw_a035",
        train,
        y,
        tr_idx,
        va_idx,
        adv_prob,
        alpha=0.35,
        log_path=log_path,
        sample_weight_override=iw_weights,
        **xgb_best_kw,
    )
    summary["shift_ablation"]["XGB_SHIFT_adv_iw_a035"] = eval_with_multipliers(r_iw, y[va_idx], adv_prob[va_idx])
    print(f"  XGB_SHIFT_adv_iw_a035: f1={r_iw['metrics']['macro_f1']:.5f}, iw_f1={r_iw['shift_metrics']['iw_macro_f1']:.5f}, Q4={r_iw['shift_metrics']['segments']['Q4_testlike']['macro_f1_present']:.5f}")

    # Test dropping f18 completely on stratified split AND on OOD f18 top-30% split
    train_no_f18 = train.copy()
    train_no_f18["f18"] = 0.0  # neutralize f18 & f18-interactions cleanly
    r_nof18 = train_xgb_holdout(
        "XGB_SHIFT_no_f18_a035",
        train_no_f18,
        y,
        tr_idx,
        va_idx,
        adv_prob,
        alpha=0.35,
        log_path=log_path,
        **xgb_best_kw,
    )
    summary["shift_ablation"]["XGB_SHIFT_no_f18_a035"] = eval_with_multipliers(r_nof18, y[va_idx], adv_prob[va_idx])
    print(f"  XGB_SHIFT_no_f18_a035: f1={r_nof18['metrics']['macro_f1']:.5f}, iw_f1={r_nof18['shift_metrics']['iw_macro_f1']:.5f}, Q4={r_nof18['shift_metrics']['segments']['Q4_testlike']['macro_f1_present']:.5f}")

    # OOD f18 top-30% split: train on bottom 70% of f18, validate on top 30% of f18 (completely above train f18 range!)
    q70 = float(train["f18"].quantile(0.70))
    ood_tr = np.where(train["f18"].to_numpy() <= q70)[0]
    ood_va = np.where(train["f18"].to_numpy() > q70)[0]
    for name, df_use in [("with_f18", train), ("no_f18", train_no_f18)]:
        r_ood = train_xgb_holdout(
            f"XGB_OOD_f18top30_{name}",
            df_use,
            y,
            ood_tr,
            ood_va,
            adv_prob,
            alpha=0.35,
            log_path=log_path,
            **xgb_best_kw,
        )
        # Note: in top 30% of f18, class 3 has very few rows; inspect both all-class and present-class
        present = np.unique(y[ood_va])
        from sklearn.metrics import f1_score
        f1_present = float(f1_score(y[ood_va], np.argmax(r_ood["probs_va"], axis=1), labels=present, average="macro", zero_division=0))
        summary["ood_f18_split"][name] = {
            "macro_f1_all7": r_ood["metrics"]["macro_f1"],
            "macro_f1_present": round(f1_present, 6),
            "accuracy": r_ood["metrics"]["accuracy"],
            "per_class_f1": r_ood["metrics"]["per_class_f1"],
        }
        print(f"  OOD f18 top-30% ({name}): f1_all7={r_ood['metrics']['macro_f1']:.5f}, f1_present={f1_present:.5f}, acc={r_ood['metrics']['accuracy']:.5f}")

    (reports_dir / "phase_d_ablation_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved reports/phase_d_ablation_summary.json")


if __name__ == "__main__":
    main()
