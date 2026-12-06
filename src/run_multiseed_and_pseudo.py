"""Phase E/F: Multi-seed stability validation, leakage-free pseudo-labeling test, and full ensemble analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ensemble import run_ensemble_evaluation
from feature_engineering import FeatureTransformer, cast_dtypes_for_model
from train_xgboost import train_xgb_holdout
from utils import (
    compute_class_weights,
    evaluate_predictions,
    log_experiment,
    make_sample_weights,
    track_resources,
)
from validation import evaluate_shift_segments, get_holdout_split


def run_multiseed_check(train_df: pd.DataFrame, y: np.ndarray, adv_prob: np.ndarray, log_path: Path) -> dict:
    seeds = [42, 1024, 2026]
    f1s, accs, iwf1s = [], [], []
    per_seed = {}
    for s in seeds:
        tr_idx, va_idx = get_holdout_split(y, test_size=0.2, seed=s)
        r = train_xgb_holdout(
            f"MULTISEED_XGB_s{s}",
            train_df,
            y,
            tr_idx,
            va_idx,
            adv_prob,
            feature_set="fe_v2",
            use_group_stats=True,
            keep_cat_as_num=True,
            alpha=0.35,
            xgb_params={"max_depth": 7, "learning_rate": 0.035, "n_estimators": 4500, "min_child_weight": 5.0, "colsample_bytree": 0.75, "reg_lambda": 2.5},
            log_path=log_path,
            seed=s,
        )
        f1s.append(r["metrics"]["macro_f1"])
        accs.append(r["metrics"]["accuracy"])
        iwf1s.append(r["shift_metrics"]["iw_macro_f1"])
        per_seed[s] = {"macro_f1": r["metrics"]["macro_f1"], "accuracy": r["metrics"]["accuracy"], "iw_f1": r["shift_metrics"]["iw_macro_f1"]}
        print(f"  Seed {s}: macro_f1={r['metrics']['macro_f1']:.5f}, acc={r['metrics']['accuracy']:.5f}, iw_f1={r['shift_metrics']['iw_macro_f1']:.5f}")

    return {
        "seeds": seeds,
        "per_seed": per_seed,
        "mean_macro_f1": round(float(np.mean(f1s)), 6),
        "std_macro_f1": round(float(np.std(f1s)), 6),
        "mean_accuracy": round(float(np.mean(accs)), 6),
        "std_accuracy": round(float(np.std(accs)), 6),
        "mean_iw_f1": round(float(np.mean(iwf1s)), 6),
    }


def evaluate_pseudo_labeling(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    adv_prob: np.ndarray,
    log_path: Path,
) -> dict:
    """Strictly leakage-free pseudo-labeling test on untouched 80:20 validation fold (seed=42)."""
    tr_idx, va_idx = get_holdout_split(y, test_size=0.2, seed=42)
    ft = FeatureTransformer(feature_set="fe_v2", use_group_stats=True, keep_cat_as_num=True)
    X_tr_raw = ft.fit_transform_train(train_df.iloc[tr_idx], y[tr_idx], seed=42)
    X_va_raw = ft.transform(train_df.iloc[va_idx])
    X_te_raw = ft.transform(test_df)

    X_tr, cat_schema = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode="lgb_xgb")
    X_va, _ = cast_dtypes_for_model(X_va_raw, ft.cat_cols_, mode="lgb_xgb", cat_categories=cat_schema)
    X_te, _ = cast_dtypes_for_model(X_te_raw, ft.cat_cols_, mode="lgb_xgb", cat_categories=cat_schema)

    y_tr, y_va = y[tr_idx], y[va_idx]
    cw = compute_class_weights(y_tr, alpha=0.35)
    sw = make_sample_weights(y_tr, cw)

    base_params = {
        "objective": "multi:softprob",
        "num_class": 7,
        "n_estimators": 4500,
        "learning_rate": 0.035,
        "max_depth": 7,
        "min_child_weight": 5.0,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.5,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "max_cat_to_onehot": 8,
        "eval_metric": "mlogloss",
        "early_stopping_rounds": 120,
        "random_state": 42,
    }
    # Step 1: Fit teacher strictly on tr_idx only
    with track_resources() as res_t:
        teacher = xgb.XGBClassifier(**base_params)
        teacher.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
        va_probs_t = teacher.predict_proba(X_va)
        te_probs_t = teacher.predict_proba(X_te)

    teacher_m = evaluate_predictions(y_va, np.argmax(va_probs_t, axis=1))
    teacher_sm = evaluate_shift_segments(y_va, np.argmax(va_probs_t, axis=1), adv_prob[va_idx])

    # Step 2: Select class-balanced high-confidence pseudo-labels from test
    # Higher threshold for majority classes (0,1 >= 0.985), slightly looser for minority (2..6 >= 0.95)
    te_pred = np.argmax(te_probs_t, axis=1)
    te_conf = np.max(te_probs_t, axis=1)
    thresh = np.where(np.isin(te_pred, [0, 1]), 0.985, 0.95)
    keep_mask = te_conf >= thresh

    # Also cap any single class to at most 15000 pseudo rows to avoid majority bias reinforcement
    rng = np.random.default_rng(42)
    selected_idx = []
    for c in range(7):
        c_idx = np.where(keep_mask & (te_pred == c))[0]
        if len(c_idx) > 15000:
            c_idx = rng.choice(c_idx, size=15000, replace=False)
        selected_idx.append(c_idx)
    sel = np.concatenate(selected_idx)
    pseudo_counts = np.bincount(te_pred[sel], minlength=7).tolist()
    print(f"  Selected {len(sel)} pseudo-test rows, class counts={pseudo_counts}")

    X_aug = pd.concat([X_tr, X_te.iloc[sel]], axis=0, ignore_index=True)
    y_aug = np.concatenate([y_tr, te_pred[sel].astype(np.int32)])
    # Re-enforce exact categorical dtypes after concat
    for col in ft.cat_cols_:
        X_aug[col] = pd.Categorical(X_aug[col], categories=cat_schema[col])

    cw_aug = compute_class_weights(y_tr, alpha=0.35)
    sw_tr = make_sample_weights(y_tr, cw_aug)
    sw_pseudo = make_sample_weights(te_pred[sel], cw_aug) * 0.5  # downweight pseudo rows 0.5x
    sw_aug = np.concatenate([sw_tr, sw_pseudo])

    with track_resources() as res_s:
        student = xgb.XGBClassifier(**base_params)
        student.fit(X_aug, y_aug, sample_weight=sw_aug, eval_set=[(X_va, y_va)], verbose=False)
        va_probs_s = student.predict_proba(X_va)

    student_m = evaluate_predictions(y_va, np.argmax(va_probs_s, axis=1))
    student_sm = evaluate_shift_segments(y_va, np.argmax(va_probs_s, axis=1), adv_prob[va_idx])

    log_experiment(
        log_path,
        experiment_id="PSEUDO_XGB_fev2_d7_a035",
        model=f"XGBoost-{xgb.__version__}",
        parameters={**base_params, "n_pseudo": int(len(sel)), "pseudo_counts": pseudo_counts},
        features="fe_v2 (gs=True, catnum=True)",
        categorical_handling="enable_categorical=True",
        class_weights="alpha=0.35 + 0.5x pseudo weight",
        validation_method="80:20 stratified (seed=42, untouched val)",
        seed=42,
        metrics=student_m,
        training_time_s=res_s["duration_s"],
        device="RTX4060-cuda:0",
        peak_vram_mb=res_s["peak_vram_mb"],
        notes=f"teacher_f1={teacher_m['macro_f1']}, iw_f1={student_sm['iw_macro_f1']}, Q4_f1={student_sm['segments']['Q4_testlike']['macro_f1_present']}",
    )
    return {
        "n_pseudo": int(len(sel)),
        "pseudo_counts": pseudo_counts,
        "teacher": {"macro_f1": teacher_m["macro_f1"], "iw_f1": teacher_sm["iw_macro_f1"], "Q4_f1": teacher_sm["segments"]["Q4_testlike"]["macro_f1_present"]},
        "student": {"macro_f1": student_m["macro_f1"], "iw_f1": student_sm["iw_macro_f1"], "Q4_f1": student_sm["segments"]["Q4_testlike"]["macro_f1_present"]},
    }


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    log_path = root / "logs" / "experiments.csv"

    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    adv_prob = np.load(reports_dir / "train_adv_oof_prob.npy")

    print("=== 1. MULTI-SEED VALIDATION (seeds 42, 1024, 2026) ===")
    ms_res = run_multiseed_check(train, y, adv_prob, log_path)
    print(f"Multi-seed Macro-F1: {ms_res['mean_macro_f1']:.5f} +/- {ms_res['std_macro_f1']:.5f}")

    print("\n=== 2. LEAKAGE-FREE PSEUDO-LABELING TEST ===")
    pl_res = evaluate_pseudo_labeling(train, test, y, adv_prob, log_path)
    print("Pseudo-labeling comparison:", json.dumps(pl_res, indent=2))

    print("\n=== 3. ENSEMBLE & NESTED-CV THRESHOLD OPTIMIZATION ===")
    ens_cache = reports_dir / "ensemble_eval_summary.json"
    if ens_cache.exists():
        cached = json.loads(ens_cache.read_text())
        ens_all = cached["ensemble_all"]
        ens_gbdt = cached["ensemble_gbdt_only"]
        print("Reusing cached reports/ensemble_eval_summary.json")
    else:
        candidate_ids = [
            "XGB5CV_fev2_d7_a035",
            "XGB5CV_fev1_te_d7_a0",
            "LGB5CV_fev1_l127_a035",
            "CB5CV_fev2_d8_a035",
            "NN5CV_ResNet_fev2_a025",
        ]
        available = [m for m in candidate_ids if (models_dir / f"{m}_oof.npy").exists()]
        gbdt_only = [m for m in available if not m.startswith("NN")]
        ens_all, _ = run_ensemble_evaluation(available, models_dir, y, adv_prob, seed=42)
        ens_gbdt, _ = run_ensemble_evaluation(gbdt_only, models_dir, y, adv_prob, seed=42)

    out_summary = {
        "multiseed": ms_res,
        "pseudo_labeling": pl_res,
        "ensemble_all": ens_all,
        "ensemble_gbdt_only": ens_gbdt,
    }
    (reports_dir / "phase_ef_summary.json").write_text(json.dumps(out_summary, indent=2))
    print("Saved reports/phase_ef_summary.json")


if __name__ == "__main__":
    main()
