"""Phase B/C: Reproduce preliminary 80:20 stratified benchmarks and build 5-fold baseline."""

from __future__ import annotations

import json
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd

from utils import (
    compute_class_weights,
    evaluate_predictions,
    log_experiment,
    make_sample_weights,
    track_resources,
)
from validation import evaluate_shift_segments, get_holdout_split, get_kfold_splits


CAT_COLS = ["f11", "f13"]


def prepare_df(df: pd.DataFrame, feature_cols: list[str], categorical: bool) -> pd.DataFrame:
    X = df[feature_cols].copy()
    if categorical:
        for c in CAT_COLS:
            if c in X.columns:
                X[c] = X[c].astype(np.int32).astype("category")
    return X


def run_lgb_holdout(
    exp_id: str,
    train_df: pd.DataFrame,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    adv_prob: np.ndarray,
    feature_cols: list[str],
    *,
    categorical: bool,
    alpha: float,
    device: str,
    log_path: Path,
    seed: int = 42,
) -> dict:
    X = prepare_df(train_df, feature_cols, categorical=categorical)
    X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
    X_va, y_va = X.iloc[va_idx], y[va_idx]

    cw = compute_class_weights(y_tr, alpha=alpha)
    sw = make_sample_weights(y_tr, cw) if alpha > 0 else None

    params = {
        "objective": "multiclass",
        "num_class": 7,
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample_for_bin": 100000,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "subsample_freq": 1,
        "random_state": seed,
        "device": device,
        "verbose": -1,
    }
    if device == "cpu":
        params["n_jobs"] = -1

    with track_resources() as res:
        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            X_tr,
            y_tr,
            sample_weight=sw,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        probs_va = clf.predict_proba(X_va)

    preds_va = np.argmax(probs_va, axis=1)
    metrics = evaluate_predictions(y_va, preds_va)
    shift_m = evaluate_shift_segments(y_va, preds_va, adv_prob[va_idx])
    actual_dev = f"RTX4060-OpenCL" if device == "gpu" else "CPU"
    log_experiment(
        log_path,
        experiment_id=exp_id,
        model=f"LightGBM-{lgb.__version__}",
        parameters={**params, "best_iteration": int(clf.best_iteration_ or params["n_estimators"])},
        features=f"{len(feature_cols)} features (all raw)",
        categorical_handling="native category (f11,f13)" if categorical else "numerical",
        class_weights=f"alpha={alpha}",
        validation_method="80:20 stratified (seed=42)",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=actual_dev,
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}",
    )
    return {
        "exp_id": exp_id,
        "best_iteration": int(clf.best_iteration_ or params["n_estimators"]),
        "metrics": metrics,
        "shift_metrics": shift_m,
        "resources": res,
    }


def run_cb_holdout(
    exp_id: str,
    train_df: pd.DataFrame,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    adv_prob: np.ndarray,
    feature_cols: list[str],
    *,
    categorical: bool,
    alpha: float,
    log_path: Path,
    seed: int = 42,
) -> dict:
    X = train_df[feature_cols].copy()
    if categorical:
        for c in CAT_COLS:
            X[c] = X[c].astype(np.int32)
    X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
    X_va, y_va = X.iloc[va_idx], y[va_idx]

    cw = compute_class_weights(y_tr, alpha=alpha)
    class_weights_list = [cw[c] for c in range(7)] if alpha > 0 else None

    params = {
        "iterations": 1500,
        "learning_rate": 0.08,
        "depth": 6,
        "loss_function": "MultiClass",
        "task_type": "GPU",
        "devices": "0",
        "gpu_ram_part": 0.75,
        "random_seed": seed,
        "verbose": 0,
    }
    if class_weights_list is not None:
        params["class_weights"] = class_weights_list

    with track_resources() as res:
        clf = cb.CatBoostClassifier(**params)
        clf.fit(
            X_tr,
            y_tr,
            cat_features=CAT_COLS if categorical else None,
            eval_set=(X_va, y_va),
            early_stopping_rounds=80,
            verbose=False,
        )
        probs_va = clf.predict_proba(X_va)

    preds_va = np.argmax(probs_va, axis=1)
    metrics = evaluate_predictions(y_va, preds_va)
    shift_m = evaluate_shift_segments(y_va, preds_va, adv_prob[va_idx])
    log_experiment(
        log_path,
        experiment_id=exp_id,
        model=f"CatBoost-{cb.__version__}",
        parameters={**params, "best_iteration": int(clf.get_best_iteration())},
        features=f"{len(feature_cols)} features (all raw)",
        categorical_handling="native cat_features (f11,f13)" if categorical else "numerical",
        class_weights=f"alpha={alpha}",
        validation_method="80:20 stratified (seed=42)",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=f"RTX4060-CUDA ({clf.get_all_params().get('task_type')})",
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}",
    )
    return {
        "exp_id": exp_id,
        "best_iteration": int(clf.get_best_iteration()),
        "metrics": metrics,
        "shift_metrics": shift_m,
        "resources": res,
    }


def run_lgb_5fold_baseline(
    train_df: pd.DataFrame,
    y: np.ndarray,
    adv_prob: np.ndarray,
    feature_cols: list[str],
    log_path: Path,
    *,
    alpha: float = 0.35,
    device: str = "gpu",
    seed: int = 42,
) -> dict:
    X = prepare_df(train_df, feature_cols, categorical=True)
    splits = get_kfold_splits(y, n_splits=5, seed=seed)
    oof_probs = np.zeros((len(train_df), 7), dtype=np.float64)
    best_iters = []

    with track_resources() as res:
        for fold, (tr_idx, va_idx) in enumerate(splits):
            X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
            X_va, y_va = X.iloc[va_idx], y[va_idx]
            cw = compute_class_weights(y_tr, alpha=alpha)
            sw = make_sample_weights(y_tr, cw) if alpha > 0 else None
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=7,
                n_estimators=1500,
                learning_rate=0.05,
                num_leaves=63,
                subsample_for_bin=100000,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                random_state=seed + fold,
                device=device,
                n_jobs=-1 if device == "cpu" else 4,
                verbose=-1,
            )
            clf.fit(
                X_tr,
                y_tr,
                sample_weight=sw,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof_probs[va_idx] = clf.predict_proba(X_va)
            best_iters.append(int(clf.best_iteration_ or 1500))

    oof_preds = np.argmax(oof_probs, axis=1)
    metrics = evaluate_predictions(y, oof_preds)
    shift_m = evaluate_shift_segments(y, oof_preds, adv_prob)
    log_experiment(
        log_path,
        experiment_id=f"BASE_LGB_5CV_cat_a{alpha}_{device}",
        model=f"LightGBM-{lgb.__version__}",
        parameters={"n_estimators": 1500, "lr": 0.05, "num_leaves": 63, "best_iters": best_iters},
        features=f"{len(feature_cols)} features (all raw)",
        categorical_handling="native category (f11,f13)",
        class_weights=f"alpha={alpha}",
        validation_method="5-fold StratifiedKFold (seed=42)",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device="RTX4060-OpenCL" if device == "gpu" else "CPU",
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}",
    )
    return {
        "best_iters": best_iters,
        "metrics": metrics,
        "shift_metrics": shift_m,
        "resources": res,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    log_path = root / "logs" / "experiments.csv"
    train = pd.read_csv(root / "train.csv")
    feature_cols = [c for c in train.columns if c not in ("id", "target")]
    y = train["target"].to_numpy(dtype=np.int32)
    adv_prob = np.load(reports_dir / "train_adv_oof_prob.npy")

    tr_idx, va_idx = get_holdout_split(y, test_size=0.2, seed=42)
    results = {}

    # Reproduce preliminary 80:20 benchmarks (running on GPU!)
    configs = [
        ("REPRO_LGB_num_a0_gpu", dict(categorical=False, alpha=0.0, device="gpu")),
        ("REPRO_LGB_num_a1_gpu", dict(categorical=False, alpha=1.0, device="gpu")),
        ("REPRO_LGB_cat_a0_gpu", dict(categorical=True, alpha=0.0, device="gpu")),
        ("REPRO_LGB_cat_a035_gpu", dict(categorical=True, alpha=0.35, device="gpu")),
        ("REPRO_LGB_cat_a035_cpu", dict(categorical=True, alpha=0.35, device="cpu")),
    ]
    for exp_id, kw in configs:
        r = run_lgb_holdout(exp_id, train, y, tr_idx, va_idx, adv_prob, feature_cols, log_path=log_path, **kw)
        results[exp_id] = r
        print(f"{exp_id}: acc={r['metrics']['accuracy']:.4f}, macro_f1={r['metrics']['macro_f1']:.4f}, "
              f"iw_f1={r['shift_metrics']['iw_macro_f1']:.4f}, time={r['resources']['duration_s']}s, "
              f"vram={r['resources']['peak_vram_mb']}MB, per_class={r['metrics']['per_class_f1']}")

    for exp_id, cat, alpha in [
        ("REPRO_CB_num_a0_gpu", False, 0.0),
        ("REPRO_CB_cat_a0_gpu", True, 0.0),
        ("REPRO_CB_cat_a035_gpu", True, 0.35),
    ]:
        r = run_cb_holdout(exp_id, train, y, tr_idx, va_idx, adv_prob, feature_cols, categorical=cat, alpha=alpha, log_path=log_path)
        results[exp_id] = r
        print(f"{exp_id}: acc={r['metrics']['accuracy']:.4f}, macro_f1={r['metrics']['macro_f1']:.4f}, "
              f"iw_f1={r['shift_metrics']['iw_macro_f1']:.4f}, time={r['resources']['duration_s']}s, "
              f"vram={r['resources']['peak_vram_mb']}MB, per_class={r['metrics']['per_class_f1']}")

    # 5-fold Stratified CV Baseline
    r_5cv = run_lgb_5fold_baseline(train, y, adv_prob, feature_cols, log_path, alpha=0.35, device="gpu")
    results["BASE_LGB_5CV_cat_a0.35_gpu"] = r_5cv
    print("\n=== 5-FOLD CV BASELINE REPORT ===")
    print(f"Macro F1: {r_5cv['metrics']['macro_f1']:.6f}, Accuracy: {r_5cv['metrics']['accuracy']:.6f}")
    print("Per-class F1:", r_5cv["metrics"]["per_class_f1"])
    print("True dist:", r_5cv["metrics"]["true_dist"])
    print("Pred dist:", r_5cv["metrics"]["pred_dist"])
    print("Shift segments:", json.dumps(r_5cv["shift_metrics"], indent=2))
    print(r_5cv["metrics"]["classification_report"])

    (reports_dir / "baseline_report.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
