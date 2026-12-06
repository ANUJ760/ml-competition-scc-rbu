"""GPU-accelerated XGBoost training, ablation, and 5-fold CV OOF/test inference."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from feature_engineering import FeatureTransformer, cast_dtypes_for_model
from utils import (
    compute_class_weights,
    evaluate_predictions,
    log_experiment,
    make_sample_weights,
    optimize_probability_multipliers,
    track_resources,
)
from validation import evaluate_shift_segments, get_kfold_splits


def train_xgb_holdout(
    exp_id: str,
    train_df: pd.DataFrame,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    adv_prob: np.ndarray,
    *,
    feature_set: str = "signal_13",
    use_group_stats: bool = False,
    use_target_enc: bool = False,
    keep_cat_as_num: bool = False,
    categorical: bool = True,
    alpha: float = 0.0,
    xgb_params: dict | None = None,
    log_path: Path,
    seed: int = 42,
    sample_weight_override: np.ndarray | None = None,
) -> dict:
    ft = FeatureTransformer(
        feature_set=feature_set,
        use_group_stats=use_group_stats,
        use_target_enc=use_target_enc,
        keep_cat_as_num=keep_cat_as_num,
    )
    X_tr_raw = ft.fit_transform_train(train_df.iloc[tr_idx], y[tr_idx], seed=seed)
    X_va_raw = ft.transform(train_df.iloc[va_idx])
    mode = "lgb_xgb" if categorical else "numeric"
    X_tr, cat_schema = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode=mode)
    X_va, _ = cast_dtypes_for_model(X_va_raw, ft.cat_cols_, mode=mode, cat_categories=cat_schema)

    y_tr, y_va = y[tr_idx], y[va_idx]
    cw = compute_class_weights(y_tr, alpha=alpha)
    sw = make_sample_weights(y_tr, cw) if alpha > 0 else None
    if sample_weight_override is not None:
        sw = sample_weight_override[tr_idx] if sw is None else sw * sample_weight_override[tr_idx]

    params = {
        "objective": "multi:softprob",
        "num_class": 7,
        "n_estimators": 3000,
        "learning_rate": 0.04,
        "max_depth": 7,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": categorical,
        "max_cat_to_onehot": 8,
        "eval_metric": "mlogloss",
        "early_stopping_rounds": 100,
        "random_state": seed,
    }
    if xgb_params:
        params.update(xgb_params)

    with track_resources() as res:
        clf = xgb.XGBClassifier(**params)
        clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
        probs_va = clf.predict_proba(X_va)
        booster_cfg = json.loads(clf.get_booster().save_config())
        actual_dev = booster_cfg["learner"]["generic_param"]["device"]

    preds_va = np.argmax(probs_va, axis=1)
    metrics = evaluate_predictions(y_va, preds_va)
    shift_m = evaluate_shift_segments(y_va, preds_va, adv_prob[va_idx])
    log_experiment(
        log_path,
        experiment_id=exp_id,
        model=f"XGBoost-{xgb.__version__}",
        parameters={**params, "best_iteration": int(clf.best_iteration)},
        features=f"{feature_set} (ncols={X_tr.shape[1]}, gs={use_group_stats}, te={use_target_enc}, catnum={keep_cat_as_num})",
        categorical_handling=f"enable_categorical={categorical} ({ft.cat_cols_})",
        class_weights=f"alpha={alpha}" + ("+adv_iw" if sample_weight_override is not None else ""),
        validation_method=f"80:20 stratified (seed={seed})",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=f"RTX4060-{actual_dev}",
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}, util={res['peak_gpu_util_pct']}%",
    )
    return {
        "exp_id": exp_id,
        "best_iteration": int(clf.best_iteration),
        "probs_va": probs_va,
        "metrics": metrics,
        "shift_metrics": shift_m,
        "resources": res,
        "actual_device": actual_dev,
    }


def train_xgb_kfold(
    exp_id: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    adv_prob: np.ndarray,
    *,
    n_splits: int = 5,
    feature_set: str = "fe_v1",
    use_group_stats: bool = False,
    use_target_enc: bool = False,
    keep_cat_as_num: bool = False,
    categorical: bool = True,
    alpha: float = 0.0,
    xgb_params: dict | None = None,
    models_dir: Path,
    log_path: Path,
    seed: int = 42,
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    splits = get_kfold_splits(y, n_splits=n_splits, seed=seed)
    oof_probs = np.zeros((len(train_df), 7), dtype=np.float64)
    test_probs = np.zeros((len(test_df), 7), dtype=np.float64)
    best_iters = []
    actual_devs = []

    base_params = {
        "objective": "multi:softprob",
        "num_class": 7,
        "n_estimators": 3500,
        "learning_rate": 0.035,
        "max_depth": 7,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": categorical,
        "max_cat_to_onehot": 8,
        "eval_metric": "mlogloss",
        "early_stopping_rounds": 120,
    }
    if xgb_params:
        base_params.update(xgb_params)

    with track_resources() as res:
        for fold, (tr_idx, va_idx) in enumerate(splits):
            ft = FeatureTransformer(
                feature_set=feature_set,
                use_group_stats=use_group_stats,
                use_target_enc=use_target_enc,
                keep_cat_as_num=keep_cat_as_num,
            )
            X_tr_raw = ft.fit_transform_train(train_df.iloc[tr_idx], y[tr_idx], seed=seed + fold)
            X_va_raw = ft.transform(train_df.iloc[va_idx])
            X_te_raw = ft.transform(test_df)

            mode = "lgb_xgb" if categorical else "numeric"
            X_tr, cat_schema = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode=mode)
            X_va, _ = cast_dtypes_for_model(X_va_raw, ft.cat_cols_, mode=mode, cat_categories=cat_schema)
            X_te, _ = cast_dtypes_for_model(X_te_raw, ft.cat_cols_, mode=mode, cat_categories=cat_schema)

            y_tr, y_va = y[tr_idx], y[va_idx]
            cw = compute_class_weights(y_tr, alpha=alpha)
            sw = make_sample_weights(y_tr, cw) if alpha > 0 else None

            fold_params = {**base_params, "random_state": seed + fold}
            clf = xgb.XGBClassifier(**fold_params)
            clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
            oof_probs[va_idx] = clf.predict_proba(X_va)
            test_probs += clf.predict_proba(X_te) / float(n_splits)
            best_iters.append(int(clf.best_iteration))
            cfg = json.loads(clf.get_booster().save_config())
            actual_devs.append(cfg["learner"]["generic_param"]["device"])
            del clf, X_tr, X_va, X_te, X_tr_raw, X_va_raw, X_te_raw
            gc.collect()

    oof_preds = np.argmax(oof_probs, axis=1)
    metrics = evaluate_predictions(y, oof_preds)
    shift_m = evaluate_shift_segments(y, oof_preds, adv_prob)

    # Also check out-of-fold probability multiplier optimization (nested CV to prevent overfitting!)
    nested_preds = np.zeros(len(y), dtype=np.int32)
    for fold, (tr_idx, va_idx) in enumerate(splits):
        w_fold, _ = optimize_probability_multipliers(oof_probs[tr_idx], y[tr_idx], seed=seed + fold)
        nested_preds[va_idx] = np.argmax(oof_probs[va_idx] * w_fold[None, :], axis=1)
    nested_metrics = evaluate_predictions(y, nested_preds)

    np.save(models_dir / f"{exp_id}_oof.npy", oof_probs.astype(np.float32))
    np.save(models_dir / f"{exp_id}_test.npy", test_probs.astype(np.float32))

    log_experiment(
        log_path,
        experiment_id=exp_id,
        model=f"XGBoost-{xgb.__version__}",
        parameters={**base_params, "best_iters": best_iters},
        features=f"{feature_set} (gs={use_group_stats}, te={use_target_enc}, catnum={keep_cat_as_num})",
        categorical_handling=f"enable_categorical={categorical}",
        class_weights=f"alpha={alpha}",
        validation_method=f"{n_splits}-fold StratifiedKFold (seed={seed})",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=f"RTX4060-{actual_devs[0]}",
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"nested_mult_f1={nested_metrics['macro_f1']}, iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}",
    )
    return {
        "exp_id": exp_id,
        "best_iters": best_iters,
        "metrics": metrics,
        "nested_mult_metrics": nested_metrics,
        "shift_metrics": shift_m,
        "resources": res,
        "actual_devices": actual_devs,
    }
