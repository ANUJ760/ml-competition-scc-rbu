"""GPU-accelerated CatBoost training, ablation, and 5-fold CV OOF/test inference."""

from __future__ import annotations

import gc
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

from feature_engineering import FeatureTransformer, cast_dtypes_for_model
from utils import (
    compute_class_weights,
    evaluate_predictions,
    log_experiment,
    optimize_probability_multipliers,
    track_resources,
)
from validation import evaluate_shift_segments, get_kfold_splits


def train_cb_holdout(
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
    cb_params: dict | None = None,
    log_path: Path,
    seed: int = 42,
) -> dict:
    ft = FeatureTransformer(
        feature_set=feature_set,
        use_group_stats=use_group_stats,
        use_target_enc=use_target_enc,
        keep_cat_as_num=keep_cat_as_num,
    )
    X_tr_raw = ft.fit_transform_train(train_df.iloc[tr_idx], y[tr_idx], seed=seed)
    X_va_raw = ft.transform(train_df.iloc[va_idx])
    mode = "catboost" if categorical else "numeric"
    X_tr, _ = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode=mode)
    X_va, _ = cast_dtypes_for_model(X_va_raw, ft.cat_cols_, mode=mode)

    y_tr, y_va = y[tr_idx], y[va_idx]
    cw = compute_class_weights(y_tr, alpha=alpha)
    cw_list = [cw[c] for c in range(7)] if alpha > 0 else None

    params = {
        "iterations": 3500,
        "learning_rate": 0.06,
        "depth": 7,
        "l2_leaf_reg": 4.0,
        "loss_function": "MultiClass",
        "task_type": "GPU",
        "devices": "0",
        "gpu_ram_part": 0.75,
        "random_seed": seed,
        "verbose": 0,
    }
    if cw_list is not None:
        params["class_weights"] = cw_list
    if cb_params:
        params.update(cb_params)

    with track_resources() as res:
        clf = cb.CatBoostClassifier(**params)
        clf.fit(
            X_tr,
            y_tr,
            cat_features=ft.cat_cols_ if categorical else None,
            eval_set=(X_va, y_va),
            early_stopping_rounds=150,
            verbose=False,
        )
        probs_va = clf.predict_proba(X_va)
        actual_tt = clf.get_all_params().get("task_type")

    preds_va = np.argmax(probs_va, axis=1)
    metrics = evaluate_predictions(y_va, preds_va)
    shift_m = evaluate_shift_segments(y_va, preds_va, adv_prob[va_idx])
    log_experiment(
        log_path,
        experiment_id=exp_id,
        model=f"CatBoost-{cb.__version__}",
        parameters={**params, "best_iteration": int(clf.get_best_iteration())},
        features=f"{feature_set} (ncols={X_tr.shape[1]}, gs={use_group_stats}, te={use_target_enc}, catnum={keep_cat_as_num})",
        categorical_handling=f"cat_features={ft.cat_cols_ if categorical else []}",
        class_weights=f"alpha={alpha}",
        validation_method=f"80:20 stratified (seed={seed})",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=f"RTX4060-{actual_tt}",
        peak_vram_mb=res["peak_vram_mb"],
        notes=f"iw_f1={shift_m['iw_macro_f1']}, Q4_f1={shift_m['segments']['Q4_testlike']['macro_f1_present']}, util={res['peak_gpu_util_pct']}%",
    )
    return {
        "exp_id": exp_id,
        "best_iteration": int(clf.get_best_iteration()),
        "probs_va": probs_va,
        "metrics": metrics,
        "shift_metrics": shift_m,
        "resources": res,
    }


def train_cb_kfold(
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
    cb_params: dict | None = None,
    models_dir: Path,
    log_path: Path,
    seed: int = 42,
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    splits = get_kfold_splits(y, n_splits=n_splits, seed=seed)
    oof_probs = np.zeros((len(train_df), 7), dtype=np.float64)
    test_probs = np.zeros((len(test_df), 7), dtype=np.float64)
    best_iters = []
    actual_tts = []

    base_params = {
        "iterations": 4000,
        "learning_rate": 0.05,
        "depth": 7,
        "l2_leaf_reg": 4.0,
        "loss_function": "MultiClass",
        "task_type": "GPU",
        "devices": "0",
        "gpu_ram_part": 0.75,
        "verbose": 0,
    }
    if cb_params:
        base_params.update(cb_params)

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

            mode = "catboost" if categorical else "numeric"
            X_tr, _ = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode=mode)
            X_va, _ = cast_dtypes_for_model(X_va_raw, ft.cat_cols_, mode=mode)
            X_te, _ = cast_dtypes_for_model(X_te_raw, ft.cat_cols_, mode=mode)

            y_tr, y_va = y[tr_idx], y[va_idx]
            cw = compute_class_weights(y_tr, alpha=alpha)
            fold_params = {**base_params, "random_seed": seed + fold}
            if alpha > 0:
                fold_params["class_weights"] = [cw[c] for c in range(7)]

            clf = cb.CatBoostClassifier(**fold_params)
            clf.fit(
                X_tr,
                y_tr,
                cat_features=ft.cat_cols_ if categorical else None,
                eval_set=(X_va, y_va),
                early_stopping_rounds=150,
                verbose=False,
            )
            oof_probs[va_idx] = clf.predict_proba(X_va)
            test_probs += clf.predict_proba(X_te) / float(n_splits)
            best_iters.append(int(clf.get_best_iteration()))
            actual_tts.append(clf.get_all_params().get("task_type"))
            del clf, X_tr, X_va, X_te, X_tr_raw, X_va_raw, X_te_raw
            gc.collect()

    oof_preds = np.argmax(oof_probs, axis=1)
    metrics = evaluate_predictions(y, oof_preds)
    shift_m = evaluate_shift_segments(y, oof_preds, adv_prob)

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
        model=f"CatBoost-{cb.__version__}",
        parameters={**base_params, "best_iters": best_iters},
        features=f"{feature_set} (gs={use_group_stats}, te={use_target_enc}, catnum={keep_cat_as_num})",
        categorical_handling=f"cat_features={categorical}",
        class_weights=f"alpha={alpha}",
        validation_method=f"{n_splits}-fold StratifiedKFold (seed={seed})",
        seed=seed,
        metrics=metrics,
        training_time_s=res["duration_s"],
        device=f"RTX4060-{actual_tts[0]}",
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
    }
