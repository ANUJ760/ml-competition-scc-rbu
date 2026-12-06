"""Phase G: Refit final validated ensemble on 100% of training data and produce verified submission."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from feature_engineering import FeatureTransformer, cast_dtypes_for_model
from optimize_thresholds import optimize_logit_offsets
from predict import write_and_verify_submission
from train_mlp import _encode_cats_and_scale, TabularResNet
from utils import (
    compute_class_weights,
    make_sample_weights,
    optimize_probability_multipliers,
    track_resources,
)
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn


def refit_xgb_full(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    *,
    feature_set: str,
    use_group_stats: bool,
    use_target_enc: bool,
    keep_cat_as_num: bool,
    alpha: float,
    xgb_params: dict,
    seeds: list[int],
) -> np.ndarray:
    ft = FeatureTransformer(
        feature_set=feature_set,
        use_group_stats=use_group_stats,
        use_target_enc=use_target_enc,
        keep_cat_as_num=keep_cat_as_num,
    )
    X_tr_raw = ft.fit_transform_train(train_df, y, seed=seeds[0])
    X_te_raw = ft.transform(test_df)
    X_tr, cat_schema = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode="lgb_xgb")
    X_te, _ = cast_dtypes_for_model(X_te_raw, ft.cat_cols_, mode="lgb_xgb", cat_categories=cat_schema)

    cw = compute_class_weights(y, alpha=alpha)
    sw = make_sample_weights(y, cw) if alpha > 0 else None
    probs = np.zeros((len(test_df), 7), dtype=np.float64)
    for s in seeds:
        clf = xgb.XGBClassifier(**{**xgb_params, "random_state": s})
        clf.fit(X_tr, y, sample_weight=sw, verbose=False)
        probs += clf.predict_proba(X_te) / float(len(seeds))
        del clf
        gc.collect()
    return probs


def refit_cb_full(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    *,
    feature_set: str,
    use_group_stats: bool,
    keep_cat_as_num: bool,
    alpha: float,
    cb_params: dict,
    seeds: list[int],
) -> np.ndarray:
    ft = FeatureTransformer(
        feature_set=feature_set,
        use_group_stats=use_group_stats,
        use_target_enc=False,
        keep_cat_as_num=keep_cat_as_num,
    )
    X_tr_raw = ft.fit_transform_train(train_df, y, seed=seeds[0])
    X_te_raw = ft.transform(test_df)
    X_tr, _ = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode="catboost")
    X_te, _ = cast_dtypes_for_model(X_te_raw, ft.cat_cols_, mode="catboost")

    cw = compute_class_weights(y, alpha=alpha)
    probs = np.zeros((len(test_df), 7), dtype=np.float64)
    for s in seeds:
        p = {**cb_params, "random_seed": s}
        if alpha > 0:
            p["class_weights"] = [cw[c] for c in range(7)]
        clf = cb.CatBoostClassifier(**p)
        clf.fit(X_tr, y, cat_features=ft.cat_cols_, verbose=False)
        probs += clf.predict_proba(X_te) / float(len(seeds))
        del clf
        gc.collect()
    return probs


def refit_lgb_full(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    *,
    feature_set: str,
    use_group_stats: bool,
    keep_cat_as_num: bool,
    alpha: float,
    lgb_params: dict,
    seeds: list[int],
) -> np.ndarray:
    ft = FeatureTransformer(
        feature_set=feature_set,
        use_group_stats=use_group_stats,
        use_target_enc=False,
        keep_cat_as_num=keep_cat_as_num,
    )
    X_tr_raw = ft.fit_transform_train(train_df, y, seed=seeds[0])
    X_te_raw = ft.transform(test_df)
    X_tr, cat_schema = cast_dtypes_for_model(X_tr_raw, ft.cat_cols_, mode="lgb_xgb")
    X_te, _ = cast_dtypes_for_model(X_te_raw, ft.cat_cols_, mode="lgb_xgb", cat_categories=cat_schema)

    cw = compute_class_weights(y, alpha=alpha)
    sw = make_sample_weights(y, cw) if alpha > 0 else None
    probs = np.zeros((len(test_df), 7), dtype=np.float64)
    for s in seeds:
        clf = lgb.LGBMClassifier(**{**lgb_params, "random_state": s})
        clf.fit(X_tr, y, sample_weight=sw)
        probs += clf.predict_proba(X_te) / float(len(seeds))
        del clf
        gc.collect()
    return probs


def refit_nn_full(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    *,
    feature_set: str,
    alpha: float,
    epochs: int,
    seeds: list[int],
) -> np.ndarray:
    ft = FeatureTransformer(feature_set=feature_set, use_group_stats=False, use_target_enc=False)
    X_tr_raw = ft.fit_transform_train(train_df, y, seed=seeds[0])
    X_te_raw = ft.transform(test_df)
    tr_num, tr_cat, te_num, te_cat, _, _, cards = _encode_cats_and_scale(X_tr_raw, X_te_raw, ft.cat_cols_)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_dims = [min(16, max(4, (c + 1) // 2)) for c in cards]
    cw = compute_class_weights(y, alpha=alpha)
    weight_tensor = torch.tensor([cw[c] for c in range(7)], dtype=torch.float32, device=device)

    probs = np.zeros((len(test_df), 7), dtype=np.float64)
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        model = TabularResNet(tr_num.shape[1], cards, emb_dims, hidden=256, n_blocks=3, dropout=0.2).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        ds = TensorDataset(torch.from_numpy(tr_num), torch.from_numpy(tr_cat), torch.from_numpy(y.astype(np.int64)))
        loader = DataLoader(ds, batch_size=512, shuffle=True)
        for _ in range(epochs):
            model.train()
            for xb_n, xb_c, yb in loader:
                xb_n, xb_c, yb = xb_n.to(device), xb_c.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb_n, xb_c), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()
        model.eval()
        preds_list = []
        te_n_t = torch.from_numpy(te_num)
        te_c_t = torch.from_numpy(te_cat)
        with torch.no_grad():
            for start in range(0, len(te_n_t), 4096):
                logits = model(te_n_t[start : start + 4096].to(device), te_c_t[start : start + 4096].to(device))
                preds_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        probs += np.vstack(preds_list) / float(len(seeds))
        del model
        torch.cuda.empty_cache()
    return probs


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    submissions_dir = root / "submissions"

    ef_summary = json.loads((reports_dir / "phase_ef_summary.json").read_text())
    cv1 = json.loads((reports_dir / "cv_part1_summary.json").read_text())
    cv2 = json.loads((reports_dir / "cv_part2_summary.json").read_text())

    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    test_ids = test["id"].to_numpy()

    # Compare ensemble_all vs ensemble_gbdt_only and select best validated strategy
    best_group_name = "ensemble_all"
    best_method = "weighted_prob_avg"
    best_pp = "argmax"
    best_score = -1.0
    for gname in ["ensemble_all", "ensemble_gbdt_only"]:
        rep = ef_summary[gname]
        print(f"\n--- {gname} ({rep['models']}) ---")
        for em in ["equal_prob_avg", "geometric_avg", "weighted_prob_avg", "logreg_stack_logprob"]:
            if em not in rep["ensembles"]:
                continue
            for pp in ["argmax", "nested_mult", "nested_logit"]:
                sc = rep["ensembles"][em][pp]["macro_f1"]
                iw = rep["ensembles"][em][pp]["iw_macro_f1"]
                q4 = rep["ensembles"][em][pp]["Q4_testlike_f1"]
                print(f"  {em} + {pp}: macro_f1={sc:.5f}, iw_f1={iw:.5f}, Q4={q4:.5f}")
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_group_name = gname
                    best_method = em
                    best_pp = pp

    ens_report = ef_summary[best_group_name]
    model_ids = ens_report["models"]
    print(f"\nSelected strategy: {best_group_name} / {best_method} + {best_pp} (nested CV Macro-F1={best_score:.6f})")

    # Compute OOF blend & CV test blend using the exact winning aggregator
    oofs = [np.load(models_dir / f"{m}_oof.npy").astype(np.float64) for m in model_ids]
    cv_tests = [np.load(models_dir / f"{m}_test.npy").astype(np.float64) for m in model_ids]

    weights = ens_report["ensembles"]["weighted_prob_avg"]["weights"] if best_method == "weighted_prob_avg" else [1.0 / len(model_ids)] * len(model_ids)
    meta_lr_full = None
    meta_lr_folds = []
    if best_method == "logreg_stack_logprob":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from validation import get_kfold_splits

        X_meta = np.hstack([np.log(np.clip(o, 1e-6, 1.0)) for o in oofs])
        X_meta_cv_test = np.hstack([np.log(np.clip(t, 1e-6, 1.0)) for t in cv_tests])
        oof_blend = np.zeros_like(oofs[0])
        cv_test_blend = np.zeros_like(cv_tests[0])
        for tr_i, va_i in get_kfold_splits(y, n_splits=5, seed=42):
            m_fold = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
            m_fold.fit(X_meta[tr_i], y[tr_i])
            oof_blend[va_i] = m_fold.predict_proba(X_meta[va_i])
            cv_test_blend += m_fold.predict_proba(X_meta_cv_test) / 5.0
            meta_lr_folds.append(m_fold)
        meta_lr_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        meta_lr_full.fit(X_meta, y)

    def combine_probs(prob_list: list[np.ndarray]) -> np.ndarray:
        if best_method == "geometric_avg":
            out = np.exp(np.mean([np.log(np.clip(p, 1e-12, 1.0)) for p in prob_list], axis=0))
            return out / out.sum(axis=1, keepdims=True)
        elif best_method == "logreg_stack_logprob":
            X_m = np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in prob_list])
            return meta_lr_full.predict_proba(X_m)
        else:
            return sum(w * p for w, p in zip(weights, prob_list))

    if best_method != "logreg_stack_logprob":
        oof_blend = combine_probs(oofs)
        cv_test_blend = combine_probs(cv_tests)

    # Refit all component models on 100% of labeled training data (using CV median best_iteration * 1.12)
    print("\n=== REFITTING ALL ENSEMBLE COMPONENTS ON 100% OF TRAIN DATA (150,000 ROWS) ===")
    refit_probs_map = {}

    with track_resources() as res:
        if "XGB5CV_fev2_d7_a035" in model_ids:
            n_iter = int(np.median(cv1["XGB5CV_fev2_d7_a035"]["best_iters"]) * 1.12)
            print(f"Refitting XGB_fev2_d7_a035 for {n_iter} trees (2 seeds) on RTX 4060 CUDA...")
            refit_probs_map["XGB5CV_fev2_d7_a035"] = refit_xgb_full(
                train,
                test,
                y,
                feature_set="fe_v2",
                use_group_stats=True,
                use_target_enc=False,
                keep_cat_as_num=True,
                alpha=0.35,
                xgb_params={
                    "objective": "multi:softprob",
                    "num_class": 7,
                    "n_estimators": n_iter,
                    "learning_rate": 0.035,
                    "max_depth": 7,
                    "min_child_weight": 5.0,
                    "subsample": 0.8,
                    "colsample_bytree": 0.75,
                    "reg_alpha": 0.5,
                    "reg_lambda": 2.5,
                    "tree_method": "hist",
                    "device": "cuda",
                    "enable_categorical": True,
                    "max_cat_to_onehot": 8,
                },
                seeds=[42, 1024],
            )

        if "XGB5CV_fev1_te_d7_a0" in model_ids:
            n_iter = int(np.median(cv2["XGB5CV_fev1_te_d7_a0"]["best_iters"]) * 1.12)
            print(f"Refitting XGB_fev1_te_d7_a0 for {n_iter} trees (2 seeds) on RTX 4060 CUDA...")
            refit_probs_map["XGB5CV_fev1_te_d7_a0"] = refit_xgb_full(
                train,
                test,
                y,
                feature_set="fe_v1",
                use_group_stats=True,
                use_target_enc=True,
                keep_cat_as_num=True,
                alpha=0.0,
                xgb_params={
                    "objective": "multi:softprob",
                    "num_class": 7,
                    "n_estimators": n_iter,
                    "learning_rate": 0.035,
                    "max_depth": 7,
                    "min_child_weight": 5.0,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_alpha": 0.5,
                    "reg_lambda": 2.0,
                    "tree_method": "hist",
                    "device": "cuda",
                    "enable_categorical": True,
                    "max_cat_to_onehot": 8,
                },
                seeds=[42, 1024],
            )

        if "CB5CV_fev2_d8_a035" in model_ids:
            n_iter = int(np.median(cv1["CB5CV_fev2_d8_a035"]["best_iters"]) * 1.10)
            print(f"Refitting CB_fev2_d8_a035 for {n_iter} iterations (2 seeds) on RTX 4060 GPU...")
            refit_probs_map["CB5CV_fev2_d8_a035"] = refit_cb_full(
                train,
                test,
                y,
                feature_set="fe_v2",
                use_group_stats=True,
                keep_cat_as_num=True,
                alpha=0.35,
                cb_params={
                    "iterations": n_iter,
                    "learning_rate": 0.065,
                    "depth": 8,
                    "l2_leaf_reg": 5.0,
                    "loss_function": "MultiClass",
                    "task_type": "GPU",
                    "devices": "0",
                    "gpu_ram_part": 0.75,
                },
                seeds=[42, 1024],
            )

        if "LGB5CV_fev1_l127_a035" in model_ids:
            n_iter = int(np.median(cv2["LGB5CV_fev1_l127_a035"]["best_iters"]) * 1.12)
            print(f"Refitting LGB_fev1_l127_a035 for {n_iter} trees (2 seeds) on RTX 4060 OpenCL...")
            refit_probs_map["LGB5CV_fev1_l127_a035"] = refit_lgb_full(
                train,
                test,
                y,
                feature_set="fe_v1",
                use_group_stats=True,
                keep_cat_as_num=True,
                alpha=0.35,
                lgb_params={
                    "objective": "multiclass",
                    "num_class": 7,
                    "n_estimators": n_iter,
                    "learning_rate": 0.03,
                    "num_leaves": 127,
                    "min_child_samples": 25,
                    "subsample_for_bin": 100000,
                    "colsample_bytree": 0.75,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "reg_alpha": 0.5,
                    "reg_lambda": 3.0,
                    "device": "gpu",
                    "n_jobs": 4,
                    "verbose": -1,
                },
                seeds=[42, 1024],
            )

        if "NN5CV_ResNet_fev2_a025" in model_ids:
            print("Refitting NN_ResNet_fev2_a025 for 32 epochs (2 seeds) on RTX 4060 CUDA...")
            refit_probs_map["NN5CV_ResNet_fev2_a025"] = refit_nn_full(
                train,
                test,
                y,
                feature_set="fe_v2",
                alpha=0.25,
                epochs=32,
                seeds=[42, 1024],
            )

    refit_test_blend = combine_probs([refit_probs_map[m] for m in model_ids])
    # Combine 50% 5-fold CV ensemble (25 early-stopped models) + 50% 100%-data refit ensemble (full-data models)
    final_test_probs = 0.5 * cv_test_blend + 0.5 * refit_test_blend
    np.save(models_dir / "final_test_probs.npy", final_test_probs.astype(np.float32))

    agree = float(np.mean(np.argmax(cv_test_blend, axis=1) == np.argmax(refit_test_blend, axis=1)))
    print(f"5-fold CV blend vs 100%-data refit blend test argmax agreement: {agree*100:.2f}%")

    # Apply validated post-processing rule
    multipliers = None
    offsets = None
    if best_pp == "nested_mult":
        multipliers, _ = optimize_probability_multipliers(oof_blend, y, seed=42)
        print("Applying OOF-validated probability multipliers:", np.round(multipliers, 4).tolist())
    elif best_pp == "nested_logit":
        offsets, _ = optimize_logit_offsets(oof_blend, y, seed=42)
        print("Applying OOF-validated logit offsets:", np.round(offsets, 4).tolist())
        final_test_probs = np.exp(np.log(np.clip(final_test_probs, 1e-12, 1.0)) + offsets[None, :])
        multipliers = None

    sub_path = submissions_dir / "submission_final.csv"
    verif = write_and_verify_submission(test_ids, final_test_probs, multipliers, sub_path, root / "test.csv")
    verif["refit_duration_s"] = res["duration_s"]
    verif["refit_peak_vram_mb"] = res["peak_vram_mb"]
    verif["cv_vs_refit_agreement"] = round(agree, 6)

    final_cfg = {
        "ensemble_group": best_group_name,
        "model_ids": model_ids,
        "ensemble_method": best_method,
        "weights": weights,
        "postprocessing": best_pp,
        "multipliers": multipliers.tolist() if multipliers is not None else None,
        "logit_offsets": offsets.tolist() if offsets is not None else None,
        "nested_cv_macro_f1": best_score,
        "submission_path": str(sub_path),
    }
    (models_dir / "final_config.json").write_text(json.dumps(final_cfg, indent=2))
    (reports_dir / "submission_verification.json").write_text(json.dumps(verif, indent=2))
    print("\n=== SUBMISSION VERIFICATION ===")
    print(json.dumps(verif, indent=2))


if __name__ == "__main__":
    main()
