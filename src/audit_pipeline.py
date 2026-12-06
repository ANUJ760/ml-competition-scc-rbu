"""Complete programmatic inference pipeline audit (Section 4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from feature_engineering import FeatureTransformer, cast_dtypes_for_model
from train_mlp import _encode_cats_and_scale


def main():
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    reports_dir = root / "reports"

    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    y = train["target"].to_numpy(dtype=np.int32)

    print("=== 1. FEATURE ENGINEERING & ALIGNMENT AUDIT ===")
    configs = [
        ("XGB5CV_fev2_d7_a035", dict(feature_set="fe_v2", use_group_stats=True, use_target_enc=False, keep_cat_as_num=True), "lgb_xgb"),
        ("XGB5CV_fev1_te_d7_a0", dict(feature_set="fe_v1", use_group_stats=True, use_target_enc=True, keep_cat_as_num=True), "lgb_xgb"),
        ("LGB5CV_fev1_l127_a035", dict(feature_set="fe_v1", use_group_stats=True, use_target_enc=False, keep_cat_as_num=True), "lgb_xgb"),
        ("CB5CV_fev2_d8_a035", dict(feature_set="fe_v2", use_group_stats=True, use_target_enc=False, keep_cat_as_num=True), "catboost"),
        ("NN5CV_ResNet_fev2_a025", dict(feature_set="fe_v2", use_group_stats=False, use_target_enc=False, keep_cat_as_num=False), "nn"),
    ]

    # Verify CV fold transform vs full-data transform column names, order, nulls, dtypes
    from validation import get_kfold_splits
    tr_idx, va_idx = get_kfold_splits(y, n_splits=5, seed=42)[0]

    audit_results = {}
    for mid, kw, mode in configs:
        ft_cv = FeatureTransformer(**kw)
        X_tr_cv = ft_cv.fit_transform_train(train.iloc[tr_idx], y[tr_idx], seed=42)
        X_va_cv = ft_cv.transform(train.iloc[va_idx])
        X_te_cv = ft_cv.transform(test)

        ft_full = FeatureTransformer(**kw)
        X_tr_full = ft_full.fit_transform_train(train, y, seed=42)
        X_te_full = ft_full.transform(test)

        cols_match_cv = list(X_tr_cv.columns) == list(X_va_cv.columns) == list(X_te_cv.columns)
        cols_match_full = list(X_tr_full.columns) == list(X_te_full.columns) == list(X_tr_cv.columns)

        if mode in ("lgb_xgb", "catboost"):
            df_tr_c, schema_cv = cast_dtypes_for_model(X_tr_cv, ft_cv.cat_cols_, mode=mode)
            df_te_c, _ = cast_dtypes_for_model(X_te_cv, ft_cv.cat_cols_, mode=mode, cat_categories=schema_cv)
            df_tr_f, schema_f = cast_dtypes_for_model(X_tr_full, ft_full.cat_cols_, mode=mode)
            df_te_f, _ = cast_dtypes_for_model(X_te_full, ft_full.cat_cols_, mode=mode, cat_categories=schema_f)
            dtypes_match = list(df_tr_c.dtypes.astype(str)) == list(df_te_c.dtypes.astype(str)) == list(df_tr_f.dtypes.astype(str)) == list(df_te_f.dtypes.astype(str))
            num_nulls_te = int(df_te_f.drop(columns=ft_full.cat_cols_).isna().sum().sum())
            cat_nan_te = {c: int(df_te_f[c].isna().sum()) for c in ft_full.cat_cols_} if mode == "lgb_xgb" else {c: 0 for c in ft_full.cat_cols_}
        else:
            tr_n, tr_c, te_n, te_c, _, _, cards = _encode_cats_and_scale(X_tr_full, X_te_full, ft_full.cat_cols_)
            dtypes_match = tr_n.shape[1] == te_n.shape[1] and tr_c.shape[1] == te_c.shape[1]
            num_nulls_te = int(np.isnan(te_n).sum() + np.isinf(te_n).sum())
            cat_nan_te = {"unseen_idx_0_counts": [int((te_c[:, i] == 0).sum()) for i in range(te_c.shape[1])]}

        audit_results[mid] = {
            "n_features": int(X_tr_full.shape[1]),
            "cat_cols": ft_full.cat_cols_,
            "cols_match_cv": cols_match_cv,
            "cols_match_full": cols_match_full,
            "dtypes_match": dtypes_match,
            "num_nulls_test": num_nulls_te,
            "cat_unseen_or_nan_test": cat_nan_te,
        }
        print(f"  {mid:24s}: ncols={X_tr_full.shape[1]}, cols_ok={cols_match_cv and cols_match_full}, dtypes_ok={dtypes_match}, num_nulls={num_nulls_te}, cat_nan={cat_nan_te}")

    print("\n=== 2. PROBABILITY ARTIFACTS AUDIT (OOF & TEST) ===")
    for mid, _, _ in configs:
        oof = np.load(models_dir / f"{mid}_oof.npy")
        tst = np.load(models_dir / f"{mid}_test.npy")
        oof_sum = oof.sum(axis=1)
        tst_sum = tst.sum(axis=1)
        print(
            f"  {mid:24s}: oof={oof.shape} sum=[{oof_sum.min():.5f}, {oof_sum.max():.5f}] nan={np.isnan(oof).sum()} | "
            f"test={tst.shape} sum=[{tst_sum.min():.5f}, {tst_sum.max():.5f}] nan={np.isnan(tst).sum()}"
        )

    (reports_dir / "pipeline_audit.json").write_text(json.dumps(audit_results, indent=2))
    print("\nSaved reports/pipeline_audit.json")


if __name__ == "__main__":
    main()
