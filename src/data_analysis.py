"""Independent exploratory data analysis and preliminary-finding reproduction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb


def analyze_datasets(root_dir: Path, reports_dir: Path) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(root_dir / "train.csv")
    test = pd.read_csv(root_dir / "test.csv")
    sub = pd.read_csv(root_dir / "sample_submission.csv")

    feature_cols = [c for c in train.columns if c not in ("id", "target")]

    print("=== SHAPES & COLUMNS ===")
    print(f"train: {train.shape}, test: {test.shape}, sample_submission: {sub.shape}")
    print(f"features ({len(feature_cols)}): {feature_cols}")
    print(f"train cols == test cols + ['target']: {list(train.columns) == list(test.columns) + ['target']}")

    print("\n=== MISSING VALUES & DUPLICATES ===")
    print("train nulls:", int(train.isna().sum().sum()), "test nulls:", int(test.isna().sum().sum()))
    print("train exact duplicate rows:", int(train.duplicated().sum()))
    print("train duplicate feature rows:", int(train.duplicated(subset=feature_cols).sum()))
    print("test duplicate feature rows:", int(test.duplicated(subset=feature_cols).sum()))
    # Check duplicate features across train with conflicting targets
    dup_feats = train[train.duplicated(subset=feature_cols, keep=False)]
    print("train rows sharing exact feature vector with another row:", len(dup_feats))

    print("\n=== ID INSPECTION ===")
    print(f"train id unique: {train['id'].is_unique}, min={train['id'].min()}, max={train['id'].max()}")
    print(f"test id unique: {test['id'].is_unique}, min={test['id'].min()}, max={test['id'].max()}")
    print(f"sub id unique: {sub['id'].is_unique}, min={sub['id'].min()}, max={sub['id'].max()}")
    train_ids = set(train["id"])
    test_ids = set(test["id"])
    sub_ids = set(sub["id"])
    print(f"train & test ID overlap: {len(train_ids & test_ids)}")
    print(f"sub IDs subset of test IDs: {sub_ids.issubset(test_ids)} (overlap={len(sub_ids & test_ids)} / {len(sub)})")
    print(f"test IDs missing from sample_submission: {len(test_ids - sub_ids)}")
    print("train id monotonic?", train["id"].is_monotonic_increasing, "test id monotonic?", test["id"].is_monotonic_increasing)

    print("\n=== TARGET DISTRIBUTION ===")
    vc = train["target"].value_counts().sort_index()
    for k, v in vc.items():
        print(f"  class {k}: {v:6d} ({100.0 * v / len(train):.4f}%)")

    print("\n=== FEATURE SUMMARY ===")
    feat_rows = []
    for col in feature_cols:
        tr_s = train[col]
        te_s = test[col]
        is_int_tr = bool(np.all(np.equal(np.mod(tr_s.to_numpy(), 1), 0)))
        is_int_te = bool(np.all(np.equal(np.mod(te_s.to_numpy(), 1), 0)))
        ks_stat, ks_p = ks_2samp(tr_s.to_numpy(), te_s.to_numpy())
        w_dist = wasserstein_distance(tr_s.to_numpy(), te_s.to_numpy())
        feat_rows.append({
            "feature": col,
            "dtype": str(tr_s.dtype),
            "is_int_train": is_int_tr,
            "is_int_test": is_int_te,
            "nunique_train": int(tr_s.nunique()),
            "nunique_test": int(te_s.nunique()),
            "train_min": float(tr_s.min()),
            "train_max": float(tr_s.max()),
            "train_mean": float(tr_s.mean()),
            "train_std": float(tr_s.std()),
            "test_min": float(te_s.min()),
            "test_max": float(te_s.max()),
            "test_mean": float(te_s.mean()),
            "test_std": float(te_s.std()),
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
            "wasserstein": float(w_dist),
        })
    feat_df = pd.DataFrame(feat_rows).sort_values("ks_stat", ascending=False)
    feat_df.to_csv(reports_dir / "feature_summary.csv", index=False)
    print(feat_df[["feature", "is_int_train", "nunique_train", "nunique_test", "train_mean", "test_mean", "ks_stat", "wasserstein"]].to_string(index=False))

    print("\n=== CATEGORICAL CANDIDATE ANALYSIS (f11, f13, any low-cardinality) ===")
    low_card = [r["feature"] for r in feat_rows if r["nunique_train"] <= 100 or r["is_int_train"]]
    print("Low-card / integer features:", low_card)
    for col in low_card:
        tr_vals = set(train[col].unique())
        te_vals = set(test[col].unique())
        print(f"\nFeature {col}: train unique={len(tr_vals)}, test unique={len(te_vals)}, unseen in test={sorted(te_vals - tr_vals)}, unseen in train={sorted(tr_vals - te_vals)}")
        ct = pd.crosstab(train[col], train["target"])
        ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
        combined = ct.copy()
        combined["total_train"] = ct.sum(axis=1)
        te_vc = test[col].value_counts()
        combined["total_test"] = combined.index.map(te_vc).fillna(0).astype(int)
        combined["train_pct"] = 100.0 * combined["total_train"] / len(train)
        combined["test_pct"] = 100.0 * combined["total_test"] / len(test)
        for c in range(7):
            if c in ct_pct.columns:
                combined[f"c{c}_pct"] = ct_pct[c].round(2)
        combined.to_csv(reports_dir / f"cat_{col}_distribution.csv")
        if col == "f11":
            print(combined.to_string())
        elif col == "f13":
            for val in [19, 13, 16]:
                if val in combined.index:
                    print(f"  f13={val}:", combined.loc[val].to_dict())
            # Also show top pure/skewed f13 categories
            pure = combined[combined[[f"c{c}_pct" for c in range(7)]].max(axis=1) >= 85.0]
            print(f"  f13 categories with >=85% single-class purity ({len(pure)}/{len(combined)}):")
            print(pure[["total_train", "total_test", "train_pct", "test_pct"] + [f"c{c}_pct" for c in range(7)]].to_string())

    print("\n=== CORRELATIONS ===")
    tr_corr = train[feature_cols].corr()
    te_corr = test[feature_cols].corr()
    tr_corr.to_csv(reports_dir / "train_corr.csv")
    te_corr.to_csv(reports_dir / "test_corr.csv")
    print(f"corr(f07, f09) train: {tr_corr.loc['f07', 'f09']:.6f}")
    print(f"corr(f07, f09) test : {te_corr.loc['f07', 'f09']:.6f}")
    # Print top correlated pairs
    pairs = []
    for i, c1 in enumerate(feature_cols):
        for c2 in feature_cols[i + 1:]:
            r_tr = tr_corr.loc[c1, c2]
            r_te = te_corr.loc[c1, c2]
            if abs(r_tr) > 0.2 or abs(r_te) > 0.2 or abs(r_tr - r_te) > 0.1:
                pairs.append((c1, c2, float(r_tr), float(r_te), float(r_tr - r_te)))
    pairs.sort(key=lambda x: max(abs(x[2]), abs(x[3])), reverse=True)
    print("Notable feature correlations (|r|>0.2 or |diff|>0.1):")
    for c1, c2, r_tr, r_te, diff in pairs[:20]:
        print(f"  {c1}-{c2}: train={r_tr:.4f}, test={r_te:.4f}, diff={diff:+.4f}")

    print("\n=== ADVERSARIAL / DOMAIN CLASSIFIER (TRAIN vs TEST) ===")
    X_adv = pd.concat([train[feature_cols], test[feature_cols]], axis=0, ignore_index=True)
    for col in low_card:
        X_adv[col] = X_adv[col].astype("category")
    y_adv = np.concatenate([np.zeros(len(train), dtype=np.int32), np.ones(len(test), dtype=np.int32)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_adv = np.zeros(len(X_adv), dtype=np.float64)
    importances = np.zeros(len(feature_cols), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_adv, y_adv)):
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=100000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_adv.iloc[tr_idx], y_adv[tr_idx])
        oof_adv[va_idx] = clf.predict_proba(X_adv.iloc[va_idx])[:, 1]
        importances += clf.feature_importances_ / 5.0

    adv_auc = roc_auc_score(y_adv, oof_adv)
    print(f"5-fold OOF Adversarial AUC (train vs test, all 21 features): {adv_auc:.6f}")
    imp_df = pd.DataFrame({"feature": feature_cols, "gain_split_importance": importances}).sort_values("gain_split_importance", ascending=False)
    print("Top adversarial features:")
    print(imp_df.head(10).to_string(index=False))

    # Save OOF adversarial probabilities for train rows for downstream shift analysis
    np.save(reports_dir / "train_adv_oof_prob.npy", oof_adv[: len(train)])
    np.save(reports_dir / "test_adv_oof_prob.npy", oof_adv[len(train) :])
    imp_df.to_csv(reports_dir / "adversarial_importance.csv", index=False)

    # Also check adversarial AUC WITH id included vs excluded just to verify id behavior
    adv_summary = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "sample_submission_shape": list(sub.shape),
        "train_target_counts": {int(k): int(v) for k, v in vc.items()},
        "adv_auc_5fold": float(adv_auc),
        "corr_f07_f09_train": float(tr_corr.loc["f07", "f09"]),
        "corr_f07_f09_test": float(te_corr.loc["f07", "f09"]),
    }
    (reports_dir / "eda_summary.json").write_text(json.dumps(adv_summary, indent=2))
    return adv_summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    analyze_datasets(root, root / "reports")
