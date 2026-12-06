"""Deep EDA: noise-feature check, ID-target check, mutual information, adversarial gain importance, and plots."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    feature_cols = [c for c in train.columns if c not in ("id", "target")]

    # 1. Check ID relationship with target
    print("=== ID vs TARGET CHECK ===")
    print(train.groupby("target")["id"].agg(["count", "mean", "std", "min", "max"]).to_string())
    # Check if id predicts target or train vs test
    tr_id_sorted = train.sort_values("id")["target"].to_numpy()
    same_adj = float(np.mean(tr_id_sorted[:-1] == tr_id_sorted[1:]))
    expected_adj = float(np.sum((np.bincount(tr_id_sorted) / len(tr_id_sorted)) ** 2))
    print(f"Adjacent target match rate when sorted by id: {same_adj:.5f} (random expectation: {expected_adj:.5f})")

    # 2. Check std, min, max, quantiles, MI with target for all 21 features
    print("\n=== FEATURE STATS & MUTUAL INFORMATION WITH TARGET ===")
    mi = mutual_info_classif(
        train[feature_cols].to_numpy(),
        train["target"].to_numpy(),
        discrete_features=[i for i, c in enumerate(feature_cols) if c in ("f11", "f13")],
        random_state=42,
    )
    rows = []
    for c, m in zip(feature_cols, mi):
        s_tr = train[c]
        s_te = test[c]
        rows.append({
            "feature": c,
            "tr_std": round(float(s_tr.std()), 4),
            "te_std": round(float(s_te.std()), 4),
            "tr_q01": round(float(s_tr.quantile(0.01)), 3),
            "tr_q99": round(float(s_tr.quantile(0.99)), 3),
            "tr_skew": round(float(s_tr.skew()), 3),
            "mi_target": round(float(m), 5),
        })
    mi_df = pd.DataFrame(rows).sort_values("mi_target", ascending=False)
    mi_df.to_csv(reports_dir / "feature_mi_stats.csv", index=False)
    print(mi_df.to_string(index=False))

    # 3. Check if f04, f08, f10, f12, f15, f16, f17, f20 have ANY class-conditional mean/std differences
    suspect_noise = ["f04", "f08", "f10", "f12", "f15", "f16", "f17", "f20"]
    print("\n=== SUSPECT NOISE FEATURES: CLASS-CONDITIONAL MEANS & ANOVA F-STATS ===")
    from scipy.stats import f_oneway
    for c in suspect_noise:
        groups = [train.loc[train["target"] == k, c].to_numpy() for k in range(7)]
        f_stat, p_val = f_oneway(*groups)
        means = [round(float(g.mean()), 4) for g in groups]
        stds = [round(float(g.std()), 4) for g in groups]
        print(f"  {c}: ANOVA F={f_stat:.3f}, p={p_val:.4f}, class_means={means}, class_stds={stds}")

    # 4. Adversarial gain importance (not split count!)
    X_adv = pd.concat([train[feature_cols], test[feature_cols]], axis=0, ignore_index=True)
    for col in ["f11", "f13"]:
        X_adv[col] = X_adv[col].astype("category")
    y_adv = np.concatenate([np.zeros(len(train), dtype=np.int32), np.ones(len(test), dtype=np.int32)])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gain_imp = np.zeros(len(feature_cols), dtype=np.float64)
    oof = np.zeros(len(X_adv), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_adv, y_adv)):
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            importance_type="gain",
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_adv.iloc[tr_idx], y_adv[tr_idx])
        oof[va_idx] = clf.predict_proba(X_adv.iloc[va_idx])[:, 1]
        gain_imp += clf.feature_importances_ / 5.0
    adv_gain_df = pd.DataFrame({"feature": feature_cols, "gain_importance": gain_imp}).sort_values("gain_importance", ascending=False)
    adv_gain_df.to_csv(reports_dir / "adversarial_gain_importance.csv", index=False)
    print("\n=== ADVERSARIAL GAIN IMPORTANCE ===")
    print(adv_gain_df.to_string(index=False))

    # Also compute adversarial AUC WITHOUT the 8 noise features
    signal_cols = [c for c in feature_cols if c not in suspect_noise]
    X_adv_sig = X_adv[signal_cols]
    oof_sig = np.zeros(len(X_adv_sig), dtype=np.float64)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_adv_sig, y_adv)):
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_adv_sig.iloc[tr_idx], y_adv[tr_idx])
        oof_sig[va_idx] = clf.predict_proba(X_adv_sig.iloc[va_idx])[:, 1]
    print(f"Adversarial AUC all 21: {roc_auc_score(y_adv, oof):.6f} | signal 13 only: {roc_auc_score(y_adv, oof_sig):.6f}")

    # Distribution of adversarial probability on train & test
    tr_p = oof_sig[: len(train)]
    te_p = oof_sig[len(train) :]
    print("Train adv P(test) quantiles [0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]:", np.round(np.quantile(tr_p, [0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]), 4))
    print("Test  adv P(test) quantiles [0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]:", np.round(np.quantile(te_p, [0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99]), 4))
    # Target breakdown by train adv probability quartile
    tr_q = pd.qcut(tr_p, 4, labels=["Q1_trainlike", "Q2", "Q3", "Q4_testlike"])
    print("\n=== TARGET PROPORTION (%) BY TRAIN ADVERSARIAL QUARTILE ===")
    print((pd.crosstab(tr_q, train["target"], normalize="index") * 100.0).round(2).to_string())

    # 5. Generate diagnostic plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    vc = train["target"].value_counts().sort_index()
    axes[0, 0].bar(vc.index.astype(str), vc.values)
    axes[0, 0].set_title("Training Target Class Distribution")
    axes[0, 0].set_xlabel("Class")
    axes[0, 0].set_ylabel("Count")

    for col, ax in [("f18", axes[0, 1]), ("f07", axes[1, 0]), ("f03", axes[1, 1])]:
        ax.hist(train[col], bins=60, density=True, alpha=0.5, label="train")
        ax.hist(test[col], bins=60, density=True, alpha=0.5, label="test")
        ax.set_title(f"Train vs Test Distribution: {col}")
        ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "eda_distributions.png", dpi=140)
    plt.close()

    # Adversarial prob histogram
    plt.figure(figsize=(8, 4.5))
    plt.hist(tr_p, bins=60, density=True, alpha=0.55, label="train")
    plt.hist(te_p, bins=60, density=True, alpha=0.55, label="test")
    plt.title("Adversarial Classifier OOF P(test) (13 signal features)")
    plt.xlabel("P(test)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "adversarial_prob_hist.png", dpi=140)
    plt.close()
    print("Saved plots to reports/")


if __name__ == "__main__":
    main()
