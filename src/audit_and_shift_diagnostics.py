"""Targeted Section 3 diagnostics: 10-decile domain similarity, importance weights, concept drift, and model comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from optimize_thresholds import optimize_logit_offsets
from validation import compute_density_ratio_weights, get_kfold_splits


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"

    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    sub_sample = pd.read_csv(root / "sample_submission.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    adv_tr = np.load(reports_dir / "train_adv_oof_prob.npy")
    adv_te = np.load(reports_dir / "test_adv_oof_prob.npy")

    # 1. Check test ID splits (sample_submission IDs 500000..619999 vs 620000..808266)
    in_sample = test["id"].isin(set(sub_sample["id"])).to_numpy()
    print("=== TEST vs SAMPLE_SUBMISSION ID SUBSET CHECK ===")
    print(f"Test rows in sample_submission IDs: {in_sample.sum()} | adv P(test) mean={adv_te[in_sample].mean():.5f}")
    print(f"Test rows NOT in sample_submission : {(~in_sample).sum()} | adv P(test) mean={adv_te[~in_sample].mean():.5f}")
    for col in ["f18", "f11", "f07", "f09", "f03", "f13"]:
        print(f"  {col:4s}: in_sample mean={test.loc[in_sample, col].mean():.4f} | rest mean={test.loc[~in_sample, col].mean():.4f}")

    # Load OOF predictions for all 5 models + reconstruct winning ensemble OOF
    ef = json.loads((reports_dir / "phase_ef_summary.json").read_text())
    model_ids = ef["ensemble_all"]["models"]
    oofs = {m: np.load(models_dir / f"{m}_oof.npy").astype(np.float64) for m in model_ids}

    # Reconstruct 5-fold OOF of logreg_stack_logprob (exact same splits seed=42)
    splits = get_kfold_splits(y, n_splits=5, seed=42)
    X_m = np.hstack([np.log(np.clip(oofs[m], 1e-6, 1.0)) for m in model_ids])
    stack_oof = np.zeros_like(oofs[model_ids[0]])
    for tr_i, va_i in splits:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        lr.fit(X_m[tr_i], y[tr_i])
        stack_oof[va_i] = lr.predict_proba(X_m[va_i])

    # Also compute nested logit adjusted predictions for stack_oof
    stack_log_p = np.log(np.clip(stack_oof, 1e-12, 1.0))
    nested_logit_preds = np.zeros(len(y), dtype=np.int32)
    fold_offsets = []
    for fold, (tr_i, va_i) in enumerate(splits):
        b_l, _ = optimize_logit_offsets(stack_oof[tr_i], y[tr_i], seed=42 + fold)
        nested_logit_preds[va_i] = np.argmax(stack_log_p[va_i] + b_l[None, :], axis=1)
        fold_offsets.append(b_l)

    # Also reconstruct weighted_prob_avg (from phase_ef_summary weights) and equal_prob_avg
    w_ppa = ef["ensemble_all"]["ensembles"]["weighted_prob_avg"]["weights"]
    w_avg_oof = sum(w * oofs[m] for w, m in zip(w_ppa, model_ids))
    eq_avg_oof = sum(oofs[m] for m in model_ids) / len(model_ids)
    # Also balanced 4-family average (0.20 XGB1 + 0.45 LGB + 0.25 CB + 0.10 NN)
    bal_oof = 0.20 * oofs["XGB5CV_fev2_d7_a035"] + 0.45 * oofs["LGB5CV_fev1_l127_a035"] + 0.25 * oofs["CB5CV_fev2_d8_a035"] + 0.10 * oofs["NN5CV_ResNet_fev2_a025"]

    # 2. Importance-weight diagnostics
    print("\n=== IMPORTANCE-WEIGHT DIAGNOSTICS ===")
    p_clip = np.clip(adv_tr, 1e-4, 1.0 - 1e-4)
    raw_odds = (p_clip / (1.0 - p_clip)) * (float(len(train)) / float(len(test)))
    raw_norm = raw_odds / np.mean(raw_odds)
    for cname, cmin, cmax in [("unclipped", 0.0, 1e9), ("clip_[0.1,10]", 0.1, 10.0), ("clip_[0.2,5.0]", 0.2, 5.0), ("clip_[0.25,4.0]", 0.25, 4.0)]:
        if cname == "unclipped":
            w = raw_norm
        else:
            w = compute_density_ratio_weights(adv_tr, len(train), len(test), clip_min=cmin, clip_max=cmax)
        ess = (np.sum(w) ** 2) / np.sum(w ** 2)
        ess_pct = 100.0 * ess / len(w)
        ext_hi = float(np.mean(w >= 3.0)) * 100.0
        ext_lo = float(np.mean(w <= 0.15)) * 100.0
        iw_stack_logit = float(f1_score(y, nested_logit_preds, average="macro", sample_weight=w, zero_division=0))
        iw_stack_arg = float(f1_score(y, np.argmax(stack_oof, axis=1), average="macro", sample_weight=w, zero_division=0))
        iw_wavg = float(f1_score(y, np.argmax(w_avg_oof, axis=1), average="macro", sample_weight=w, zero_division=0))
        iw_lgb = float(f1_score(y, np.argmax(oofs["LGB5CV_fev1_l127_a035"], axis=1), average="macro", sample_weight=w, zero_division=0))
        print(f"  {cname:16s}: min={w.min():.4f}, med={np.median(w):.4f}, mean={w.mean():.4f}, max={w.max():.2f}, "
              f"ESS={ess:.0f} ({ess_pct:.1f}%), <=0.15:{ext_lo:.1f}%, >=3.0:{ext_hi:.1f}% | "
              f"iw_f1(stack+logit={iw_stack_logit:.5f}, stack_arg={iw_stack_arg:.5f}, w_avg={iw_wavg:.5f}, LGB={iw_lgb:.5f})")

    # 3. 10-decile Domain Similarity Analysis
    # Note: adv_tr has many exact zeros (~25-30%); use rank-based deciles (duplicates='drop' or rank/N)
    ranks = pd.Series(adv_tr).rank(method="first")
    deciles = pd.qcut(ranks, 10, labels=[f"D{i}" for i in range(1, 11)])
    print("\n=== 10-DECILE DOMAIN SIMILARITY ANALYSIS (Winning Ensemble: stack+nested_logit) ===")
    decile_rows = []
    candidates = {
        "stack_logit": nested_logit_preds,
        "stack_argmax": np.argmax(stack_oof, axis=1),
        "weighted_avg": np.argmax(w_avg_oof, axis=1),
        "equal_avg": np.argmax(eq_avg_oof, axis=1),
        "balanced_4fam": np.argmax(bal_oof, axis=1),
        "LGB": np.argmax(oofs["LGB5CV_fev1_l127_a035"], axis=1),
        "XGB_fev2": np.argmax(oofs["XGB5CV_fev2_d7_a035"], axis=1),
        "CB": np.argmax(oofs["CB5CV_fev2_d8_a035"], axis=1),
        "NN": np.argmax(oofs["NN5CV_ResNet_fev2_a025"], axis=1),
    }

    for d in [f"D{i}" for i in range(1, 11)]:
        mask = (deciles == d).to_numpy()
        y_d = y[mask]
        p_d = adv_tr[mask]
        present = np.unique(y_d)
        counts = np.bincount(y_d, minlength=7)
        props = np.round(100.0 * counts / len(y_d), 2).tolist()
        pred_d = candidates["stack_logit"][mask]
        f1_all = float(f1_score(y_d, pred_d, labels=list(range(7)), average="macro", zero_division=0))
        f1_pres = float(f1_score(y_d, pred_d, labels=present, average="macro", zero_division=0))
        per_c = {int(c): round(float(v), 4) for c, v in zip(range(7), f1_score(y_d, pred_d, labels=list(range(7)), average=None, zero_division=0))}
        acc_d = float(accuracy_score(y_d, pred_d))
        row = {
            "decile": d,
            "n": int(mask.sum()),
            "p_min": round(float(p_d.min()), 5),
            "p_max": round(float(p_d.max()), 5),
            "p_mean": round(float(p_d.mean()), 5),
            "macro_f1_all7": round(f1_all, 5),
            "macro_f1_present": round(f1_pres, 5),
            "accuracy": round(acc_d, 5),
            "class_counts": counts.tolist(),
            "class_pct": props,
            "per_class_f1": per_c,
        }
        # Compare candidate Macro-F1 inside each decile
        comp = {}
        for cname, preds_all in candidates.items():
            comp[cname] = round(float(f1_score(y_d, preds_all[mask], labels=present, average="macro", zero_division=0)), 5)
        row["model_comparison_present_f1"] = comp
        decile_rows.append(row)
        print(f"  {d:3s} (n={mask.sum()}, p=[{p_d.min():.4f}, {p_d.max():.4f}]): "
              f"f1_all7={f1_all:.4f}, acc={acc_d:.4f}, counts={counts.tolist()} | per_c={per_c}")

    print("\n=== MODEL COMPARISON ACROSS DECILE GROUPS (D1..D10 + D8-10 + D9-10 + D10) ===")
    for cname, preds_all in candidates.items():
        d_f1s = [r["model_comparison_present_f1"][cname] for r in decile_rows]
        m_d8_10 = deciles.isin(["D8", "D9", "D10"]).to_numpy()
        m_d9_10 = deciles.isin(["D9", "D10"]).to_numpy()
        m_d10 = (deciles == "D10").to_numpy()
        f_full = float(f1_score(y, preds_all, average="macro"))
        f_d8_10 = float(f1_score(y[m_d8_10], preds_all[m_d8_10], average="macro", zero_division=0))
        f_d9_10 = float(f1_score(y[m_d9_10], preds_all[m_d9_10], average="macro", zero_division=0))
        f_d10 = float(f1_score(y[m_d10], preds_all[m_d10], average="macro", zero_division=0))
        print(f"  {cname:14s}: Full={f_full:.5f} | D8-10={f_d8_10:.5f} | D9-10={f_d9_10:.5f} | D10={f_d10:.5f} | D1..D10={[round(x,3) for x in d_f1s]}")

    # 4. Concept drift vs Covariate shift check
    # Check log-loss and calibration across deciles & check feature-target relationship stability
    print("\n=== CONCEPT DRIFT vs COVARIATE SHIFT DIAGNOSTIC ===")
    # 4a. Check per-decile calibration / log-loss of stack_oof and LGB
    for d in ["D1", "D3", "D5", "D7", "D8", "D9", "D10"]:
        mask = (deciles == d).to_numpy()
        ll_stack = float(log_loss(y[mask], np.clip(stack_oof[mask], 1e-6, 1.0), labels=list(range(7))))
        ll_lgb = float(log_loss(y[mask], np.clip(oofs["LGB5CV_fev1_l127_a035"][mask], 1e-6, 1.0), labels=list(range(7))))
        ll_xgb = float(log_loss(y[mask], np.clip(oofs["XGB5CV_fev2_d7_a035"][mask], 1e-6, 1.0), labels=list(range(7))))
        acc_stack = float(accuracy_score(y[mask], np.argmax(stack_oof[mask], axis=1)))
        mean_conf = float(np.max(stack_oof[mask], axis=1).mean())
        print(f"  {d:3s}: stack_acc={acc_stack:.4f}, mean_conf={mean_conf:.4f}, logloss(stack={ll_stack:.4f}, LGB={ll_lgb:.4f}, XGB={ll_xgb:.4f})")

    # 4b. Check conditional target distribution within fixed (f11, f13) buckets across f18 low vs high (concept drift test!)
    print("\n  Concept drift check: P(target | f11, f13, f07_bin) in low-adv (train-like) vs high-adv (test-like):")
    tr_copy = train[["f11", "f13", "f07", "f18", "target"]].copy()
    tr_copy["is_testlike"] = adv_tr >= np.median(adv_tr)
    # Check top 3 most populated (f11, f13) strata with overlap in both halves
    for (v11, v13), grp in tr_copy.groupby(["f11", "f13"]):
        lo = grp[~grp["is_testlike"]]
        hi = grp[grp["is_testlike"]]
        if len(lo) >= 1500 and len(hi) >= 1500:
            # Further condition on f07 in [-70, -40] so covariates overlap!
            lo_ov = lo[(lo["f07"] >= -70) & (lo["f07"] <= -40)]
            hi_ov = hi[(hi["f07"] >= -70) & (hi["f07"] <= -40)]
            if len(lo_ov) >= 300 and len(hi_ov) >= 300:
                p_lo = np.round((lo_ov["target"].value_counts(normalize=True).reindex(range(7), fill_value=0.0).to_numpy()) * 100, 1)
                p_hi = np.round((hi_ov["target"].value_counts(normalize=True).reindex(range(7), fill_value=0.0).to_numpy()) * 100, 1)
                print(f"    (f11={v11}, f13={v13}, f07 in [-70,-40]): n_lo={len(lo_ov)}, n_hi={len(hi_ov)} | P(y)_lo={p_lo.tolist()} vs P(y)_hi={p_hi.tolist()}")

    # 4c. Check feature support overlap: what % of test.csv lies outside train range or in high-adv region
    print("\n  Test.csv f18 & adv_prob distribution vs train:")
    print(f"    Test fraction with f18 > max(train f18=-61.95): {(test['f18'] > train['f18'].max()).mean()*100:.2f}%")
    print(f"    Test fraction with adv P(test) > max(train adv P99={np.quantile(adv_tr, 0.99):.4f}): {(adv_te > np.quantile(adv_tr, 0.99)).mean()*100:.2f}%")
    print(f"    Test fraction with adv P(test) >= 0.95: {(adv_te >= 0.95).mean()*100:.2f}%")

    out = {
        "decile_rows": decile_rows,
        "fold_logit_offsets": [np.round(o, 5).tolist() for o in fold_offsets],
    }
    (reports_dir / "shift_decile_diagnostics.json").write_text(json.dumps(out, indent=2))
    print("\nSaved reports/shift_decile_diagnostics.json")


if __name__ == "__main__":
    main()
