"""Fast nested-CV test-like ensemble reweighting and submission generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predict import write_and_verify_submission
from utils import fast_macro_f1
from validation import compute_density_ratio_weights, get_kfold_splits


def optimize_weighted_logloss_weights(probs_list: list[np.ndarray], y_true: np.ndarray, sample_weight: np.ndarray) -> np.ndarray:
    m = len(probs_list)
    idx = np.arange(len(y_true))
    true_probs = np.stack([p[idx, y_true] for p in probs_list], axis=0)

    def obj(raw_w: np.ndarray) -> float:
        ex = np.exp(raw_w - np.max(raw_w))
        w = ex / np.sum(ex)
        p_true = np.dot(w, true_probs)
        return -float(np.sum(sample_weight * np.log(np.clip(p_true, 1e-12, 1.0))) / np.sum(sample_weight))

    res = minimize(obj, np.zeros(m), method="BFGS")
    ex = np.exp(res.x - np.max(res.x))
    return ex / np.sum(ex)


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    submissions_dir = root / "submissions"

    y = pd.read_csv(root / "train.csv", usecols=["target"])["target"].to_numpy(dtype=np.int32)
    test = pd.read_csv(root / "test.csv", usecols=["id", "f18"])
    test_ids = test["id"].to_numpy()
    adv_tr = np.load(reports_dir / "train_adv_oof_prob.npy")
    splits = get_kfold_splits(y, n_splits=5, seed=42)

    w_iw10 = compute_density_ratio_weights(adv_tr, len(y), len(test), 0.1, 10.0)
    w_iw5 = compute_density_ratio_weights(adv_tr, len(y), len(test), 0.2, 5.0)
    ranks = pd.Series(adv_tr).rank(method="first")
    deciles = pd.qcut(ranks, 10, labels=[f"D{i}" for i in range(1, 11)])
    m_d8_10 = deciles.isin(["D8", "D9", "D10"]).to_numpy()
    m_d9_10 = deciles.isin(["D9", "D10"]).to_numpy()
    m_d10 = (deciles == "D10").to_numpy()

    ids = [
        "XGB5CV_fev2_d7_a035",
        "XGB5CV_fev1_te_d7_a0",
        "LGB5CV_fev1_l127_a035",
        "CB5CV_fev2_d8_a035",
        "NN5CV_ResNet_fev2_a025",
    ]
    oofs = [np.load(models_dir / f"{m}_oof.npy").astype(np.float64) for m in ids]
    tests = [np.load(models_dir / f"{m}_test.npy").astype(np.float64) for m in ids]

    # Reconstruct stacker OOF & test
    X_m = np.hstack([np.log(np.clip(o, 1e-6, 1.0)) for o in oofs])
    X_t = np.hstack([np.log(np.clip(t, 1e-6, 1.0)) for t in tests])
    stack_oof = np.zeros_like(oofs[0])
    stack_test = np.zeros_like(tests[0])
    for tr_i, va_i in splits:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        lr.fit(X_m[tr_i], y[tr_i])
        stack_oof[va_i] = lr.predict_proba(X_m[va_i])
        stack_test += lr.predict_proba(X_t) / 5.0

    # 1. Nested-CV importance-weighted log-loss blend (all 5 models)
    iw_oof = np.zeros_like(oofs[0])
    for tr_i, va_i in splits:
        wf = optimize_weighted_logloss_weights([o[tr_i] for o in oofs], y[tr_i], w_iw10[tr_i])
        for k, o in enumerate(oofs):
            iw_oof[va_i] += wf[k] * o[va_i]
    w_iw_full = optimize_weighted_logloss_weights(oofs, y, w_iw10)
    iw_test = sum(w * t for w, t in zip(w_iw_full, tests))

    # 2. Nested-CV importance-weighted log-loss blend (GBDT-only, no NN extrapolation)
    gbdt_idx = [0, 1, 2, 3]
    oofs_g = [oofs[i] for i in gbdt_idx]
    tests_g = [tests[i] for i in gbdt_idx]
    iw_g_oof = np.zeros_like(oofs[0])
    for tr_i, va_i in splits:
        wf = optimize_weighted_logloss_weights([o[tr_i] for o in oofs_g], y[tr_i], w_iw10[tr_i])
        for k, o in enumerate(oofs_g):
            iw_g_oof[va_i] += wf[k] * o[va_i]
    w_iw_g_full = optimize_weighted_logloss_weights(oofs_g, y, w_iw10)
    iw_g_test = sum(w * t for w, t in zip(w_iw_g_full, tests_g))

    # 3. Unweighted log-loss blend from phase_ef_summary
    ef = json.loads((reports_dir / "phase_ef_summary.json").read_text())
    w_unw = ef["ensemble_all"]["ensembles"]["weighted_prob_avg"]["weights"]
    unw_oof = sum(w * o for w, o in zip(w_unw, oofs))
    unw_test = sum(w * t for w, t in zip(w_unw, tests))

    # 4. Also test blends between stack_oof & iw_oof / unw_oof / iw_g_oof, and mild class-3/4 adjustment
    candidates = {
        "stack_argmax": (stack_oof, stack_test),
        "unw_logloss_avg": (unw_oof, unw_test),
        "iw_logloss_all5": (iw_oof, iw_test),
        "iw_logloss_gbdt": (iw_g_oof, iw_g_test),
        "0.5_stack+0.5_iw_all5": (0.5 * stack_oof + 0.5 * iw_oof, 0.5 * stack_test + 0.5 * iw_test),
        "0.3_stack+0.7_iw_all5": (0.3 * stack_oof + 0.7 * iw_oof, 0.3 * stack_test + 0.7 * iw_test),
        "0.5_stack+0.5_iw_gbdt": (0.5 * stack_oof + 0.5 * iw_g_oof, 0.5 * stack_test + 0.5 * iw_g_test),
        "0.3_stack+0.7_iw_gbdt": (0.3 * stack_oof + 0.7 * iw_g_oof, 0.3 * stack_test + 0.7 * iw_g_test),
        "0.5_unw+0.5_iw_gbdt": (0.5 * unw_oof + 0.5 * iw_g_oof, 0.5 * unw_test + 0.5 * iw_g_test),
    }

    print("w_unw (all5):", [round(float(x), 4) for x in w_unw])
    print("w_iw10 (all5):", [round(float(x), 4) for x in w_iw_full])
    print("w_iw10 (gbdt4):", [round(float(x), 4) for x in w_iw_g_full])
    print("\n=== CANDIDATE TEST-LIKE REWEIGHTED ENSEMBLES (ARGMAX) ===")

    results = {}
    for name, (oof_p, _) in candidates.items():
        pr = np.argmax(oof_p, axis=1)
        f_full = fast_macro_f1(y, pr)
        f_iw10 = fast_macro_f1(y, pr, sample_weight=w_iw10)
        f_iw5 = fast_macro_f1(y, pr, sample_weight=w_iw5)
        f_d8_10 = fast_macro_f1(y[m_d8_10], pr[m_d8_10])
        f_d9_10 = fast_macro_f1(y[m_d9_10], pr[m_d9_10])
        f_d10 = fast_macro_f1(y[m_d10], pr[m_d10])
        acc = float(accuracy_score(y, pr))
        results[name] = {
            "full_f1": round(f_full, 6),
            "iw10_f1": round(f_iw10, 6),
            "iw5_f1": round(f_iw5, 6),
            "d8_10_f1": round(f_d8_10, 6),
            "d9_10_f1": round(f_d9_10, 6),
            "d10_f1": round(f_d10, 6),
            "acc": round(acc, 6),
        }
        print(f"  {name:24s}: Full={f_full:.5f} | iw10={f_iw10:.5f} | iw5={f_iw5:.5f} | D8-10={f_d8_10:.5f} | D9-10={f_d9_10:.5f} | D10={f_d10:.5f} | acc={acc:.5f}")

    # Pick candidate maximizing composite test-like + overall generalization (iw10_f1 + d8_10_f1 + d9_10_f1) / 3
    best_name = max(
        results.keys(),
        key=lambda k: (results[k]["iw10_f1"] + results[k]["d8_10_f1"] + results[k]["d9_10_f1"]) / 3.0,
    )
    print(f"\nSelected test-like reweighted ensemble: {best_name} -> {results[best_name]}")

    best_oof, best_test = candidates[best_name]
    out_path = submissions_dir / "submission_testlike_reweighted.csv"
    verif = write_and_verify_submission(test_ids, best_test, None, out_path, root / "test.csv")
    print("Verified test-like reweighted submission:", json.dumps(verif, indent=2))

    (reports_dir / "testlike_reweight_summary.json").write_text(
        json.dumps(
            {
                "w_unw": [round(float(x), 5) for x in w_unw],
                "w_iw10_all5": [round(float(x), 5) for x in w_iw_full],
                "w_iw10_gbdt4": [round(float(x), 5) for x in w_iw_g_full],
                "results": results,
                "selected": best_name,
                "verification": verif,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
