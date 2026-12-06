"""Evaluate diverse model combinations and nested-CV ensemble weighting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from optimize_thresholds import evaluate_postprocessing_nested
from validation import get_kfold_splits


def optimize_blend_weights_logloss(probs_list: list[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    """Find convex probability weights minimizing multiclass log-loss (proper scoring rule)."""
    m = len(probs_list)
    idx = np.arange(len(y_true))
    true_probs = np.stack([p[idx, y_true] for p in probs_list], axis=0)  # (M, N)

    def obj(raw_w: np.ndarray) -> float:
        ex = np.exp(raw_w - np.max(raw_w))
        w = ex / np.sum(ex)
        p_true = np.dot(w, true_probs)
        return -float(np.mean(np.log(np.clip(p_true, 1e-12, 1.0))))

    res = minimize(obj, np.zeros(m), method="BFGS")
    ex = np.exp(res.x - np.max(res.x))
    return ex / np.sum(ex)


def rank_average(probs_list: list[np.ndarray]) -> np.ndarray:
    from scipy.stats import rankdata

    n, c = probs_list[0].shape
    out = np.zeros((n, c), dtype=np.float64)
    for p in probs_list:
        ranked = np.zeros_like(p, dtype=np.float64)
        for j in range(c):
            ranked[:, j] = rankdata(p[:, j]) / float(n)
        out += ranked
    out /= float(len(probs_list))
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out


def run_ensemble_evaluation(
    model_ids: list[str],
    models_dir: Path,
    y: np.ndarray,
    adv_prob: np.ndarray,
    seed: int = 42,
) -> dict:
    oofs = [np.load(models_dir / f"{mid}_oof.npy").astype(np.float64) for mid in model_ids]
    tests = [np.load(models_dir / f"{mid}_test.npy").astype(np.float64) for mid in model_ids]

    report = {"models": model_ids, "single_models": {}, "ensembles": {}}
    for mid, oof in zip(model_ids, oofs):
        pp = evaluate_postprocessing_nested(oof, y, adv_prob, seed=seed)
        report["single_models"][mid] = pp

    # 1. Equal probability average
    eq_oof = np.mean(oofs, axis=0)
    eq_test = np.mean(tests, axis=0)
    report["ensembles"]["equal_prob_avg"] = evaluate_postprocessing_nested(eq_oof, y, adv_prob, seed=seed)

    # 2. Geometric mean (log-prob average)
    log_oofs = [np.log(np.clip(o, 1e-12, 1.0)) for o in oofs]
    log_tests = [np.log(np.clip(t, 1e-12, 1.0)) for t in tests]
    geo_oof = np.exp(np.mean(log_oofs, axis=0))
    geo_oof /= geo_oof.sum(axis=1, keepdims=True)
    geo_test = np.exp(np.mean(log_tests, axis=0))
    geo_test /= geo_test.sum(axis=1, keepdims=True)
    report["ensembles"]["geometric_avg"] = evaluate_postprocessing_nested(geo_oof, y, adv_prob, seed=seed)

    # 3. Nested log-loss weighted probability average
    splits = get_kfold_splits(y, n_splits=5, seed=seed)
    w_oof = np.zeros_like(eq_oof)
    fold_ws = []
    for tr_idx, va_idx in splits:
        w_fold = optimize_blend_weights_logloss([o[tr_idx] for o in oofs], y[tr_idx])
        fold_ws.append(w_fold)
        for k, o in enumerate(oofs):
            w_oof[va_idx] += w_fold[k] * o[va_idx]
    w_full = optimize_blend_weights_logloss(oofs, y)
    w_test = np.zeros_like(eq_test)
    for k, t in enumerate(tests):
        w_test += w_full[k] * t
    w_res = evaluate_postprocessing_nested(w_oof, y, adv_prob, seed=seed)
    w_res["weights"] = [round(float(x), 4) for x in w_full]
    report["ensembles"]["weighted_prob_avg"] = w_res

    # 4. Rank averaging (OOF)
    rk_oof = rank_average(oofs)
    report["ensembles"]["rank_avg"] = evaluate_postprocessing_nested(rk_oof, y, adv_prob, seed=seed)

    # 5. Logistic Regression meta-learner on OOF log-probabilities (nested 5-fold)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_meta = np.hstack([np.log(np.clip(o, 1e-6, 1.0)) for o in oofs])
    X_meta_test = np.hstack([np.log(np.clip(t, 1e-6, 1.0)) for t in tests])
    meta_oof = np.zeros_like(eq_oof)
    meta_test = np.zeros_like(eq_test)
    for tr_idx, va_idx in splits:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
        lr.fit(X_meta[tr_idx], y[tr_idx])
        meta_oof[va_idx] = lr.predict_proba(X_meta[va_idx])
        meta_test += lr.predict_proba(X_meta_test) / 5.0
    report["ensembles"]["logreg_stack_logprob"] = evaluate_postprocessing_nested(meta_oof, y, adv_prob, seed=seed)

    return report, {
        "equal_prob_avg": (eq_oof, eq_test),
        "geometric_avg": (geo_oof, geo_test),
        "weighted_prob_avg": (w_oof, w_test),
        "logreg_stack_logprob": (meta_oof, meta_test),
    }
