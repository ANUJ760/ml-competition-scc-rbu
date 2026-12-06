"""Nested-CV probability multiplier and logit-offset optimization for Macro-F1."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from utils import evaluate_predictions, fast_macro_f1, optimize_probability_multipliers
from validation import compute_density_ratio_weights, evaluate_shift_segments, get_kfold_splits


def optimize_logit_offsets(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_classes: int = 7,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Optimize additive logit offsets b_c (b_0=0): argmax_c (log(p_c + eps) + b_c)."""
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    rng = np.random.default_rng(seed)

    def obj(b_rest: np.ndarray) -> float:
        b = np.zeros(n_classes, dtype=np.float64)
        b[1:] = np.clip(b_rest, -3.0, 3.0)
        preds = np.argmax(log_p + b[None, :], axis=1)
        return -fast_macro_f1(y_true, preds, n_classes=n_classes)

    best_b = np.zeros(n_classes, dtype=np.float64)
    best_f1 = -obj(np.zeros(n_classes - 1))

    starts = [np.zeros(n_classes - 1)]
    for _ in range(3):
        starts.append(rng.normal(0.0, 0.35, size=n_classes - 1))

    for init in starts:
        cur = init.copy()
        cur_f1 = -obj(cur)
        for step in [0.4, 0.2, 0.1, 0.04, 0.015]:
            improved = True
            while improved:
                improved = False
                for i in range(n_classes - 1):
                    for d in (-step, step):
                        cand = cur.copy()
                        cand[i] += d
                        val = -obj(cand)
                        if val > cur_f1 + 1e-7:
                            cur = cand
                            cur_f1 = val
                            improved = True
        if cur_f1 > best_f1 + 1e-7:
            best_f1 = cur_f1
            best_b = np.zeros(n_classes, dtype=np.float64)
            best_b[1:] = np.clip(cur, -3.0, 3.0)

    res = minimize(obj, best_b[1:], method="Nelder-Mead", options={"maxiter": 150})
    if -res.fun > best_f1 + 1e-7:
        best_f1 = -float(res.fun)
        best_b = np.zeros(n_classes, dtype=np.float64)
        best_b[1:] = np.clip(res.x, -3.0, 3.0)
    return best_b, best_f1


def optimize_weighted_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    sample_weight: np.ndarray,
    *,
    n_classes: int = 7,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Optimize probability multipliers for sample-weighted Macro-F1 (test-like distribution)."""
    rng = np.random.default_rng(seed)

    def obj(log_w_rest: np.ndarray) -> float:
        w = np.ones(n_classes, dtype=np.float64)
        w[1:] = np.exp(np.clip(log_w_rest, -3.0, 3.0))
        preds = np.argmax(probs * w[None, :], axis=1)
        return -fast_macro_f1(y_true, preds, sample_weight=sample_weight, n_classes=n_classes)

    best_w = np.ones(n_classes, dtype=np.float64)
    best_f1 = -obj(np.zeros(n_classes - 1))
    starts = [np.zeros(n_classes - 1)] + [rng.normal(0.0, 0.35, size=n_classes - 1) for _ in range(3)]
    for init in starts:
        cur = init.copy()
        cur_f1 = -obj(cur)
        for step in [0.4, 0.2, 0.1, 0.04, 0.015]:
            improved = True
            while improved:
                improved = False
                for i in range(n_classes - 1):
                    for d in (-step, step):
                        cand = cur.copy()
                        cand[i] += d
                        val = -obj(cand)
                        if val > cur_f1 + 1e-7:
                            cur = cand
                            cur_f1 = val
                            improved = True
        if cur_f1 > best_f1 + 1e-7:
            best_f1 = cur_f1
            best_w = np.ones(n_classes, dtype=np.float64)
            best_w[1:] = np.exp(np.clip(cur, -3.0, 3.0))
    return best_w, best_f1


def evaluate_postprocessing_nested(
    oof_probs: np.ndarray,
    y: np.ndarray,
    adv_prob: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    splits = get_kfold_splits(y, n_splits=n_splits, seed=seed)
    iw_all = compute_density_ratio_weights(adv_prob, len(y), 308267, clip_min=0.1, clip_max=10.0)

    argmax_preds = np.argmax(oof_probs, axis=1)
    mult_preds = np.zeros(len(y), dtype=np.int32)
    logit_preds = np.zeros(len(y), dtype=np.int32)
    iw_mult_preds = np.zeros(len(y), dtype=np.int32)

    fold_mults, fold_logits, fold_iw_mults = [], [], []
    log_p = np.log(np.clip(oof_probs, 1e-12, 1.0))

    for fold, (tr_idx, va_idx) in enumerate(splits):
        w_m, _ = optimize_probability_multipliers(oof_probs[tr_idx], y[tr_idx], seed=seed + fold)
        mult_preds[va_idx] = np.argmax(oof_probs[va_idx] * w_m[None, :], axis=1)
        fold_mults.append(w_m.tolist())

        b_l, _ = optimize_logit_offsets(oof_probs[tr_idx], y[tr_idx], seed=seed + fold)
        logit_preds[va_idx] = np.argmax(log_p[va_idx] + b_l[None, :], axis=1)
        fold_logits.append(b_l.tolist())

        w_iw, _ = optimize_weighted_multipliers(oof_probs[tr_idx], y[tr_idx], iw_all[tr_idx], seed=seed + fold)
        iw_mult_preds[va_idx] = np.argmax(oof_probs[va_idx] * w_iw[None, :], axis=1)
        fold_iw_mults.append(w_iw.tolist())

    res = {}
    for name, preds in [
        ("argmax", argmax_preds),
        ("nested_mult", mult_preds),
        ("nested_logit", logit_preds),
        ("nested_iw_mult", iw_mult_preds),
    ]:
        m = evaluate_predictions(y, preds)
        sm = evaluate_shift_segments(y, preds, adv_prob)
        res[name] = {
            "macro_f1": m["macro_f1"],
            "accuracy": m["accuracy"],
            "per_class_f1": m["per_class_f1"],
            "iw_macro_f1": sm["iw_macro_f1"],
            "Q4_testlike_f1": sm["segments"]["Q4_testlike"]["macro_f1_present"],
            "pred_dist": m["pred_dist"],
        }

    # Full OOF fitted parameters (to apply to test if validated!)
    w_full, _ = optimize_probability_multipliers(oof_probs, y, seed=seed)
    b_full, _ = optimize_logit_offsets(oof_probs, y, seed=seed)
    res["full_mult_weights"] = [round(float(x), 5) for x in w_full]
    res["full_logit_offsets"] = [round(float(x), 5) for x in b_full]
    res["mean_fold_mult_weights"] = [round(float(x), 5) for x in np.mean(fold_mults, axis=0)]
    res["mean_fold_logit_offsets"] = [round(float(x), 5) for x in np.mean(fold_logits, axis=0)]
    return res
