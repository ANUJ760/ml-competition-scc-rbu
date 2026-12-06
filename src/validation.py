"""Validation splits and distribution-shift-aware evaluation utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def get_holdout_split(y: np.ndarray, test_size: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(y)), y))
    return tr_idx, va_idx


def get_kfold_splits(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def compute_density_ratio_weights(
    adv_prob_train: np.ndarray,
    n_train: int,
    n_test: int,
    clip_min: float = 0.1,
    clip_max: float = 10.0,
) -> np.ndarray:
    """Estimate w(x) = p_test(x) / p_train(x) = (P(test|x)/(1-P(test|x))) * (N_train / N_test)."""
    p = np.clip(adv_prob_train, 1e-4, 1.0 - 1e-4)
    odds = (p / (1.0 - p)) * (float(n_train) / float(n_test))
    w = np.clip(odds, clip_min, clip_max)
    return w / np.mean(w)


def evaluate_shift_segments(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    adv_prob: np.ndarray,
    n_train_total: int = 150000,
    n_test_total: int = 308267,
) -> dict:
    """Compute unweighted Macro-F1, importance-weighted Macro-F1, and quartile Macro-F1/Accuracy."""
    iw = compute_density_ratio_weights(adv_prob, n_train_total, n_test_total, clip_min=0.1, clip_max=10.0)
    iw_f1 = float(f1_score(y_true, y_pred, average="macro", sample_weight=iw, zero_division=0))
    iw_acc = float(accuracy_score(y_true, y_pred, sample_weight=iw))

    q_edges = np.quantile(adv_prob, [0.0, 0.25, 0.5, 0.75, 1.0])
    q_labels = ["Q1_trainlike", "Q2", "Q3", "Q4_testlike"]
    seg_metrics = {}
    for i, lbl in enumerate(q_labels):
        if i < 3:
            mask = (adv_prob >= q_edges[i]) & (adv_prob < q_edges[i + 1])
        else:
            mask = (adv_prob >= q_edges[i]) & (adv_prob <= q_edges[i + 1])
        # Note: some rare classes may be absent in Q4_testlike; compute present-class macro-F1 & acc
        present = np.unique(y_true[mask])
        f1_present = float(f1_score(y_true[mask], y_pred[mask], labels=present, average="macro", zero_division=0))
        acc_seg = float(accuracy_score(y_true[mask], y_pred[mask]))
        seg_metrics[lbl] = {
            "n": int(mask.sum()),
            "n_classes_present": int(len(present)),
            "macro_f1_present": round(f1_present, 6),
            "accuracy": round(acc_seg, 6),
        }

    return {
        "iw_macro_f1": round(iw_f1, 6),
        "iw_accuracy": round(iw_acc, 6),
        "segments": seg_metrics,
    }
