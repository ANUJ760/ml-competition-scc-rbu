"""Shared utilities for GPU monitoring, evaluation metrics, class weighting, and experiment logging."""

from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


EXPERIMENT_COLUMNS = [
    "experiment_id",
    "timestamp",
    "model",
    "parameters",
    "features",
    "categorical_handling",
    "class_weights",
    "validation_method",
    "seed",
    "macro_f1",
    "accuracy",
    "per_class_f1",
    "training_time_s",
    "device",
    "peak_vram_mb",
    "notes",
]


def query_nvidia_smi() -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "mem_used_mb": float(parts[1]),
        "mem_total_mb": float(parts[2]),
        "gpu_util_pct": float(parts[3]),
    }


@contextmanager
def track_resources(poll_interval: float = 0.2):
    """Context manager measuring wall time, peak VRAM via nvidia-smi, and peak GPU util."""
    samples: list[dict] = []
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                samples.append(query_nvidia_smi())
            except Exception:
                pass
            time.sleep(poll_interval)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    info: dict = {}
    t0 = time.perf_counter()
    try:
        yield info
    finally:
        dt_s = time.perf_counter() - t0
        stop.set()
        t.join(timeout=1.0)
        info["duration_s"] = round(dt_s, 3)
        info["peak_vram_mb"] = round(max((s["mem_used_mb"] for s in samples), default=0.0), 1)
        info["peak_gpu_util_pct"] = round(max((s["gpu_util_pct"] for s in samples), default=0.0), 1)
        info["gpu_name"] = samples[0]["gpu_name"] if samples else "unknown"


def compute_class_weights(y_train: np.ndarray, alpha: float, n_classes: int = 7) -> dict[int, float]:
    """Compute w_c = (N / (n_classes * N_c)) ** alpha on training labels only."""
    if alpha == 0.0:
        return {c: 1.0 for c in range(n_classes)}
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    n_total = float(len(y_train))
    weights = (n_total / (n_classes * np.maximum(counts, 1.0))) ** alpha
    return {c: float(weights[c]) for c in range(n_classes)}


def make_sample_weights(y_train: np.ndarray, class_weights: dict[int, float]) -> np.ndarray:
    w_arr = np.array([class_weights[c] for c in range(len(class_weights))], dtype=np.float64)
    return w_arr[y_train]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 7) -> dict:
    """Compute authoritative macro-F1, accuracy, per-class F1, confusion matrix, and distributions."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    acc = float(accuracy_score(y_true, y_pred))
    per_class = f1_score(y_true, y_pred, labels=list(range(n_classes)), average=None)
    per_class_dict = {int(c): round(float(per_class[c]), 6) for c in range(n_classes)}
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    true_dist = np.bincount(y_true, minlength=n_classes).tolist()
    pred_dist = np.bincount(y_pred, minlength=n_classes).tolist()
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    return {
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(acc, 6),
        "per_class_f1": per_class_dict,
        "confusion_matrix": cm.tolist(),
        "true_dist": true_dist,
        "pred_dist": pred_dist,
        "classification_report": report,
    }


def log_experiment(
    log_path: Path,
    *,
    experiment_id: str,
    model: str,
    parameters: dict | str,
    features: str,
    categorical_handling: str,
    class_weights: str,
    validation_method: str,
    seed: int | str,
    metrics: dict,
    training_time_s: float,
    device: str,
    peak_vram_mb: float | str,
    notes: str = "",
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    row = {
        "experiment_id": experiment_id,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "parameters": json.dumps(parameters) if isinstance(parameters, dict) else str(parameters),
        "features": features,
        "categorical_handling": categorical_handling,
        "class_weights": class_weights,
        "validation_method": validation_method,
        "seed": seed,
        "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "per_class_f1": json.dumps(metrics["per_class_f1"]),
        "training_time_s": round(float(training_time_s), 3),
        "device": device,
        "peak_vram_mb": peak_vram_mb,
        "notes": notes,
    }
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def fast_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_classes: int = 7,
) -> float:
    """Vectorized bincount Macro-F1 (matches sklearn.metrics.f1_score(..., average='macro'))."""
    idx = y_true * n_classes + y_pred
    cm = np.bincount(idx, weights=sample_weight, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
    return float(np.mean(f1))


def optimize_probability_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_classes: int = 7,
    n_restarts: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Coordinate-search class probability multipliers maximizing macro-F1.
    w_0 is fixed to 1.0 (scale invariance); returns (multipliers, best_macro_f1).
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)

    def objective(log_w_rest: np.ndarray) -> float:
        w = np.ones(n_classes, dtype=np.float64)
        w[1:] = np.exp(np.clip(log_w_rest, -3.0, 3.0))
        preds = np.argmax(probs * w[None, :], axis=1)
        return -fast_macro_f1(y_true, preds, n_classes=n_classes)

    best_w = np.ones(n_classes, dtype=np.float64)
    best_f1 = fast_macro_f1(y_true, np.argmax(probs, axis=1), n_classes=n_classes)

    starts = [np.zeros(n_classes - 1)]
    counts = np.bincount(y_true, minlength=n_classes).astype(np.float64)
    prior_ratio = counts[0] / np.maximum(counts, 1.0)
    for p in [0.15, 0.3, 0.5]:
        starts.append(np.log(prior_ratio[1:] ** p))
    for _ in range(n_restarts):
        starts.append(rng.normal(0.0, 0.35, size=n_classes - 1))

    for init in starts:
        cur = init.copy()
        cur_f1 = -objective(cur)
        for step_scale in [0.4, 0.2, 0.1, 0.04, 0.015]:
            improved = True
            while improved:
                improved = False
                for idx in range(n_classes - 1):
                    for delta in (-step_scale, step_scale):
                        cand = cur.copy()
                        cand[idx] += delta
                        f1_val = -objective(cand)
                        if f1_val > cur_f1 + 1e-7:
                            cur = cand
                            cur_f1 = f1_val
                            improved = True
        if cur_f1 > best_f1 + 1e-7:
            best_f1 = cur_f1
            best_w = np.ones(n_classes, dtype=np.float64)
            best_w[1:] = np.exp(np.clip(cur, -3.0, 3.0))

    res = minimize(objective, np.log(best_w[1:]), method="Nelder-Mead", options={"maxiter": 150})
    if -res.fun > best_f1 + 1e-7:
        best_f1 = -float(res.fun)
        best_w = np.ones(n_classes, dtype=np.float64)
        best_w[1:] = np.exp(np.clip(res.x, -3.0, 3.0))

    return best_w, best_f1
