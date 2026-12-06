"""Verify actual GPU execution and measure VRAM / speed across PyTorch, XGBoost, CatBoost, and LightGBM."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb


def query_nvidia_smi() -> dict:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "mem_used_mb": float(parts[2]),
        "mem_total_mb": float(parts[3]),
        "gpu_util_pct": float(parts[4]),
    }


def monitor_during(fn):
    """Run fn() while sampling nvidia-smi peak memory and GPU util in background thread."""
    import threading

    stop = threading.Event()
    samples = []

    def poll():
        while not stop.is_set():
            try:
                samples.append(query_nvidia_smi())
            except Exception:
                pass
            time.sleep(0.1)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    t0 = time.perf_counter()
    res = fn()
    dt = time.perf_counter() - t0
    stop.set()
    t.join(timeout=1.0)
    peak_mem = max((s["mem_used_mb"] for s in samples), default=0.0)
    peak_util = max((s["gpu_util_pct"] for s in samples), default=0.0)
    return res, dt, peak_mem, peak_util


def main():
    root = Path(__file__).resolve().parent.parent
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    results = {"baseline_gpu": query_nvidia_smi(), "libraries": {}}

    # Synthetic benchmark workload: 50k rows, 21 features (2 categorical), 7 classes
    rng = np.random.default_rng(42)
    X_np = rng.standard_normal((50000, 21), dtype=np.float32)
    X_np[:, 11] = rng.integers(0, 4, size=50000)
    X_np[:, 13] = rng.integers(0, 36, size=50000)
    y_np = rng.integers(0, 7, size=50000, dtype=np.int32)
    X_df = pd.DataFrame(X_np, columns=[f"f{i:02d}" for i in range(21)])
    X_df["f11"] = X_df["f11"].astype(np.int32).astype("category")
    X_df["f13"] = X_df["f13"].astype(np.int32).astype("category")

    # 1. PyTorch
    def run_torch():
        torch.cuda.reset_peak_memory_stats()
        a = torch.randn((4096, 4096), device="cuda")
        b = a @ a
        torch.cuda.synchronize()
        return {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "torch_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "checksum": float(b[0, 0].item()),
        }

    torch_res, dt, peak_mem, peak_util = monitor_during(run_torch)
    torch_res.update({"duration_s": round(dt, 3), "smi_peak_mem_mb": peak_mem, "smi_peak_util_pct": peak_util})
    results["libraries"]["pytorch"] = torch_res
    print("PyTorch:", torch_res)

    # 2. XGBoost GPU (with categorical support check)
    def run_xgb():
        clf = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            device="cuda",
            enable_categorical=True,
            eval_metric="mlogloss",
            random_state=42,
        )
        clf.fit(X_df, y_np)
        booster_cfg = json.loads(clf.get_booster().save_config())
        dev_cfg = booster_cfg["learner"]["generic_param"]["device"]
        gb_cfg = booster_cfg["learner"]["gradient_booster"]
        updater_list = gb_cfg.get("updater", [])
        if isinstance(updater_list, list) and updater_list:
            updater_names = [u.get("name") for u in updater_list]
        elif isinstance(updater_list, dict):
            updater_names = list(updater_list.keys())
        else:
            updater_names = list(gb_cfg.keys())
        return {
            "version": xgb.__version__,
            "configured_device": "cuda",
            "booster_device": dev_cfg,
            "updaters": updater_names,
            "enable_categorical": True,
        }

    xgb_res, dt, peak_mem, peak_util = monitor_during(run_xgb)
    xgb_res.update({"duration_s": round(dt, 3), "smi_peak_mem_mb": peak_mem, "smi_peak_util_pct": peak_util})
    results["libraries"]["xgboost"] = xgb_res
    print("XGBoost:", xgb_res)

    # 3. CatBoost GPU
    def run_cat():
        X_cb = X_df.copy()
        X_cb["f11"] = X_cb["f11"].astype(np.int32)
        X_cb["f13"] = X_cb["f13"].astype(np.int32)
        clf = cb.CatBoostClassifier(
            iterations=200,
            depth=6,
            learning_rate=0.1,
            loss_function="MultiClass",
            task_type="GPU",
            devices="0",
            cat_features=["f11", "f13"],
            verbose=0,
            random_seed=42,
        )
        clf.fit(X_cb, y_np)
        return {
            "version": cb.__version__,
            "configured_device": "GPU:0",
            "actual_task_type": clf.get_all_params().get("task_type"),
            "tree_count": clf.tree_count_,
        }

    cb_res, dt, peak_mem, peak_util = monitor_during(run_cat)
    cb_res.update({"duration_s": round(dt, 3), "smi_peak_mem_mb": peak_mem, "smi_peak_util_pct": peak_util})
    results["libraries"]["catboost"] = cb_res
    print("CatBoost:", cb_res)

    # 4. LightGBM GPU (OpenCL) vs CPU comparison (with categoricals!)
    def run_lgb_gpu():
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            num_leaves=63,
            learning_rate=0.1,
            device="gpu",
            random_state=42,
            verbose=1,
        )
        clf.fit(X_df, y_np)
        return {"version": lgb.__version__, "configured_device": "gpu"}

    lgb_gpu_res, dt, peak_mem, peak_util = monitor_during(run_lgb_gpu)
    lgb_gpu_res.update({"duration_s": round(dt, 3), "smi_peak_mem_mb": peak_mem, "smi_peak_util_pct": peak_util})
    results["libraries"]["lightgbm_gpu"] = lgb_gpu_res
    print("LightGBM GPU:", lgb_gpu_res)

    def run_lgb_cpu():
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            num_leaves=63,
            learning_rate=0.1,
            device="cpu",
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_df, y_np)
        return {"version": lgb.__version__, "configured_device": "cpu"}

    lgb_cpu_res, dt, peak_mem, peak_util = monitor_during(run_lgb_cpu)
    lgb_cpu_res.update({"duration_s": round(dt, 3), "smi_peak_mem_mb": peak_mem, "smi_peak_util_pct": peak_util})
    results["libraries"]["lightgbm_cpu"] = lgb_cpu_res
    print("LightGBM CPU:", lgb_cpu_res)

    (logs_dir / "gpu_verification.json").write_text(json.dumps(results, indent=2))
    print("Saved logs/gpu_verification.json")


if __name__ == "__main__":
    main()
