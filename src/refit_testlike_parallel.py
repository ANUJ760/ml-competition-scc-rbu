"""Parallel CPU (LightGBM 24-thread) + GPU (RTX 4060 CUDA NN/CB/XGB) 100%-data refit for test-like ensemble."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from finalize_submission import refit_cb_full, refit_lgb_full, refit_nn_full, refit_xgb_full
from predict import write_and_verify_submission
from utils import track_resources


def run_cpu_lgb(root_str: str, n_iter_lgb: int) -> np.ndarray:
    root = Path(root_str)
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    return refit_lgb_full(
        train,
        test,
        y,
        feature_set="fe_v1",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.35,
        lgb_params={
            "objective": "multiclass",
            "num_class": 7,
            "n_estimators": n_iter_lgb,
            "learning_rate": 0.03,
            "num_leaves": 127,
            "min_child_samples": 25,
            "subsample_for_bin": 100000,
            "colsample_bytree": 0.75,
            "subsample": 0.8,
            "subsample_freq": 1,
            "reg_alpha": 0.5,
            "reg_lambda": 3.0,
            "device": "cpu",
            "n_jobs": 24,
            "verbose": -1,
        },
        seeds=[42, 1024],
    )


def run_gpu_models(root_str: str, n_iter_xgb1: int, n_iter_xgb2: int, n_iter_cb: int) -> dict[str, np.ndarray]:
    root = Path(root_str)
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    y = train["target"].to_numpy(dtype=np.int32)
    # Match the validated final refit's two-seed variance reduction.  The old
    # test-like version used one seed for CB/XGB but then blended it 50:50 with
    # the CV ensemble, creating an avoidable source of submission drift.
    out = {}
    out["NN5CV_ResNet_fev2_a025"] = refit_nn_full(
        train,
        test,
        y,
        feature_set="fe_v2",
        alpha=0.25,
        epochs=32,
        seeds=[42, 1024],
    )
    out["CB5CV_fev2_d8_a035"] = refit_cb_full(
        train,
        test,
        y,
        feature_set="fe_v2",
        use_group_stats=True,
        keep_cat_as_num=True,
        alpha=0.35,
        cb_params={
            "iterations": n_iter_cb,
            "learning_rate": 0.065,
            "depth": 8,
            "l2_leaf_reg": 5.0,
            "loss_function": "MultiClass",
            "task_type": "GPU",
            "devices": "0",
            "gpu_ram_part": 0.75,
        },
        seeds=[42, 1024],
    )
    out["XGB5CV_fev2_d7_a035"] = refit_xgb_full(
        train,
        test,
        y,
        feature_set="fe_v2",
        use_group_stats=True,
        use_target_enc=False,
        keep_cat_as_num=True,
        alpha=0.35,
        xgb_params={
            "objective": "multi:softprob",
            "num_class": 7,
            "n_estimators": n_iter_xgb1,
            "learning_rate": 0.035,
            "max_depth": 7,
            "min_child_weight": 5.0,
            "subsample": 0.8,
            "colsample_bytree": 0.75,
            "reg_alpha": 0.5,
            "reg_lambda": 2.5,
            "tree_method": "hist",
            "device": "cuda",
            "enable_categorical": True,
            "max_cat_to_onehot": 8,
        },
        seeds=[42, 1024],
    )
    out["XGB5CV_fev1_te_d7_a0"] = refit_xgb_full(
        train,
        test,
        y,
        feature_set="fe_v1",
        use_group_stats=True,
        use_target_enc=True,
        keep_cat_as_num=True,
        alpha=0.0,
        xgb_params={
            "objective": "multi:softprob",
            "num_class": 7,
            "n_estimators": n_iter_xgb2,
            "learning_rate": 0.035,
            "max_depth": 7,
            "min_child_weight": 5.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "tree_method": "hist",
            "device": "cuda",
            "enable_categorical": True,
            "max_cat_to_onehot": 8,
        },
        seeds=[42, 1024],
    )
    return out


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    submissions_dir = root / "submissions"

    cv1 = json.loads((reports_dir / "cv_part1_summary.json").read_text())
    cv2 = json.loads((reports_dir / "cv_part2_summary.json").read_text())
    rw = json.loads((reports_dir / "testlike_reweight_summary.json").read_text())

    n_iter_lgb = int(np.median(cv2["LGB5CV_fev1_l127_a035"]["best_iters"]) * 1.12)
    n_iter_cb = int(np.median(cv1["CB5CV_fev2_d8_a035"]["best_iters"]) * 1.10)
    n_iter_xgb1 = int(np.median(cv1["XGB5CV_fev2_d7_a035"]["best_iters"]) * 1.12)
    n_iter_xgb2 = int(np.median(cv2["XGB5CV_fev1_te_d7_a0"]["best_iters"]) * 1.12)

    print(f"Launching parallel CPU (LightGBM {n_iter_lgb} trees, 24 threads, 2 seeds) + RTX 4060 GPU (NN + CB + XGB)...")
    with track_resources() as res:
        with ProcessPoolExecutor(max_workers=2) as ex:
            fut_cpu = ex.submit(run_cpu_lgb, str(root), n_iter_lgb)
            fut_gpu = ex.submit(run_gpu_models, str(root), n_iter_xgb1, n_iter_xgb2, n_iter_cb)
            lgb_refit = fut_cpu.result()
            gpu_refit = fut_gpu.result()

    refit_map = {**gpu_refit, "LGB5CV_fev1_l127_a035": lgb_refit}
    ids = [
        "XGB5CV_fev2_d7_a035",
        "XGB5CV_fev1_te_d7_a0",
        "LGB5CV_fev1_l127_a035",
        "CB5CV_fev2_d8_a035",
        "NN5CV_ResNet_fev2_a025",
    ]
    # The current selected "test-like" candidate is unw_logloss_avg.  Make
    # this explicit and fail closed if a later reweighting run selects a
    # candidate which this refit code does not reproduce.  Previously the
    # selected candidate was silently ignored, making its name misleading and
    # allowing a different refit configuration to regress the submission.
    selected = rw["selected"]
    if selected != "unw_logloss_avg":
        raise ValueError(
            f"Selected blend {selected!r} is not implemented by this refit; "
            "run_testlike_reweight.py must export its full blend specification first."
        )
    w_unw = np.asarray(rw["w_unw"], dtype=np.float64)
    cv_tests = [np.load(models_dir / f"{m}_test.npy").astype(np.float64) for m in ids]

    cv_blend = sum(w * t for w, t in zip(w_unw, cv_tests))
    refit_blend = sum(w * refit_map[m] for w, m in zip(w_unw, ids))
    final_reweighted_probs = 0.5 * cv_blend + 0.5 * refit_blend
    agree = float(np.mean(np.argmax(cv_blend, axis=1) == np.argmax(refit_blend, axis=1)))
    print(f"Parallel refit finished in {res['duration_s']}s (peak VRAM={res['peak_vram_mb']}MB), CV vs refit agreement={agree*100:.2f}%")

    test_ids = pd.read_csv(root / "test.csv", usecols=["id"])["id"].to_numpy()
    out_path = submissions_dir / "submission_testlike_reweighted.csv"
    verif = write_and_verify_submission(test_ids, final_reweighted_probs, None, out_path, root / "test.csv")
    verif["parallel_refit_duration_s"] = res["duration_s"]
    verif["parallel_refit_peak_vram_mb"] = res["peak_vram_mb"]
    verif["cv_vs_refit_agreement"] = round(agree, 6)
    verif["selected_oof_blend"] = selected
    verif["model_seeds"] = [42, 1024]
    (reports_dir / "testlike_reweight_verif.json").write_text(json.dumps(verif, indent=2))
    print("Verified final reweighted submission:", json.dumps(verif, indent=2))


if __name__ == "__main__":
    main()
