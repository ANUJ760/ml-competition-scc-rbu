"""Run 5-fold OOF ensemble & nested-CV postprocessing evaluation and save validated CV submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble import run_ensemble_evaluation
from optimize_thresholds import optimize_logit_offsets
from predict import write_and_verify_submission
from utils import optimize_probability_multipliers


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    submissions_dir = root / "submissions"

    train = pd.read_csv(root / "train.csv", usecols=["target"])
    test_ids = pd.read_csv(root / "test.csv", usecols=["id"])["id"].to_numpy()
    y = train["target"].to_numpy(dtype=np.int32)
    adv_prob = np.load(reports_dir / "train_adv_oof_prob.npy")

    candidate_ids = [
        "XGB5CV_fev2_d7_a035",
        "XGB5CV_fev1_te_d7_a0",
        "LGB5CV_fev1_l127_a035",
        "CB5CV_fev2_d8_a035",
        "NN5CV_ResNet_fev2_a025",
    ]
    available = [m for m in candidate_ids if (models_dir / f"{m}_oof.npy").exists()]
    gbdt_only = [m for m in available if not m.startswith("NN")]

    ens_all, probs_all = run_ensemble_evaluation(available, models_dir, y, adv_prob, seed=42)
    ens_gbdt, probs_gbdt = run_ensemble_evaluation(gbdt_only, models_dir, y, adv_prob, seed=42)

    print("=== SINGLE MODELS (5-fold OOF) ===")
    for mid, rep in ens_all["single_models"].items():
        print(
            f"  {mid:24s}: argmax={rep['argmax']['macro_f1']:.6f} (iw={rep['argmax']['iw_macro_f1']:.5f}), "
            f"nested_mult={rep['nested_mult']['macro_f1']:.6f} (iw={rep['nested_mult']['iw_macro_f1']:.5f}), "
            f"nested_logit={rep['nested_logit']['macro_f1']:.6f}"
        )

    best_tuple = None
    best_score = -1.0
    for gname, rep, pmap in [("ensemble_all", ens_all, probs_all), ("ensemble_gbdt_only", ens_gbdt, probs_gbdt)]:
        print(f"\n=== {gname} ({rep['models']}) ===")
        for em, er in rep["ensembles"].items():
            w_str = f" weights={er['weights']}" if "weights" in er else ""
            print(f"  [{em}]{w_str}")
            for pp in ["argmax", "nested_mult", "nested_logit", "nested_iw_mult"]:
                sc = er[pp]["macro_f1"]
                iw = er[pp]["iw_macro_f1"]
                q4 = er[pp]["Q4_testlike_f1"]
                print(f"    {pp:15s}: macro_f1={sc:.6f}, acc={er[pp]['accuracy']:.5f}, iw_f1={iw:.5f}, Q4={q4:.5f}")
                if pp in ("argmax", "nested_mult", "nested_logit") and em in pmap and sc > best_score + 1e-6:
                    best_score = sc
                    best_tuple = (gname, em, pp, rep, pmap)

    gname, em, pp, rep, pmap = best_tuple
    oof_blend, test_blend = pmap[em]
    multipliers = None
    if pp == "nested_mult":
        multipliers, _ = optimize_probability_multipliers(oof_blend, y, seed=42)
        print(f"\nBest CV ensemble: {gname}/{em}+{pp} ({best_score:.6f}), multipliers={np.round(multipliers, 4).tolist()}")
    elif pp == "nested_logit":
        offsets, _ = optimize_logit_offsets(oof_blend, y, seed=42)
        print(f"\nBest CV ensemble: {gname}/{em}+{pp} ({best_score:.6f}), offsets={np.round(offsets, 4).tolist()}")
        test_blend = np.exp(np.log(np.clip(test_blend, 1e-12, 1.0)) + offsets[None, :])
    else:
        print(f"\nBest CV ensemble: {gname}/{em}+{pp} ({best_score:.6f})")

    cv_sub_path = submissions_dir / "submission_cv_ensemble.csv"
    verif = write_and_verify_submission(test_ids, test_blend, multipliers, cv_sub_path, root / "test.csv")
    print("Verified CV ensemble submission:", json.dumps(verif, indent=2))

    summary = {"ensemble_all": ens_all, "ensemble_gbdt_only": ens_gbdt, "cv_submission_verif": verif}
    (reports_dir / "ensemble_eval_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
