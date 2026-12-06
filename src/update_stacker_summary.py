"""Update phase_ef_summary.json with converged scaled LogisticRegression stacker and refresh CV submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from optimize_thresholds import evaluate_postprocessing_nested, optimize_logit_offsets
from predict import write_and_verify_submission
from validation import get_kfold_splits


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    models_dir = root / "models"
    submissions_dir = root / "submissions"

    y = pd.read_csv(root / "train.csv", usecols=["target"])["target"].to_numpy(dtype=np.int32)
    test_ids = pd.read_csv(root / "test.csv", usecols=["id"])["id"].to_numpy()
    adv = np.load(reports_dir / "train_adv_oof_prob.npy")
    splits = get_kfold_splits(y, n_splits=5, seed=42)

    ef = json.loads((reports_dir / "phase_ef_summary.json").read_text())

    best_test_probs = None
    best_oof_probs = None
    for gname in ["ensemble_all", "ensemble_gbdt_only"]:
        ids = ef[gname]["models"]
        oofs = [np.load(models_dir / f"{m}_oof.npy").astype(np.float64) for m in ids]
        tests = [np.load(models_dir / f"{m}_test.npy").astype(np.float64) for m in ids]
        X_m = np.hstack([np.log(np.clip(o, 1e-6, 1.0)) for o in oofs])
        X_t = np.hstack([np.log(np.clip(t, 1e-6, 1.0)) for t in tests])
        meta_oof = np.zeros_like(oofs[0])
        meta_test = np.zeros_like(tests[0])
        for tr_i, va_i in splits:
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
            lr.fit(X_m[tr_i], y[tr_i])
            meta_oof[va_i] = lr.predict_proba(X_m[va_i])
            meta_test += lr.predict_proba(X_t) / 5.0
        ef[gname]["ensembles"]["logreg_stack_logprob"] = evaluate_postprocessing_nested(meta_oof, y, adv, seed=42)
        if gname == "ensemble_all":
            best_oof_probs = meta_oof
            best_test_probs = meta_test

    (reports_dir / "phase_ef_summary.json").write_text(json.dumps(ef, indent=2))
    print("Updated reports/phase_ef_summary.json with converged scaled stacker:")
    print("  ensemble_all logreg_stack_logprob nested_logit:", ef["ensemble_all"]["ensembles"]["logreg_stack_logprob"]["nested_logit"])

    offsets, _ = optimize_logit_offsets(best_oof_probs, y, seed=42)
    adj_test = np.exp(np.log(np.clip(best_test_probs, 1e-12, 1.0)) + offsets[None, :])
    verif = write_and_verify_submission(
        test_ids,
        adj_test,
        None,
        submissions_dir / "submission_cv_ensemble.csv",
        root / "test.csv",
    )
    print("Refreshed submissions/submission_cv_ensemble.csv:", json.dumps(verif, indent=2))


if __name__ == "__main__":
    main()
