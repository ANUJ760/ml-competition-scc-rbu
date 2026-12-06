"""Section 5: Independent final submission integrity & distribution comparison check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    sub_final_path = root / "submissions" / "submission_final.csv"
    sub_cv_path = root / "submissions" / "submission_cv_ensemble.csv"

    train = pd.read_csv(root / "train.csv", usecols=["target"])
    test = pd.read_csv(root / "test.csv", usecols=["id"])
    sub_final = pd.read_csv(sub_final_path)
    sub_cv = pd.read_csv(sub_cv_path)

    # Re-read verification checks
    checks = {
        "row_count": int(len(sub_final)),
        "expected_rows": int(len(test)),
        "exact_308267": len(sub_final) == 308267 == len(test),
        "columns_exact": list(sub_final.columns) == ["id", "target"],
        "no_nulls": int(sub_final.isna().sum().sum()) == 0,
        "id_unique": bool(sub_final["id"].is_unique),
        "ids_exact_match_order": bool(np.array_equal(sub_final["id"].to_numpy(), test["id"].to_numpy())),
        "target_is_int": bool(pd.api.types.is_integer_dtype(sub_final["target"])),
        "target_values_0_to_6": bool(set(sub_final["target"].unique()).issubset(set(range(7)))),
        "reload_ok": True,
    }
    assert all(
        checks[k]
        for k in [
            "exact_308267",
            "columns_exact",
            "no_nulls",
            "id_unique",
            "ids_exact_match_order",
            "target_is_int",
            "target_values_0_to_6",
        ]
    ), f"Check failed: {checks}"

    # Distribution comparisons
    ef = json.loads((reports_dir / "phase_ef_summary.json").read_text())
    oof_dist = ef["ensemble_all"]["ensembles"]["logreg_stack_logprob"]["nested_logit"]["pred_dist"]
    train_dist = np.bincount(train["target"].to_numpy(), minlength=7).tolist()
    cv_dist = np.bincount(sub_cv["target"].to_numpy(), minlength=7).tolist()
    final_dist = np.bincount(sub_final["target"].to_numpy(), minlength=7).tolist()

    def pct(arr):
        s = float(sum(arr))
        return [round(100.0 * x / s, 3) for x in arr]

    agree_cv_final = float(np.mean(sub_cv["target"].to_numpy() == sub_final["target"].to_numpy()))

    dist_table = {
        "train_counts": train_dist,
        "train_pct": pct(train_dist),
        "oof_pred_counts": oof_dist,
        "oof_pred_pct": pct(oof_dist),
        "cv_sub_counts": cv_dist,
        "cv_sub_pct": pct(cv_dist),
        "final_sub_counts": final_dist,
        "final_sub_pct": pct(final_dist),
        "agreement_cv_vs_final_pct": round(agree_cv_final * 100.0, 3),
    }
    print("=== SUBMISSION INTEGRITY CHECKS ===")
    print(json.dumps(checks, indent=2))
    print("\n=== CLASS DISTRIBUTION COMPARISON ===")
    print(json.dumps(dist_table, indent=2))
    (reports_dir / "final_integrity_and_distributions.json").write_text(
        json.dumps({"checks": checks, "distributions": dist_table}, indent=2)
    )


if __name__ == "__main__":
    main()
