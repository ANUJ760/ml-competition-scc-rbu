"""Final submission generator, full-data refit option, and strict competition verification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify_submission(sub_path: Path, test_csv_path: Path) -> dict:
    test = pd.read_csv(test_csv_path, usecols=["id"])
    sub = pd.read_csv(sub_path)

    checks = {
        "file_exists": sub_path.exists(),
        "columns_exact": list(sub.columns) == ["id", "target"],
        "row_count_matches_test": len(sub) == len(test),
        "n_rows": int(len(sub)),
        "expected_n_rows": int(len(test)),
        "no_nulls": int(sub.isna().sum().sum()) == 0,
        "id_unique": bool(sub["id"].is_unique),
        "ids_match_test_exact_order": bool(np.array_equal(sub["id"].to_numpy(), test["id"].to_numpy())),
        "target_is_int": bool(pd.api.types.is_integer_dtype(sub["target"])),
        "target_values_valid_0_to_6": bool(set(sub["target"].unique()).issubset(set(range(7)))),
        "pred_class_counts": {int(k): int(v) for k, v in sub["target"].value_counts().sort_index().items()},
        "pred_class_pct": {int(k): round(100.0 * float(v) / len(sub), 3) for k, v in sub["target"].value_counts().sort_index().items()},
    }
    all_ok = all(
        checks[k]
        for k in [
            "file_exists",
            "columns_exact",
            "row_count_matches_test",
            "no_nulls",
            "id_unique",
            "ids_match_test_exact_order",
            "target_is_int",
            "target_values_valid_0_to_6",
        ]
    )
    checks["ALL_PASSED"] = all_ok
    if not all_ok:
        raise AssertionError(f"Submission verification FAILED: {json.dumps(checks, indent=2)}")
    return checks


def write_and_verify_submission(
    test_ids: np.ndarray,
    probs: np.ndarray,
    multipliers: np.ndarray | None,
    out_path: Path,
    test_csv_path: Path,
) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adj_probs = probs if multipliers is None else probs * np.asarray(multipliers)[None, :]
    preds = np.argmax(adj_probs, axis=1).astype(np.int64)
    sub = pd.DataFrame({"id": test_ids, "target": preds})
    sub.to_csv(out_path, index=False)
    return verify_submission(out_path, test_csv_path)
