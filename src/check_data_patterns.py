"""Inspect class-conditional geometry of f07/f09, f01/f14/f19, and (f11, f13) pairs."""

from pathlib import Path
import pandas as pd


def main():
    root = Path(__file__).resolve().parent.parent
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")

    print("=== CLASS-CONDITIONAL MEANS OF SIGNAL FEATURES ===")
    cols = ["f00", "f01", "f02", "f03", "f05", "f06", "f07", "f09", "f11", "f13", "f14", "f18", "f19"]
    print(train.groupby("target")[cols].mean().round(2).to_string())

    print("\n=== CLASS-CONDITIONAL MEANS OF (f07 - f09), (f01 + f14), (f03 - f18) ===")
    tmp = pd.DataFrame({
        "target": train["target"],
        "f07_minus_f09": train["f07"] - train["f09"],
        "f01_plus_f14": train["f01"] + train["f14"],
        "f14_minus_f19": train["f14"] - train["f19"],
        "f05_plus_f06": train["f05"] + train["f06"],
        "f00_minus_f02": train["f00"] - train["f02"],
        "f03_minus_f18": train["f03"] - train["f18"],
    })
    print(tmp.groupby("target").agg(["mean", "std"]).round(2).to_string())

    tr_pairs = set(zip(train["f11"], train["f13"]))
    te_pairs = set(zip(test["f11"], test["f13"]))
    print(f"\n(f11, f13) unique pairs: train={len(tr_pairs)}, test={len(te_pairs)}, unseen_in_test={len(te_pairs - tr_pairs)}")
    te_pair_series = pd.Series(list(zip(test["f11"], test["f13"])))
    unseen_rows = int(te_pair_series.isin(te_pairs - tr_pairs).sum())
    print(f"Test rows with unseen (f11, f13) pair: {unseen_rows} ({100.0*unseen_rows/len(test):.3f}%)")


if __name__ == "__main__":
    main()
