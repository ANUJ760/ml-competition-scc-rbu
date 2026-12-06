"""Analyze how shifted features (f18, f03, f07, f09, f11) behave with target across bins in train."""

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent.parent
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")

    for col in ["f18", "f03", "f07", "f09", "f06"]:
        bins = pd.qcut(train[col], 6)
        ct = pd.crosstab(bins, train["target"], normalize="index") * 100.0
        print(f"\n=== Target % across {col} sextiles in TRAIN ===")
        print(ct.round(2).to_string())
        print(f"Train {col} quantiles [0, .1, .5, .9, 1.0]:", np.round(np.quantile(train[col], [0, 0.1, 0.5, 0.9, 1.0]), 2))
        print(f"Test  {col} quantiles [0, .1, .5, .9, 1.0]:", np.round(np.quantile(test[col], [0, 0.1, 0.5, 0.9, 1.0]), 2))

    # Check overlap fraction of test outside train max/min
    print("\n=== Test fraction outside train [min, max] ===")
    for col in ["f00", "f01", "f02", "f03", "f05", "f06", "f07", "f09", "f14", "f18", "f19"]:
        tr_min, tr_max = train[col].min(), train[col].max()
        below = float((test[col] < tr_min).mean())
        above = float((test[col] > tr_max).mean())
        if below > 0.001 or above > 0.001:
            print(f"  {col}: train=[{tr_min:.2f}, {tr_max:.2f}], test below={below*100:.2f}%, above={above*100:.2f}%")


if __name__ == "__main__":
    main()
