"""Modular, leakage-free feature engineering pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


ALL_21 = [f"f{i:02d}" for i in range(21)]
NOISE_8 = ["f04", "f08", "f10", "f12", "f15", "f16", "f17", "f20"]
SIGNAL_13 = [c for c in ALL_21 if c not in NOISE_8]
CAT_BASE = ["f11", "f13"]


def add_domain_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row-wise interactions derived from EDA correlation clusters."""
    out = df.copy()
    # f07-f09 cluster (r=0.976 train, 0.928 test)
    out["f07_minus_f09"] = out["f07"] - out["f09"]
    out["f07_plus_f09"] = out["f07"] + out["f09"]
    out["f07_div_f09"] = out["f07"] / (np.abs(out["f09"]) + 1.0)
    # f01-f14-f19-f05-f06 cluster
    out["f01_plus_f14"] = out["f01"] + out["f14"]
    out["f14_minus_f19"] = out["f14"] - out["f19"]
    out["f05_minus_f14"] = out["f05"] - out["f14"]
    out["f05_plus_f06"] = out["f05"] + out["f06"]
    out["f01_plus_f19"] = out["f01"] + out["f19"]
    # f00-f02-f09 cluster
    out["f00_minus_f02"] = out["f00"] - out["f02"]
    out["f00_minus_f09"] = out["f00"] - out["f09"]
    out["f02_minus_f07"] = out["f02"] - out["f07"]
    # Shifted cluster f03-f18
    out["f03_minus_f18"] = out["f03"] - out["f18"]
    out["f03_plus_f18"] = out["f03"] + out["f18"]
    # Categorical interaction
    out["f11_f13"] = (out["f11"].astype(np.int32) * 100 + out["f13"].astype(np.int32)).astype(np.int32)
    return out


class FeatureTransformer:
    """Fold-safe transformer fitting OLS residual + group statistics + smoothed target encoding on train fold only."""

    def __init__(
        self,
        feature_set: str = "signal_13",
        use_cat_interaction: bool = False,
        use_group_stats: bool = False,
        use_target_enc: bool = False,
        keep_cat_as_num: bool = False,
        te_smoothing: float = 20.0,
    ):
        self.feature_set = feature_set
        self.use_cat_interaction = use_cat_interaction
        self.use_group_stats = use_group_stats
        self.use_target_enc = use_target_enc
        self.keep_cat_as_num = keep_cat_as_num
        self.te_smoothing = te_smoothing

        self.slope_07_09_: float = 1.0
        self.intercept_07_09_: float = 0.0
        self.group_stats_: dict = {}
        self.global_means_: dict = {}
        self.te_maps_: dict = {}
        self.class_priors_: np.ndarray | None = None
        self.cat_cols_: list[str] = []

    def _base_select(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.feature_set == "all_21":
            return df[ALL_21].copy()
        elif self.feature_set == "signal_13":
            return df[SIGNAL_13].copy()
        elif self.feature_set in ("fe_v1", "fe_v2", "fe_v2_nof18int"):
            out = add_domain_interactions(df[SIGNAL_13])
            if self.feature_set == "fe_v2_nof18int":
                out = out.drop(columns=["f03_minus_f18", "f03_plus_f18"])
            return out
        else:
            raise ValueError(f"Unknown feature_set: {self.feature_set}")

    def fit(self, X_df: pd.DataFrame, y: np.ndarray) -> "FeatureTransformer":
        base = self._base_select(X_df)
        # Fit OLS residuals strictly on training fold
        ols_pairs = [("f07", "f09")]
        if self.feature_set in ("fe_v2", "fe_v2_nof18int"):
            ols_pairs += [
                ("f01", "f14"),
                ("f14", "f19"),
                ("f05", "f14"),
                ("f05", "f06"),
                ("f00", "f02"),
                ("f00", "f09"),
                ("f01", "f19"),
            ]
        self.ols_params_: dict[tuple[str, str], tuple[float, float]] = {}
        for y_col, x_col in ols_pairs:
            xv = base[x_col].to_numpy(dtype=np.float64)
            yv = base[y_col].to_numpy(dtype=np.float64)
            vx = np.var(xv)
            if vx > 1e-9:
                slope = float(np.cov(xv, yv, ddof=0)[0, 1] / vx)
                intercept = float(np.mean(yv) - slope * np.mean(xv))
            else:
                slope, intercept = 0.0, float(np.mean(yv))
            self.ols_params_[(y_col, x_col)] = (slope, intercept)
        self.slope_07_09_, self.intercept_07_09_ = self.ols_params_[("f07", "f09")]

        # Group stats (mean/std of signal numerical cols grouped by f11 and f13)
        if self.use_group_stats:
            if self.feature_set in ("fe_v2", "fe_v2_nof18int"):
                stat_cols = ["f00", "f01", "f02", "f03", "f05", "f06", "f07", "f09", "f14", "f18", "f19"]
                if self.feature_set == "fe_v2_nof18int":
                    stat_cols = [c for c in stat_cols if c != "f18"]
            else:
                stat_cols = ["f07", "f09", "f03", "f06", "f14", "f18"]
            self.stat_cols_ = stat_cols
            self.global_means_ = {c: float(base[c].mean()) for c in stat_cols}
            self.global_stds_ = {c: max(float(base[c].std()), 1e-6) for c in stat_cols}
            self.group_stats_ = {}
            group_keys = ["f11", "f13"]
            for gcol in group_keys:
                grp = base.groupby(gcol, observed=False)[stat_cols].agg(["mean", "std"])
                self.group_stats_[gcol] = grp

        # Smoothed multiclass target encoding map (for transforming val/test)
        if self.use_target_enc:
            priors = np.bincount(y, minlength=7).astype(np.float64) / len(y)
            self.class_priors_ = priors
            self.te_maps_ = {}
            te_cols = ["f13"] + (["f11_f13"] if "f11_f13" in base.columns else [])
            for col in te_cols:
                col_vals = base[col].astype(np.int32)
                mapping = {}
                df_tmp = pd.DataFrame({"k": col_vals, "y": y})
                counts = df_tmp.groupby("k")["y"].value_counts().unstack(fill_value=0)
                for c in range(7):
                    if c not in counts.columns:
                        counts[c] = 0
                counts = counts[list(range(7))]
                totals = counts.sum(axis=1).to_numpy(dtype=np.float64)[:, None]
                smoothed = (counts.to_numpy(dtype=np.float64) + self.te_smoothing * priors[None, :]) / (
                    totals + self.te_smoothing
                )
                for key, row in zip(counts.index.to_numpy(), smoothed):
                    mapping[int(key)] = row
                self.te_maps_[col] = mapping

        return self

    def _transform_core(self, X_df: pd.DataFrame, te_override: pd.DataFrame | None = None) -> pd.DataFrame:
        out = self._base_select(X_df)
        if self.feature_set in ("fe_v1", "fe_v2", "fe_v2_nof18int"):
            for (y_col, x_col), (slope, intercept) in self.ols_params_.items():
                out[f"{y_col}_resid_{x_col}"] = out[y_col] - (slope * out[x_col] + intercept)

        if self.use_group_stats:
            for gcol in ["f11", "f13"]:
                grp = self.group_stats_[gcol]
                keys = out[gcol].astype(np.int32)
                for c in self.stat_cols_:
                    mean_map = grp[(c, "mean")].to_dict()
                    mapped_mean = keys.map(mean_map).fillna(self.global_means_[c]).to_numpy(dtype=np.float32)
                    diff = out[c].to_numpy(dtype=np.float32) - mapped_mean
                    out[f"{c}_diff_{gcol}_mean"] = diff
                    if self.feature_set in ("fe_v2", "fe_v2_nof18int"):
                        std_map = grp[(c, "std")].to_dict()
                        mapped_std = np.maximum(
                            keys.map(std_map).fillna(self.global_stds_[c]).to_numpy(dtype=np.float32),
                            1e-3,
                        )
                        out[f"{c}_z_{gcol}"] = diff / mapped_std

        if self.use_target_enc:
            if te_override is not None:
                for col in te_override.columns:
                    out[col] = te_override[col].to_numpy(dtype=np.float32)
            else:
                te_cols = ["f13"] + (["f11_f13"] if "f11_f13" in out.columns else [])
                for col in te_cols:
                    mapping = self.te_maps_[col]
                    priors = self.class_priors_
                    vals = out[col].astype(np.int32).to_numpy()
                    mat = np.array([mapping.get(int(v), priors) for v in vals], dtype=np.float32)
                    for c in range(7):
                        out[f"te_{col}_c{c}"] = mat[:, c]

        if self.keep_cat_as_num:
            out["f13_num"] = out["f13"].astype(np.int32)

        cat_cols = ["f11", "f13"]
        if "f11_f13" in out.columns:
            cat_cols.append("f11_f13")
        self.cat_cols_ = cat_cols
        return out

    def fit_transform_train(self, X_df: pd.DataFrame, y: np.ndarray, seed: int = 42) -> pd.DataFrame:
        self.fit(X_df, y)
        te_oof_df = None
        if self.use_target_enc:
            base = self._base_select(X_df)
            te_cols = ["f13"] + (["f11_f13"] if "f11_f13" in base.columns else [])
            te_data = {}
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for col in te_cols:
                oof_mat = np.zeros((len(base), 7), dtype=np.float32)
                vals = base[col].astype(np.int32).to_numpy()
                for tr_i, va_i in skf.split(vals, y):
                    y_tr = y[tr_i]
                    priors = np.bincount(y_tr, minlength=7).astype(np.float64) / len(y_tr)
                    df_tmp = pd.DataFrame({"k": vals[tr_i], "y": y_tr})
                    counts = df_tmp.groupby("k")["y"].value_counts().unstack(fill_value=0)
                    for c in range(7):
                        if c not in counts.columns:
                            counts[c] = 0
                    counts = counts[list(range(7))]
                    totals = counts.sum(axis=1).to_numpy(dtype=np.float64)[:, None]
                    smoothed = (counts.to_numpy(dtype=np.float64) + self.te_smoothing * priors[None, :]) / (
                        totals + self.te_smoothing
                    )
                    mapping = {int(k): row for k, row in zip(counts.index.to_numpy(), smoothed)}
                    oof_mat[va_i] = np.array([mapping.get(int(v), priors) for v in vals[va_i]], dtype=np.float32)
                for c in range(7):
                    te_data[f"te_{col}_c{c}"] = oof_mat[:, c]
            te_oof_df = pd.DataFrame(te_data, index=base.index)
        return self._transform_core(X_df, te_override=te_oof_df)

    def transform(self, X_df: pd.DataFrame) -> pd.DataFrame:
        return self._transform_core(X_df, te_override=None)


def cast_dtypes_for_model(
    df: pd.DataFrame,
    cat_cols: list[str],
    mode: str,
    cat_categories: dict[str, list[int]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    """Prepare DataFrame dtypes for 'lgb_xgb' (category), 'catboost' (int32), or 'numeric' (float32).
    If cat_categories is None, categories are learned from df (call on train fold first, then pass
    returned cat_categories to val/test transforms to prevent unseen-category errors and leakage).
    """
    out = df.copy()
    learned: dict[str, list[int]] = {} if cat_categories is None else cat_categories
    for c in out.columns:
        if c in cat_cols:
            if mode == "lgb_xgb":
                vals = out[c].astype(np.int32)
                if cat_categories is None:
                    cats = sorted(int(v) for v in vals.unique())
                    learned[c] = cats
                else:
                    cats = cat_categories[c]
                out[c] = pd.Categorical(vals, categories=cats)
            elif mode == "catboost":
                out[c] = out[c].astype(np.int32)
            elif mode == "numeric":
                out[c] = out[c].astype(np.float32)
        else:
            out[c] = out[c].astype(np.float32)
    return out, learned
