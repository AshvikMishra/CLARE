"""Discrimination, calibration, stability and feature-screening metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

EPS = 1e-6


def ks_statistic(y_true, y_prob) -> float:
    """Max separation between cumulative bad and good distributions."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y_true, y_prob, n_bins=6) -> float:
    """Weighted mean |observed default rate - mean PD| over equal-width PD bins."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def ece_decile(y_true, y_prob, n_bins=10) -> float:
    """ECE over equal-count PD bins (deciles by default) [S1-18].

    Equal-width bins put most loans into 2-3 bins when PDs sit below ~0.35; equal-count
    bins give every bin the same amount of data, so miscalibration can't hide in a wide bin.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = pd.qcut(pd.Series(y_prob).rank(method="first"), q=n_bins, labels=False).to_numpy()
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if np.any(mask):
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def metric_row(name, y_true, y_prob) -> dict:
    y_prob = np.asarray(y_prob)
    return {
        "model": name,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "ks_stat": ks_statistic(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "ece_decile": ece_decile(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
        "mean_pd": float(y_prob.mean()),
        "actual_default_rate": float(np.mean(y_true)),
    }


def _woe_table(bins: pd.Series, y: pd.Series) -> pd.DataFrame:
    g = (
        pd.DataFrame({"bin": bins, "y": np.asarray(y)})
        .groupby("bin", observed=True, dropna=False)
        .agg(total=("y", "count"), bad=("y", "sum"))
        .reset_index()
    )
    g["good"] = g["total"] - g["bad"]
    g["dist_bad"] = (g["bad"] + 0.5) / (g["bad"].sum() + 0.5 * len(g))
    g["dist_good"] = (g["good"] + 0.5) / (g["good"].sum() + 0.5 * len(g))
    g["woe"] = np.log((g["dist_good"] + EPS) / (g["dist_bad"] + EPS))
    g["iv_component"] = (g["dist_good"] - g["dist_bad"]) * g["woe"]
    return g


def woe_iv_from_score(y_true, score, n_bins=10):
    """WOE table and Information Value of a score cut into quantile bins."""
    tbl = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(score)}).dropna()
    if tbl.empty:
        return pd.DataFrame(), np.nan
    bins = pd.qcut(tbl["score"].rank(method="first"), q=n_bins, duplicates="drop")
    g = _woe_table(bins, tbl["y"])
    return g, float(g["iv_component"].sum())


def feature_iv(x: pd.Series, y: pd.Series, n_bins=10, max_categories=30) -> float:
    """Information Value of one feature. Missing values form their own bin."""
    x = x.reset_index(drop=True)
    y = y.reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > n_bins:
        bins = pd.Series(pd.NA, index=x.index, dtype="object")
        present = x.notna()
        bins[present] = pd.qcut(x[present].rank(method="first"), q=n_bins, labels=False).astype(str)
        bins = bins.fillna("missing")
    else:
        bins = x.astype("string").fillna("missing")
        top = bins.value_counts().index[:max_categories]
        bins = bins.where(bins.isin(top), "other")
    return float(_woe_table(bins, y)["iv_component"].sum())


def iv_band(iv: float) -> str:
    if iv < 0.02:
        return "not predictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious (check leakage)"


def feature_screening_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Per-feature missing rate, cardinality, IV and default rate when missing. Use on training data only."""
    y = y.reset_index(drop=True)
    rows = []
    for col in X.columns:
        x = X[col].reset_index(drop=True)
        miss = x.isna()
        iv = feature_iv(x, y)
        rows.append({
            "feature": col,
            "missing_rate": float(miss.mean()),
            "n_unique": int(x.nunique()),
            "iv": iv,
            "iv_band": iv_band(iv),
            "default_rate_when_missing": float(y[miss].mean()) if miss.any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)


def missing_by_year(df: pd.DataFrame, features, year: pd.Series) -> pd.DataFrame:
    """Share of missing values per feature per issue year (only features with any missing)."""
    m = df[features].isna().groupby(year.values).mean().T
    return m[m.max(axis=1) > 0].sort_values(m.columns[0], ascending=False)


def psi(reference, current, bins: int = 10) -> float:
    """Population (score) or Characteristic (input) Stability Index of `current` against `reference`.

    PSI = sum (cur - ref) * ln(cur / ref) over the reference's quantile bins. The outer edges are open
    (-inf, inf), so values outside the reference range still count, and missing values get their own bin,
    so a change in how often a field is missing shows up as drift [fix: the earlier Stage 1 version dropped
    both]. Rule of thumb: < 0.10 stable, 0.10-0.25 some shift, > 0.25 major shift.
    Used by Stage 1 (monthly 2015 vs training) and Stage 6 monitoring (vs 2014).
    """
    ref = pd.Series(reference, dtype=float)
    cur = pd.Series(current, dtype=float)
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return psi_categorical(ref.round(6), cur.round(6))
    edges[0], edges[-1] = -np.inf, np.inf

    def shares(s):
        b = pd.cut(s, edges, labels=False, include_lowest=True)
        counts = b.value_counts(dropna=False)
        return counts / counts.sum()
    return _psi_from_shares(shares(ref), shares(cur))


def psi_categorical(reference, current) -> float:
    """PSI over category shares (missing values count as their own category)."""
    r = pd.Series(reference).astype(str).value_counts(normalize=True)
    c = pd.Series(current).astype(str).value_counts(normalize=True)
    return _psi_from_shares(r, c)


def _psi_from_shares(r: pd.Series, c: pd.Series, eps: float = 1e-4) -> float:
    idx = r.index.union(c.index)
    r = r.reindex(idx, fill_value=0).clip(lower=eps)
    c = c.reindex(idx, fill_value=0).clip(lower=eps)
    return float(((c - r) * np.log(c / r)).sum())
