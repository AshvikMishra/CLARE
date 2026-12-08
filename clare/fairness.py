"""Fair-lending checks on proxy groups (the data has no race, sex or age).

Proxies: Census region and state, 3-digit zip, income band, credit-history length (rough age proxy;
age is ECOA-protected), joint vs individual application (rough marital-status proxy; ECOA-protected).
Findings are about these proxies, not about protected groups directly.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .calibration import CalibratedPD
from .config import ARTIFACTS_DIR, XGB_PARAMS, get_xgb_device
from .features import MONOTONE_CONSTRAINTS, safe_onehot_name

FOUR_FIFTHS = 0.8
CALIBRATION_GAP = 0.02

CENSUS_REGION = {
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"),
    **dict.fromkeys(["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN", "AR", "LA",
                     "OK", "TX"], "South"),
    **dict.fromkeys(["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"], "West"),
}
HISTORY_BANDS = [0, 60, 120, 240, 360, np.inf]          # months of credit history
HISTORY_LABELS = ["<5y", "5-10y", "10-20y", "20-30y", "30y+"]


def proxy_groups(df: pd.DataFrame, income_edges=None, top_zip: int = 30, min_state: int = 1000) -> pd.DataFrame:
    """Proxy group columns for full applications (engineered Stage 1 rows)."""
    out = pd.DataFrame(index=df.index)
    out["region"] = df["addr_state"].map(CENSUS_REGION).fillna("Other")
    counts = df["addr_state"].value_counts()
    out["state"] = df["addr_state"].where(df["addr_state"].map(counts) >= min_state, "Other (small)")
    zips = df["zip_code"].value_counts().index[:top_zip]
    out["zip3"] = df["zip_code"].where(df["zip_code"].isin(zips))
    inc = df["total_effective_income"]
    edges = np.quantile(inc.dropna(), [0, .2, .4, .6, .8, 1]) if income_edges is None else income_edges
    out["income_band"] = pd.cut(inc, np.unique(edges), labels=False, include_lowest=True).map(
        lambda q: f"Q{int(q) + 1}" if pd.notna(q) else np.nan)
    out["credit_history"] = pd.cut(df["months_of_credit_history"], HISTORY_BANDS, labels=HISTORY_LABELS, right=False)
    out["application"] = np.where(df["is_joint_app"] == 1, "joint", "individual")
    return out


def adverse_impact(approve, groups: pd.Series, min_n: int = 500) -> pd.DataFrame:
    """Approval rate per group and adverse impact ratio vs the highest-approval group (flag < 0.8)."""
    t = pd.DataFrame({"g": groups.to_numpy(), "a": np.asarray(approve, bool)}).dropna()
    t = t.groupby("g", observed=True)["a"].agg(n="size", approval_rate="mean")
    t = t[t["n"] >= min_n]
    t["air"] = t["approval_rate"] / t["approval_rate"].max()
    t["flag"] = t["air"] < FOUR_FIFTHS
    return t.sort_values("air")


FICO_BANDS = [0, 680, 700, 720, 750, 800, 900]
DTI_BANDS = [-np.inf, 10, 15, 20, 25, 30, 35, np.inf]


def mix_adjusted_ratio(approve, fico, dti, purpose, groups: pd.Series, min_n: int = 500) -> pd.Series:
    """Approval rate per group divided by the rate its credit mix predicts (Stage 5's check).

    Each applicant's expected approval is the approval rate of their FICO band x DTI band x purpose cell,
    over all groups. A ratio near 1 means the group's raw gap comes from its applicants' credit profiles.
    """
    t = pd.DataFrame({"a": np.asarray(approve, bool), "g": np.asarray(groups),
                      "fb": pd.cut(np.asarray(fico, float), FICO_BANDS, right=False),
                      "db": pd.cut(np.asarray(dti, float), DTI_BANDS, right=False), "pg": np.asarray(purpose)})
    t["expected"] = t.groupby(["fb", "db", "pg"], observed=True)["a"].transform("mean")
    g = t.groupby("g").agg(n=("a", "size"), approval=("a", "mean"), expected=("expected", "mean"))
    g = g[g["n"] >= min_n]
    return (g["approval"] / g["expected"]).rename("mix_adjusted_ratio")


def calibration_by_group(pd_, y, groups: pd.Series, min_n: int = 500) -> pd.DataFrame:
    """Mean PD vs default rate per group. gap > 0 = over-predicted (group penalised)."""
    t = pd.DataFrame({"g": groups.to_numpy(), "pd": np.asarray(pd_, float), "y": np.asarray(y, float)}).dropna()
    t = t.groupby("g", observed=True).agg(n=("y", "size"), mean_pd=("pd", "mean"), default_rate=("y", "mean"))
    t = t[t["n"] >= min_n]
    t["gap"] = t["mean_pd"] - t["default_rate"]
    se = np.sqrt(t["default_rate"] * (1 - t["default_rate"]) / t["n"])
    t["ci_low"], t["ci_high"] = t["gap"] - 1.96 * se, t["gap"] + 1.96 * se
    t["flag"] = (t["gap"].abs() > CALIBRATION_GAP) & ((t["ci_low"] > 0) | (t["ci_high"] < 0))
    return t.sort_values("gap")


def controlled_pd_gap(pd_, controls: pd.DataFrame, groups: pd.Series, min_n: int = 500) -> pd.DataFrame:
    """OLS of logit(PD) on credit controls + group dummies: risk attributed to each group beyond the controls.

    Coefficients are on the log-odds scale relative to the largest group; `pd_pts_at_mean` converts
    to PD points at the sample's mean PD.
    """
    p = np.clip(np.asarray(pd_, float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    g = groups.astype("string").fillna("NA")
    keep = (g.map(g.value_counts()) >= min_n) & controls.notna().all(axis=1) & np.isfinite(z)
    g = g[keep]
    keep = keep & g.reindex(keep.index).map(g.value_counts()).ge(min_n).fillna(False)
    ref = g[keep].value_counts().idxmax()
    D = pd.get_dummies(g[keep], dtype=float).drop(columns=[ref])
    C = controls[keep].astype(float)
    C = (C - C.mean()) / C.std()
    X = np.column_stack([np.ones(keep.sum()), C.to_numpy(), D.to_numpy()])
    beta, *_ = np.linalg.lstsq(X, z[keep.to_numpy()], rcond=None)
    resid = z[keep.to_numpy()] - X @ beta
    cov = np.linalg.pinv(X.T @ X) * resid.var(ddof=X.shape[1])
    k = 1 + C.shape[1]
    coef, se = beta[k:], np.sqrt(np.diag(cov))[k:]
    pbar = p.mean()
    return pd.DataFrame({"coef_logodds": coef, "se": se, "pd_pts_at_mean": coef * pbar * (1 - pbar),
                         "significant": np.abs(coef / se) > 1.96}, index=D.columns).assign(reference=ref) \
        .sort_values("coef_logodds")


def retrain_pd(train: pd.DataFrame, calib: pd.DataFrame, drop=(), add_categorical=(), target: str = "default_flag"):
    """Refit Stage 1 with a changed feature set (same XGBoost settings and constraints, sigmoid on calib).

    drop: features removed; add_categorical: categorical features added (e.g. addr_state for comparison).
    """
    spec = json.loads((ARTIFACTS_DIR / "feature_list.json").read_text())
    features = [f for f in spec["features"] if f not in drop] + [f for f in add_categorical if f not in spec["features"]]
    numeric = [f for f in spec["numeric_features"] if f in features]
    categorical = [f for f in spec["categorical_features"] if f in features] +         [f for f in add_categorical if f not in spec["categorical_features"]]
    onehot = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                feature_name_combiner=safe_onehot_name))])
    pre = ColumnTransformer([("num", "passthrough", numeric), ("cat", onehot, categorical)],
                            verbose_feature_names_out=False).set_output(transform="pandas")
    mono = {f: d for f, d in MONOTONE_CONSTRAINTS.items() if f in numeric}
    pipe = Pipeline([("preprocess", clone(pre)),
                     ("model", XGBClassifier(**XGB_PARAMS, device=get_xgb_device(), monotone_constraints=mono))])
    pipe.fit(train[features], train[target])
    return CalibratedPD(pipe, features, method="sigmoid").fit(calib, calib[target])


def shap_matrix(pd_model: CalibratedPD, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP contributions (raw log-odds) per raw feature (one-hot columns summed back)."""
    pre, booster = pd_model.pipeline[:-1], pd_model.pipeline[-1].get_booster()
    Z = pre.transform(X[pd_model.features])
    contrib = booster.predict(xgb.DMatrix(Z.to_numpy(np.float32), feature_names=list(Z.columns)), pred_contribs=True)
    cats = [c for c in pd_model.features if not pd.api.types.is_numeric_dtype(X[c])]
    src = [next((f for f in cats if col.startswith(f + "_")), col) for col in Z.columns]
    return pd.DataFrame(contrib[:, :-1], columns=src, index=X.index).T.groupby(level=0).sum().T


def shap_by_value(shap: pd.DataFrame, X: pd.DataFrame, by: str, features: list[str], bins: int = 10) -> pd.DataFrame:
    """Mean combined SHAP of `features` by decile of `by`. > 0 means those features raise PD for that decile."""
    v = X[by].to_numpy(float)
    dec = pd.qcut(pd.Series(v, index=X.index).rank(method="first"), bins, labels=range(1, bins + 1))
    return pd.DataFrame({"decile": dec, "value": v, "shap": shap[features].sum(axis=1)}).groupby("decile", observed=True)         .agg(min_value=("value", "min"), max_value=("value", "max"), mean_shap=("shap", "mean"))


def reason_consistency(reason_codes: pd.Series, X: pd.DataFrame, shap: pd.DataFrame) -> pd.DataFrame:
    """For numeric reason features: share of applicants whose value is on the risky side of the median.

    The risky side is the model's own direction for the feature: the sign of the rank correlation
    between the feature's value and its SHAP contribution (e.g. loan amount raises PD in the model even
    though, across applicants, larger loans go to safer borrowers).
    """
    rows = []
    codes = reason_codes[reason_codes.fillna("") != ""].str.split("|").explode()
    for f, idx in codes.groupby(codes).groups.items():
        if f not in X.columns or f not in shap.columns or not pd.api.types.is_numeric_dtype(X[f]) or X[f].nunique() < 3:
            continue
        common = shap.index
        direction = np.sign(X.loc[common, f].corr(shap[f], method="spearman"))
        med = X[f].median()
        v = X.loc[idx, f]
        ok = (v > med) if direction > 0 else (v < med)
        rows.append({"feature": f, "times_given": len(idx), "risky_side_share": float(ok.mean()),
                     "model_direction": "higher = riskier" if direction > 0 else "lower = riskier"})
    return pd.DataFrame(rows).set_index("feature").sort_values("times_given", ascending=False)
