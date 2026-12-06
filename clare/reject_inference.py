"""Reject inference: shared-feature PD models, augmentation methods and the pseudo-reject experiment.

Methods (see docs/stage2-reject-inference-PRD.md):
- accepts_only: train on accepted loans only (the control / "known good-bad" model).
- fuzzy:  each reject enters twice, as bad with weight PD and as good with weight 1 - PD.
- parcel: as fuzzy, but the bad weight is k x PD (capped). k measures how much riskier
          rejects are than accepted look-alikes, and is estimated from data.
- uplift: no retraining. Rejected applicants get min(k x PD_accepts_only, cap) [S2-01].
          Works because the decision engine always knows who was rejected, while a model
          trained on shared features cannot tell a reject from an accepted look-alike.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from .calibration import PD_FLOOR
from .config import XGB_PARAMS
from .features import safe_onehot_name
from .metrics import ece_decile
from .rejects import FICO_BANDS, SHARED_CATEGORICAL, SHARED_FEATURES, SHARED_NUMERIC, band

SHARED_MONOTONE = {"fico": -1, "dti": 1, "loan_amnt": 1}
MAX_BAD_PROB = 0.95
METHODS = ("accepts_only", "fuzzy", "parcel", "uplift")
AUC_TOLERANCE = 0.005  # a method may not lose more than this vs accepts-only to win


def make_shared_pipeline(device: str = "cpu") -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", "passthrough", SHARED_NUMERIC),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                         feature_name_combiner=safe_onehot_name)),
            ]), SHARED_CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = XGBClassifier(**XGB_PARAMS, device=device, monotone_constraints=SHARED_MONOTONE)
    return Pipeline([("preprocess", pre), ("model", model)])


class SharedPD:
    """PD model on the shared features. No post-hoc calibration (it would undo the correction)."""

    def __init__(self, pipeline, method: str, k: float | None = None, pd_floor: float = PD_FLOOR):
        self.pipeline = pipeline
        self.method = method
        self.k = k
        self.pd_floor = pd_floor
        self.features = list(SHARED_FEATURES)

    def fit(self, X, y, sample_weight=None):
        self.pipeline.fit(X[self.features], np.asarray(y), model__sample_weight=sample_weight)
        return self

    def predict_pd(self, X) -> np.ndarray:
        p = self.pipeline.predict_proba(X[self.features])[:, 1]
        return np.clip(p, self.pd_floor, 1 - self.pd_floor)


class UpliftPD:
    """Reject PD = min(k x accepts-only PD, cap). For rejected applicants only [S2-01].

    Ranking among rejects is unchanged; accepted applicants keep the accepts-only (or Stage 1) PD.
    """

    def __init__(self, kgb: SharedPD, k: float, max_pd: float = MAX_BAD_PROB):
        self.kgb = kgb
        self.k = k
        self.max_pd = max_pd
        self.method = "uplift"
        self.features = kgb.features

    def predict_pd(self, X) -> np.ndarray:
        return np.minimum(self.k * self.kgb.predict_pd(X), self.max_pd)


def augment(X_acc, y_acc, X_rej=None, pd_rej=None, method="accepts_only", k=1.0, reject_weight=1.0):
    """Build the training set for a method: accepted loans (weight 1) plus rejects with inferred outcomes."""
    X_a = X_acc[SHARED_FEATURES].reset_index(drop=True)
    y_a = np.asarray(y_acc)
    if method == "accepts_only":
        return X_a, y_a, np.ones(len(X_a))
    if method == "fuzzy":
        p_bad = np.asarray(pd_rej, dtype=float)
    elif method == "parcel":
        p_bad = np.minimum(k * np.asarray(pd_rej, dtype=float), MAX_BAD_PROB)
    else:
        raise ValueError(f"method must be one of {METHODS}")
    X_r = X_rej[SHARED_FEATURES].reset_index(drop=True)
    n_r = len(X_r)
    X = pd.concat([X_a, X_r, X_r], ignore_index=True)
    y = np.concatenate([y_a, np.ones(n_r), np.zeros(n_r)])
    w = np.concatenate([np.ones(len(X_a)), reject_weight * p_bad, reject_weight * (1 - p_bad)])
    return X, y, w


def fit_method(method, X_acc, y_acc, X_rej=None, pd_rej=None, device="cpu", k=1.0, reject_weight=1.0) -> SharedPD:
    X, y, w = augment(X_acc, y_acc, X_rej, pd_rej, method, k, reject_weight)
    return SharedPD(make_shared_pipeline(device), method, k if method == "parcel" else None).fit(X, y, w)


def estimate_k(y_rej, pd_rej) -> float:
    """Uplift: actual default rate of (pseudo-)rejects / mean PD the accepts-only model gives them."""
    return float(np.mean(y_rej) / np.mean(pd_rej))


def riskiest_mask(score, frac: float) -> np.ndarray:
    """Boolean mask selecting exactly round(frac * n) rows with the highest score."""
    score = np.asarray(score)
    n_rej = int(round(frac * len(score)))
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-score, kind="stable")[:n_rej]] = True
    return mask


def evaluate(pd_all, y_all, reject_mask) -> dict:
    """Metrics for a through-the-door population with known outcomes and a marked reject group."""
    pd_all, y_all = np.asarray(pd_all), np.asarray(y_all)
    rej = np.asarray(reject_mask)
    return {
        "mean_pd_rejects": float(pd_all[rej].mean()),
        "actual_dr_rejects": float(y_all[rej].mean()),
        "bias_rejects": float(pd_all[rej].mean() - y_all[rej].mean()),
        "auc_rejects": float(roc_auc_score(y_all[rej], pd_all[rej])),
        "mean_pd_accepts": float(pd_all[~rej].mean()),
        "actual_dr_accepts": float(y_all[~rej].mean()),
        "auc_population": float(roc_auc_score(y_all, pd_all)),
        "ece_decile_population": ece_decile(y_all, pd_all),
        "bias_population": float(pd_all.mean() - y_all.mean()),
    }


def k_by_band(fico, y_rej, pd_rej, edges=FICO_BANDS) -> pd.DataFrame:
    """Uplift diagnostic by FICO band: is the gap between rejects and look-alikes uniform?"""
    df = pd.DataFrame({"fico_band": band(pd.Series(np.asarray(fico)), edges), "y": np.asarray(y_rej),
                       "pd": np.asarray(pd_rej)})
    g = df.groupby("fico_band", observed=True).agg(n=("y", "size"), actual_dr=("y", "mean"), mean_pd_kgb=("pd", "mean"))
    g["k"] = g["actual_dr"] / g["mean_pd_kgb"]
    return g.reset_index()


def run_pseudo_reject_experiment(train_X, train_y, train_rank, eval_X, eval_y, eval_rank, frac, device="cpu"):
    """One pseudo-reject experiment at a given reject rate.

    1. In the training window, the riskiest `frac` by `train_rank` become pseudo-rejects (outcomes hidden).
    2. Fit accepts-only on pseudo-accepts; estimate k from the hidden outcomes of pseudo-rejects.
    3. Fit fuzzy and parcel models on pseudo-accepts + pseudo-rejects; uplift needs no fitting.
    4. In the evaluation window, the riskiest `frac` by `eval_rank` are pseudo-rejects; score every method.

    Returns (results DataFrame, k, k-by-FICO-band DataFrame).
    """
    train_y = np.asarray(train_y)
    tr_rej = riskiest_mask(train_rank, frac)
    ev_rej = riskiest_mask(eval_rank, frac)

    X_a, y_a = train_X[~tr_rej], train_y[~tr_rej]
    X_r, y_r_hidden = train_X[tr_rej], train_y[tr_rej]

    kgb = fit_method("accepts_only", X_a, y_a, device=device)
    pd_r = kgb.predict_pd(X_r)
    k = estimate_k(y_r_hidden, pd_r)
    bands = k_by_band(X_r["fico"], y_r_hidden, pd_r)

    models = {
        "accepts_only": kgb,
        "fuzzy": fit_method("fuzzy", X_a, y_a, X_r, pd_r, device=device),
        "parcel": fit_method("parcel", X_a, y_a, X_r, pd_r, device=device, k=k),
    }
    preds = {name: model.predict_pd(eval_X) for name, model in models.items()}
    # Uplift: accepted applicants keep the accepts-only PD; known rejects get k x PD.
    preds["uplift"] = np.where(ev_rej, UpliftPD(kgb, k).predict_pd(eval_X), preds["accepts_only"])
    rows = [
        {"reject_rate": frac, "method": name, "k": k if name in ("parcel", "uplift") else np.nan,
         **evaluate(p, eval_y, ev_rej)}
        for name, p in preds.items()
    ]
    return pd.DataFrame(rows), k, bands


def choose_winner(results: pd.DataFrame) -> str:
    """Smallest |bias on pseudo-rejects| among methods whose population AUC is within tolerance of accepts-only."""
    base_auc = results.loc[results["method"] == "accepts_only", "auc_population"].iloc[0]
    eligible = results[results["auc_population"] >= base_auc - AUC_TOLERANCE]
    return eligible.loc[eligible["bias_rejects"].abs().idxmin(), "method"]
