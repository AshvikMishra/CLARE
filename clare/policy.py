"""Approval policies and portfolio metrics.

Primary policy: approve if expected NPV after costs > hurdle (default 0) and PD <= PD_max.
Comparison:     approve if PD <= tau (the original plan's PD cutoff).
Benchmark:      Lending Club's actual book (approve every accepted loan).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class PricedPD:
    """Price-aware PD for accept/decline decisions at a known price.

    logit(PD_priced) = a + b * logit(PD_stage1) + c * int_rate, fitted on a held-out year.
    Lending Club's price carries information Stage 1 deliberately excludes (its own grade);
    when the decision is whether to accept a loan at that price, the price is legitimately known.
    Stage 1 PD itself stays independent.
    """

    def fit(self, pd_stage1, int_rate, y):
        X = np.column_stack([_logit(pd_stage1), np.asarray(int_rate, dtype=float)])
        self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(X, np.asarray(y))
        return self

    def predict(self, pd_stage1, int_rate):
        X = np.column_stack([_logit(pd_stage1), np.asarray(int_rate, dtype=float)])
        return self.model_.predict_proba(X)[:, 1]

    @property
    def coefficients(self) -> dict:
        return {"intercept": float(self.model_.intercept_[0]), "logit_pd": float(self.model_.coef_[0, 0]),
                "int_rate": float(self.model_.coef_[0, 1])}


def portfolio_metrics(df: pd.DataFrame, approve, name: str = "") -> dict:
    """Portfolio summary for the approved subset of df.

    Needs columns: funded_amnt, default_flag, pd, el, e_npv, r_npv.
    """
    a = np.asarray(approve, dtype=bool)
    sub = df[a]
    funded = float(sub["funded_amnt"].sum())
    return {
        "policy": name,
        "loans": int(a.sum()),
        "approval_rate": float(a.mean()),
        "funded_$m": funded / 1e6,
        "default_rate": float(sub["default_flag"].mean()) if len(sub) else np.nan,
        "mean_pd": float(sub["pd"].mean()) if len(sub) else np.nan,
        "el_$m": float(sub["el"].sum()) / 1e6,
        "expected_npv_$m": float(sub["e_npv"].sum()) / 1e6,
        "realised_npv_$m": float(sub["r_npv"].sum()) / 1e6,
        "realised_return": float(sub["r_npv"].sum()) / funded if funded else np.nan,
    }


def npv_policy(e_npv, pd_, hurdle: float = 0.0, pd_max: float = 1.0) -> np.ndarray:
    return (np.asarray(e_npv) > hurdle) & (np.asarray(pd_) <= pd_max)


def choose_pd_max(df: pd.DataFrame, max_default_rate: float, grid=None, hurdle: float = 0.0) -> float:
    """Loosest PD ceiling whose NPV-approved portfolio keeps default rate <= max_default_rate."""
    grid = np.round(np.arange(0.05, 1.0001, 0.005), 3) if grid is None else grid
    feasible = [
        c for c in grid
        if (m := npv_policy(df["e_npv"], df["pd"], hurdle, c)).any()
        and df.loc[m, "default_flag"].mean() <= max_default_rate
    ]
    return float(max(feasible)) if feasible else float(min(grid))


def choose_reject_pd_max(book_loans: int, book_defaults: float, reject_pd, max_default_rate: float,
                         grid=None) -> float:
    """Loosest PD ceiling on added (rejected) applicants keeping the combined book's default rate within the limit.

    Combined default rate = (book defaults + sum of added PDs) / (book loans + added loans), where
    `reject_pd` holds the PDs of applicants the engine would otherwise approve.
    """
    p = np.sort(np.asarray(reject_pd, dtype=float))
    grid = np.round(np.arange(0.01, 1.0001, 0.001), 3) if grid is None else grid
    feasible = []
    for c in grid:
        n = np.searchsorted(p, c, side="right")
        if (book_defaults + p[:n].sum()) / (book_loans + n) <= max_default_rate:
            feasible.append(c)
    return float(max(feasible)) if feasible else 0.0


def choose_pd_cutoff(df: pd.DataFrame, max_default_rate: float, grid=None, objective: str = "r_npv"):
    """PD cutoff maximising total `objective` subject to default rate <= max_default_rate."""
    grid = np.round(np.arange(0.03, 0.5001, 0.005), 3) if grid is None else grid
    rows = []
    for c in grid:
        m = df["pd"].to_numpy() <= c
        if not m.any():
            continue
        rows.append({"tau": float(c), "objective": float(df.loc[m, objective].sum()),
                     "default_rate": float(df.loc[m, "default_flag"].mean()), "approval_rate": float(m.mean())})
    curve = pd.DataFrame(rows)
    feasible = curve[curve["default_rate"] <= max_default_rate]
    return float(feasible.loc[feasible["objective"].idxmax(), "tau"]), curve


def frontier(df: pd.DataFrame, score, thresholds, approve_if="below") -> pd.DataFrame:
    """Approval rate, default rate and NPV as a threshold on `score` moves."""
    s = np.asarray(score)
    rows = []
    for t in thresholds:
        m = s <= t if approve_if == "below" else s > t
        if m.any():
            rows.append({"threshold": float(t), **portfolio_metrics(df, m)})
    return pd.DataFrame(rows)


def compare_by(df: pd.DataFrame, policies: dict, by: str) -> pd.DataFrame:
    """Approval rate and realised NPV per segment for each policy."""
    out = {}
    for name, mask in policies.items():
        g = df.assign(_a=np.asarray(mask, dtype=bool)).groupby(by, observed=True)
        out[(name, "approval_rate")] = g["_a"].mean()
        out[(name, "realised_npv_$m")] = g.apply(lambda x: x.loc[x["_a"], "r_npv"].sum() / 1e6)
    return pd.DataFrame(out)
