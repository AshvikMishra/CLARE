"""Recession stress: a satellite model linking default to unemployment, scenarios, and stressed portfolios.

Satellite model (loan level):
    logit(default) = a + b * logit(PD_stage1) + c * u_life + issue-year effects [+ state effects]
u_life = the borrower's state unemployment averaged over months 1-24 on book. Year effects absorb
Lending Club's changing underwriting; c is identified from differences across states (and, with
state effects, from within-state changes over time). A scenario's unemployment rise du shifts
every PD by c * du on the log-odds scale.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .economics import loan_economics, pd_band

_EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class SatelliteModel:
    def fit(self, pd_stage1, u_life, year, y, state, state_effects: bool = False):
        X = pd.DataFrame({"logit_pd": logit(pd_stage1), "u_life": np.asarray(u_life, dtype=float)})
        X = X.join(pd.get_dummies(pd.Series(np.asarray(year), name="year"), prefix="y", drop_first=True, dtype=float))
        if state_effects:
            X = X.join(pd.get_dummies(pd.Series(np.asarray(state), name="st"), prefix="st", drop_first=True, dtype=float))
        y = np.asarray(y)
        self.columns_ = list(X.columns)
        self.model_ = LogisticRegression(penalty=None, max_iter=5000).fit(X.to_numpy(), y)
        self.se_ = self._cluster_se(X.to_numpy(), y, np.asarray(state))
        self.state_effects = state_effects
        return self

    def _cluster_se(self, X, y, groups) -> np.ndarray:
        """Cluster-robust (sandwich) standard errors, clustered by state."""
        Xc = np.column_stack([np.ones(len(X)), X])
        p = self.model_.predict_proba(X)[:, 1]
        H = (Xc * (p * (1 - p))[:, None]).T @ Xc
        scores = Xc * (y - p)[:, None]
        S = pd.DataFrame(scores).groupby(groups).sum().to_numpy()
        n_g = len(S)
        B = S.T @ S * n_g / (n_g - 1)
        Hinv = np.linalg.pinv(H)
        return np.sqrt(np.diag(Hinv @ B @ Hinv))[1:]

    def coef(self, name: str) -> tuple[float, float]:
        i = self.columns_.index(name)
        return float(self.model_.coef_[0, i]), float(self.se_[i])

    @property
    def u_coef(self):
        return self.coef("u_life")

    def summary(self) -> dict:
        c, se = self.u_coef
        b, b_se = self.coef("logit_pd")
        return {"u_life_coef": c, "u_life_se": se, "u_life_ci95": [c - 1.96 * se, c + 1.96 * se],
                "logit_pd_coef": b, "logit_pd_se": b_se, "state_effects": self.state_effects}


@dataclass
class Scenario:
    name: str
    du: float = 0.0              # unemployment shock (pts), mapped to PD via the satellite model
    pd_mult: float | None = None # fixed PD multiplier instead of du (cross-checks)
    lgd_add: float = 0.0
    slow_prepay: bool = False    # use the 2007-08 vintage payoff curve
    source: str = ""

    def to_dict(self):
        return asdict(self)


def stress_pd(pd_, scenario: Scenario, u_coef: float, cap: float = 0.99) -> np.ndarray:
    pd_ = np.asarray(pd_, dtype=float)
    if scenario.pd_mult is not None:
        return np.minimum(pd_ * scenario.pd_mult, cap)
    return np.minimum(sigmoid(logit(pd_) + u_coef * scenario.du), cap)


def stressed_economics(amount, rate, pd_, band_pd, installment, f_by_band, lgd, g_t, **kwargs) -> pd.DataFrame:
    """E[NPV], EL, EAD per loan under given PD / LGD / payoff curve (timing band from band_pd)."""
    amount, rate, pd_ = (np.asarray(a, dtype=float) for a in (amount, rate, pd_))
    installment = None if installment is None else np.asarray(installment, dtype=float)
    bands = pd_band(band_pd)
    out = np.full((len(amount), 3), np.nan)
    for b in np.unique(bands):
        m = bands == b
        e = loan_economics(amount[m], rate[m], pd_[m], f_by_band[int(b)], lgd, g_t=g_t,
                           installment=None if installment is None else installment[m], **kwargs)
        out[m] = e[["ead", "el", "e_npv"]].to_numpy()
    return pd.DataFrame(out, columns=["ead", "el", "e_npv"])


def tightest_ceiling(pd_base, pd_stress, base_rate_numer, base_rate_denom, limit, approve=None, grid=None):
    """Loosest PD ceiling (on baseline PD) keeping the stressed default rate within `limit`.

    Stressed default rate of the approved set = baseline rate x (sum stressed PD / sum baseline PD),
    where the baseline rate is given per loan as numer/denom (realised default flag, or expected PD).
    `approve` restricts candidates (e.g. the engine's approvals). Returns (ceiling, curve).
    """
    pd_base, pd_stress = np.asarray(pd_base, float), np.asarray(pd_stress, float)
    num, den = np.asarray(base_rate_numer, float), np.asarray(base_rate_denom, float)
    approve = np.ones(len(pd_base), bool) if approve is None else np.asarray(approve, bool)
    grid = np.round(np.arange(0.02, 1.0001, 0.005), 3) if grid is None else grid
    rows = []
    for c in grid:
        m = approve & (pd_base <= c)
        if not m.any():
            continue
        dr = num[m].sum() / den[m].sum() * pd_stress[m].sum() / pd_base[m].sum()
        rows.append({"ceiling": float(c), "loans": int(m.sum()), "stressed_dr": float(dr)})
    curve = pd.DataFrame(rows)
    ok = curve[curve["stressed_dr"] <= limit]
    return (float(ok["ceiling"].max()) if len(ok) else 0.0), curve
