"""Production monitoring for the decision engine [S6-12].

Each check returns a value and a status (green / amber / red) against the thresholds below, which are
saved with the results (`THRESHOLDS`). A red status triggers a playbook action in the replay.

- Population stability (PSI) of PD and of the top inputs, against the 2014 calibration year.
  PSI = sum (cur - ref) * ln(cur / ref) over bins (deciles of the reference). Rule of thumb:
  < 0.10 stable, 0.10-0.25 some shift, > 0.25 major shift.
- Actual vs expected charge-offs at equal months on book (see `performance`), with a 95% interval.
- Expected default rate of new bookings against the risk appetite.
- Approval-rate ratio by proxy group (adverse impact ratio, four-fifths rule).
- Reason side check: every directional reason text states the side the applicant is actually on.
- Operations: share of applications rejected at validation; service errors.
"""
import numpy as np
import pandas as pd

from .features import MONOTONE_CONSTRAINTS
from .reasons import REASON_TEXT_DIRECTIONAL

THRESHOLDS = {
    "psi": {"amber": 0.10, "red": 0.25},
    "ae": {"amber_band": [0.9, 1.1], "red_band": [0.8, 1.25]},
    "risk_appetite": {"limit": 0.149, "amber_margin": 0.005, "red_months": 2},
    "air": {"amber": 0.9, "red": 0.8},
    "side_check": {"red_below": 1.0},
    "validation_rejects": {"amber": 0.01},
    "service_errors": {"red": 0.001},
}
GREEN, AMBER, RED = "green", "amber", "red"


def psi(reference, current, bins: int = 10) -> float:
    """PSI of a numeric variable, bins = quantiles of the reference (missing values get their own bin)."""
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
    r = pd.Series(reference).astype(str).value_counts(normalize=True)
    c = pd.Series(current).astype(str).value_counts(normalize=True)
    return _psi_from_shares(r, c)


def _psi_from_shares(r: pd.Series, c: pd.Series, eps: float = 1e-4) -> float:
    idx = r.index.union(c.index)
    r = r.reindex(idx, fill_value=0).clip(lower=eps)
    c = c.reindex(idx, fill_value=0).clip(lower=eps)
    return float(((c - r) * np.log(c / r)).sum())


def status_psi(v: float) -> str:
    t = THRESHOLDS["psi"]
    return RED if v > t["red"] else AMBER if v > t["amber"] else GREEN


def status_ae(ae: dict) -> str:
    """Red: outside 0.8-1.25 and the interval excludes 1. Amber: outside 0.9-1.1 and excludes 1."""
    if not np.isfinite(ae.get("ae", np.nan)):
        return GREEN
    excludes_one = ae["lo"] > 1 or ae["hi"] < 1
    lo, hi = THRESHOLDS["ae"]["red_band"]
    if excludes_one and not lo <= ae["ae"] <= hi:
        return RED
    lo, hi = THRESHOLDS["ae"]["amber_band"]
    return AMBER if excludes_one and not lo <= ae["ae"] <= hi else GREEN


def status_appetite(expected_default_rate: float) -> str:
    t = THRESHOLDS["risk_appetite"]
    if expected_default_rate > t["limit"]:
        return RED
    return AMBER if expected_default_rate > t["limit"] - t["amber_margin"] else GREEN


def status_air(min_air: float) -> str:
    t = THRESHOLDS["air"]
    return RED if min_air < t["red"] else AMBER if min_air < t["amber"] else GREEN


def top_inputs(booster, columns, categorical, n: int = 10) -> list[str]:
    """Raw model inputs with the largest total gain (one-hot columns summed back to their feature)."""
    gain = booster.get_score(importance_type="total_gain")
    by = {}
    for col, g in gain.items():
        src = next((f for f in categorical if col.startswith(f + "_")), col)
        by[src] = by.get(src, 0.0) + g
    return [f for f, _ in sorted(by.items(), key=lambda kv: -kv[1])[:n]]


RISKY_SIDE_BY_CONSTRAINT = {f: ("high" if s > 0 else "low") for f, s in MONOTONE_CONSTRAINTS.items()}


def reason_side_check(dec: pd.DataFrame, X: pd.DataFrame, reference: dict,
                      risky_by_constraint: dict = RISKY_SIDE_BY_CONSTRAINT) -> pd.DataFrame:
    """Independent check of directional reason texts on declines [F-07], as a library function.

    For each directional feature reason: the side the text claims, against the side worked out without
    the engine (the monotone constraint's risky side, otherwise the value against the 2014 median;
    'neutral' when the value is missing). Returns one row per reason with `agrees`.
    """
    rows = []
    decision = dec["decision"].to_numpy()
    r1, r2, r3 = (dec[f"reason_{j}"].to_numpy() for j in (1, 2, 3))
    codes = dec["reason_codes"].to_numpy()
    cols = {f: X[f].to_numpy() for f in REASON_TEXT_DIRECTIONAL if f in X.columns}
    for i in np.flatnonzero(decision == "decline"):
        given = {r1[i], r2[i], r3[i]}
        for f in [c for c in str(codes[i]).split("|") if c]:
            if f not in REASON_TEXT_DIRECTIONAL:
                continue
            high, low = REASON_TEXT_DIRECTIONAL[f]
            claimed = ("high" if high in given else "low" if low in given
                       else "neutral" if f"{high} / {low}" in given else None)
            v = cols[f][i] if f in cols else np.nan
            data_side = "neutral" if pd.isna(v) or f not in reference else (
                "high" if float(v) > reference[f] else "low")
            expected = risky_by_constraint.get(f, data_side) if data_side != "neutral" else "neutral"
            rows.append({"feature": f, "claimed": claimed, "expected": expected})
    t = pd.DataFrame(rows, columns=["feature", "claimed", "expected"])
    t["agrees"] = t["claimed"] == t["expected"]
    return t
