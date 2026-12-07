"""Rejected applications: loading, in-policy filtering and shared features.

Shared features are the fields both the accepted and the rejected file record the
same way. Both populations go through `shared_from_accepted` / `shared_from_rejects`
so the model sees identically defined columns.
"""
import re

import numpy as np
import pandas as pd

from .config import ACCEPTED_PATH, REJECTED_PATH

# FICO era: from Nov 2013 Risk_Score is VantageScore 2.0 (range up to 990).
FICO_ERA_START = pd.Timestamp("2007-01-01")
FICO_ERA_END = pd.Timestamp("2013-10-31")

# Lending Club hard rules, as observed in accepted loans (FICO >= 660 from 2008, DTI < 35, <= $35k).
MIN_SCORE, MAX_SCORE = 660, 850
MAX_DTI = 35.0
MIN_AMOUNT, MAX_AMOUNT = 1000, 35000

SHARED_NUMERIC = ["fico", "dti", "loan_amnt"]
SHARED_CATEGORICAL = ["purpose_group"]  # addr_state removed from all PD models [S1-19]; kept as a column for monitoring
SHARED_FEATURES = SHARED_NUMERIC + SHARED_CATEGORICAL

PURPOSE_CODES = {
    "debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
    "small_business", "car", "medical", "moving", "vacation", "house", "wedding",
    "renewable_energy", "educational",
}

# Free-text title -> purpose code. First match wins, so specific rules come first
# ("credit card consolidation" is credit_card, not debt_consolidation).
_PURPOSE_RULES = [
    ("credit_card", r"credit\s*card|\bcc\b|\bcards?\b"),
    ("debt_consolidation", r"consolidat|\bdebt|pay\s*off|payoff|refinanc|\bbills?\b"),
    ("car", r"\bcar\b|\bauto|vehicle|truck|motorcycle"),
    ("home_improvement", r"home\s*improve|remodel|renovat|kitchen|bathroom|\broof|\bpool\b|repair"),
    ("house", r"home\s*buy|\bhouse\b|down\s*payment|mortgage"),
    ("small_business", r"business|start[\s-]*up|inventory|equipment"),
    ("medical", r"medical|surgery|dental|hospital|doctor"),
    ("wedding", r"wedding|engage|\bring\b"),
    ("moving", r"\bmov(e|ing)\b|relocat"),
    ("vacation", r"vacation|travel|\btrip\b|honeymoon"),
    ("educational", r"educat|school|tuition|student|college"),
    ("renewable_energy", r"solar|renewable|green\s*energy"),
    ("major_purchase", r"purchase|furniture|computer|appliance"),
]
_COMPILED_RULES = [(code, re.compile(pattern)) for code, pattern in _PURPOSE_RULES]


def _map_title(title) -> str:
    if not isinstance(title, str):
        return "other"
    t = title.strip().lower()
    if t in PURPOSE_CODES:
        return t
    for code, rx in _COMPILED_RULES:
        if rx.search(t):
            return code
    return "other"


def title_to_purpose(titles: pd.Series) -> pd.Series:
    """Map loan titles to Lending Club purpose codes (exact code if present, else keyword rules)."""
    uniques = pd.Series(titles.unique())
    mapping = dict(zip(uniques, uniques.map(_map_title)))
    return titles.map(mapping).astype("string")


def load_rejects(path=REJECTED_PATH) -> pd.DataFrame:
    return pd.read_csv(path, engine="pyarrow")


def filter_rejects(r: pd.DataFrame):
    """Keep FICO-era, public-product, in-policy rejected applications.

    Returns (filtered frame with parsed columns, step-by-step row counts).
    """
    log = {"raw_rows": len(r)}
    r = r.assign(
        app_date=pd.to_datetime(r["Application Date"], errors="coerce"),
        dti_num=pd.to_numeric(r["Debt-To-Income Ratio"].astype("string").str.rstrip("%"), errors="coerce"),
    )
    r = r[r["app_date"].between(FICO_ERA_START, FICO_ERA_END)]
    log["fico_era_rows"] = len(r)
    r = r[r["Policy Code"] == 0]
    log["public_product_rows"] = len(r)
    in_policy = (
        r["Risk_Score"].between(MIN_SCORE, MAX_SCORE)
        & (r["dti_num"] >= 0) & (r["dti_num"] < MAX_DTI)
        & r["Amount Requested"].between(MIN_AMOUNT, MAX_AMOUNT)
        & r["State"].notna()
    )
    r = r[in_policy].copy()
    log["in_policy_rows"] = len(r)
    return r, log


def shared_from_rejects(r: pd.DataFrame) -> pd.DataFrame:
    """Shared features for filtered rejects (output of `filter_rejects`)."""
    return pd.DataFrame({
        "fico": r["Risk_Score"].astype(float),
        "dti": r["dti_num"].astype(float),
        "loan_amnt": r["Amount Requested"].astype(float),
        "addr_state": r["State"].astype("string"),
        "purpose_group": title_to_purpose(r["Loan Title"]),
        "app_date": r["app_date"],
    }, index=r.index)


def shared_from_accepted(a: pd.DataFrame) -> pd.DataFrame:
    """Shared features for accepted loans (rows of Stage 1's scored_loans.parquet)."""
    return pd.DataFrame({
        "fico": (a["fico_range_low"] + a["fico_range_high"]) / 2.0,
        "dti": a["dti"].astype(float),
        "loan_amnt": a["loan_amnt"].astype(float),
        "addr_state": a["addr_state"].astype("string"),
        "purpose_group": a["purpose"].astype("string").where(a["purpose"].isin(PURPOSE_CODES), "other"),
    }, index=a.index)


def count_accepted_issued(start=FICO_ERA_START, end=FICO_ERA_END, path=ACCEPTED_PATH) -> int:
    """Number of loans Lending Club issued in [start, end], any term or status.

    Used to set reject weights so rejects vs accepted matches the real applicant mix.
    """
    issued = pd.read_csv(path, engine="pyarrow", usecols=["issue_d"])["issue_d"]
    dates = pd.to_datetime(issued, format="%b-%Y", errors="coerce")
    return int(dates.between(start, end).sum())


def band(series: pd.Series, edges, labels=None) -> pd.Series:
    """Cut a numeric series into labelled bands (for PD-shift reports)."""
    return pd.cut(series, bins=edges, labels=labels, right=False)


FICO_BANDS = [660, 680, 700, 720, 750, 800, np.inf]
DTI_BANDS = [0, 10, 15, 20, 25, 30, 35]
