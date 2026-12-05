"""Loading, target definition, scope filters and the temporal split."""
import pandas as pd

from .config import ACCEPTED_PATH, TERM_MONTHS, TEST_YEAR, TRAIN_YEARS, VAL_YEAR

TARGET = "default_flag"
DATE_COL = "issue_date_parsed"
LABEL_MAP = {"Fully Paid": 0, "Charged Off": 1}


def load_accepted(path=ACCEPTED_PATH) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def build_target(df_raw: pd.DataFrame, term_months: int = TERM_MONTHS):
    """Label loans, restrict to one term, and keep only matured vintages.

    Steps:
    1. Keep only final outcomes: Fully Paid -> 0, Charged Off -> 1.
    2. Keep only loans of `term_months` (S1-01).
    3. Keep loans issued at least `term_months` before the latest resolved issue
       date, so every loan had its full term to default (limits right-censoring).

    Returns the filtered frame and a dict of row counts for reporting.
    """
    log = {"raw_rows": len(df_raw)}

    status = df_raw["loan_status"].astype("string").str.strip()
    df = df_raw[status.isin(list(LABEL_MAP))].copy()
    df[TARGET] = status[df.index].map(LABEL_MAP).astype("int8")
    log["resolved_rows"] = len(df)

    df[DATE_COL] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df[df[DATE_COL].notna()]

    term = df["term"].astype("string").str.extract(r"(\d+)")[0].astype(float)
    df = df[term == term_months]
    log["term_rows"] = len(df)

    max_issue = df[DATE_COL].max()
    maturity_cutoff = max_issue - pd.DateOffset(months=term_months)
    df = df[df[DATE_COL] <= maturity_cutoff].copy()
    log["mature_rows"] = len(df)
    log["latest_resolved_issue"] = str(max_issue.date())
    log["maturity_cutoff"] = str(maturity_cutoff.date())

    df["issue_year"] = df[DATE_COL].dt.year.astype("int16")
    df["issue_month"] = df[DATE_COL].dt.month.astype("int8")
    return df, log


def temporal_split(df: pd.DataFrame, train_years=TRAIN_YEARS, val_year=VAL_YEAR, test_year=TEST_YEAR):
    """Split by issue year into train / validation / test, sorted by issue date.

    Sorting matters: walk-forward CV (TimeSeriesSplit) assumes rows are in time order.
    """
    df = df.sort_values(DATE_COL, kind="stable")
    year = df[DATE_COL].dt.year
    parts = {
        "train": df[year.isin(list(train_years))],
        "validation": df[year == val_year],
        "test": df[year == test_year],
    }
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"Temporal split produced an empty {name} partition.")
        if part[TARGET].nunique() < 2:
            raise ValueError(f"Temporal split {name} partition has a single target class.")
    return parts
