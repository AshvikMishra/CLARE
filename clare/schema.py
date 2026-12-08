"""Raw application -> validated, engineered model inputs [F-02].

The engine scores engineered Stage 1 features (effective DTI, credit history in months, FICO and
utilisation fill-ins, risk flags). A real caller sends raw application fields. This module:
- defines which raw fields each route needs (`RAW_FIELDS`, `SHARED_RAW_FIELDS`);
- builds a schema of valid values from Lending Club's accepted-loan file (`build_schema`): the range
  of every numeric field and the allowed values of every categorical field, as Lending Club recorded
  them. Bounds are for catching bad input, not model parameters;
- validates an application against it (`validate_application`), returning every problem at once;
- engineers the model inputs with the same `engineer_features` used in training
  (`prepare_applications`), so training and serving can't drift apart.

Unknown categories are rejected, not mapped to "other": a silent mapping would hide upstream bugs.
Every problem is reported as an ApplicationError, never as a crash [F-17]. Only 36-month loans are
supported: `term` is required on a full application and must be 36 months [F-20].
"""
import json

import numpy as np
import pandas as pd

from .data import DATE_COL
from .features import ENGINEERED, engineer_features

# Raw fields the engineering step reads (besides model features passed through unchanged).
ENGINEER_INPUTS = ["annual_inc", "dti", "earliest_cr_line", "inq_last_6mths", "pub_rec", "delinq_2yrs", "mort_acc"]
JOINT_INPUTS = ["annual_inc_joint", "dti_joint", "verification_status_joint"]
# Must be present and non-missing (the rest may be null: e.g. months since a delinquency that never happened).
REQUIRED_NON_NULL = ["loan_amnt", "annual_inc", "dti", "fico_range_low", "fico_range_high", "earliest_cr_line",
                     "purpose", "home_ownership", "verification_status", "application_type"]
DATE_FIELDS = ["earliest_cr_line"]
TERM_FIELD = "term"
SUPPORTED_TERM = 36
SHARED_RAW_FIELDS = ["fico", "dti", "loan_amnt", "purpose_group"]
# Policy fields get plausibility bounds, not Lending Club's observed range: its accepted loans are already
# filtered by its own policy (FICO >= ~610), and an applicant outside policy must reach the hard rules
# and get a policy decline, not a validation error.
PLAUSIBLE_BOUNDS = {"fico_range_low": [300.0, 850.0], "fico_range_high": [300.0, 850.0],
                    "loan_amnt": [1.0, 100_000.0], "dti": [0.0, 999.0], "annual_inc": [0.0, 1e8],
                    "annual_inc_joint": [0.0, 1e8], "dti_joint": [0.0, 999.0]}
HEADROOM = 2.0  # other numeric fields: valid up to 2x the largest value Lending Club recorded


class ApplicationError(ValueError):
    """The application can't be scored as given: missing fields or invalid values."""

    def __init__(self, problems):
        self.problems = list(problems) if not isinstance(problems, str) else [problems]
        super().__init__("; ".join(self.problems))


def raw_fields(model_features) -> list[str]:
    """Raw fields a full application needs: model features that aren't engineered, plus engineering inputs."""
    passthrough = [f for f in model_features if f not in ENGINEERED]
    return list(dict.fromkeys(passthrough + ENGINEER_INPUTS))


def build_schema(raw: pd.DataFrame, model_features, categorical_features) -> dict:
    """Valid ranges and categories, from Lending Club's raw accepted-loan records."""
    fields = raw_fields(model_features)
    numeric, categorical = {}, {}
    for f in fields + JOINT_INPUTS:
        if f in DATE_FIELDS or f not in raw.columns:
            continue
        col = raw[f]
        if f in categorical_features or f == "verification_status_joint" or not pd.api.types.is_numeric_dtype(col):
            if f == "revol_util" or f == "int_rate":
                col = pd.to_numeric(col.astype(str).str.rstrip("%"), errors="coerce")
            else:
                categorical[f] = sorted(map(str, col.dropna().unique()))
                continue
        lo, hi = float(np.nanmin(col)), float(np.nanmax(col))
        numeric[f] = PLAUSIBLE_BOUNDS.get(f, [min(lo, 0.0), hi * HEADROOM if hi > 0 else hi])
    return {"fields": fields, "joint_fields": JOINT_INPUTS, "required_non_null": REQUIRED_NON_NULL,
            "numeric": numeric, "categorical": categorical, "date_fields": DATE_FIELDS,
            "shared_fields": SHARED_RAW_FIELDS}


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and v.strip() == "")


def _number(v):
    """float(v), or None if v isn't a number. Booleans are not numbers; '45%' is 45."""
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        x = float(v.strip().rstrip("%")) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _term_problem(v) -> str | None:
    digits = "".join(ch for ch in str(v) if ch.isdigit())
    if not digits or int(digits) != SUPPORTED_TERM:
        return f"term must be {SUPPORTED_TERM} months (the only term the models were built for), got {v!r}"
    return None


def validate_application(app: dict, schema: dict, route: str = "full", application_date=None) -> list[str]:
    """Every problem with one raw application (empty list = valid)."""
    if route == "shared":
        return _validate_shared(app, schema)
    problems = []
    missing = [f for f in schema["fields"] + [TERM_FIELD] if f not in app]
    if missing:
        problems.append(f"missing fields: {missing}")
    for f in schema["required_non_null"]:
        if f in app and _is_missing(app[f]):
            problems.append(f"{f} is required")
    for f, (lo, hi) in schema["numeric"].items():
        v = app.get(f)
        if _is_missing(v):
            continue
        x = _number(v)
        if x is None:
            problems.append(f"{f} must be a number, got {v!r}")
            continue
        if not lo <= x <= hi:
            problems.append(f"{f}={x:g} is outside the valid range [{lo:g}, {hi:g}]")
    for f, allowed in schema["categorical"].items():
        v = app.get(f)
        if not _is_missing(v) and str(v) not in allowed:
            problems.append(f"{f}={v!r} is not one of {allowed}")
    for f in schema["date_fields"]:
        v = app.get(f)
        if _is_missing(v):
            continue
        d = pd.to_datetime(v, format="%b-%Y", errors="coerce")
        if pd.isna(d):
            problems.append(f"{f} must look like 'Aug-2003', got {v!r}")
        elif application_date is not None and d > pd.Timestamp(application_date):
            problems.append(f"{f} is after the application date")
    lo, hi = _number(app.get("fico_range_low")), _number(app.get("fico_range_high"))
    if lo is not None and hi is not None and lo > hi:
        problems.append("fico_range_low is above fico_range_high")
    if TERM_FIELD in app and (p := _term_problem(app[TERM_FIELD])):
        problems.append(p)
    if str(app.get("application_type", "")).lower().startswith("joint"):
        for f in ("annual_inc_joint", "dti_joint"):
            if _is_missing(app.get(f)):
                problems.append(f"{f} is required for a joint application")
    return problems


def _validate_shared(app: dict, schema: dict) -> list[str]:
    problems = []
    missing = [f for f in SHARED_RAW_FIELDS if f not in app or _is_missing(app[f])]
    if missing:
        problems.append(f"missing fields: {missing}")
    bounds = {"fico": (300, 850), "dti": tuple(PLAUSIBLE_BOUNDS["dti"]), "loan_amnt": tuple(PLAUSIBLE_BOUNDS["loan_amnt"])}
    for f, (lo, hi) in bounds.items():
        v = app.get(f)
        if _is_missing(v):
            continue
        x = _number(v)
        if x is None:
            problems.append(f"{f} must be a number, got {v!r}")
        elif not lo <= x <= hi:
            problems.append(f"{f}={x:g} is outside the valid range [{lo:g}, {hi:g}]")
    if not _is_missing(app.get(TERM_FIELD)) and (p := _term_problem(app[TERM_FIELD])):
        problems.append(p)
    allowed = schema["categorical"].get("purpose", [])
    v = app.get("purpose_group")
    if not _is_missing(v) and allowed and str(v) not in allowed:
        problems.append(f"purpose_group={v!r} is not one of {allowed}")
    return problems


def _blank(col: pd.Series) -> np.ndarray:
    """Vectorised _is_missing: NaN/None, or a blank string."""
    miss = col.isna().to_numpy().copy()
    if col.dtype == object or pd.api.types.is_string_dtype(col):
        miss = miss | col.map(lambda v: isinstance(v, str) and v.strip() == "").to_numpy(dtype=bool)
    return miss


def validate_frame(df: pd.DataFrame, schema: dict, application_date=None) -> list[list[str]]:
    """validate_application for every row of a DataFrame, vectorised [S6-07].

    Same checks, same messages, same order as validate_application (tested against it), but fast enough for
    a million applications. application_date: one date, a Series aligned with df, or None.
    """
    n = len(df)
    out = [[] for _ in range(n)]
    values = {c: df[c].tolist() for c in df.columns}   # native Python values, for messages

    def add(mask, make):
        for i in np.flatnonzero(mask):
            out[i].append(make(i))

    missing = [f for f in schema["fields"] + [TERM_FIELD] if f not in df.columns]
    if missing:
        add(np.ones(n, bool), lambda i: f"missing fields: {missing}")
    blank = {c: _blank(df[c]) for c in df.columns}
    for f in schema["required_non_null"]:
        if f in df.columns:
            add(blank[f], lambda i, f=f: f"{f} is required")
    for f, (lo, hi) in schema["numeric"].items():
        if f not in df.columns:
            continue
        col = df[f]
        present = ~blank[f]
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            x = col.to_numpy(dtype=float)
        else:
            x = col.map(lambda v: np.nan if _is_missing(v) else (_number(v) if _number(v) is not None else np.inf))
            x = x.to_numpy(dtype=float)
        bad_type = present & ~np.isfinite(x)
        add(bad_type, lambda i, f=f: f"{f} must be a number, got {values[f][i]!r}")
        with np.errstate(invalid="ignore"):
            out_range = present & np.isfinite(x) & ~((x >= lo) & (x <= hi))
        add(out_range, lambda i, f=f, x=x, lo=lo, hi=hi: f"{f}={x[i]:g} is outside the valid range [{lo:g}, {hi:g}]")
    for f, allowed in schema["categorical"].items():
        if f not in df.columns:
            continue
        bad = ~blank[f] & ~df[f].astype(str).isin(allowed).to_numpy()
        add(bad, lambda i, f=f, allowed=allowed: f"{f}={values[f][i]!r} is not one of {allowed}")
    dates = None if application_date is None else (
        pd.to_datetime(application_date).to_numpy() if isinstance(application_date, pd.Series)
        else np.full(n, pd.Timestamp(application_date).to_datetime64()))
    for f in schema["date_fields"]:
        if f not in df.columns:
            continue
        present = ~blank[f]
        d = pd.to_datetime(df[f].where(present), format="%b-%Y", errors="coerce").to_numpy()
        add(present & pd.isna(d), lambda i, f=f: f"{f} must look like 'Aug-2003', got {values[f][i]!r}")
        if dates is not None:
            add(present & ~pd.isna(d) & (d > dates), lambda i, f=f: f"{f} is after the application date")
    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        lo = df["fico_range_low"].map(_number).astype(float).to_numpy()
        hi = df["fico_range_high"].map(_number).astype(float).to_numpy()
        add(~np.isnan(lo) & ~np.isnan(hi) & (lo > hi), lambda i: "fico_range_low is above fico_range_high")
    if TERM_FIELD in df.columns:
        digits = df[TERM_FIELD].astype(str).str.replace(r"\D", "", regex=True)
        ok = digits.ne("") & (pd.to_numeric(digits, errors="coerce") == SUPPORTED_TERM)
        add(~ok.to_numpy(), lambda i: _term_problem(values[TERM_FIELD][i]))
    if "application_type" in df.columns:
        joint = df["application_type"].astype(str).str.lower().str.startswith("joint").to_numpy()
        for f in ("annual_inc_joint", "dti_joint"):
            miss = blank[f] if f in df.columns else np.ones(n, bool)
            add(joint & miss, lambda i, f=f: f"{f} is required for a joint application")
    return out


def _engineer(df: pd.DataFrame, schema: dict, dates) -> pd.DataFrame:
    """Coerce numeric fields and build the engineered model inputs (rows already validated)."""
    df = df.copy()
    for f in JOINT_INPUTS:
        if f not in df.columns:
            df[f] = np.nan
    for f in df.columns:     # JSON null arrives as None; the training imputers only treat NaN as missing
        if df[f].dtype == object:
            df[f] = df[f].where(df[f].notna(), np.nan)
    for f in schema["numeric"]:
        if f in df.columns and not pd.api.types.is_numeric_dtype(df[f]):
            df[f] = pd.to_numeric(df[f].astype(str).str.rstrip("%").replace({"None": np.nan, "nan": np.nan}),
                                  errors="coerce")
    df[DATE_COL] = pd.to_datetime(dates).to_numpy() if isinstance(dates, pd.Series) else dates
    df["issue_month"] = pd.DatetimeIndex(df[DATE_COL]).month
    return engineer_features(df)


def prepare_applications(apps, schema: dict, application_date=None, route: str = "full") -> pd.DataFrame:
    """Validate raw applications and return the frame the engine scores.

    apps: a list of dicts or a DataFrame of raw fields. application_date: the decision date (default
    today); it sets `issue_month` and the credit-history length. Raises ApplicationError listing every
    problem (prefixed with the row number when there are several applications).
    """
    df = pd.DataFrame(apps) if not isinstance(apps, pd.DataFrame) else apps.copy()
    date = pd.Timestamp(application_date) if application_date is not None else pd.Timestamp.today().normalize()
    if route == "shared":
        problems = []
        for i, row in enumerate(df.to_dict("records")):
            p = validate_application(row, schema, route, date)
            problems += [f"row {i}: {x}" for x in p] if len(df) > 1 else p
        if problems:
            raise ApplicationError(problems)
        out = df[SHARED_RAW_FIELDS].copy()
        for f in ("fico", "dti", "loan_amnt"):
            out[f] = out[f].map(_number).astype(float)
        return out
    per_row = validate_frame(df.reset_index(drop=True), schema, date)
    problems = [f"row {i}: {x}" if len(df) > 1 else x for i, p in enumerate(per_row) for x in p]
    if problems:
        raise ApplicationError(problems)
    return _engineer(df, schema, date)


SMALL_BATCH = 16    # up to this many rows, validate row by row (API single decisions)


def prepare_valid(df: pd.DataFrame, schema: dict, application_date) -> tuple[pd.DataFrame, dict]:
    """Full-route batch that keeps going past bad rows [S6-07]: (engineered valid rows, {row position: problems}).

    The service's batch endpoint and the replay use this, so one bad application doesn't stop the rest.
    application_date: one date or a Series aligned with df (the replay uses each loan's issue month).
    """
    df = df.reset_index(drop=True)
    small = len(df) <= SMALL_BATCH
    if small:     # a few rows: the row validator is ~60x faster than the column-wise one (same messages, tested)
        rows = df.to_dict("records")
        day = (application_date if isinstance(application_date, pd.Series)
               else pd.Series(pd.Timestamp(application_date), index=df.index))
        per_row = [validate_application(r, schema, application_date=day.iat[i]) for i, r in enumerate(rows)]
    else:
        per_row = validate_frame(df, schema, application_date)
    bad = {i: p for i, p in enumerate(per_row) if p}
    keep = np.array([not p for p in per_row])
    dates = application_date[keep].reset_index(drop=True) if isinstance(application_date, pd.Series) else (
        pd.Timestamp(application_date))
    if small and keep.any():  # numbers as floats up front, so the frame is built with numeric columns
        numeric = set(schema["numeric"])
        num = lambda v: np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else _number(v)   # noqa: E731
        df = pd.DataFrame([{k: (num(v) if k in numeric else v) for k, v in r.items()} for r in rows],
                          columns=df.columns)
    X = _engineer(df[keep].reset_index(drop=True), schema, dates) if keep.any() else df.iloc[:0]
    X.index = np.flatnonzero(keep)
    return X, bad


def save_schema(schema: dict, path) -> None:
    path.write_text(json.dumps(schema, indent=2))


def load_schema(path) -> dict:
    return json.loads(path.read_text())
