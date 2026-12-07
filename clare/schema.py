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


def prepare_applications(apps, schema: dict, application_date=None, route: str = "full") -> pd.DataFrame:
    """Validate raw applications and return the frame the engine scores.

    apps: a list of dicts or a DataFrame of raw fields. application_date: the decision date (default
    today); it sets `issue_month` and the credit-history length. Raises ApplicationError listing every
    problem (prefixed with the row number when there are several applications).
    """
    df = pd.DataFrame(apps) if not isinstance(apps, pd.DataFrame) else apps.copy()
    date = pd.Timestamp(application_date) if application_date is not None else pd.Timestamp.today().normalize()
    problems = []
    for i, row in enumerate(df.to_dict("records")):
        p = validate_application(row, schema, route, date)
        problems += [f"row {i}: {x}" for x in p] if len(df) > 1 else p
    if problems:
        raise ApplicationError(problems)
    if route == "shared":
        out = df[SHARED_RAW_FIELDS].copy()
        for f in ("fico", "dti", "loan_amnt"):
            out[f] = out[f].map(_number).astype(float)
        return out
    for f in JOINT_INPUTS:
        if f not in df.columns:
            df[f] = np.nan
    for f in schema["numeric"]:
        if f in df.columns:
            df[f] = pd.to_numeric(df[f].astype(str).str.rstrip("%").replace({"None": np.nan, "nan": np.nan}),
                                  errors="coerce")
    df[DATE_COL] = date
    df["issue_month"] = date.month
    return engineer_features(df)


def save_schema(schema: dict, path) -> None:
    path.write_text(json.dumps(schema, indent=2))


def load_schema(path) -> dict:
    return json.loads(path.read_text())
