"""Feature engineering and the origination-time feature audit.

Selection rule: a column is a model input only if it would be known at the moment
of the lending decision. Every column gets an audit row with the reason it was
kept or dropped.
"""
import pandas as pd

from .config import MAX_TRAIN_MISSING
from .data import DATE_COL, TARGET

# --- Explicit drops, each with the reason shown in the audit table ---------------
EXPLICIT_DROP: dict[str, str] = {}


def _drop(cols, reason):
    for col in cols:
        EXPLICIT_DROP[col] = reason


_drop(
    [
        "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
        "recoveries", "collection_recovery_fee", "out_prncp", "out_prncp_inv",
        "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
        "last_fico_range_high", "last_fico_range_low",
        "debt_settlement_flag_date", "orig_projected_additional_accrued_interest",
    ],
    "Post-origination performance field (leakage)",
)
_drop(
    ["pymnt_plan", "payment_plan_start_date"],
    "Post-origination payment/hardship plan field (leakage) [S1-10]",
)
_drop(["funded_amnt", "funded_amnt_inv", "installment"], "Set after the approval decision")
_drop(["grade", "sub_grade", "int_rate"], "Lending Club's own risk grade/price; circular as a PD input")
_drop(["id", "member_id", "url"], "Identifier")
_drop(["desc", "title", "emp_title"], "Free text / high cardinality")
_drop(
    ["policy_code", "hardship_type", "deferral_term", "hardship_length", "disbursement_method"],
    "Constant or near-constant",
)
_drop(
    [
        "dti", "dti_joint", "annual_inc", "annual_inc_joint", "effective_dti",
        "earliest_cr_line", "earliest_cr_date", "inq_last_6mths", "inq_last_6mths_capped",
        "pub_rec", "delinq_2yrs", "mort_acc",
    ],
    "Replaced by an engineered feature",
)
_drop(["zip_code"], "Fair-lending proxy risk; ~900 sparse categories [S1-13]")
_drop(["addr_state"], "Geography is a redlining proxy; Stage 5 showed removing it costs AUC 0.0007 and 0.7% of "
      "realised NPV while narrowing state approval gaps (lowest ratio 0.82 -> 0.94). Kept for monitoring [S1-19]")
_drop(
    ["initial_list_status"],
    "Lending Club investor-allocation decision, not a borrower attribute; drifts over time [S1-14]",
)
_drop(["issue_year"], "Calendar year cannot generalise to unseen vintages [S1-02]")
_drop(["term"], "Constant after the 36-month scope filter [S1-01]")

# --- Name-token drops -------------------------------------------------------------
TOKEN_DROP = {
    "settlement": "Debt-settlement field (post-origination)",
    "recovery": "Recovery field (post-origination)",
    "collection": "Collection field (post-origination)",
    "last_pymnt": "Payment field (post-origination)",
    "next_pymnt": "Payment field (post-origination)",
    "hardship": "Hardship-programme field (post-origination)",
    "sec_app": "Secondary-applicant field, mostly empty; joint signal kept via engineered features",
    "_joint": "Raw joint field, consolidated into engineered features",
}

# Columns that a token would wrongly catch (S1-11). These win over the token rules.
KEEP_OVERRIDE = {
    "is_joint_app": "Engineered joint-application flag (overrides '_joint' token) [S1-11]",
    "collections_12_mths_ex_med": "Bureau field known at origination (overrides 'collection' token) [S1-11]",
}

RAW_DATE_COLS = {DATE_COL, "issue_d"}

ENGINEERED = {
    "issue_month", "is_joint_app", "total_effective_income", "effective_dti_capped",
    "fico_is_missing", "revol_util_missing", "months_of_credit_history",
    "multiple_recent_inquiries", "has_public_record", "has_recent_delinquency",
    "has_mortgage_history",
}

# Monotonic constraints (S1-03): +1 = PD may only rise with the feature, -1 = only fall.
# revol_util is deliberately unconstrained: risk is U-shaped near 0% utilisation.
MONOTONE_CONSTRAINTS = {
    "loan_amnt": 1,
    "effective_dti_capped": 1,
    "fico_range_low": -1,
    "fico_range_high": -1,
}

# Non-feature columns carried into the scored output for later stages (S1-04):
# pricing (Stage 3-4), recoveries for LGD (Stage 3), shared fields for reject inference (Stage 2),
# geography for fair-lending monitoring (Stage 5; not a model input).
PASSTHROUGH_COLS = [
    "id", "loan_status", "term", "int_rate", "grade", "sub_grade",
    "funded_amnt", "installment", "annual_inc", "dti", "zip_code", "addr_state", "title",
    "total_pymnt", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee", "last_pymnt_d",
]


def safe_onehot_name(feature: str, category) -> str:
    """One-hot column name XGBoost accepts (no '[', ']' or '<'), e.g. 'emp_length_lt 1 year'.

    Module-level (not a lambda) so fitted pipelines can be pickled.
    """
    name = f"{feature}_{category}"
    return name.replace("<", "lt ").replace("[", "(").replace("]", ")")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build origination-time risk features. Returns a new frame."""
    df = df.copy()

    # Joint applications: use joint income/DTI when present, keep a flag.
    df["is_joint_app"] = (
        df["annual_inc_joint"].notna() | df["dti_joint"].notna() | df["verification_status_joint"].notna()
    ).astype(int)
    joint = df["is_joint_app"] == 1
    df["total_effective_income"] = df["annual_inc"].where(~joint, df["annual_inc_joint"])
    df["effective_dti"] = df["dti"].where(~joint, df["dti_joint"])

    # DTI above 50 is a policy hard-stop or a data error.
    df["effective_dti_capped"] = df["effective_dti"].clip(upper=50.0)

    # Missing FICO is treated as subprime, not average, and flagged.
    df["fico_is_missing"] = df["fico_range_low"].isna().astype(int)
    df["fico_range_low"] = df["fico_range_low"].fillna(550.0)
    df["fico_range_high"] = df["fico_range_high"].fillna(554.0)

    # Revolving utilisation: parse "xx%" strings; missing treated as high and flagged.
    if pd.api.types.is_string_dtype(df["revol_util"]):
        df["revol_util"] = df["revol_util"].str.replace("%", "", regex=False).astype(float)
    df["revol_util_missing"] = df["revol_util"].isna().astype(int)
    df["revol_util"] = df["revol_util"].fillna(90.0)

    # Credit age at origination, in months.
    earliest = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["months_of_credit_history"] = (
        ((df[DATE_COL] - earliest).dt.days / 30.44).fillna(0).clip(lower=0, upper=600)
    )

    # Simple, explainable risk flags.
    df["multiple_recent_inquiries"] = (df["inq_last_6mths"].fillna(0).clip(upper=5) > 1).astype(int)
    df["has_public_record"] = (df["pub_rec"].fillna(0) > 0).astype(int)
    df["has_recent_delinquency"] = (df["delinq_2yrs"].fillna(0) > 0).astype(int)
    df["has_mortgage_history"] = (df["mort_acc"].fillna(0) > 0).astype(int)
    return df


def audit_features(df: pd.DataFrame):
    """Classify every column as kept/dropped with a reason.

    Rule order: target source -> keep overrides -> explicit drops -> name tokens
    -> raw dates -> engineered -> default keep.
    Returns (audit_df, kept_features).
    """
    rows = []
    for col in df.columns:
        if col == TARGET:
            continue
        col_lower = col.lower()
        token = next((t for t in TOKEN_DROP if t in col_lower), None)

        if col == "loan_status":
            available, kept, reason = False, False, "Target source; never a model input"
        elif col in KEEP_OVERRIDE:
            available, kept, reason = True, True, KEEP_OVERRIDE[col]
        elif col in EXPLICIT_DROP:
            reason = EXPLICIT_DROP[col]
            post = "leakage" in reason or "post-origination" in reason.lower() or "after the approval" in reason
            available, kept = not post, False
        elif token is not None:
            reason = TOKEN_DROP[token]
            available, kept = "post-origination" not in reason, False
        elif col in RAW_DATE_COLS:
            available, kept, reason = True, False, "Raw date; only derived date features are used"
        elif col in ENGINEERED:
            available, kept, reason = True, True, "Engineered risk feature"
        else:
            available, kept, reason = True, True, "Available at origination"

        rows.append({
            "Feature": col,
            "Available at Origination?": "Yes" if available else "No",
            "Kept?": "Yes" if kept else "No",
            "Reason": reason,
        })

    audit_df = (
        pd.DataFrame(rows)
        .sort_values(["Kept?", "Feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    kept = audit_df.loc[audit_df["Kept?"] == "Yes", "Feature"].tolist()
    return audit_df, kept


def drop_sparse_in_train(audit_df: pd.DataFrame, X_train: pd.DataFrame, threshold: float = MAX_TRAIN_MISSING):
    """Drop features that are almost entirely missing in the training years (S1-15).

    Lending Club added many bureau fields in late 2015; they are empty for every
    training vintage, so the model cannot learn from them and they would only
    appear (and shift) in later data. Uses training data only.
    """
    miss = X_train.isna().mean()
    sparse = miss[miss > threshold].index.tolist()
    audit_df = audit_df.copy()
    mask = audit_df["Feature"].isin(sparse)
    audit_df.loc[mask, "Kept?"] = "No"
    audit_df.loc[mask, "Reason"] = f">{threshold:.0%} missing in training years (field introduced later) [S1-15]"
    kept = [f for f in X_train.columns if f not in sparse]
    return audit_df, kept, sparse
