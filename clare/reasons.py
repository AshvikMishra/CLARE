"""Reason codes: the features that pushed an applicant's PD up the most (SHAP on the XGBoost model).

Like the reasons US lenders must give a declined applicant (ECOA / Reg B adverse-action notices),
which must be specific and accurate. Contributions are computed on the model's raw log-odds; the
calibrator is monotone, so the ranking is the same as for the calibrated PD. One-hot columns are
summed back to their source feature.

Direction-aware text [S5-F1]: a numeric feature can raise PD because its value is high OR low (for
example low bankcard use signals a thin file). The text is chosen from the applicant's own value
against a reference median (2014 applicants), so it always describes the applicant's data. Monotone-
constrained features (FICO, DTI, amount) always get their risky-side text: the constraint fixes it.
Geography is not a model input [S1-19] and is never given as a reason.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

EXCLUDED_REASONS = {"addr_state", "issue_month"}

# Numeric features: (text when the value is high, text when it is low).
REASON_TEXT_DIRECTIONAL = {
    "fico": ("Credit score", "Credit score too low"),
    "dti": ("Debt-to-income ratio too high", "Debt-to-income ratio"),
    "loan_amnt": ("Requested amount too high for the credit profile", "Requested amount"),
    "fico_range_low": ("Credit score", "Credit score too low"),
    "fico_range_high": ("Credit score", "Credit score too low"),
    "effective_dti_capped": ("Debt-to-income ratio too high", "Debt-to-income ratio"),
    "total_effective_income": ("Income level", "Income too low for the requested amount"),
    "revol_util": ("High use of revolving credit", "Little use of revolving credit (thin credit file)"),
    "bc_util": ("High use of bankcard credit", "Little use of bankcard credit (thin credit file)"),
    "percent_bc_gt_75": ("Many bankcards above 75% of their limit", "Bankcard balances relative to limits"),
    "bc_open_to_buy": ("Unused bankcard credit", "Little unused bankcard credit"),
    "revol_bal": ("High revolving balance", "Low revolving balance (limited credit use)"),
    "total_rev_hi_lim": ("Total revolving credit limit", "Low total revolving credit limit"),
    "total_bc_limit": ("Total bankcard limit", "Low total bankcard limit"),
    "tot_hi_cred_lim": ("Total credit limit", "Low total credit limit"),
    "avg_cur_bal": ("Average balance across accounts", "Low average balance across accounts"),
    "tot_cur_bal": ("High total balances", "Low total balances"),
    "total_bal_ex_mort": ("High non-mortgage debt", "Low non-mortgage balances (limited credit use)"),
    "total_il_high_credit_limit": ("High instalment credit limits", "Low instalment credit limits"),
    "mths_since_recent_inq": ("Time since last credit inquiry", "Recent credit inquiry"),
    "acc_open_past_24mths": ("Many accounts opened in the last 24 months", "Few accounts opened recently"),
    "num_tl_op_past_12m": ("Many accounts opened in the last 12 months", "Few accounts opened recently"),
    "months_of_credit_history": ("Length of credit history", "Short credit history"),
    "mo_sin_old_rev_tl_op": ("Age of oldest revolving account", "Short revolving credit history"),
    "mo_sin_old_il_acct": ("Age of oldest instalment account", "Short instalment credit history"),
    "mo_sin_rcnt_rev_tl_op": ("Time since last revolving account opened", "Recently opened revolving account"),
    "mo_sin_rcnt_tl": ("Time since last account opened", "Recently opened account"),
    "mths_since_recent_bc": ("Time since last bankcard opened", "Recently opened bankcard"),
    "mort_acc": ("Number of mortgage accounts", "No mortgage history"),
    "mths_since_last_delinq": ("Time since last delinquency", "Recent delinquency"),
    "mths_since_recent_revol_delinq": ("Time since last revolving delinquency", "Recent revolving delinquency"),
    "mths_since_recent_bc_dlq": ("Time since last bankcard delinquency", "Recent bankcard delinquency"),
    "mths_since_last_major_derog": ("Time since major derogatory record", "Recent major derogatory record"),
    "mths_since_last_record": ("Time since public record", "Recent public record"),
    "num_accts_ever_120_pd": ("Accounts ever 120+ days past due", "Number of past-due accounts"),
    "num_tl_90g_dpd_24m": ("Accounts 90+ days past due in the last 24 months", "Number of past-due accounts"),
    "pct_tl_nvr_dlq": ("Share of accounts never delinquent", "Many accounts with past delinquencies"),
    "pub_rec_bankruptcies": ("Bankruptcy on file", "Public records"),
    "tax_liens": ("Tax lien on file", "Public records"),
    "num_actv_rev_tl": ("Many active revolving accounts", "Few active revolving accounts"),
    "num_rev_tl_bal_gt_0": ("Many revolving accounts carrying a balance", "Few revolving accounts in use"),
    "num_actv_bc_tl": ("Many active bankcards", "Few active bankcards"),
    "num_bc_tl": ("Many bankcard accounts", "Few bankcard accounts"),
    "num_bc_sats": ("Many bankcards in good standing", "Few bankcards in good standing"),
    "num_il_tl": ("Many instalment accounts", "Few instalment accounts"),
    "num_op_rev_tl": ("Many open revolving accounts", "Few open revolving accounts"),
    "num_rev_accts": ("Many revolving accounts", "Few revolving accounts"),
    "num_sats": ("Many accounts in good standing", "Few accounts in good standing"),
    "open_acc": ("Many open accounts", "Few open accounts"),
    "total_acc": ("Many credit accounts", "Few credit accounts (limited credit history)"),
}
# Monotone-constrained features (Stage 1 MONOTONE_CONSTRAINTS, Stage 2 SHARED_MONOTONE): PD can only rise
# on one side, so a positive SHAP contribution always means the value is on that side of the model's
# average applicant (which need not match the 2014 median, e.g. a 700 FICO among rejected applicants).
MONOTONE_RISKY_SIDE = {
    "fico": "low", "fico_range_low": "low", "fico_range_high": "low",
    "dti": "high", "effective_dti_capped": "high", "loan_amnt": "high",
}

# Binary flags and categorical features: one fixed text.
REASON_TEXT = {
    "purpose_group": "Loan purpose carries higher risk",
    "purpose": "Loan purpose carries higher risk",
    "fico_is_missing": "No credit score on file",
    "emp_length": "Length of employment",
    "home_ownership": "Housing status",
    "verification_status": "Income verification status",
    "revol_util_missing": "Revolving credit use not reported",
    "multiple_recent_inquiries": "Several recent credit inquiries",
    "has_mortgage_history": "No mortgage history",
    "has_recent_delinquency": "Recent delinquency",
    "has_public_record": "Public record on file",
    "is_joint_app": "Application type",
    "application_type": "Application type",
}

# Engine-level reasons (not from SHAP).
REASON_DOWNSIZED = "Requested amount is more than the credit profile supports; a smaller loan is offered"
REASON_NO_PRICE = "Risk too high to lend at any allowed interest rate"
REASON_STRESS = "Not profitable under the stressed default assumption"
REASON_RISK_LIMIT = "Risk above the portfolio's default-rate limit"
REASON_RATE_TOO_LOW = "Offered interest rate too low for the risk"  # [F-14]


def reason_side(value, reference) -> str | None:
    """'high' or 'low' for a numeric value against its reference median (None if unknown)."""
    if reference is None or value is None or pd.isna(value):
        return None
    return "high" if float(value) > float(reference) else "low"


def reason_text(feature: str, value=None, reference=None) -> str:
    """Plain-English reason. Numeric features get the text for the side the applicant is on."""
    if feature in REASON_TEXT_DIRECTIONAL:
        high, low = REASON_TEXT_DIRECTIONAL[feature]
        side = MONOTONE_RISKY_SIDE.get(feature) or reason_side(value, reference)
        if side is None:
            return f"{high} / {low}"
        return high if side == "high" else low
    if feature in REASON_TEXT:
        return REASON_TEXT[feature]
    name = feature.replace("_", " ").capitalize()
    side = reason_side(value, reference)
    return name if side is None else f"{name} ({side})"


def _source_features(columns, categorical) -> np.ndarray:
    """Map each transformed column back to its raw feature (one-hot 'purpose_x' -> 'purpose')."""
    out = []
    for c in columns:
        src = next((f for f in categorical if c.startswith(f + "_")), c)
        out.append(src)
    return np.asarray(out)


def top_reasons(booster: xgb.Booster, Z: np.ndarray, columns, categorical, n: int = 3) -> list[list[str]]:
    """Top-n raw features (by positive SHAP contribution to PD) for each row of transformed matrix Z."""
    if len(Z) == 0:
        return []
    contrib = booster.predict(xgb.DMatrix(Z, feature_names=list(columns)), pred_contribs=True)[:, :-1]
    src = _source_features(columns, categorical)
    by_feature = pd.DataFrame(contrib, columns=src).T.groupby(level=0).sum().T  # rows x raw features
    by_feature = by_feature.drop(columns=[c for c in EXCLUDED_REASONS if c in by_feature.columns])
    vals = by_feature.to_numpy()
    names = by_feature.columns.to_numpy()
    order = np.argsort(-vals, axis=1)[:, :n]
    result = []
    for i, idx in enumerate(order):
        result.append([names[j] for j in idx if vals[i, j] > 0])
    return result
