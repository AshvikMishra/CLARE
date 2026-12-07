"""Reason codes: the features that pushed an applicant's PD up the most (SHAP on the XGBoost model).

Like the reasons US lenders must give a declined applicant (ECOA / Reg B adverse-action notices).
Contributions are computed on the model's raw log-odds; the calibrator is monotone, so the ranking
is the same as for the calibrated PD. One-hot columns are summed back to their source feature.
Geography (addr_state) is never given as a reason: a decline "because of your state" is a
fair-lending red flag, even though the PD model uses it.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

EXCLUDED_REASONS = {"addr_state", "issue_month"}

REASON_TEXT = {
    # Shared with Stage 2's reject scorer
    "fico": "Credit score too low",
    "dti": "Debt-to-income ratio too high",
    "loan_amnt": "Requested amount too high for the credit profile",
    "purpose_group": "Loan purpose carries higher risk",
    # Stage 1
    "fico_range_low": "Credit score too low",
    "fico_range_high": "Credit score too low",
    "fico_is_missing": "No credit score on file",
    "effective_dti_capped": "Debt-to-income ratio too high",
    "total_effective_income": "Income too low for the requested amount",
    "purpose": "Loan purpose carries higher risk",
    "emp_length": "Length of employment",
    "home_ownership": "Housing status (no mortgage or ownership)",
    "verification_status": "Income verification status",
    "revol_util": "High use of revolving credit",
    "revol_util_missing": "Revolving credit use not reported",
    "bc_util": "High use of bankcard credit",
    "percent_bc_gt_75": "Many bankcards above 75% of their limit",
    "bc_open_to_buy": "Little unused bankcard credit",
    "revol_bal": "High revolving balance",
    "total_rev_hi_lim": "Low total revolving credit limit",
    "total_bc_limit": "Low total bankcard limit",
    "tot_hi_cred_lim": "Low total credit limit",
    "avg_cur_bal": "Low average balance across accounts",
    "tot_cur_bal": "Total current balances",
    "total_bal_ex_mort": "High non-mortgage debt",
    "total_il_high_credit_limit": "Instalment credit limits",
    "multiple_recent_inquiries": "Several recent credit inquiries",
    "mths_since_recent_inq": "Recent credit inquiry",
    "acc_open_past_24mths": "Many accounts opened in the last 24 months",
    "num_tl_op_past_12m": "Many accounts opened in the last 12 months",
    "months_of_credit_history": "Short credit history",
    "mo_sin_old_rev_tl_op": "Short revolving credit history",
    "mo_sin_old_il_acct": "Short instalment credit history",
    "mo_sin_rcnt_rev_tl_op": "Recently opened revolving account",
    "mo_sin_rcnt_tl": "Recently opened account",
    "mths_since_recent_bc": "Recently opened bankcard",
    "has_mortgage_history": "No mortgage history",
    "mort_acc": "No mortgage history",
    "has_recent_delinquency": "Recent delinquency",
    "mths_since_last_delinq": "Time since last delinquency",
    "mths_since_recent_revol_delinq": "Recent revolving delinquency",
    "mths_since_recent_bc_dlq": "Recent bankcard delinquency",
    "mths_since_last_major_derog": "Major derogatory record",
    "num_accts_ever_120_pd": "Accounts ever 120+ days past due",
    "num_tl_90g_dpd_24m": "Accounts 90+ days past due in the last 24 months",
    "pct_tl_nvr_dlq": "Share of accounts ever delinquent",
    "has_public_record": "Public record on file",
    "mths_since_last_record": "Public record on file",
    "pub_rec_bankruptcies": "Bankruptcy on file",
    "tax_liens": "Tax lien on file",
    "num_actv_rev_tl": "Many active revolving accounts",
    "num_rev_tl_bal_gt_0": "Many revolving accounts carrying a balance",
    "num_actv_bc_tl": "Many active bankcards",
    "open_acc": "Number of open accounts",
    "total_acc": "Number of credit accounts",
    "is_joint_app": "Application type",
    "application_type": "Application type",
}

# Engine-level reasons (not from SHAP).
REASON_DOWNSIZED = "Requested amount is more than the credit profile supports; a smaller loan is offered"
REASON_NO_PRICE = "Risk too high to lend at any allowed interest rate"
REASON_STRESS = "Not profitable under the stressed default assumption"
REASON_RISK_LIMIT = "Risk above the portfolio's default-rate limit"


def reason_text(feature: str) -> str:
    return REASON_TEXT.get(feature, feature.replace("_", " ").capitalize())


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
