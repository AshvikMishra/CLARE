"""Loan economics for a balance-sheet lender: amortisation, EAD, EL and NPV.

Conventions (36-month amortising loans):
- k = number of monthly payments made before a default (0..35).
- T = month a repaid loan is paid off (1..36); T < 36 is a prepayment.
- Bal_k = balance outstanding after k payments.
- Cash flows are monthly and discounted at the annual cost of funds / 12.
- Borrower payments pay a servicing fee; recoveries are already net of the collection fee.
"""
import numpy as np
import pandas as pd

from .config import COST_OF_FUNDS, RECOVERY_LAG_MONTHS, SERVICING_FEE, TERM_MONTHS

N = TERM_MONTHS


def monthly_installment(amount, annual_rate_pct, n=N):
    """Level payment for an amortising loan (annual rate in percent, e.g. 11.5)."""
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    a = np.asarray(amount, dtype=float)
    return a * r / (1 - (1 + r) ** -n)


def balance_schedule(amount, annual_rate_pct, installment, n=N) -> np.ndarray:
    """Balance after k payments, k = 0..n. Shape (loans, n + 1); the last column is ~0."""
    r = (np.asarray(annual_rate_pct, dtype=float) / 1200.0)[:, None]
    a = np.asarray(amount, dtype=float)[:, None]
    m = np.asarray(installment, dtype=float)[:, None]
    k = np.arange(n + 1)[None, :]
    growth = (1 + r) ** k
    return np.clip(a * growth - m * (growth - 1) / r, 0, None)


def payments_before_default(issue_date: pd.Series, last_payment: pd.Series, n=N) -> np.ndarray:
    """Number of monthly payments made before default, from issue and last-payment months (0 if none)."""
    last = pd.to_datetime(last_payment, format="%b-%Y", errors="coerce")
    months = (last.dt.year - issue_date.dt.year) * 12 + (last.dt.month - issue_date.dt.month)
    return months.fillna(0).clip(0, n - 1).astype(int).to_numpy()


def default_timing(issue_date, last_payment, n=N) -> np.ndarray:
    """Empirical distribution f(k) of payments made before default (charged-off loans only)."""
    k = payments_before_default(issue_date, last_payment, n)
    return np.bincount(k, minlength=n)[:n] / len(k)


def payoff_timing(issue_date, last_payment, n=N) -> np.ndarray:
    """Empirical distribution g(T) of payoff month T = 1..n for fully-paid loans (index T - 1).

    Captures prepayment: Lending Club borrowers often repay early, which cuts interest income.
    """
    t = payments_before_default(issue_date, last_payment, n=n + 1)
    t = np.clip(t, 1, n)
    return np.bincount(t - 1, minlength=n)[:n] / len(t)


def estimate_lgd(defaults: pd.DataFrame) -> dict:
    """Dollar-weighted LGD on charged-off loans: 1 - net recoveries / exposure at default.

    Exposure at default = funded amount - principal repaid; net recoveries = recoveries - collection fee.
    """
    ead = (defaults["funded_amnt"] - defaults["total_rec_prncp"]).clip(lower=0)
    net_rec = (defaults["recoveries"] - defaults["collection_recovery_fee"]).clip(lower=0)
    loan_lgd = (1 - net_rec / ead.where(ead > 0)).clip(0, 1)
    return {
        "lgd": float(1 - net_rec.sum() / ead.sum()),
        "lgd_loan_mean": float(loan_lgd.mean()),
        "ead_share_of_funded": float(ead.sum() / defaults["funded_amnt"].sum()),
        "zero_recovery_share": float((defaults["recoveries"] <= 0).mean()),
        "n": int(len(defaults)),
    }


def _discount(cof, months):
    return (1 + cof / 12.0) ** -np.asarray(months, dtype=float)


def _annuity(cof, k):
    """Present value of 1 paid at the end of months 1..k (vectorised over k)."""
    d = 1 / (1 + cof / 12.0)
    k = np.asarray(k, dtype=float)
    return d * (1 - d ** k) / (1 - d)


def loan_economics(amount, annual_rate_pct, pd_, f_k, lgd, g_t=None, installment=None,
                   cof=COST_OF_FUNDS, servicing=SERVICING_FEE, recovery_lag=RECOVERY_LAG_MONTHS,
                   n=N) -> pd.DataFrame:
    """Per-loan EAD, EL and expected NPV.

    E[NPV] = (1 - PD) * NPV_repay + PD * sum_k f(k) * NPV_default(k)
      NPV_repay      = (1 - servicing) * sum_T g(T) * [M * annuity(T) + Bal_T * disc(T)] - A
                       (g = payoff-month distribution; g=None means every loan runs the full term)
      NPV_default(k) = (1 - servicing) * M * annuity(k) + (1 - LGD) * Bal_k * disc(k + lag) - A
    """
    amount = np.asarray(amount, dtype=float)
    rate = np.asarray(annual_rate_pct, dtype=float)
    pd_ = np.asarray(pd_, dtype=float)
    m = monthly_installment(amount, rate, n) if installment is None else np.asarray(installment, dtype=float)
    f_k = np.asarray(f_k, dtype=float)
    g_t = np.eye(n)[n - 1] if g_t is None else np.asarray(g_t, dtype=float)
    k = np.arange(n)
    t = np.arange(1, n + 1)

    bal_all = balance_schedule(amount, rate, m, n)                 # (loans, n + 1), k = 0..n
    bal = bal_all[:, :n]                                           # balance after k = 0..n-1 payments
    ead = bal @ f_k                                                # expected exposure at default
    pv_payoff = (bal_all[:, 1:] * _discount(cof, t)[None, :]) @ g_t  # prepaid balance at payoff
    npv_repay = (1 - servicing) * (m * (g_t @ _annuity(cof, t)) + pv_payoff) - amount
    pv_payments_if_default = (1 - servicing) * m * (f_k @ _annuity(cof, k))
    pv_recovery = (1 - lgd) * (bal * _discount(cof, k + recovery_lag)[None, :]) @ f_k
    npv_default = pv_payments_if_default + pv_recovery - amount
    e_npv = (1 - pd_) * npv_repay + pd_ * npv_default
    return pd.DataFrame({
        "installment_used": m,
        "ead": ead,
        "el": pd_ * lgd * ead,
        "npv_repay": npv_repay,
        "npv_default": npv_default,
        "e_npv": e_npv,
        "e_return": e_npv / amount,
    })


def realised_npv(df: pd.DataFrame, cof=COST_OF_FUNDS, servicing=SERVICING_FEE,
                 recovery_lag=RECOVERY_LAG_MONTHS) -> np.ndarray:
    """Approximate realised NPV from payment totals (monthly cash flows aren't in the data).

    Borrower payments (total_pymnt - recoveries) are spread evenly from month 1 to the last
    payment month; net recoveries arrive `recovery_lag` months after the last payment.
    """
    t = payments_before_default(df["issue_date_parsed"], df["last_pymnt_d"], n=10_000)
    borrower_paid = (df["total_pymnt"] - df["recoveries"]).clip(lower=0).to_numpy()
    t = np.where((borrower_paid > 0) & (t == 0), 1, t)  # paid within the first month
    net_rec = (df["recoveries"] - df["collection_recovery_fee"]).clip(lower=0).to_numpy()
    per_month = np.divide(borrower_paid, t, out=np.zeros_like(borrower_paid), where=t > 0)
    pv_payments = (1 - servicing) * per_month * _annuity(cof, t)
    pv_recovery = net_rec * _discount(cof, t + recovery_lag)
    return pv_payments + pv_recovery - df["funded_amnt"].to_numpy()


# --- Default timing by PD band ------------------------------------------------------------------
# Safer loans that default do so later (more payments first), so one pooled f(k) is too
# pessimistic for safe loans and too optimistic for risky ones. Bands use Stage 1 PD, which every
# applicant has (no Lending Club grade needed).
PD_BANDS = [0.0, 0.08, 0.12, 0.16, 0.22, 1.01]


def pd_band(pd_) -> np.ndarray:
    return pd.cut(np.asarray(pd_, dtype=float), PD_BANDS, labels=False, right=False).astype(int)


def default_timing_by_band(defaults: pd.DataFrame, pd_col: str = "pd") -> dict:
    """f(k) per Stage 1 PD band, from charged-off loans."""
    bands = pd_band(defaults[pd_col])
    return {
        int(b): default_timing(defaults.loc[bands == b, "issue_date_parsed"], defaults.loc[bands == b, "last_pymnt_d"])
        for b in np.unique(bands)
    }


def economics_frame(df: pd.DataFrame, pd_decision, f_by_band: dict, lgd: float, g_t,
                    band_pd=None, **kwargs) -> pd.DataFrame:
    """loan_economics with default timing chosen by PD band. Returns rows aligned with df.

    pd_decision: PD used for valuation (e.g. price-aware PD); band_pd: PD used to pick the
    timing band (Stage 1 PD; defaults to pd_decision).
    """
    pd_decision = np.asarray(pd_decision, dtype=float)
    bands = pd_band(pd_decision if band_pd is None else band_pd)
    out = pd.DataFrame(index=df.index, columns=["installment_used", "ead", "el", "npv_repay", "npv_default",
                                               "e_npv", "e_return"], dtype=float)
    for b in np.unique(bands):
        m = bands == b
        part = df[m]
        e = loan_economics(part["funded_amnt"], part["int_rate"], pd_decision[m], f_by_band[int(b)], lgd,
                           g_t=g_t, installment=part["installment"], **kwargs)
        out.loc[part.index] = e.to_numpy()
    return out
