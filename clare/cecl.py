"""Lifetime expected credit loss (CECL-style allowance) and vintage loss analysis.

Method: loss-rate (non-DCF), undiscounted. For each loan the expected net loss in month m on book is
    EL_m = PD * f(k) * LGD * Bal_k,   charged off at m = k + CHARGEOFF_LAG (as realised losses are).
The day-1 allowance is sum_m EL_m = PD * LGD * EAD. A scenario applies a PD multiplier in the
reasonable-and-supportable period (months 1-12), reverting straight-line to 1 over months 13-24.
"""
import numpy as np
import pandas as pd

from .economics import N, balance_schedule, pd_band, payments_before_default

RS_MONTHS = 12          # reasonable-and-supportable forecast period
REVERSION_MONTHS = 12   # straight-line reversion to the historical loss level
CHARGEOFF_LAG = 5       # months from the last payment to charge-off (~150 days past due)


# --- realised losses ------------------------------------------------------------------------------
def realised_losses(df: pd.DataFrame) -> pd.DataFrame:
    """Per loan: default flag, charge-off month on book, and net loss (exposure at default - net recoveries)."""
    k = payments_before_default(df["issue_date_parsed"], df["last_pymnt_d"], n=10_000)
    ead = (df["funded_amnt"] - df["total_rec_prncp"]).clip(lower=0).to_numpy()
    net_rec = (df["recoveries"] - df["collection_recovery_fee"]).clip(lower=0).to_numpy()
    d = df["default_flag"].to_numpy() == 1
    return pd.DataFrame({
        "default": d,
        "chargeoff_month": np.where(d, k + CHARGEOFF_LAG, np.nan),
        "net_loss": np.where(d, np.clip(ead - net_rec, 0, None), 0.0),
        "resolution_month": np.where(d, k + CHARGEOFF_LAG, np.maximum(k, 1)),
    }, index=df.index)


def vintage_loss_curves(df: pd.DataFrame, by: str = "vintage", max_month: int = 48) -> pd.DataFrame:
    """Cumulative net loss as % of funded, by month on book (rows) and vintage (columns)."""
    loss = realised_losses(df)
    months = np.arange(1, max_month + 1)
    out = {}
    for v, idx in df.groupby(by).groups.items():
        l = loss.loc[idx]
        funded = df.loc[idx, "funded_amnt"].sum()
        per_month = l[l["default"]].groupby("chargeoff_month")["net_loss"].sum()
        out[v] = per_month.reindex(months, fill_value=0).cumsum() / funded
    return pd.DataFrame(out, index=pd.Index(months, name="month_on_book"))


# --- expected losses ------------------------------------------------------------------------------
def expected_loss_matrix(df: pd.DataFrame, pd_, f_by_band: dict, lgd: float, band_pd=None,
                         return_pd_matrix: bool = False):
    """EL by month on book (loans x (N + CHARGEOFF_LAG - 1)): column m-1 is the expected net loss
    charged off in month m (a default after k payments is charged off at m = k + CHARGEOFF_LAG).

    With return_pd_matrix=True also returns the default-probability matrix P (P[i, m-1] = PD_i * f_i(m-1)).
    """
    pd_ = np.asarray(pd_, dtype=float)
    bands = pd_band(pd_ if band_pd is None else band_pd)
    bal = balance_schedule(df["funded_amnt"].to_numpy(float), df["int_rate"].to_numpy(float),
                           df["installment"].to_numpy(float))[:, :N]
    f = np.vstack([f_by_band[int(b)] for b in bands])
    P = pd_[:, None] * f
    el = P * lgd * bal
    # Recognise each loss at charge-off (k + CHARGEOFF_LAG), the same timing as realised losses.
    pad = np.zeros((len(pd_), CHARGEOFF_LAG - 1))
    el, P = np.hstack([pad, el]), np.hstack([pad, P])
    return (el, P) if return_pd_matrix else el


def scenario_weights(multiplier: float, n: int = N + CHARGEOFF_LAG - 1) -> np.ndarray:
    """Monthly PD multiplier: full shock in the R&S period, straight-line back to 1, then 1."""
    m = np.arange(1, n + 1)
    w = np.ones(n)
    w[m <= RS_MONTHS] = multiplier
    rev = (m > RS_MONTHS) & (m <= RS_MONTHS + REVERSION_MONTHS)
    w[rev] = multiplier + (1 - multiplier) * (m[rev] - RS_MONTHS) / REVERSION_MONTHS
    return w


def allowance(el_matrix: np.ndarray, multiplier: float = 1.0) -> np.ndarray:
    """Day-1 lifetime allowance per loan under a scenario multiplier (with reversion)."""
    return el_matrix @ scenario_weights(multiplier, el_matrix.shape[1])


def weighted_allowance(el_matrix: np.ndarray, scenarios: dict, weights: dict) -> np.ndarray:
    """Probability-weighted allowance across scenarios {name: multiplier}, weights {name: prob}."""
    return sum(weights[s] * allowance(el_matrix, m) for s, m in scenarios.items())


# --- allowance roll-forward -----------------------------------------------------------------------
def rollforward(df: pd.DataFrame, el_matrix: np.ndarray, pd_matrix: np.ndarray, quarters, g_t=None) -> pd.DataFrame:
    """Quarterly allowance roll-forward for a book of loans (baseline, no scenario overlay).

    Closing allowance at quarter end = sum over live loans (issued, not yet paid off or charged off) of
    the expected loss in their remaining months, conditional on still being on the book:
        remaining_i = sum_{m > age} EL_im / S_i(age),
        S_i(age) = 1 - P(charged off by age) - (1 - PD_i) * P(paid off by age)   [g_t = payoff timing].
    Without the payoff term, early repayments would release reserves the remaining loans still need.
    New loans enter at their day-1 allowance. Charge-offs = realised net losses whose charge-off
    month falls in the quarter. Provision = closing - opening + charge-offs (the P&L charge).
    """
    loss = realised_losses(df)
    issue = df["issue_date_parsed"].dt.to_period("M")
    el_cum = np.cumsum(el_matrix, axis=1)
    p_cum = np.cumsum(pd_matrix, axis=1)
    total = el_cum[:, -1]
    pd_life = pd_matrix.sum(axis=1)
    g_cum = np.zeros(1) if g_t is None else np.cumsum(np.asarray(g_t, dtype=float))[:-1]  # payoff before maturity
    n_m = el_matrix.shape[1]
    rows, opening = [], 0.0
    for q in quarters:
        q_end = pd.Period(pd.Timestamp(q), "Q").asfreq("M", "end")
        age = (q_end.ordinal - issue.map(lambda p: p.ordinal)).to_numpy(dtype=int)  # completed months on book
        issued = age >= 0
        alive = issued & (age < loss["resolution_month"].to_numpy())
        idx = np.clip(age, 0, n_m) - 1
        used_el = np.where(idx >= 0, el_cum[np.arange(len(age)), np.maximum(idx, 0)], 0.0)
        used_p = np.where(idx >= 0, p_cum[np.arange(len(age)), np.maximum(idx, 0)], 0.0)
        paid_off = 0.0 if g_t is None else (1 - pd_life) * g_cum[np.clip(age, 1, len(g_cum)) - 1] * (age >= 1)
        survival = np.clip(1 - used_p - paid_off, 1e-3, None)
        remaining = np.where(alive, (total - used_el) / survival, 0.0)
        co_age = age - np.nan_to_num(loss["chargeoff_month"].to_numpy(), nan=1e9)
        charged = loss["default"].to_numpy() & (co_age >= 0) & (co_age < 3)
        closing = float(remaining.sum())
        chargeoffs = float(loss.loc[charged, "net_loss"].sum())
        rows.append({"quarter": str(pd.Period(pd.Timestamp(q), "Q")), "opening": opening, "chargeoffs": chargeoffs,
                     "provision": closing - opening + chargeoffs, "closing": closing, "live_loans": int(alive.sum())})
        opening = closing
    return pd.DataFrame(rows).set_index("quarter")
