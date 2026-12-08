"""Loan performance as known at a past date, and loan value along the path a loan actually took [S6-08].

The data is one snapshot (payments to Mar 2019). A loan's state at an earlier month m is rebuilt from
its final status and last payment date:
  paid_off     final status Fully Paid and last payment <= m
  charged_off  final status Charged Off and charge-off month <= m, where charge-off month =
               last payment + 5 months (the Stage 5 convention), capped at the snapshot
  delinquent   payments stopped before m - 1 and the loan later charged off or is late at the snapshot
  current      otherwise (issued by m)
A loan that fell behind and then caught up before the snapshot looks as if it always paid: early
delinquency is slightly understated. Charge-offs and payoffs are exact to the month.

Expected charge-offs at equal age. A loan with PD p is expected to have charged off by month-on-book t
with probability p * F(t), where F(t) = sum of f(k) over k <= t - 5 (k payments before default, then
charge-off 5 months after the last payment). f is Stage 3's default timing by PD band.

Path value. The NPV of a loan at a given rate, along the path its borrower actually took (paid off at T,
or charged off after k payments, or still open at the snapshot), using the Stage 3 cash-flow conventions.
Recoveries use the Stage 3 LGD: recent recoveries in the data are incomplete. Open loans add the
expected value of their remaining cash flows (Stage 3 economics on the remaining balance and term).
"""
import numpy as np
import pandas as pd

from .config import RECOVERY_LAG_MONTHS, SERVICING_FEE, TERM_MONTHS
from .economics import balance_schedule, loan_economics, monthly_installment, pd_band

N = TERM_MONTHS
CHARGE_OFF_LAG = 5          # months from the last payment to charge-off (Stage 5 convention)
SNAPSHOT = pd.Timestamp("2019-03-01")
LATE_STATUSES = ("Late (31-120 days)", "Late (16-30 days)", "In Grace Period", "Default")
DELINQUENT_ROLL = 0.75      # assumed share of loans 2+ months behind at the snapshot that go on to charge off


def months_between(start, end) -> np.ndarray:
    s, e = pd.DatetimeIndex(start), pd.DatetimeIndex(end)
    return np.asarray((e.year - s.year) * 12 + (e.month - s.month), dtype=float)


def loan_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Issue month, last payment month (issue month if none) and charge-off month for each loan."""
    issue = pd.to_datetime(df["issue_d"], format="%b-%Y")
    last = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y", errors="coerce").fillna(issue)
    co = (last + pd.DateOffset(months=CHARGE_OFF_LAG)).where(df["loan_status"].eq("Charged Off"))
    co = co.where(co <= SNAPSHOT, SNAPSHOT)
    return pd.DataFrame({"issue": issue.to_numpy(), "last_payment": last.to_numpy(), "charge_off": co.to_numpy()},
                        index=df.index)


def state_as_of(df: pd.DataFrame, asof, dates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each loan's state and months on book as known at `asof` (loans not yet issued get 'not_issued')."""
    asof = pd.Timestamp(asof)
    d = loan_dates(df) if dates is None else dates
    status = df["loan_status"].to_numpy()
    issued = d["issue"].to_numpy() <= asof
    paid = (status == "Fully Paid") & (d["last_payment"].to_numpy() <= asof)
    co = (status == "Charged Off") & (d["charge_off"].to_numpy() <= asof)
    stopped = months_between(d["last_payment"], np.full(len(d), asof)) >= 2
    went_bad = (status == "Charged Off") | np.isin(status, LATE_STATUSES)
    delinquent = ~paid & ~co & stopped & went_bad
    state = np.select([~issued, paid, co, delinquent], ["not_issued", "paid_off", "charged_off", "delinquent"],
                      "current")
    mob = np.clip(months_between(d["issue"], np.full(len(d), asof)), 0, None)
    return pd.DataFrame({"state": state, "mob": mob}, index=df.index)


def cumulative_charge_off_share(f_by_band: dict, max_mob: int = 60) -> dict:
    """F(t) per PD band: share of lifetime defaults charged off by month-on-book t (t = 0..max_mob)."""
    out = {}
    for b, f in f_by_band.items():
        f = np.asarray(f, dtype=float)
        F = np.zeros(max_mob + 1)
        for t in range(max_mob + 1):
            k = t - CHARGE_OFF_LAG
            F[t] = f[: min(k, N - 1) + 1].sum() if k >= 0 else 0.0
        out[int(b)] = F
    return out


def expected_charged_off(pd_, mob, cum_share: dict, band_pd=None) -> np.ndarray:
    """Probability each loan has charged off by its months on book: PD x F_band(mob)."""
    pd_ = np.asarray(pd_, dtype=float)
    bands = pd_band(pd_ if band_pd is None else band_pd)
    t = np.clip(np.asarray(mob, dtype=int), 0, len(next(iter(cum_share.values()))) - 1)
    F = np.zeros(len(pd_))
    for b in np.unique(bands):
        m = bands == b
        F[m] = cum_share[int(b)][t[m]]
    return pd_ * F


def actual_vs_expected(charged_off, expected) -> dict:
    """A/E with a 95% interval (normal approximation; variance = sum p(1 - p))."""
    a = float(np.sum(charged_off))
    e = float(np.sum(expected))
    if e <= 0:
        return {"n": int(len(expected)), "actual": a, "expected": e, "ae": np.nan, "lo": np.nan, "hi": np.nan}
    sd = float(np.sqrt(np.sum(np.asarray(expected) * (1 - np.asarray(expected)))))
    return {"n": int(len(expected)), "actual": a, "expected": e, "ae": a / e,
            "lo": max(a - 1.96 * sd, 0.0) / e, "hi": (a + 1.96 * sd) / e}


def path_npv(amount, rate, cof, outcome: pd.DataFrame, pd_=None, lgd: float = 0.897, f_by_band: dict | None = None,
             g_t=None, servicing: float = SERVICING_FEE, recovery_lag: int = RECOVERY_LAG_MONTHS) -> pd.DataFrame:
    """NPV of each loan at its own rate and funding cost, along the path it actually took.

    outcome: from `final_outcome` (state at the snapshot, payments made k). pd_, f_by_band and g_t (Stage 3
    payoff timing) are needed only for loans still open at the snapshot: their remaining cash flows are valued
    as a loan of the outstanding balance over the remaining term, with the remaining PD (lifetime PD less the
    share of default timing already passed) and the survivors' payoff timing. Returns realised NPV to date,
    expected remaining value (discounted to issue) and their sum.
    """
    amount = np.asarray(amount, dtype=float)
    rate = np.asarray(rate, dtype=float)
    cof = np.broadcast_to(np.asarray(cof, dtype=float), amount.shape)
    state = outcome["state"].to_numpy()
    k = np.clip(outcome["k"].to_numpy(dtype=int), 0, N)
    m = monthly_installment(amount, rate)
    bal = balance_schedule(amount, rate, m)                                # (loans, N + 1)
    bal_k = bal[np.arange(len(k)), k]
    d = 1 / (1 + cof / 12.0)
    ann = d * (1 - d ** k) / (1 - d)                                       # PV of 1 a month for k months
    disc_k = d ** k
    paid = state == "paid_off"
    co = state == "charged_off"
    open_ = ~paid & ~co
    to_date = (1 - servicing) * m * ann - amount
    to_date = np.where(paid, to_date + (1 - servicing) * bal_k * disc_k, to_date)
    to_date = np.where(co, to_date + (1 - lgd) * bal_k * d ** (k + recovery_lag), to_date)
    remaining = np.zeros(len(k))
    if open_.any():
        if pd_ is None or f_by_band is None:
            raise ValueError("open loans need pd_ and f_by_band for their remaining value")
        idx = np.flatnonzero(open_)
        p = np.asarray(pd_, dtype=float)[idx]
        kk = np.minimum(k[idx], N - 1)
        bands = pd_band(p)
        done = np.zeros(len(idx))
        for b in np.unique(bands):
            sel = bands == b
            cdf = np.cumsum(np.asarray(f_by_band[int(b)], dtype=float))
            done[sel] = np.where(kk[sel] > 0, cdf[np.clip(kk[sel] - 1, 0, N - 1)], 0.0)
        p_rem = np.clip(p * (1 - done) / np.clip(1 - p * done, 1e-9, None), 0, 1)
        p_rem = np.where(outcome["delinquent"].to_numpy()[idx], DELINQUENT_ROLL, p_rem)
        remaining[idx] = _remaining_value(bal_k[idx], rate[idx], m[idx], kk, p_rem, cof[idx], bands, f_by_band,
                                          g_t, lgd, servicing, recovery_lag)
    return pd.DataFrame({"npv_to_date": to_date, "remaining_value": remaining, "npv": to_date + remaining},
                        index=outcome.index)


def final_outcome(df: pd.DataFrame, dates: pd.DataFrame | None = None) -> pd.DataFrame:
    """State at the snapshot and k = payments made (months from issue to last payment, capped at 36)."""
    d = loan_dates(df) if dates is None else dates
    st = state_as_of(df, SNAPSHOT, d)
    k = np.clip(months_between(d["issue"], d["last_payment"]), 0, N)
    paid = st["state"].eq("paid_off").to_numpy()
    k = np.where(paid, np.maximum(k, 1), k)
    return pd.DataFrame({"state": st["state"], "k": k.astype(int),
                         "delinquent": st["state"].eq("delinquent").to_numpy()}, index=df.index)


def _remaining_value(bal, rate, inst, k, p_rem, cof, bands, f_by_band, g_t, lgd, servicing, recovery_lag):
    """PV at issue of an open loan's expected remaining cash flows, grouped by (band, k, cof)."""
    out = np.zeros(len(bal))
    g = np.asarray(g_t, dtype=float) if g_t is not None else np.eye(N)[N - 1]
    keys = pd.DataFrame({"b": bands, "k": k, "c": np.round(cof, 6)})
    for (b, kk, c), ix in keys.groupby(["b", "k", "c"]).indices.items():
        n_rem = N - int(kk)
        f = np.asarray(f_by_band[int(b)], dtype=float)[int(kk):]
        f = f / f.sum() if f.sum() > 0 else np.full(n_rem, 1 / n_rem)
        gr = g[int(kk):]
        gr = gr / gr.sum() if gr.sum() > 0 else np.eye(n_rem)[n_rem - 1]
        with np.errstate(divide="ignore", invalid="ignore"):     # e_return is unused; balances can be 0
            e = loan_economics(bal[ix], rate[ix], p_rem[ix], f, lgd, g_t=gr, installment=inst[ix], cof=c,
                               servicing=servicing, recovery_lag=recovery_lag, n=n_rem)
        out[ix] = (e["e_npv"].to_numpy() + bal[ix]) * (1 + c / 12.0) ** -int(kk)
    return out
