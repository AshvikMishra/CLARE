"""Macro data for Stage 5: state and national unemployment (FRED), cached under data/.

Series: {ST}UR (monthly, seasonally adjusted state unemployment rate, BLS LAUS via FRED),
UNRATE (national) and CORCCACBS (credit-card charge-off rate, all commercial banks; quarterly).
"""
import io
import urllib.request

import numpy as np
import pandas as pd

from .config import DATA_DIR

MACRO_DIR = DATA_DIR / "extra_datasets" / "macro"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS",
    "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC",
    "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]
LIFE_MONTHS = 24  # unemployment is averaged over the first 24 months on book


def _fetch(series_id: str) -> pd.Series:
    with urllib.request.urlopen(FRED_URL.format(series_id), timeout=60) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")[series_id].astype(float)


def download_macro(out_dir=MACRO_DIR) -> dict:
    """Download state + national unemployment and card charge-offs from FRED to CSV (run once)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    states = pd.concat({st: _fetch(f"{st}UR") for st in STATES}, axis=1)
    states.to_csv(out_dir / "state_unemployment.csv")
    national = pd.concat([_fetch("UNRATE"), _fetch("CORCCACBS")], axis=1)
    national.to_csv(out_dir / "national.csv")
    return {"states": states.shape, "national": national.shape}


def load_state_unemployment(out_dir=MACRO_DIR) -> pd.DataFrame:
    """Monthly unemployment rate (%), index = month start, columns = state codes."""
    return pd.read_csv(out_dir / "state_unemployment.csv", index_col=0, parse_dates=True)


def load_national(out_dir=MACRO_DIR) -> pd.DataFrame:
    """UNRATE (monthly, %) and CORCCACBS (quarterly, %; NaN between quarters)."""
    return pd.read_csv(out_dir / "national.csv", index_col=0, parse_dates=True)


def forward_average(u: pd.DataFrame, months: int = LIFE_MONTHS) -> pd.DataFrame:
    """For each issue month t: mean unemployment over months t+1..t+months (NaN if not yet observed)."""
    return u[::-1].rolling(months, min_periods=months).mean()[::-1].shift(-1)


def u_life(issue_month: pd.Series, state: pd.Series, u: pd.DataFrame, months: int = LIFE_MONTHS) -> np.ndarray:
    """State unemployment averaged over each loan's first `months` months on book."""
    fwd = forward_average(u, months).stack()
    fwd.index.names = ["date", "state"]
    keys = pd.MultiIndex.from_arrays([pd.to_datetime(issue_month).dt.to_period("M").dt.to_timestamp(),
                                      state.astype(str)])
    return fwd.reindex(keys).to_numpy()


def historical_shock(national_u: pd.Series, start: str, end: str, months: int = LIFE_MONTHS) -> dict:
    """Worst rise in unemployment over a loan's life for loans issued in [start, end].

    shock = max over issue months t of (mean u over t+1..t+months) - u at t.
    """
    rise = (forward_average(national_u.to_frame(), months).iloc[:, 0] - national_u).loc[start:end]
    t = rise.idxmax()
    return {"shock_pts": float(rise.max()), "issue_month": str(t.date()), "u_at_issue": float(national_u.loc[t])}


def loss_episode_multiplier(chargeoffs: pd.Series, base_start: str, base_end: str, vint_start: str, vint_end: str,
                            life_quarters: int = 12) -> dict:
    """Recession multiplier from an industry loss series: worst vintage's lifetime average loss rate
    (next `life_quarters` quarters from issue) / the average loss rate in a pre-recession base period."""
    co = chargeoffs.dropna()
    base = float(co.loc[base_start:base_end].mean())
    life = {d: float(co.loc[d:].iloc[:life_quarters].mean()) for d in co.loc[vint_start:vint_end].index}
    worst = max(life, key=life.get)
    return {"multiplier": life[worst] / base, "base_rate": base, "worst_vintage": str(worst.date()),
            "worst_lifetime_rate": life[worst], "base_period": f"{base_start}..{base_end}"}
