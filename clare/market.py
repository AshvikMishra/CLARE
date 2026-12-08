"""Stage 6 market inputs: the lender's funding cost and the competing offer [S6-09, S6-10].

Funding cost. A balance-sheet lender funds 3-year loans with roughly 3-year money, so the cost of funds
moves with the 3-year Treasury yield (FRED `DGS3`, daily, averaged by month) plus a fixed credit spread.
The spread is set so the 2014 average equals the 3% Stage 3 assumed, so 2014 economics are unchanged and
only later movements in rates feed through. Each loan is match-funded at its origination month's rate.

Competition. Every replayed application was approved by Lending Club at a known rate, so Lending Club's
offer is the competing price. Headline rule: the borrower takes the engine's offer only if its rate is no
higher than Lending Club's. Sensitivity: take-up falls smoothly as the engine's rate rises above (or
increases as it falls below) Lending Club's, P(take) = 1 / (1 + exp((r_engine - r_LC) / scale)).
"""
import numpy as np
import pandas as pd

from .config import COST_OF_FUNDS
from .macro import MACRO_DIR, _fetch

TREASURY_SERIES = "DGS3"
SPREAD_YEAR = 2014


def download_treasury(out_dir=MACRO_DIR) -> pd.Series:
    """Monthly average 3-year Treasury yield (%), cached as CSV under data/ (download once)."""
    path = out_dir / "treasury_3y.csv"
    if path.exists():
        s = pd.read_csv(path, parse_dates=["date"]).set_index("date")[TREASURY_SERIES]
        return s
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = _fetch(TREASURY_SERIES)
    monthly = daily.resample("MS").mean().dropna().rename(TREASURY_SERIES)
    monthly.index.name = "date"
    monthly.to_csv(path)
    return monthly


def funding_curve(treasury: pd.Series, base_cof: float = COST_OF_FUNDS, spread_year: int = SPREAD_YEAR) -> pd.DataFrame:
    """Monthly cost of funds = 3y Treasury + spread, the spread fixed so the spread_year average is base_cof."""
    t = treasury / 100.0
    spread = base_cof - t[t.index.year == spread_year].mean()
    return pd.DataFrame({"treasury_3y": t, "spread": spread, "cost_of_funds": t + spread})


def take_up(engine_rate, lc_rate, approved, scale: float | None = None) -> np.ndarray:
    """Probability the borrower takes the engine's offer over Lending Club's.

    scale=None: the headline rule (1 if the engine's rate <= Lending Club's, else 0).
    scale > 0 (percentage points): smooth take-up, 50% at equal rates.
    Declined applications are never taken (0).
    """
    r_e = np.asarray(engine_rate, dtype=float)
    r_l = np.asarray(lc_rate, dtype=float)
    ok = np.asarray(approved, dtype=bool) & np.isfinite(r_e)
    if scale is None:
        p = (r_e <= r_l + 1e-9).astype(float)
    else:
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp((r_e - r_l) / scale))
    return np.where(ok, p, 0.0)
