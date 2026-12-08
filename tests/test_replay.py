"""Stage 6 replay building blocks: no look-ahead, loan value along a path, funding, take-up, recalibration."""
import numpy as np
import pandas as pd
import pytest

from clare.challenger import fit_recalibration
from clare.economics import loan_economics
from clare.market import funding_curve, take_up
from clare.monitoring import psi, status_ae
from clare.performance import (SNAPSHOT, cumulative_charge_off_share, final_outcome, loan_dates, path_npv,
                               state_as_of)

F_BY_BAND = {b: np.r_[np.full(20, 0.04), np.full(16, 0.0125)] for b in range(5)}   # sums to 1


def _loans():
    return pd.DataFrame({
        "issue_d": ["Jan-2016", "Jan-2016", "Jan-2016", "Jun-2016", "Jan-2017", "Jan-2016"],
        "loan_status": ["Fully Paid", "Charged Off", "Current", "Late (31-120 days)", "Charged Off", "Fully Paid"],
        "last_pymnt_d": ["Mar-2017", "Apr-2016", "Feb-2019", "Nov-2018", None, "Jan-2019"],
    })


def _knowable_at(df: pd.DataFrame, asof) -> pd.DataFrame:
    """What a lender's own records would show at asof: no final statuses or payments after it."""
    st = state_as_of(df, asof)
    d = loan_dates(df)
    out = df.copy()
    out["loan_status"] = st["state"].map({"paid_off": "Fully Paid", "charged_off": "Charged Off",
                                          "delinquent": "Late (31-120 days)", "current": "Current",
                                          "not_issued": "Current"})
    last = d["last_payment"].where(d["last_payment"] <= asof, pd.Timestamp(asof) - pd.DateOffset(months=1))
    out["last_pymnt_d"] = pd.DatetimeIndex(last).strftime("%b-%Y")
    return out[st["state"] != "not_issued"]


@pytest.mark.parametrize("asof", ["2016-06-01", "2016-09-01", "2017-06-01", "2018-12-01"])
def test_state_as_of_uses_no_future_information(asof):
    """The state rebuilt from the final snapshot equals the state from records cut at asof [S6-08]."""
    df = _loans()
    full = state_as_of(df, asof)
    cut = _knowable_at(df, asof)
    again = state_as_of(cut, asof)
    pd.testing.assert_series_equal(full.loc[cut.index, "state"], again["state"], check_names=False)


def test_state_rules():
    st = state_as_of(_loans(), "2016-10-01")
    assert st["state"].tolist() == ["current", "charged_off", "current", "current", "not_issued", "current"]
    assert state_as_of(_loans(), SNAPSHOT)["state"].tolist()[:2] == ["paid_off", "charged_off"]


def test_path_npv_open_loan_at_issue_equals_expected_npv():
    """A loan still open with no payments made is worth its expected NPV (closed-form consistency)."""
    out = pd.DataFrame({"state": ["current"], "k": [0], "delinquent": [False]})
    g = np.full(36, 1 / 36)
    v = path_npv([10_000.0], [12.0], 0.03, out, pd_=[0.1], lgd=0.9, f_by_band=F_BY_BAND, g_t=g)
    e = loan_economics([10_000.0], [12.0], [0.1], F_BY_BAND[2], 0.9, g_t=g, cof=0.03)
    assert v["npv"].iat[0] == pytest.approx(e["e_npv"].iat[0], rel=1e-9)


def test_path_npv_paid_in_full_is_interest_less_costs():
    out = pd.DataFrame({"state": ["paid_off"], "k": [36], "delinquent": [False]})
    v = path_npv([10_000.0], [12.0], 1e-9, out, servicing=0.0)
    m = 10_000 * 0.01 / (1 - 1.01 ** -36)
    assert v["npv"].iat[0] == pytest.approx(36 * m - 10_000, rel=1e-6)


def test_charge_off_timing_share():
    F = cumulative_charge_off_share(F_BY_BAND)
    assert F[0][4] == 0 and F[0][5] == pytest.approx(0.04) and F[0][60] == pytest.approx(1.0)


def test_funding_spread_matches_stage3_in_2014():
    t = pd.Series([0.8, 1.0, 1.2, 2.5], index=pd.to_datetime(["2014-01-01", "2014-06-01", "2014-12-01", "2018-06-01"]))
    f = funding_curve(t)
    assert f.loc["2014", "cost_of_funds"].mean() == pytest.approx(0.03)
    assert f.loc["2018-06-01", "cost_of_funds"] == pytest.approx(0.03 + 0.015)


def test_take_up_rules():
    assert take_up([10, 12, 12], [11, 11, 11], [True, True, False]).tolist() == [1, 0, 0]
    smooth = take_up([10, 11, 12], [11, 11, 11], [True, True, True], scale=1.0)
    assert smooth[0] > 0.5 == smooth[1] > smooth[2]


def test_recalibration_recovers_known_shift():
    rng = np.random.default_rng(0)
    p0 = rng.uniform(0.03, 0.3, 200_000)
    true = 1 / (1 + np.exp(-(0.3 + np.log(p0 / (1 - p0)))))
    mob = rng.integers(12, 25, len(p0))
    F = cumulative_charge_off_share(F_BY_BAND)
    share = np.array([F[0][t] for t in mob])
    y = rng.random(len(p0)) < true * share
    a, b = fit_recalibration(p0, y, mob, F)
    assert a == pytest.approx(0.3, abs=0.06) and b == pytest.approx(1.0, abs=0.06)


def test_psi_and_ae_status():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50_000)
    assert psi(x, rng.normal(size=50_000)) < 0.01
    assert psi(x, rng.normal(1.0, 1, size=50_000)) > 0.25
    assert status_ae({"ae": 1.3, "lo": 1.25, "hi": 1.35}) == "red"
    assert status_ae({"ae": 1.02, "lo": 0.95, "hi": 1.09}) == "green"


def test_mix_adjusted_ratio_explains_credit_mix_gap():
    """A state whose applicants have lower FICO is approved less, but no less than its credit mix predicts."""
    from clare.fairness import mix_adjusted_ratio
    rng = np.random.default_rng(2)
    n = 40_000
    state = np.where(rng.random(n) < 0.5, "AA", "BB")
    fico = np.where(state == "AA", rng.normal(740, 30, n), rng.normal(690, 30, n)).clip(660, 850)
    dti = rng.uniform(0, 35, n)
    approve = rng.random(n) < np.where(fico >= 720, 0.9, 0.5)
    raw = pd.Series(approve).groupby(state).mean()
    assert raw["BB"] / raw["AA"] < 0.8                                    # raw ratio flags BB
    mix = mix_adjusted_ratio(approve, fico, dti, np.full(n, "debt"), pd.Series(state))
    assert mix["BB"] == pytest.approx(1.0, abs=0.03) and mix["AA"] == pytest.approx(1.0, abs=0.03)
