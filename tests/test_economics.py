"""Loan economics against closed-form cases."""
import numpy as np
import pytest

from clare.economics import N, balance_schedule, loan_economics, monthly_installment

NO_COSTS = dict(cof=1e-9, servicing=0.0, recovery_lag=0)   # cof = 0 is 0/0 in the annuity formula


def test_installment_known_value():
    # $10,000 at 12% over 36 months: $332.14 a month
    assert monthly_installment(10_000, 12.0) == pytest.approx(332.143, abs=1e-3)


def test_amortisation_reaches_zero():
    amount, rate = np.array([1_000.0, 10_000.0, 35_000.0]), np.array([5.0, 12.0, 25.89])
    bal = balance_schedule(amount, rate, monthly_installment(amount, rate))
    assert bal.shape == (3, N + 1)
    np.testing.assert_allclose(bal[:, 0], amount)
    np.testing.assert_allclose(bal[:, -1], 0.0, atol=1e-6)
    assert (np.diff(bal, axis=1) <= 1e-9).all()


def test_no_default_full_term_is_total_interest():
    # PD 0, no discounting or fees, every loan runs the full term: NPV = 36 x installment - amount
    f_k = np.full(N, 1 / N)
    e = loan_economics([10_000.0], [12.0], [0.0], f_k, lgd=0.9, g_t=None, **NO_COSTS)
    m = monthly_installment(10_000, 12.0)
    assert e["e_npv"].iat[0] == pytest.approx(N * m - 10_000, rel=1e-6)
    assert e["el"].iat[0] == 0


def test_certain_default_before_first_payment():
    # PD 1, default before any payment, LGD 1: the whole amount is lost
    f_k = np.eye(N)[0]
    e = loan_economics([10_000.0], [12.0], [1.0], f_k, lgd=1.0, **NO_COSTS)
    assert e["e_npv"].iat[0] == pytest.approx(-10_000)
    assert e["ead"].iat[0] == pytest.approx(10_000)
    assert e["el"].iat[0] == pytest.approx(10_000)


def test_npv_falls_with_pd_and_rises_with_rate():
    f_k = np.full(N, 1 / N)
    pds = np.linspace(0, 0.5, 6)
    by_pd = loan_economics(np.full(6, 10_000.0), np.full(6, 15.0), pds, f_k, lgd=0.9)["e_npv"].to_numpy()
    assert (np.diff(by_pd) < 0).all()
    rates = np.linspace(6, 26, 6)
    by_rate = loan_economics(np.full(6, 10_000.0), rates, np.full(6, 0.1), f_k, lgd=0.9)["e_npv"].to_numpy()
    assert (np.diff(by_rate) > 0).all()
