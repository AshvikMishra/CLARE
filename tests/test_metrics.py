"""Closed-form checks of the evaluation and monitoring metrics (no trained models needed)."""
import numpy as np

from clare import monitoring
from clare.metrics import ece_decile, ks_statistic, psi


def test_psi_stable_for_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=50_000), rng.normal(size=50_000)) < 0.01


def test_psi_counts_a_change_in_missing_share():
    """A field missing for 20% of the reference and never missing now is a real shift (earlier bug: ignored)."""
    rng = np.random.default_rng(1)
    ref = rng.normal(size=50_000)
    ref[:10_000] = np.nan
    cur = rng.normal(size=50_000)
    assert psi(ref, cur) > 0.25


def test_psi_counts_values_outside_the_reference_range():
    """Values beyond the reference's min/max fall in the open outer bins instead of being dropped."""
    rng = np.random.default_rng(2)
    ref = rng.uniform(0, 1, size=50_000)
    cur = np.r_[rng.uniform(0, 1, size=25_000), rng.uniform(1.5, 2.5, size=25_000)]
    assert psi(ref, cur) > 0.25


def test_one_psi_implementation():
    """Stage 1 (clare.metrics) and Stage 6 monitoring use the same function."""
    assert monitoring.psi is psi


def test_ks_and_decile_ece():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 1000)
    assert ks_statistic(y, y.astype(float)) == 1.0
    p = np.full(len(y), 0.5)
    assert ece_decile(y, p) < 1e-12           # constant 0.5 on a 50% base rate is perfectly calibrated
