"""The README's benchmark claims, recomputed from the saved artifacts (tools/benchmarks.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmarks as b  # noqa: E402


@pytest.fixture(scope="module")
def test_year():
    return b.load_test()


def test_model_ranks_at_least_as_well_as_lending_club_price(test_year):
    s = b.stage1_benchmarks(test_year)
    assert s["auc_model"] == pytest.approx(0.6838, abs=5e-4)
    assert s["auc_lc_interest_rate"] == pytest.approx(0.6784, abs=5e-4)
    assert s["auc_model"] > s["auc_lc_interest_rate"]


def test_brier_skill_over_base_rate(test_year):
    s = b.stage1_benchmarks(test_year)
    assert s["brier_base_rate"] == pytest.approx(0.1267, abs=5e-4)
    assert s["brier_skill"] == pytest.approx(0.053, abs=0.002)


def test_decile_and_grade_calibration_as_documented(test_year):
    d = b.decile_table(test_year)
    assert d["gap_pts"].abs().max() < 2.2                      # README: every decile within 2.1 points
    assert (d.loc[d["decile"].between(2, 6), "gap_pts"] > 1.4).all()   # deciles 2-6 under-predict 1.4-2.1 pts
    g = b.grade_table(test_year).set_index("grade")
    assert g.loc["A", "predicted"] > g.loc["A", "actual"]      # over-predicts the safest grade
    for grade in "DEFG":                                       # under-predicts the riskiest grades
        assert g.loc[grade, "actual"] - g.loc[grade, "predicted"] > 0.04


def test_policy_beats_naive_rules():
    d14, d15 = b.load_policy_2014_2015()
    out = b.policy_benchmarks(d14, d15, n_boot=0)
    rows = {r["policy"]: r for r in out["policies"]}
    clare = rows["CLARE Stage 3 policy"]["vs_lc_$m"]
    naive = max(r["vs_lc_$m"] for k, r in rows.items() if k.startswith("Naive"))
    assert clare == pytest.approx(8.41, abs=0.01)
    assert naive < 0.5
    assert clare > 10 * naive
