"""Whole-pipeline gate: every stage's saved results meet its acceptance criteria.

Stage 1's notebook has no PASS/FAIL cell, so its criteria are checked here from `metrics.json`,
`feature_list.json` and the scored data. Stages 2-6 save their own acceptance checks.
"""
import json

import numpy as np
import pytest

from clare.artifacts import check_provenance, load_json
from clare.config import ARTIFACTS_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR, STAGE6_DIR
from clare.features import MONOTONE_CONSTRAINTS

STAGE5_DIR = ARTIFACTS_DIR / "stage5"


@pytest.fixture(scope="module")
def stage1():
    m = load_json("metrics.json")
    return m, {r["model"]: r for r in m["test"]}["Selected XGBoost (sigmoid)"]


def test_stage1_test_metrics(stage1):
    m, sel = stage1
    assert sel["roc_auc"] >= 0.68
    assert sel["ece_decile"] <= 0.015                      # calibrated across deciles
    assert abs(sel["mean_pd"] - sel["actual_default_rate"]) < 0.015   # known under-prediction, ~1.1 pts
    assert m["selected_calibration"] == "sigmoid" and m["pd_floor"] == 0.0005


def test_stage1_features_are_governed():
    spec = load_json("feature_list.json")
    assert len(spec["features"]) == 67
    assert "addr_state" not in spec["features"]               # S1-19: no geography
    for leak in ("grade", "sub_grade", "int_rate", "installment", "funded_amnt", "total_pymnt", "recoveries"):
        assert leak not in spec["features"]                   # post-origination or Lending Club's own pricing
    assert spec["monotone_constraints"] == MONOTONE_CONSTRAINTS


def test_stage1_scored_data(scored):
    assert set(scored["split"]) == {"train", "validation", "test"}
    years = scored.groupby("split")["issue_date_parsed"].agg(["min", "max"])
    assert years.loc["train", "max"].year <= 2013
    assert years.loc["validation", "min"].year == years.loc["validation", "max"].year == 2014
    assert years.loc["test", "min"].year == years.loc["test", "max"].year == 2015
    assert scored["pd"].between(0.0005, 1).all() and np.isfinite(scored["pd"]).all()


# Stage 6 needs the 2016-18 data to build; skip its checks if it hasn't been built (artifacts-v1 predates it)
HAVE_STAGE6 = (STAGE6_DIR / "metrics.json").exists()
STAGES = [STAGE2_DIR, STAGE3_DIR, STAGE4_DIR, STAGE5_DIR] + [
    pytest.param(STAGE6_DIR, marks=pytest.mark.skipif(not HAVE_STAGE6, reason="stage6 artifacts not built"))]


@pytest.mark.parametrize("stage_dir", STAGES, ids=lambda d: d.name)
def test_stage_acceptance_checks_pass(stage_dir):
    checks = json.loads((stage_dir / "metrics.json").read_text())["acceptance_checks"]
    failed = [k for k, ok in checks.items() if not ok]
    assert checks and not failed, failed


def test_every_stage_built_from_current_inputs():
    check_provenance(STAGE2_DIR, STAGE3_DIR, STAGE4_DIR, STAGE5_DIR, *([STAGE6_DIR] if HAVE_STAGE6 else []))
