"""Decision engine: Stage 3 consistency, single = batch, monotonicity and regressions for the fixes PRD."""
import numpy as np
import pandas as pd
import pytest

from clare.artifacts import StaleArtifactError, check_provenance
from clare.config import STAGE4_DIR
from clare.engine import DecisionEngine, EngineConfig
from clare.reasons import (REASON_DOWNSIZED, REASON_NO_PRICE, REASON_RATE_TOO_LOW, REASON_RISK_LIMIT,
                           REASON_STRESS)
from clare.schema import ApplicationError

ENGINE_REASONS = {REASON_DOWNSIZED, REASON_NO_PRICE, REASON_RATE_TOO_LOW, REASON_RISK_LIMIT, REASON_STRESS}


@pytest.fixture(scope="module")
def batch15(engine, test_sample):
    test, _ = test_sample
    return engine.decide_batch(test, "full", rate=test["int_rate"], installment=test["installment"], sizing=False)


def test_engine_reproduces_stage3(batch15, test_sample):
    _, s3 = test_sample
    hard = (batch15["decline_type"] == "hard_rule").to_numpy()
    approve = (batch15["decision"] == "approve").to_numpy()
    assert (approve == s3["approve__NPV_gt_0_priced"].to_numpy())[~hard].all()
    np.testing.assert_allclose(batch15["e_npv"].to_numpy()[~hard], s3["e_npv_priced"].to_numpy()[~hard], atol=0.01)


def test_single_matches_batch_full(engine, test_sample, batch15):
    test, _ = test_sample
    cols = ["amount_offered", "rate", "pd", "e_npv"]
    for i in range(0, 200, 20):
        one = engine.decide(test.iloc[[i]], route="full", rate=test["int_rate"].iat[i],
                            installment=test["installment"].iat[i], sizing=False)
        assert one["decision"] == batch15["decision"].iat[i]
        assert one["reason_1"] == batch15["reason_1"].iat[i]
        np.testing.assert_allclose([one[c] for c in cols], batch15[cols].iloc[i].to_numpy(float), equal_nan=True)


def test_single_matches_batch_shared(engine, pool_sample):
    batch = engine.decide_batch(pool_sample.head(200), "shared", sizing=False)
    for i in range(0, 200, 20):
        one = engine.decide(pool_sample.iloc[[i]], route="shared", sizing=False)
        assert one["decision"] == batch["decision"].iat[i]
        assert one["e_npv"] == pytest.approx(batch["e_npv"].iat[i], nan_ok=True)


def test_reload_gives_same_config_and_decisions(engine, pool_sample):
    assert EngineConfig.load() == engine.config
    again = DecisionEngine.load(device="cpu")
    a = engine.decide_batch(pool_sample, "shared", reasons=False)
    b = again.decide_batch(pool_sample, "shared", reasons=False)
    pd.testing.assert_frame_equal(a, b)


# --- monotonicity --------------------------------------------------------------------------------
def _risk_based(engine, X):
    return engine.decide_batch(X, "full", sizing=False, reasons=False)["pd_model"].to_numpy()


def test_pd_falls_with_fico(engine, test_sample):
    X = test_sample[0].head(300)
    up = X.assign(fico_range_low=X["fico_range_low"] + 40, fico_range_high=X["fico_range_high"] + 40)
    assert (_risk_based(engine, up) <= _risk_based(engine, X) + 1e-12).all()


def test_pd_rises_with_dti_and_amount(engine, test_sample):
    X = test_sample[0].head(300)
    base = _risk_based(engine, X)
    more_dti = X.assign(effective_dti_capped=np.minimum(X["effective_dti_capped"] + 5, 39.0))
    assert (_risk_based(engine, more_dti) >= base - 1e-12).all()
    more_amt = X.assign(loan_amnt=np.minimum(X["loan_amnt"] + 5000, 35000.0))
    assert (_risk_based(engine, more_amt) >= base - 1e-12).all()


def test_reject_pd_falls_with_fico(engine, pool_sample):
    X = pool_sample.head(300)
    lo = engine.decide_batch(X, "shared", sizing=False, reasons=False)["pd_model"].to_numpy()
    hi = engine.decide_batch(X.assign(fico=X["fico"] + 40), "shared", sizing=False, reasons=False)["pd_model"].to_numpy()
    assert (hi <= lo + 1e-12).all()


# --- regressions ---------------------------------------------------------------------------------
def test_f01_route_required_and_missing_fields_raise(engine, test_sample):
    row = test_sample[0].iloc[[0]]
    with pytest.raises(TypeError):
        engine.decide(row)                                   # no route: no silent fallback
    with pytest.raises(ApplicationError, match="missing"):
        engine.decide(row.drop(columns=["revol_util"]), route="full")
    with pytest.raises(ApplicationError):
        engine.decide(row, route="partial")
    shared_row = {"fico": 700, "dti": 20, "loan_amnt": 10000}   # no purpose_group
    with pytest.raises(ApplicationError, match="purpose_group"):
        engine.decide(shared_row, route="shared")


def test_f06_codes_match_shown_reasons(batch15):
    for _, r in batch15[batch15["decision"] == "decline"].iterrows():
        codes = [c for c in r["reason_codes"].split("|") if c]
        texts = [r[f"reason_{j}"] for j in (1, 2, 3) if r[f"reason_{j}"]]
        feature_texts = [t for t in texts if t not in ENGINE_REASONS]
        if r["decline_type"] == "hard_rule":
            assert not codes
        else:
            assert len(codes) == len(feature_texts) <= 3


def test_f14_rate_too_low(engine, test_sample):
    """An applicant the engine approves at its own price, offered a much lower rate, is told the rate is too low."""
    test, _ = test_sample
    rb = engine.decide_batch(test.head(500), "full", sizing=False, reasons=False)
    ok = rb.index[(rb["decision"] == "approve") & (rb["rate"] > 12)]
    assert len(ok), "no risk-based approvals above 12% in the sample"
    X = test.loc[ok[:20]]
    out = engine.decide_batch(X, "full", rate=np.full(len(X), 5.0), sizing=False)
    low = out[out["decline_type"] == "unprofitable"]
    assert len(low) and (low["reason_1"] == REASON_RATE_TOO_LOW).all()


def test_joint_application_uses_joint_dti(engine, test_sample):
    row = test_sample[0].iloc[[0]].copy()
    row[["fico_range_low", "fico_range_high", "loan_amnt"]] = [720, 724, 10000]
    joint_high = row.assign(dti=10.0, effective_dti_capped=45.0, is_joint_app=1)
    assert engine.decide(joint_high, route="full")["decline_type"] == "hard_rule"
    joint_ok = row.assign(dti=45.0, effective_dti_capped=20.0, is_joint_app=1)
    assert engine.decide(joint_ok, route="full")["decline_type"] != "hard_rule"
    no_joint = row.assign(dti=45.0, effective_dti_capped=np.nan)
    assert engine.decide(no_joint, route="full")["decline_type"] == "hard_rule"


def test_f03_risk_based_ceiling_is_set(engine):
    assert engine.config.pd_max_risk_based < 1.0


def test_f04_provenance(tmp_path):
    check_provenance(*[STAGE4_DIR.parent / s for s in ("stage2", "stage3", "stage4")])
    (tmp_path / "provenance.json").write_text('{"stage1_version": "not-current"}')
    with pytest.raises(StaleArtifactError, match="re-run"):
        check_provenance(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StaleArtifactError, match="no provenance"):
        check_provenance(empty)


# --- second review (F-15 to F-21) ----------------------------------------------------------------
def test_f15_rate_too_low_only_if_approvable_at_own_price(engine, test_sample, batch15):
    test, _ = test_sample
    rtl = (batch15["reason_1"] == REASON_RATE_TOO_LOW).to_numpy()
    assert rtl.any()
    own = engine.decide_batch(test[rtl], "full", sizing=False, reasons=False)
    assert (own["decision"] == "approve").all()


@pytest.mark.parametrize("rate", [0.1239, 0.0, -5.0, 1239.0, float("nan")])
def test_f16_bad_rate_rejected(engine, test_sample, rate):
    row = test_sample[0].iloc[[0]]
    with pytest.raises(ApplicationError, match="rate"):
        engine.decide(row, route="full", rate=rate)


def test_f16_installment_must_fit_rate(engine, test_sample):
    row = test_sample[0].iloc[[0]]
    r, inst = row["int_rate"].iat[0], row["installment"].iat[0]
    engine.decide(row, route="full", rate=r, installment=inst)            # Lending Club's own figures pass
    with pytest.raises(ApplicationError, match="installment"):
        engine.decide(row, route="full", rate=r, installment=inst * 3)
    with pytest.raises(ApplicationError, match="installment"):
        engine.decide(row, route="full", installment=inst)                 # installment without a rate


def test_f17_decide_takes_one_row(engine, test_sample):
    with pytest.raises(ApplicationError, match="one applicant"):
        engine.decide(test_sample[0].iloc[:3], route="full")


def test_f18_missing_fico_has_its_own_reason(engine, test_sample):
    row = test_sample[0].iloc[[0]].copy()
    row[["fico_range_low", "fico_range_high"]] = np.nan
    out = engine.decide(row, route="full")
    assert out["decline_type"] == "hard_rule" and out["reason_1"] == "No credit score on file"


def test_f19_upstream_change_detected(tmp_path):
    import json
    import shutil
    from clare.artifacts import stage_version
    root = tmp_path
    for name in ("stage2", "stage3", "stage4"):
        shutil.copytree(STAGE4_DIR.parent / name, root / name)
    check_provenance(root / "stage4")   # copies are identical: passes
    (root / "stage2" / "experiment.json").write_text(json.dumps({"changed": True}))
    assert stage_version(root / "stage2") != stage_version(STAGE4_DIR.parent / "stage2")
    with pytest.raises(StaleArtifactError, match="stage2"):
        check_provenance(root / "stage4")


def test_f21_shared_route_dti_limit(engine):
    app = {"fico": 720, "dti": 37.0, "loan_amnt": 10000, "purpose_group": "debt_consolidation"}
    out = engine.decide(app, route="shared")
    assert out["decline_type"] == "hard_rule" and "35%" in out["reason_1"]
