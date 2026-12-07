"""Raw-application validation and feature engineering [F-02]."""
import numpy as np
import pandas as pd
import pytest

from clare.config import STAGE4_DIR
from clare.schema import ApplicationError, load_schema, prepare_applications, validate_application

if not (STAGE4_DIR / "schema.json").exists():
    pytest.skip("run the Stage 4 notebook first (it saves schema.json and raw_sample_2015.parquet)",
                allow_module_level=True)

DATE = "2015-07-01"


@pytest.fixture(scope="module")
def schema():
    return load_schema(STAGE4_DIR / "schema.json")


@pytest.fixture(scope="module")
def raw():
    return pd.read_parquet(STAGE4_DIR / "raw_sample_2015.parquet")


@pytest.fixture(scope="module")
def apps(raw):
    return raw.drop(columns=["id", "issue_d"])


def test_raw_sample_reproduces_scored_decisions(engine, scored, schema, raw, apps):
    X = prepare_applications(apps, schema, application_date=DATE)
    ref = scored.set_index("id").loc[raw["id"]]
    np.testing.assert_allclose(engine.pd_model.predict_pd(X), ref["pd"].to_numpy(), atol=1e-5)  # CPU vs GPU rounding
    d4 = pd.read_parquet(STAGE4_DIR / "decisions_2015.parquet").set_index("id").loc[raw["id"]]
    out = engine.decide_batch(X, "full", rate=ref["int_rate"].to_numpy(), installment=ref["installment"].to_numpy(),
                              sizing=False, reasons=False)
    assert (out["decision"].to_numpy() == d4["decision"].to_numpy()).all()


def test_valid_application_has_no_problems(schema, apps):
    assert validate_application(apps.iloc[0].to_dict(), schema, application_date=DATE) == []


def test_bad_application_lists_every_problem(schema, apps):
    bad = apps.iloc[0].to_dict()
    bad.update(fico_range_low=900, purpose="crypto", earliest_cr_line="2030-01")
    bad.pop("dti")
    with pytest.raises(ApplicationError) as err:
        prepare_applications([bad], schema, application_date=DATE)
    text = " ".join(err.value.problems)
    for expected in ("dti", "fico_range_low=900", "purpose='crypto'", "earliest_cr_line"):
        assert expected in text


def test_fico_order_and_joint_fields(schema, apps):
    a = apps.iloc[0].to_dict()
    a.update(fico_range_low=720, fico_range_high=700)
    assert any("above fico_range_high" in p for p in validate_application(a, schema))
    j = apps.iloc[0].to_dict()
    j.update(application_type="Joint App", annual_inc_joint=None, dti_joint=None)
    problems = validate_application(j, schema)
    assert any("annual_inc_joint" in p for p in problems) and any("dti_joint" in p for p in problems)


def test_out_of_policy_applicant_is_valid_input(schema, apps):
    """A FICO of 600 is plausible input: it must reach the hard rules, not fail validation."""
    a = apps.iloc[0].to_dict()
    a.update(fico_range_low=600, fico_range_high=604)
    assert validate_application(a, schema, application_date=DATE) == []


def test_credit_history_after_application_rejected(schema, apps):
    a = apps.iloc[0].to_dict()
    a.update(earliest_cr_line="Aug-2016")
    assert any("after the application" in p for p in validate_application(a, schema, application_date=DATE))


def test_shared_route_validation(schema):
    ok = {"fico": 700, "dti": 20.0, "loan_amnt": 10_000, "purpose_group": "debt_consolidation"}
    assert prepare_applications([ok], schema, route="shared").shape == (1, 4)
    with pytest.raises(ApplicationError):
        prepare_applications([{**ok, "fico": 1000}], schema, route="shared")


# --- second review (F-17, F-20) ------------------------------------------------------------------
@pytest.mark.parametrize("field,value", [("fico_range_low", "abc"), ("dti", True), ("annual_inc", [1]),
                                         ("loan_amnt", float("inf"))])
def test_f17_bad_types_are_reported_not_raised(schema, apps, field, value):
    a = apps.iloc[0].to_dict()
    a[field] = value
    problems = validate_application(a, schema, application_date=DATE)
    assert any(field in p for p in problems)


def test_f17_shared_bad_types_reported(schema):
    with pytest.raises(ApplicationError, match="fico must be a number"):
        prepare_applications([{"fico": "abc", "dti": 20, "loan_amnt": 1000, "purpose_group": "other"}],
                             schema, route="shared")


@pytest.mark.parametrize("term,ok", [(" 36 months", True), ("36 months", True), (36, True),
                                     (" 60 months", False), (60, False), ("", False)])
def test_f20_term(schema, apps, term, ok):
    a = apps.iloc[0].to_dict()
    a["term"] = term
    problems = validate_application(a, schema, application_date=DATE)
    assert (problems == []) == ok


def test_f20_term_required(schema, apps):
    a = apps.iloc[0].to_dict()
    a.pop("term")
    assert any("term" in p for p in validate_application(a, schema, application_date=DATE))
