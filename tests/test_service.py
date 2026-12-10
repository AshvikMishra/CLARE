"""Stage 6 decision service: API = library, error handling, notices, counteroffers, serving bundle [S6-01 to S6-06]."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from clare.config import STAGE4_DIR
from clare.schema import load_schema, validate_application, validate_frame
from clare.serving import decide_one, decide_raw

ROOT = Path(__file__).resolve().parents[1]
DATE = "2015-07-01"


@pytest.fixture(scope="module")
def client():
    from service.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def raw_apps():
    raw = pd.read_parquet(STAGE4_DIR / "raw_sample_2015.parquet")
    return raw.drop(columns=["id", "issue_d"])


def _records(df):
    return [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in df.to_dict("records")]


def test_batch_endpoint_matches_library(client, engine, raw_apps):
    schema = load_schema(STAGE4_DIR / "schema.json")
    lib = decide_raw(engine, schema, raw_apps, application_date=DATE)
    r = client.post("/v1/decide/batch", json={"applications": _records(raw_apps), "application_date": DATE})
    assert r.status_code == 200
    api = pd.DataFrame(r.json()["results"])
    assert (api["decision"].to_numpy() == lib["decision"].to_numpy()).all()
    np.testing.assert_allclose(api["pd"].astype(float), lib["pd"].astype(float), rtol=1e-9)
    np.testing.assert_allclose(api["rate"].astype(float), lib["rate"].astype(float), rtol=1e-9)
    assert (api["reason_1"].fillna("") == lib["reason_1"].fillna("")).all()


def test_single_endpoint_matches_library(client, engine, raw_apps):
    schema = load_schema(STAGE4_DIR / "schema.json")
    for a in _records(raw_apps.head(25)):
        lib = decide_one(engine, schema, a, application_date=DATE)
        api = client.post("/v1/decide", json={"application": a, "application_date": DATE}).json()
        assert api["decision"] == lib["decision"]
        assert api["pd"] == pytest.approx(lib["pd"], rel=1e-9)
        assert api["model_versions"]["stage1_model"]


def test_invalid_input_is_422_with_every_problem(client, raw_apps):
    a = _records(raw_apps.head(1))[0]
    a.update(fico_range_low=900, purpose="crypto")
    a.pop("dti")
    r = client.post("/v1/decide", json={"application": a, "application_date": DATE})
    assert r.status_code == 422
    text = " ".join(r.json()["detail"])
    for part in ("dti", "fico_range_low=900", "purpose='crypto'"):
        assert part in text
    r = client.post("/v1/decide", json={"application": _records(raw_apps.head(1))[0], "rate": 0.1239})
    assert r.status_code == 422 and "rate" in " ".join(r.json()["detail"])


def test_batch_keeps_going_past_bad_rows(client, raw_apps):
    rows = _records(raw_apps.head(5))
    rows[2]["term"] = " 60 months"
    out = client.post("/v1/decide/batch", json={"applications": rows, "application_date": DATE}).json()["results"]
    assert out[2]["decision"] == "invalid" and "term" in out[2]["errors"][0]
    assert all(o["decision"] in ("approve", "decline") for i, o in enumerate(out) if i != 2)


def test_decline_has_notice_and_counteroffer(client, raw_apps):
    for a in _records(raw_apps):
        r = client.post("/v1/decide", json={"application": a, "application_date": DATE, "counteroffer": True}).json()
        if r["decision"] == "decline" and r["decline_type"] != "hard_rule":
            n = r["adverse_action_notice"]
            assert n["principal_reasons"] and len(n["principal_reasons"]) <= 4
            assert "Equal Credit Opportunity Act" in n["ecoa_notice"]
            assert n["credit_score_disclosure"]["range"] == [300, 850]
            if r["counteroffer"]:
                assert r["counteroffer"]["amount"] < r["amount_requested"]
            return
    pytest.skip("no non-hard-rule decline in the sample")


def test_approval_has_no_notice(client, raw_apps):
    r = client.post("/v1/decide", json={"application": _records(raw_apps.head(1))[0], "application_date": DATE}).json()
    if r["decision"] == "approve":
        assert r["adverse_action_notice"] is None and r["monthly_payment"] > 0


def test_sensitivity_pd_falls_with_fico(client, raw_apps):
    a = _records(raw_apps.head(1))[0]
    r = client.post("/v1/sensitivity", json={"application": a, "field": "fico_range_low",
                                              "values": list(range(660, 841, 20)), "application_date": DATE}).json()
    pds = [p["pd"] for p in r["points"]]
    assert all(b <= a + 1e-12 for a, b in zip(pds, pds[1:]))


def test_sensitivity_at_a_given_rate_matches_decide(client, raw_apps):
    """With a rate, each what-if point is priced at that rate, exactly as /v1/decide prices it."""
    a = _records(raw_apps.head(1))[0]
    fico = float(a["fico_range_low"])
    r = client.post("/v1/sensitivity", json={"application": a, "field": "fico_range_low", "values": [fico],
                                              "rate": 9.5, "application_date": DATE}).json()
    one = client.post("/v1/decide", json={"application": a, "rate": 9.5, "application_date": DATE}).json()
    p = r["points"][0]
    assert p["decision"] == one["decision"] and p["rate"] == pytest.approx(9.5)
    assert p["pd"] == pytest.approx(one["pd"], rel=1e-9)
    assert r["pd_ceiling"] == client.get("/v1/policy").json()["pd_max_given_rate"]


def test_sensitivity_rate_out_of_range_is_422(client, raw_apps):
    a = _records(raw_apps.head(1))[0]
    r = client.post("/v1/sensitivity", json={"application": a, "field": "dti", "values": [10], "rate": 0.12,
                                              "application_date": DATE})
    assert r.status_code == 422 and "rate must be an annual percentage" in str(r.json()["detail"])


def test_sensitivity_fico_850_is_valid(client, raw_apps):
    """The top of the FICO scale is a valid score (its range is capped at 850, not 854)."""
    a = _records(raw_apps.head(1))[0]
    r = client.post("/v1/sensitivity", json={"application": a, "field": "fico_range_low", "values": [846, 850],
                                              "application_date": DATE}).json()
    assert all(p["decision"] != "invalid" for p in r["points"]), r["points"]


def test_policy_endpoint(client):
    p = client.get("/v1/policy").json()
    assert p["min_fico"] == 660 and p["max_dti"] == 40 and 0 < p["pd_max_risk_based"] < 1
    assert "fico_range_low" in p["sensitivity_fields"]


def test_shared_route(client):
    a = {"fico": 720, "dti": 15.0, "loan_amnt": 10000, "purpose_group": "debt_consolidation"}
    r = client.post("/v1/decide", json={"application": a, "route": "shared"})
    assert r.status_code == 200 and r.json()["decision"] in ("approve", "decline")


def test_version_and_schema(client):
    v = client.get("/v1/version").json()
    assert {"stage1_model", "stage2", "stage3", "stage4"} <= set(v)
    assert "fields" in client.get("/v1/schema").json()


def test_serving_bundle_matches_artifacts(engine, raw_apps):
    """service/model (committed, 2.6 MB) gives the same decisions as the full artifacts."""
    bundle = ROOT / "service" / "model"
    if not (bundle / "pd_model.joblib").exists():
        pytest.skip("run tools/export_serving.py")
    code = ("import json,pandas as pd;from clare.engine import DecisionEngine;from clare.schema import load_schema;"
            "from clare.config import STAGE4_DIR;from clare.serving import decide_raw;"
            "e=DecisionEngine.load(device='cpu');s=load_schema(STAGE4_DIR/'schema.json');"
            "raw=pd.read_parquet(r'%s').drop(columns=['id','issue_d']);"
            "print(json.dumps(decide_raw(e,s,raw,application_date='2015-07-01')['pd'].astype(float).tolist()))"
            % (STAGE4_DIR / "raw_sample_2015.parquet"))
    env = dict(os.environ, CLARE_ARTIFACTS_DIR=str(bundle))
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    bundle_pd = json.loads(out.stdout.strip().splitlines()[-1])
    schema = load_schema(STAGE4_DIR / "schema.json")
    lib = decide_raw(engine, schema, raw_apps, application_date=DATE)["pd"].astype(float)
    np.testing.assert_allclose(bundle_pd, lib, rtol=1e-9)


def test_validate_frame_equals_row_validator(raw_apps):
    schema = load_schema(STAGE4_DIR / "schema.json")
    df = raw_apps.astype(object).copy()
    bad = {0: ("fico_range_low", "abc"), 1: ("dti", True), 2: ("annual_inc", float("inf")), 3: ("term", " 60 months"),
           4: ("purpose", "crypto"), 5: ("earliest_cr_line", "2030-01"), 6: ("fico_range_low", 900),
           7: ("revol_util", "45%"), 8: ("earliest_cr_line", "Aug-2019"), 9: ("application_type", "Joint App")}
    for i, (f, v) in bad.items():
        df.at[i, f] = v
    vec = validate_frame(df, schema, DATE)
    row = [validate_application(r, schema, application_date=DATE) for r in df.to_dict("records")]
    assert vec == row
    assert sum(map(bool, row)) >= 9


def test_json_null_categorical_is_imputed_like_nan(engine, raw_apps):
    """A missing category sent as JSON null (None) must be imputed exactly like NaN in a DataFrame."""
    schema = load_schema(STAGE4_DIR / "schema.json")
    cat = [c for c in schema["categorical"] if c in raw_apps]
    rows = raw_apps[raw_apps[cat].isna().any(axis=1)].head(10)
    assert len(rows), "sample has no missing categorical values"
    lib = decide_raw(engine, schema, rows, application_date=DATE)["pd"].astype(float).to_numpy()
    one = [decide_one(engine, schema, r, application_date=DATE)["pd"] for r in _records(rows)]
    np.testing.assert_allclose(one, lib, rtol=1e-12)
