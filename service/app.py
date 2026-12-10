"""CLARE decision API [S6-01].

    uvicorn service.app:app --reload            # local, http://127.0.0.1:8000 (UI) and /docs (OpenAPI)

Every decision goes through `clare.serving` (the same code the Stage 6 replay runs), is returned with
the versions of the models that made it, and is written to the decision log [S6-04].

Model files: the repo's `artifacts/` if the notebooks have been run, otherwise the committed serving
bundle in `service/model/` (2.6 MB of model and settings files, written by tools/export_serving.py).
Set CLARE_ARTIFACTS_DIR to choose explicitly. CLARE_PUBLIC=1 (the hosted demo) turns on per-IP rate
limits and turns off the batch endpoint.
"""
import json
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path(__file__).resolve().parent / "model"
if "CLARE_ARTIFACTS_DIR" not in os.environ and not (ROOT / "artifacts" / "stage4" / "engine.json").exists():
    os.environ["CLARE_ARTIFACTS_DIR"] = str(BUNDLE)        # must be set before clare.config is imported

import numpy as np                                          # noqa: E402
import pandas as pd                                         # noqa: E402
from fastapi import FastAPI, Request                        # noqa: E402
from fastapi.responses import FileResponse, JSONResponse    # noqa: E402
from fastapi.staticfiles import StaticFiles                 # noqa: E402
from pydantic import BaseModel, Field                       # noqa: E402

from clare.artifacts import stage1_version, stage_version   # noqa: E402
from clare.config import ARTIFACTS_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR  # noqa: E402
from clare.engine import DecisionEngine                     # noqa: E402
from clare.schema import ApplicationError, load_schema      # noqa: E402
from clare.serving import _plain, decide_one, decide_raw    # noqa: E402

from .decision_log import DecisionLog                       # noqa: E402

PUBLIC = os.environ.get("CLARE_PUBLIC", "0") == "1"
MAX_BATCH = 5000
MAX_BODY = 64_000 if PUBLIC else 20_000_000
RATE_LIMIT = (60, 60.0)                                     # requests per window (s), per IP, public only
STATIC = Path(__file__).resolve().parent / "static"
LOG_DIR = Path(os.environ.get("CLARE_LOG_DIR", ROOT / "logs" / "decisions"))
FICO_MAX = 850.0
SENSITIVITY_FIELDS = {"fico_range_low", "annual_inc", "dti", "loan_amnt", "revol_util", "inq_last_6mths"}

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = DecisionEngine.load(device="cpu")             # checks provenance: refuses mismatched model files
    state["engine"] = engine
    state["schema"] = load_schema(STAGE4_DIR / "schema.json")
    state["versions"] = {"stage1_model": stage1_version(ARTIFACTS_DIR),
                         **{f"stage{n}": stage_version(d) for n, d in ((2, STAGE2_DIR), (3, STAGE3_DIR), (4, STAGE4_DIR))},
                         "code": os.environ.get("RENDER_GIT_COMMIT", "local")[:12],
                         "model_dir": "artifacts" if Path(ARTIFACTS_DIR) == ROOT / "artifacts" else "service/model"}
    state["log"] = DecisionLog(LOG_DIR)
    yield
    state["log"].flush()


app = FastAPI(title="CLARE decision API", version="6.0",
              description="Credit decisions from the CLARE engine: PD, price, expected NPV, reasons, adverse action "
                          "notices. Portfolio project on public Lending Club data; not a real lender.",
              lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_hits: dict = defaultdict(deque)


@app.middleware("http")
async def guard(request: Request, call_next):
    rid = uuid.uuid4().hex[:12]
    request.state.rid = rid
    size = int(request.headers.get("content-length") or 0)
    if size > MAX_BODY:
        return JSONResponse({"detail": f"request body over {MAX_BODY:,} bytes", "request_id": rid}, status_code=413)
    if PUBLIC and request.url.path.startswith("/v1/") and request.method == "POST":
        ip = request.client.host if request.client else "?"
        q, now = _hits[ip], time.monotonic()
        while q and now - q[0] > RATE_LIMIT[1]:
            q.popleft()
        if len(q) >= RATE_LIMIT[0]:
            return JSONResponse({"detail": "rate limit: try again in a minute", "request_id": rid}, status_code=429)
        q.append(now)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:                                # engine failure: 500 with the request id, logged
        print(json.dumps({"request_id": rid, "path": request.url.path, "error": repr(exc)}), flush=True)
        return JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    ms = 1000 * (time.perf_counter() - t0)
    response.headers["X-Request-ID"] = rid
    print(json.dumps({"request_id": rid, "method": request.method, "path": request.url.path,
                      "status": response.status_code, "ms": round(ms, 2)}), flush=True)
    return response


@app.exception_handler(ApplicationError)
async def application_error(request: Request, exc: ApplicationError):
    return JSONResponse({"detail": exc.problems, "request_id": getattr(request.state, "rid", None)}, status_code=422)


# --- request / response models -------------------------------------------------------------------
class DecideRequest(BaseModel):
    application: dict[str, Any] = Field(..., description="Raw application fields (see GET /v1/schema)")
    route: Literal["full", "shared"] = "full"
    rate: float | None = Field(None, description="Offered annual rate in %, e.g. 12.39. Omit for the engine's price")
    installment: float | None = None
    counteroffer: bool = Field(False, description="On a decline, also return the largest smaller amount approvable")
    application_date: date | None = Field(None, description="Decision date (default today)")


class DecideResponse(BaseModel):
    request_id: str
    decision: Literal["approve", "decline"]
    decline_type: str | None
    amount_requested: float
    amount_offered: float
    rate: float | None
    monthly_payment: float | None
    pd: float | None
    el: float | None
    e_npv: float | None
    reasons: list[str]
    reason_codes: list[str]
    counteroffer: dict | None = None
    adverse_action_notice: dict | None = None
    model_versions: dict
    latency_ms: float


class BatchRequest(BaseModel):
    applications: list[dict[str, Any]] = Field(..., max_length=MAX_BATCH)
    route: Literal["full", "shared"] = "full"
    rates: list[float] | None = None
    installments: list[float] | None = None
    application_date: date | None = None


class SensitivityRequest(BaseModel):
    application: dict[str, Any]
    field: str
    values: list[float] = Field(..., max_length=60)
    rate: float | None = Field(None, description="Offered annual rate in %, held fixed at every point (price-aware "
                                                 "PD). Omit for the engine's risk-based price")
    application_date: date | None = None


def _response(rec: dict, rid: str, ms: float) -> dict:
    from clare.economics import monthly_installment
    approved = rec["decision"] == "approve"
    rate = rec.get("rate")
    pay = float(monthly_installment(rec["amount_offered"], rate)) if approved and rate else None
    return {
        "request_id": rid, "decision": rec["decision"], "decline_type": rec.get("decline_type") or None,
        "amount_requested": rec["amount_requested"], "amount_offered": rec["amount_offered"],
        "rate": rate, "monthly_payment": None if pay is None else round(pay, 2), "pd": rec.get("pd"),
        "el": rec.get("el"), "e_npv": rec.get("e_npv"),
        "reasons": [r for r in (rec.get("reason_1"), rec.get("reason_2"), rec.get("reason_3")) if r],
        "reason_codes": [c for c in str(rec.get("reason_codes") or "").split("|") if c],
        "counteroffer": rec.get("counteroffer"), "adverse_action_notice": rec.get("adverse_action_notice"),
        "model_versions": state["versions"], "latency_ms": round(ms, 2),
    }


# --- endpoints -----------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/v1/health")
def health():
    return {"status": "ok", "public": PUBLIC}


@app.get("/v1/version")
def version():
    """Hashes of the model files serving decisions (the engine refuses to start on a mismatched set)."""
    return state["versions"]


@app.get("/v1/schema")
def schema():
    """Raw fields, valid ranges and categories for a full application; the 4 fields of the shared route."""
    return state["schema"]


@app.get("/v1/examples")
def examples():
    """Sample raw applications from Lending Club's July 2015 loans, for trying the API."""
    path = BUNDLE / "examples.json"
    return json.loads(path.read_text()) if path.exists() else []


@app.get("/v1/monitoring")
def monitoring():
    """Stage 6 production replay (2016-18): monthly monitoring, change log, scorecard, winner's curse."""
    path = BUNDLE / "stage6_summary.json"
    if not path.exists():
        return JSONResponse({"detail": "run the Stage 6 notebook to produce the replay summary"}, status_code=404)
    return json.loads(path.read_text())


@app.post("/v1/decide", response_model=DecideResponse)
def decide(req: DecideRequest, request: Request):
    t0 = time.perf_counter()
    rec = decide_one(state["engine"], state["schema"], req.application, req.route, req.application_date,
                     req.rate, req.installment, counteroffer=req.counteroffer)
    ms = 1000 * (time.perf_counter() - t0)
    out = _response(rec, request.state.rid, ms)
    state["log"].write([{"request_id": out["request_id"], "route": req.route, "application": req.application,
                         "rate_given": req.rate, **{k: out[k] for k in ("decision", "decline_type", "amount_offered",
                                                                         "rate", "pd", "e_npv", "reasons")},
                         "model_versions": state["versions"], "latency_ms": ms}])
    return out


@app.post("/v1/decide/batch")
def decide_batch(req: BatchRequest, request: Request):
    """Up to 5,000 applications. Invalid rows come back with their problems; the rest are decided."""
    if PUBLIC:
        return JSONResponse({"detail": "batch is disabled on the public demo; run the service locally"},
                            status_code=403)
    n = len(req.applications)
    for name, v in (("rates", req.rates), ("installments", req.installments)):
        if v is not None and len(v) != n:
            raise ApplicationError(f"{name} needs one value per application ({n}), got {len(v)}")
    t0 = time.perf_counter()
    res = decide_raw(state["engine"], state["schema"], req.applications, req.route, req.application_date,
                     req.rates, req.installments)
    ms = 1000 * (time.perf_counter() - t0)
    cols = [c for c in ("decision", "decline_type", "amount_offered", "rate", "pd", "el", "e_npv", "reason_1",
                        "reason_2", "reason_3", "reason_codes", "errors") if c in res.columns]
    results = [{"row": i, **{c: _plain(v) for c, v in zip(cols, r)}} for i, r in enumerate(res[cols].itertuples(index=False))]
    state["log"].write([{"request_id": request.state.rid, "route": req.route, "row": r["row"],
                         "decision": r["decision"], "pd": r.get("pd"), "rate": r.get("rate"),
                         "model_versions": state["versions"], "latency_ms": ms / max(n, 1)} for r in results])
    return {"request_id": request.state.rid, "n": n, "latency_ms": round(ms, 2), "results": results}


@app.post("/v1/sensitivity")
def sensitivity(req: SensitivityRequest, request: Request):
    """What-if: the decision as one field varies, everything else held fixed (one batch call).

    With `rate`, every point is priced at that rate (as /v1/decide does), so the curve matches the decision.
    """
    if req.field not in SENSITIVITY_FIELDS:
        raise ApplicationError(f"field must be one of {sorted(SENSITIVITY_FIELDS)}")
    rows = []
    for v in req.values:
        a = dict(req.application)
        a[req.field] = v
        if req.field == "fico_range_low":
            a["fico_range_high"] = min(v + 4, FICO_MAX)       # 850 is a valid score: its range can't go past 850
        rows.append(a)
    rates = None if req.rate is None else [req.rate] * len(rows)
    res = decide_raw(state["engine"], state["schema"], rows, "full", req.application_date, rates)
    out = []
    for v, (_, r) in zip(req.values, res.iterrows()):
        out.append({"value": v, "decision": r["decision"], "decline_type": _plain(r.get("decline_type")) or None,
                    "pd": _plain(r.get("pd")), "rate": _plain(r.get("rate")), "e_npv": _plain(r.get("e_npv")),
                    "errors": r["errors"]})
    cfg = state["engine"].config
    return {"request_id": request.state.rid, "field": req.field, "rate": req.rate,
            "pd_ceiling": cfg.pd_max if req.rate is not None else cfg.pd_max_risk_based, "points": out}


@app.get("/v1/policy")
def policy():
    """The engine's policy settings: hard rules, price limits, hurdle return and PD ceilings."""
    c = state["engine"].config
    return {"term_months": 36, "min_fico": c.min_fico, "max_dti": c.max_dti, "max_dti_shared": c.max_dti_shared,
            "min_amount": c.min_amount, "max_amount": c.max_amount, "rate_floor": c.rate_floor,
            "rate_cap": c.rate_cap, "min_rate": c.min_rate, "max_rate": c.max_rate, "hurdle": c.hurdle,
            "pd_max_given_rate": c.pd_max, "pd_max_risk_based": c.pd_max_risk_based,
            "reject_pd_max": c.reject_pd_max, "sensitivity_fields": sorted(SENSITIVITY_FIELDS)}


@app.get("/v1/log/summary")
def log_summary():
    """Decisions logged by this instance, by day and outcome (DuckDB over the Parquet log)."""
    state["log"].flush()
    return state["log"].summary()
