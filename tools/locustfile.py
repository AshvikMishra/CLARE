"""Load test for the decision service [S6-15].

    uvicorn service.app:app --port 8000 --workers 1                      # terminal 1
    locust -f tools/locustfile.py --host http://127.0.0.1:8000 --headless -u 1 -r 1 -t 60s --tags single
                                     # terminal 2: latency with no queue (one borrower at a time)
    locust -f tools/locustfile.py --host http://127.0.0.1:8000 --headless -u 10 -r 10 -t 60s
                                     # throughput under load: singles and 1,000-row batches together

Two request types: a single decision (the latency a borrower waits for) and a 1,000-row batch.
One uvicorn worker uses one CPU core, so under load requests queue behind each other (and behind batches).
Applications are the 300 raw July-2015 Lending Club records in the Stage 4 artifacts.
"""
import random
from pathlib import Path

import pandas as pd
from locust import HttpUser, between, tag, task

ROOT = Path(__file__).resolve().parents[1]
_raw = pd.read_parquet(ROOT / "artifacts" / "stage4" / "raw_sample_2015.parquet").drop(columns=["id", "issue_d"])
APPS = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in _raw.to_dict("records")]
BATCH = (APPS * 4)[:1000]


class Applicant(HttpUser):
    wait_time = between(0.0, 0.1)

    @tag("single")
    @task(20)
    def single(self):
        self.client.post("/v1/decide", json={"application": random.choice(APPS), "application_date": "2015-07-01"},
                         name="decide (1 application)")

    @tag("batch")
    @task(1)
    def batch(self):
        self.client.post("/v1/decide/batch", json={"applications": BATCH, "application_date": "2015-07-01"},
                         name="decide/batch (1,000 applications)")
