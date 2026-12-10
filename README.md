# CLARE: Credit Lending Approval and Risk Engine

[![tests](https://github.com/AshvikMishra/CLARE/actions/workflows/tests.yml/badge.svg)](https://github.com/AshvikMishra/CLARE/actions/workflows/tests.yml)

An end-to-end consumer credit decision system built on Lending Club data (36-month loans). For each applicant it estimates the probability of default (PD), prices the loan, decides whether to approve and for how much, and explains every decline. It is served as an API with a demo page, and replayed month by month through 2016–18 against a competitor, a rising cost of funds and its own model drift. Each stage is backtested against what actually happened to Lending Club's loans.

**In short:** the PD model ranks risk at least as well as Lending Club's own interest rate does, without using Lending Club's grade or rate. Choosing loans with it on expected profit beat Lending Club's 2015 book by $8.4M, where simple grade or rate rules gained $0.3M at most. When the engine instead competed on price in 2016–18, the loans it won defaulted 75% above prediction (a winner's curse), and its own monitoring caught it.

## Results

| | Result (2015 out-of-time test unless noted) |
|---|---|
| **PD model** | AUC 0.684 (95% CI 0.681–0.686), against 0.678 for Lending Club's own interest rate used as a risk score · KS 0.265 · Brier 0.120 (0.127 when predicting the base rate for every loan) · decile ECE 0.011. No grade, rate or geography inputs |
| **Reject inference** | Bias on hidden rejects (2014 pseudo-rejects) cut from −10.3 pts to −0.9 pt |
| **Approval policy** | **$75.7M vs Lending Club's $67.3M realised NPV (+12.5%; 95% CI +$7.1M to +$9.7M)**, with a lower default rate (13.9% vs 14.9%). The best naive rule chosen the same way on 2014 (decline sub-grades F5, G4, G5, or cap the rate) adds $0.2–0.3M |
| **Expansion (2013, expected)** | **+26,824 loans (+34%) and +$17.7M expected NPV** from Lending Club's rejected applicants, at Lending Club's default rate |
| **Risk and compliance** | 2008-style stress: the book's expected NPV goes from +$122M to −$75M. CECL day-1 reserve 1.00× realised losses on 2014 (the calibration year) and 0.89× on 2015 (out of time). State removed from the model (costs 0.3% of NPV); lowest state approval ratio 0.94 |
| **Production replay (2016–18)** | **Winner's curse measured:** loans the engine won on price charged off 1.75× the model PD, against 1.11× for loans it lost. Choosing loans at Lending Club's price: **$199.7M vs Lending Club's $143.3M** (cash realised to March 2019 plus the projected value of balances still open); undercutting Lending Club: $2.6M. Model drift (A/E 0.97 → 1.33) caught by monitoring and fixed by a recalibrated challenger in Jul 2018 |
| **Service** | FastAPI with adverse action notices and counteroffers; API = library on 300 raw applications; load-tested: single decision p50 56 ms, p95 78 ms over HTTP on a laptop CPU (about 25 ms of that is the engine's in-process `decide()`) |

Confidence intervals resample loans, so they cover sampling noise, not a different economic year. The benchmarks are recomputed from the saved artifacts by `python tools/benchmarks.py` and checked by `tests/test_benchmarks.py`.

![Stage 1 calibration on 2015: close by risk decile, compressed by Lending Club grade](docs/figures/calibration_2015.png)

By its own risk deciles the model is within 2.1 points everywhere; it under-predicts deciles 2–6 by 1.4–2.1 points because 2015 defaulted more than 2014, the calibration year. By Lending Club grade, which the model never sees, it is compressed: grade A over-predicted, grades D–G under-predicted. Lending Club's grade carries information the model lacks, which is what the replay's winner's curse exposes:

![2016-18 replay: loans the engine won on price charged off far above prediction in every grade](docs/figures/winners_curse_2016_18.png)

## How It Works

```
applicant ─► hard rules ─► PD ─────────────► price ──────────► size (optional) ─► decision + reasons
             FICO, DTI,    Stage 1 model     Lending Club's     highest E[NPV]     approve if E[NPV] > 0
             amount        + price-aware     rate, or a         amount ≤ request    within the risk limit;
                           or reject uplift  risk-based rate                       SHAP reason codes
```

| Stage | What it adds | Key result | Details |
|---|---|---|---|
| 1. PD model | Leakage-safe, calibrated, monotonic XGBoost PD; train 2007–13, validate 2014, test 2015 | AUC 0.684, ECE 0.011 | [stage-1](stage-1/README.md) |
| 2. Reject inference | PD for applicants Lending Club rejected, using an uplift chosen in a pseudo-reject experiment (k = 1.732) | Rejected applicants' mean PD 16.0% → 27.8% | [stage-2](stage-2/README.md) |
| 3. Expected loss and policy | Per-loan cash-flow NPV: LGD 0.897, prepayment, default timing, 3% cost of funds, 1% servicing fee. Approve if E[NPV] > 0 | +$8.4M vs Lending Club on 2015; robust to PD, LGD and funding stress tests | [stage-3](stage-3/README.md) |
| 4. Decision engine | `decide(applicant, route)`: PD from the route the caller names (full application or rejected applicant), raw-input validation, risk-based pricing, optional sizing, reason codes, expansion to rejected applicants | Matches Stage 3 on 2015; +34% loans on 2013 rejected applicants | [stage-4](stage-4/README.md) |
| 5. Stress, CECL, fairness | Recession scenarios from 40 years of Fed loss data, lifetime-loss reserve with roll-forward, fair-lending checks on proxy groups; state removed from the models, direction-aware reason texts, optional downturn overlay | Mild-recession policy would have earned $76.2M (vs $75.7M) at a 12.4% default rate (hindsight, 2015); reserve 1.00× realised on 2014, 0.89× on 2015 | [stage-5](stage-5/README.md) |
| 6. Service and replay | FastAPI service and demo page; 988,585 decisions replayed month by month through 2016–18 with competition, funding cost, monitoring, a playbook and champion/challenger governance; model card | Winner's curse 1.75× vs 1.11×; Stage 3 policy +$56M over Lending Club; challenger promoted Jul 2018 | [stage-6](stage-6/README.md) |

Each stage's design decisions and deviations are recorded in [docs/](docs/). The governance summary is the [model card](docs/model-card.md). Likely reviewer questions, with answers and the key figures, are in [docs/defending-CLARE.md](docs/defending-CLARE.md).

## Quick Start

```python
from clare.artifacts import load_json
from clare.config import STAGE4_DIR
from clare.engine import DecisionEngine
from clare.schema import load_schema, prepare_applications

engine = DecisionEngine.load(device="cpu")   # Stage 1-4 artifacts; fails if they come from different Stage 1 models
schema = load_schema(STAGE4_DIR / "schema.json")

X = prepare_applications([raw_application], schema)   # validates raw fields, engineers the model inputs
engine.decide(X, route="full")                         # risk-based price
engine.decide(X, route="full", rate=12.39, installment=167.0)   # at a given rate
# {'decision': 'approve', 'amount_offered': 5000.0, 'rate': 12.39, 'pd': 0.179,
#  'el': 455.4, 'e_npv': 105.0, 'reason_1': '', ...}
```

- `route` is required: `"full"` for a full application, `"shared"` for the 4-field rejected-applicant model (`fico`, `dti`, `loan_amnt`, `purpose_group`). A missing field raises `ApplicationError` instead of switching models.
- `prepare_applications` rejects missing fields, non-numeric or out-of-range values, unknown categories and any term other than 36 months, listing every problem at once.
- A given rate must be an annual percentage (12.39, not 0.1239), and `decide()` takes one applicant; use `decide_batch()` for many.

## Run the Service

```bash
pip install -r requirements-serve.txt        # FastAPI, XGBoost (CPU), pandas, SHAP: no dataset needed
uvicorn service.app:app --port 8000          # demo page http://127.0.0.1:8000, API docs /docs
```

```bash
curl -X POST http://127.0.0.1:8000/v1/decide -H "Content-Type: application/json" \
     -d '{"application": {...raw fields...}, "application_date": "2015-07-01", "counteroffer": true}'
```

The service runs on the 2.6 MB serving bundle in `service/model/`. `GET /v1/examples` returns sample applicants, `GET /v1/schema` the fields and their ranges. Declines come with an illustrative adverse action notice and, if asked, a counteroffer. `render.yaml` deploys it as a free Render web service (no Docker): connect the repository in Render. The free tier sleeps when idle, so the first request can take about a minute.

## Setup

**Fastest route (no dataset needed):** `pip install -r requirements.lock`, then `python tools/fetch_artifacts.py` downloads the trained models and outputs of all six stages (212 MB, checksum-verified) from the [`artifacts-v2` release](https://github.com/AshvikMishra/CLARE/releases/tag/artifacts-v2). The Quick Start and all 95 tests then work straight away.

**Full rebuild from the raw data:**

1. `pip install -r requirements.lock` to reproduce the published numbers exactly (Python 3.12.7), or `pip install -r requirements.txt` for minimum versions. XGBoost uses CUDA when it's available.
2. Download the Kaggle dataset "Lending Club" by wordsforthewise and unzip both `.csv.gz` files.
3. Save the files:
   - `accepted_2007_to_2018Q4.csv` → `data/accepted_loans.csv`
   - `rejected_2007_to_2018Q4.csv` → `data/extra_datasets/rejected_loans.csv`
4. Run the notebooks in order. Each one writes its outputs to `artifacts/`.
   - `stage-1/stage1-pd-model.ipynb`
   - `stage-2/stage2-reject-inference.ipynb`
   - `stage-3/stage3-policy.ipynb`
   - `stage-4/stage4-decision-engine.ipynb`
   - `stage-5/stage5-risk.ipynb` (downloads public FRED series once)
   - `stage-6/stage6-replay.ipynb` (about 25 minutes; downloads the 3-year Treasury series once)
5. `python -m pytest tests -q` (95 tests, about 30 seconds) checks the saved artifacts: every stage's acceptance criteria (Stage 1's from its saved metrics), provenance across all stages, engine = Stage 3, single = batch, API = library, no look-ahead in the replay, monotonicity, closed-form economics and metrics, input validation, the README benchmarks and the fixes in [docs/fixes-PRD.md](docs/fixes-PRD.md). On a fresh clone, before the notebooks have run, only the 23 closed-form tests (economics, metrics and replay building blocks) run and the rest are skipped.

Re-running a stage means re-running every later stage: each stage records the versions of the Stage 1 model and the earlier outputs it was built from, and the engine won't load a mix. The Stage 4–6 notebooks are generated by `tools/build_nb4.py`, `tools/build_nb5.py` and `tools/build_nb6.py`; `tools/run_nb.py` executes a notebook in place. After re-running Stages 1–4 or 6, `python tools/export_serving.py` refreshes the serving bundle, and `python tools/benchmarks.py --figures` refreshes the benchmarks and the figures in `docs/figures/`.

## Repository Layout

```
clare/          package: data, features, calibration, metrics, artifacts, rejects, reject_inference,
                economics (EAD/EL/NPV), policy (approval rules), engine (decide), reasons (SHAP codes),
                macro (FRED data), stress, cecl, fairness, schema (raw input validation),
                serving (the one decision path), market, performance, monitoring, challenger, replay
service/        FastAPI app, demo page (static/), decision log, serving bundle (model/, 2.6 MB)
stage-1..6/     notebook, README and walkthrough per stage
docs/           PRD per stage: decisions, deviations, acceptance criteria; fixes-PRD; model card; reviewer Q&A;
                figures/ (README charts, drawn by tools/benchmarks.py)
tests/          pytest suite on the saved artifacts
tools/          notebook builders (Stages 4-6), notebook runner, fetch_artifacts.py, export_serving.py,
                benchmarks.py (README benchmarks and figures), locustfile.py (load test)
.github/        CI: closed-form tests on every push, full suite against the released models
render.yaml     Render deployment of the service
artifacts/      models and scored data written by the notebooks (gitignored)
data/           raw Lending Club files (gitignored)
```

## Validation Principles

- **Time-based splits:** every parameter is set on 2007–2014. 2015 is used only for the final test.
- **Leakage-safe features:** every feature is audited and dropped if it is only known after origination. Lending Club's own grade and rate are excluded from the PD model, and so is state (a redlining proxy).
- **Realised outcomes:** policies are judged on realised cash flows, not on expected values.
- **Stated limits:**
  - Rejected-applicant results are expected, not realised.
  - Loan sizing can only be bounded (−$2.3M to +$12.8M).
  - Risk-based pricing inherits Stage 1's grade-level miscalibration.

  Each stage README lists its own limits in full.

## Model Risk Register

Ordered by how much of the result depends on each assumption.

| # | Risk | Why it matters | Mitigation in the engine | What would validate it |
|---|---|---|---|---|
| 1 | **Reject uplift k = 1.732** | Measured on pseudo-rejects (the riskiest 30% by Stage 1). Lending Club also rejected for verification, fraud and policy reasons the data doesn't show, so the real gap may be larger. The whole expansion result (+$17.7M) depends on k and can't be checked without reject outcomes | Rejected applicants are approved only if E[NPV] > 0 at k × 1.2 as well, and a PD ceiling keeps the combined book at Lending Club's default rate | Outcomes from a small, capped test-and-learn sample of approved rejects |
| 2 | **No economic inputs** | The PD reflects 2007–14 conditions. A 2008-style recession takes the 2015 book's E[NPV] from +$122M to −$75M | Stage 5 scenarios; an optional × 1.2 downturn overlay (off by default) | Monitoring realised vs predicted default rates by vintage |
| 3 | **Adverse selection on risk-based prices** | **Measured in Stage 6:** loans won on price against Lending Club charged off 1.75× the model PD (1.11× for loans lost), in every grade; competing on price earned $2.6M against $199.7M for choosing loans at Lending Club's price (2016–18) | PD ceiling; own-book monitoring with an adverse-selection overlay and ceiling playbook (Stage 6) | Price against the market rate rather than from cost |
| 4 | **Loan sizing is causal only in part** | A smaller loan's lower PD comes from the model; how much is causal is unknown | Sizing is off in the headline; its effect is reported as a range | A randomised amount test |
| 5 | **Profit model omissions** | Origination fees, capital and operating costs are not modelled | Decisions compared with Lending Club's book under the same assumptions | Full product P&L |

### Other Limitations

- **Modest discrimination, slight under-prediction.** AUC 0.684 is typical for Lending Club data but weak in absolute terms. The 2015 mean PD is 13.8% against 14.9% actual: calibration is fitted on 2014, and defaults rose in 2015. It isn't corrected on 2015 because that would use the test year.
- **Reserve shortfall follows from it.** The day-1 CECL reserve on the 2015 book is $181.5M; realised losses needed $224.5M of provisions, so $43M lands as extra provisions in 2016–17. Across all 2015 Lending Club loans the reserve covers 0.89× of realised losses (Stage 5).
- **Narrow data.** One lender, 36-month loans, originations 2007–2015. The training period has no full recession, so the stress scenarios use assumed loss multipliers from Fed data, not loans observed in a downturn.
- **Fairness is checked on proxies only.** The data has no protected attributes, so fair-lending checks use region, state and other proxy groups. In the 2013 expansion pool, 25 of 39 states have approval ratios below 0.8; after controlling for credit mix they are 0.95–1.08. A real deployment would need a proper disparate-impact review.
- **Input tolerance.** A supplied installment may be up to 15% above the amortising payment, because some real Lending Club loans are (rates modified after issue). Tighter checks would reject genuine loans.
- **A demo service, not a production system.** The API, decision log and monitoring are real code, but run on one process with no authentication, and the monitoring has only run in the replay. Recalibration is the only model change it supports; there is no retraining job.

## Roadmap

- [x] Stage 1: PD model
- [x] Stage 2: Reject inference
- [x] Stage 3: Expected loss and approval policy
- [x] Stage 4: Decision engine, sizing and expansion
- [x] Stage 5: Recession stress, CECL and fair-lending checks
- [x] Stage 6: Decision service and production replay 2016–18 (competition, funding, monitoring, governance)
- [ ] Next: price against the market rate; point-in-time economic inputs; re-derive policy cut-offs when the model changes

## Licence

Code under the [MIT licence](LICENSE). The data is the public Lending Club loan data from Kaggle and is not redistributed here; the released artifacts contain models and scores derived from it.
