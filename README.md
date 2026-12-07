# CLARE: Credit Lending Approval and Risk Engine

[![tests](https://github.com/AshvikMishra/CLARE/actions/workflows/tests.yml/badge.svg)](https://github.com/AshvikMishra/CLARE/actions/workflows/tests.yml)

An end-to-end consumer credit decision system built on Lending Club data (2007–2015, 36-month loans). For each applicant it estimates the probability of default (PD), prices the loan, decides whether to approve and for how much, and explains every decline. Each stage is backtested against what actually happened to Lending Club's loans.

## Results

| | Result (2015 out-of-time test unless noted) |
|---|---|
| **PD model** | AUC 0.684 · KS 0.265 · Brier 0.120 · decile ECE 0.011 (no geography inputs) |
| **Reject inference** | Bias on hidden rejects (2014 pseudo-rejects) cut from −10.3 pts to −0.9 pt |
| **Approval policy** | **$75.7M vs Lending Club's $67.3M realised NPV (+12.5%)**, with a lower default rate (13.9% vs 14.9%) |
| **Expansion (2013, expected)** | **+26,824 loans (+34%) and +$17.7M expected NPV** from Lending Club's rejected applicants, at Lending Club's default rate |
| **Risk and compliance** | 2008-style stress: the book's expected NPV goes from +$122M to −$75M. CECL day-1 reserve 1.00× realised losses on 2014 (the calibration year) and 0.89× on 2015 (out of time). State removed from the model (costs 0.3% of NPV); lowest state approval ratio 0.94 |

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

Each stage's design decisions and deviations are recorded in [docs/](docs/). Likely reviewer questions, with answers and the key figures, are in [docs/defending-CLARE.md](docs/defending-CLARE.md).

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

## Setup

**Fastest route (no dataset needed):** `pip install -r requirements.lock`, then `python tools/fetch_artifacts.py` downloads the trained models and outputs of all five stages (123 MB, checksum-verified) from the [`artifacts-v1` release](https://github.com/AshvikMishra/CLARE/releases/tag/artifacts-v1). The Quick Start and all 56 tests then work straight away.

**Full rebuild from the raw data:**

1. `pip install -r requirements.lock` to reproduce the published numbers exactly (Python 3.12.7), or `pip install -r requirements.txt` for minimum versions. XGBoost uses CUDA when it's available.
2. Download the Kaggle dataset "Lending Club" by wordsforthewise and unzip both `.csv.gz` files.
3. Save the files:
   - `accepted_2007_to_2018Q4.csv` → `data/accepted_loans.csv`
   - `rejected_2007_to_2018Q4.csv` → `data/extra_datasets/rejected_loans.csv`
4. Run the notebooks in order. Each one writes its outputs to `artifacts/`.
   - `stage-1/test-stage-1.ipynb`
   - `stage-2/stage2-reject-inference.ipynb`
   - `stage-3/stage3-policy.ipynb`
   - `stage-4/stage4-decision-engine.ipynb`
   - `stage-5/stage5-risk.ipynb` (downloads public FRED series once)
5. `python -m pytest tests -q` (56 tests, about 7 seconds) checks the saved artifacts: every stage's acceptance criteria (Stage 1's from its saved metrics), provenance across all stages, engine = Stage 3, single = batch, monotonicity, closed-form economics, input validation and the fixes in [docs/fixes-PRD.md](docs/fixes-PRD.md). On a fresh clone, before the notebooks have run, only the 5 closed-form economics tests run and the rest are skipped.

Re-running a stage means re-running every later stage: each stage records the versions of the Stage 1 model and the earlier outputs it was built from, and the engine won't load a mix. The Stage 4 and 5 notebooks are generated by `tools/build_nb4.py` and `tools/build_nb5.py`; `tools/run_nb.py` executes a notebook in place.

## Repository Layout

```
clare/          package: data, features, calibration, metrics, artifacts, rejects, reject_inference,
                economics (EAD/EL/NPV), policy (approval rules), engine (decide), reasons (SHAP codes),
                macro (FRED data), stress, cecl, fairness, schema (raw input validation)
stage-1..5/     notebook, README and walkthrough per stage
docs/           PRD per stage: decisions, deviations, acceptance criteria; fixes-PRD for the review fixes
tests/          pytest suite on the saved artifacts
tools/          notebook builders for Stages 4-5, a notebook runner, and fetch_artifacts.py
.github/        CI: economics tests on every push, full suite against the released models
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
| 3 | **Adverse selection on risk-based prices** | Stage 1 under-prices loans Lending Club grades F–G and over-prices grade A. Against a better-informed lender the engine wins the borrowers it under-prices | A risk-based PD ceiling set on 2014 so the engine-priced book is no riskier than the Stage 3 book | Realised default rate of engine-priced loans by grade |
| 4 | **Loan sizing is causal only in part** | A smaller loan's lower PD comes from the model; how much is causal is unknown | Sizing is off in the headline; its effect is reported as a range | A randomised amount test |
| 5 | **Profit model omissions** | Origination fees, capital and operating costs are not modelled | Decisions compared with Lending Club's book under the same assumptions | Full product P&L |

### Other Limitations

- **Modest discrimination, slight under-prediction.** AUC 0.684 is typical for Lending Club data but weak in absolute terms. The 2015 mean PD is 13.8% against 14.9% actual: calibration is fitted on 2014, and defaults rose in 2015. It isn't corrected on 2015 because that would use the test year.
- **Reserve shortfall follows from it.** The day-1 CECL reserve on the 2015 book is $181.5M; realised losses needed $224.5M of provisions, so $43M lands as extra provisions in 2016–17. Across all 2015 Lending Club loans the reserve covers 0.89× of realised losses (Stage 5).
- **Narrow data.** One lender, 36-month loans, originations 2007–2015. The training period has no full recession, so the stress scenarios use assumed loss multipliers from Fed data, not loans observed in a downturn.
- **Fairness is checked on proxies only.** The data has no protected attributes, so fair-lending checks use region, state and other proxy groups. In the 2013 expansion pool, 25 of 39 states have approval ratios below 0.8; after controlling for credit mix they are 0.95–1.08. A real deployment would need a proper disparate-impact review.
- **Input tolerance.** A supplied installment may be up to 15% above the amortising payment, because some real Lending Club loans are (rates modified after issue). Tighter checks would reject genuine loans.
- **Research code, not a service.** The engine is a Python library loaded in-process. There is no API, live monitoring or retraining job yet (see Roadmap).

## Roadmap

- [x] Stage 1: PD model
- [x] Stage 2: Reject inference
- [x] Stage 3: Expected loss and approval policy
- [x] Stage 4: Decision engine, sizing and expansion
- [x] Stage 5: Recession stress, CECL and fair-lending checks
- [ ] Next: serving project (scoring API, drift job, dashboard, structured logs, p95 latency)

## Licence

Code under the [MIT licence](LICENSE). The data is the public Lending Club loan data from Kaggle and is not redistributed here; the released artifacts contain models and scores derived from it.
