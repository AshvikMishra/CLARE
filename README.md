# CLARE: Credit Lending Approval and Risk Engine

An end-to-end consumer credit decision system built on Lending Club data (2007–2015, 36-month loans). For each applicant it estimates the probability of default (PD), prices the loan, decides whether to approve and for how much, and explains every decline. Each stage is backtested against what actually happened to Lending Club's loans.

## Results

| | Result (2015 out-of-time test unless noted) |
|---|---|
| **PD model** | AUC 0.685 · KS 0.265 · Brier 0.120 · decile ECE 0.011 |
| **Reject inference** | Bias on hidden rejects cut from −10.6 pts to −1.0 pt |
| **Approval policy** | **$76.1M vs Lending Club's $67.3M realised NPV (+13%)**, with a lower default rate (13.9% vs 14.9%) |
| **Expansion (2013, expected)** | **+24,871 loans (+32%) and +$16.7M expected NPV** from Lending Club's rejected applicants, at Lending Club's default rate |

## How It Works

```
applicant ─► hard rules ─► PD ─────────────► price ──────────► size (optional) ─► decision + reasons
             FICO, DTI,    Stage 1 model     Lending Club's     highest E[NPV]     approve if E[NPV] > 0
             amount        + price-aware     rate, or a         amount ≤ request    within the risk limit;
                           or reject uplift  risk-based rate                       SHAP reason codes
```

| Stage | What it adds | Key result | Details |
|---|---|---|---|
| 1. PD model | Leakage-safe, calibrated, monotonic XGBoost PD; train 2007–13, validate 2014, test 2015 | AUC 0.685, ECE 0.011 | [stage-1](stage-1/README.md) |
| 2. Reject inference | PD for applicants Lending Club rejected, using an uplift chosen in a pseudo-reject experiment (k = 1.753) | Rejected applicants' mean PD 15.5% → 27.2% | [stage-2](stage-2/README.md) |
| 3. Expected loss and policy | Per-loan cash-flow NPV: LGD 0.897, prepayment, default timing, 3% cost of funds, 1% servicing fee. Approve if E[NPV] > 0 | +$8.8M vs Lending Club on 2015; robust to PD, LGD and funding stress tests | [stage-3](stage-3/README.md) |
| 4. Decision engine | `decide()`: PD chosen by the information available, risk-based pricing, optional sizing, reason codes, expansion to rejected applicants | Matches Stage 3 on 2015; +32% loans on 2013 rejected applicants | [stage-4](stage-4/README.md) |

Each stage's design decisions and deviations are recorded in [docs/](docs/).

## Quick Start

```python
from clare.engine import DecisionEngine

engine = DecisionEngine.load()        # loads Stage 1-4 artifacts
engine.decide(applicant, rate=12.39, installment=167.0)
# {'decision': 'approve', 'amount_offered': 5000.0, 'rate': 12.39, 'pd': 0.168,
#  'el': 428.4, 'e_npv': 132.3, 'reason_1': '', ...}
```

## Setup

1. `pip install -r requirements.txt` (Python 3.12; XGBoost uses CUDA when it's available).
2. Download the Kaggle dataset "Lending Club" by wordsforthewise and unzip both `.csv.gz` files.
3. Save the files:
   - `accepted_2007_to_2018Q4.csv` → `data/accepted_loans.csv`
   - `rejected_2007_to_2018Q4.csv` → `data/extra_datasets/rejected_loans.csv`
4. Run the notebooks in order. Each one writes its outputs to `artifacts/`.
   - `stage-1/test-stage-1.ipynb`
   - `stage-2/stage2-reject-inference.ipynb`
   - `stage-3/stage3-policy.ipynb`
   - `stage-4/stage4-decision-engine.ipynb`

## Repository Layout

```
clare/          package: data, features, calibration, metrics, artifacts, rejects, reject_inference,
                economics (EAD/EL/NPV), policy (approval rules), engine (decide), reasons (SHAP codes)
stage-1..4/     notebook and README per stage (plus a walkthrough for stages 1-3)
docs/           PRD per stage: decisions, deviations, acceptance criteria
artifacts/      models and scored data written by the notebooks (gitignored)
data/           raw Lending Club files (gitignored)
```

## Validation Principles

- **Time-based splits:** every parameter is set on 2007–2014. 2015 is used only for the final test.
- **Leakage-safe features:** every feature is audited and dropped if it is only known after origination. Lending Club's own grade and rate are excluded from the PD model.
- **Realised outcomes:** policies are judged on realised cash flows, not on expected values.
- **Stated limits:**
  - Rejected-applicant results are expected, not realised.
  - Loan sizing can only be bounded (−$2.9M to +$12.7M).
  - Risk-based pricing inherits Stage 1's grade-level miscalibration.

  Each stage README lists its own limits in full.

## Roadmap

- [x] Stage 1: PD model
- [x] Stage 2: Reject inference
- [x] Stage 3: Expected loss and approval policy
- [x] Stage 4: Decision engine, sizing and expansion
- [ ] Stage 5 (optional): fair-lending tests and a 2008–09-style macro stress
