# CLARE: Credit Decision System Roadmap

## Status (At a Glance)

- Stage 1 complete: leakage-safe, calibrated, monotonic Probability of Default (PD) model for 36-month loans.
  - 2015 out-of-time test: **AUC 0.685 · KS 0.265 · Brier 0.120 · decile ECE 0.011**. Details in [stage-1/README.md](stage-1/README.md).
  - Change log and decisions: [docs/stage1-changes-PRD.md](docs/stage1-changes-PRD.md).
- Stage 2 complete: reject inference. An accepts-only model under-predicts hidden rejects by 10.6 pts; a data-estimated uplift (k = 1.75) applied to known rejects cuts that to 1.0 pt. Rejected applicants' mean PD rises from 15.5% to 27.2%.
  - Details in [stage-2/README.md](stage-2/README.md).
  - Design and decisions: [docs/stage2-reject-inference-PRD.md](docs/stage2-reject-inference-PRD.md).
- Stage 3 complete: expected loss and approval policy for a balance-sheet lender (3% cost of funds, 1% servicing fee).
  - Rule: approve when expected NPV > 0, valuing each loan with a price-aware PD.
  - 2015 backtest on realised cash flows: **$76.1M vs Lending Club's $67.3M (+13%)**, at a default rate of **13.9% vs 14.9%**.
  - Details in [stage-3/README.md](stage-3/README.md).
  - Design and decisions: [docs/stage3-policy-PRD.md](docs/stage3-policy-PRD.md).

## Repository Layout

```
clare/            shared package: data, features, calibration, metrics, artifacts,
                  rejects (reject loading + shared features), reject_inference (Stage 2 methods),
                  economics (cash flows, EAD/EL/NPV), policy (approval rules, portfolio metrics)
stage-1/          Stage 1 PD model notebook, README and explainer
stage-2/          Stage 2 reject inference notebook, README and explainer
stage-3/          Stage 3 expected loss and approval policy notebook and README
docs/             change PRDs
artifacts/        models + scored data written by stage notebooks (gitignored); later stages in artifacts/stage2/, artifacts/stage3/
data/             raw data (gitignored, see below)
```

## Setup

1. `pip install -r requirements.txt` (Python 3.12).
2. Download the Lending Club dataset from Kaggle ("Lending Club" by wordsforthewise, which includes `accepted_2007_to_2018Q4.csv.gz` and `rejected_2007_to_2018Q4.csv.gz`; unzip both).
3. Save the accepted file as `data/accepted_loans.csv` and the rejected file as `data/extra_datasets/rejected_loans.csv`.
4. Run `stage-1/test-stage-1.ipynb`. It writes the model and scored loans to `artifacts/` for later stages.
5. Run `stage-2/stage2-reject-inference.ipynb`. It writes reject-inferred PDs to `artifacts/stage2/`.
6. Run `stage-3/stage3-policy.ipynb`. It writes the policy, per-loan decisions and backtest metrics to `artifacts/stage3/`. It needs only Stage 1's outputs.

## Stage 1 Deliverable

- Calibrated PD model with a 3-way out-of-time split (train 2007–13, validation 2014, test 2015).
- Core metrics: AUC, KS, Brier, ECE, decile lift, IV, and monthly PSI/CSI.
- Saved artifacts (`artifacts/pd_model.joblib`, `artifacts/scored_loans.parquet`) that the later stages use as their risk input.

## Stage 2 Deliverable

- Pseudo-reject experiment comparing accepts-only, fuzzy augmentation, parceling and direct uplift; uplift selected.
- Reject PD for in-policy rejected applicants: min(1.753 × accepts-only PD, 0.95). Stage 1's PD remains the scorer for approved applicants.
- Saved artifacts (`artifacts/stage2/ri_model.joblib`, `artifacts/stage2/scored_rejects.parquet`, with an `expansion_pool` flag for Jan–Oct 2013 rejects) for Stages 3–5.

## Stage 3 Deliverable

- Per-loan cash-flow economics:
  - EL = PD × LGD × EAD.
  - Expected NPV covering prepayment, default timing by risk band, recovery lag, cost of funds and servicing.
  - Checked against realised 2014 cash flows (ratio 1.01).
- Policies compared on 2015 realised NPV: price-aware NPV > 0 (primary), price-blind NPV > 0, a PD cutoff, and Lending Club's book.
- Stress tests on PD, LGD and cost of funds.

## What Comes Next (Concise Plan)

1. ~~Reject inference~~ (done, Stage 2)
2. ~~Approval policy and profit-risk trade-off~~ (done, Stage 3)
3. Loan allocation engine
- Replace "predict loan amount" with policy optimization.
- For each applicant, choose the highest loan size satisfying risk constraints.

4. Unified decision engine
- Pipeline: Applicant features -> PD -> Risk -> Approve/Reject -> Loan amount.

5. Portfolio evaluation
- Report portfolio-level default rate, approval rate, and expected profit.

## Planned Notebook Flow

1. Notebook 1: Clean PD model, 36-month loans (done).
2. Notebook 2: Reject inference (done).
3. Notebook 3: Expected loss and approval policy (done).
4. Notebook 4: Allocation engine and portfolio simulation.
