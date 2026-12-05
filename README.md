# CLARE: Credit Decision System Roadmap

## Status (At a Glance)

- Stage 1 complete: leakage-safe, calibrated, monotonic Probability of Default (PD) model for 36-month loans.
- 2015 out-of-time test: **AUC 0.685 · KS 0.265 · Brier 0.120 · decile ECE 0.011**. Details in [stage-1-archive/README.md](stage-1-archive/README.md).
- Change log and decisions: [docs/stage1-changes-PRD.md](docs/stage1-changes-PRD.md).

## Repository Layout

```
clare/            shared package: data, features, calibration, metrics, artifacts
stage-1-archive/  Stage 1 PD model notebook + README
docs/             change PRDs
artifacts/        model + scored loans written by stage notebooks (gitignored)
data/             raw data (gitignored, see below)
```

## Setup

1. `pip install -r requirements.txt` (Python 3.12).
2. Download the Lending Club dataset from Kaggle ("Lending Club" by wordsforthewise, which includes `accepted_2007_to_2018Q4.csv.gz` and `rejected_2007_to_2018Q4.csv.gz`; unzip both).
3. Save the accepted file as `data/accepted_loans.csv` and the rejected file as `data/extra_datasets/rejected_loans.csv`.
4. Run `stage-1-archive/test-stage-1.ipynb`. It writes the model and scored loans to `artifacts/` for later stages.

## Stage 1 Deliverable

- Calibrated PD model with a 3-way out-of-time split (train 2007–13, validation 2014, test 2015).
- Core metrics: AUC, KS, Brier, ECE, decile lift, IV, and monthly PSI/CSI.
- Saved artifacts (`artifacts/pd_model.joblib`, `artifacts/scored_loans.parquet`) that the later stages use as their risk input.

## What Comes Next (Concise Plan)

1. Reject inference
- Debias PD by incorporating rejected applicants.
- Compare baseline vs corrected model on AUC, calibration, and PD shift.

2. Approval policy from PD
- Convert PD into approve/reject decisions using expected loss:
	$$EL = PD \times LGD \times EAD$$
- Approve when risk is below policy threshold.

3. Profit-risk optimization
- Evaluate PD cutoffs by approval rate, default rate, and expected profit:
	$$Profit = Interest - (PD \times LGD \times EAD)$$

4. Loan allocation engine
- Replace "predict loan amount" with policy optimization.
- For each applicant, choose the highest loan size satisfying risk constraints.

5. Unified decision engine
- Pipeline: Applicant features -> PD -> Risk -> Approve/Reject -> Loan amount.

6. Portfolio evaluation
- Report portfolio-level default rate, approval rate, and expected profit.

## Planned Notebook Flow

1. Notebook 1: Clean PD model, 36-month loans (done).
2. Notebook 2: Reject inference.
3. Notebook 3: Decision policy and threshold tuning.
4. Notebook 4: Allocation engine and portfolio simulation.

