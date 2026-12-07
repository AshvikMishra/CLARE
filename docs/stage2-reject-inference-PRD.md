# Stage 2 — Reject Inference PRD

**Goal:** Measure and correct the bias of a model trained only on approved loans, and give rejected applicants a defensible PD so Stages 3–5 can estimate what approving some of them would earn.

**Status:** Implemented 2026-12-05. All 5 acceptance criteria pass; results in `stage-2/README.md`. Follow-up S2-01 (direct uplift) is implemented and selected.

## Decisions

- **Role:** Stage 1 PD stays the model for applicants with full bureau data. Stage 2 delivers a **reject-inferred PD for rejected applicants**, plus a measurement of how biased an accepts-only model is.
- **Reject pool:** in-policy, FICO-era rejects only (details below), about 362k applications.
- **Expansion pool for Stages 3–5:** in-policy rejects from Jan–Oct 2013, about 153k. They are labelled as out-of-period estimates, because 2014–2015 rejects have no comparable FICO score.
- **Methods:** accepts-only baseline, fuzzy augmentation and parceling with uplift (rationale below).
- **Validation:** pseudo-reject experiment.

## Data

**Rejects** (`data/extra_datasets/rejected_loans.csv`, 27.6M rows). A row is kept if all of these hold:
- Application date Jan 2007–Oct 2013. After that, `Risk_Score` is VantageScore 2.0 (range up to 990) and can't be compared with FICO.
- `Policy Code == 0` (code 2 marks products that weren't publicly available).
- **In-policy:** 660 ≤ `Risk_Score` ≤ 850, 0 ≤ DTI < 35, and amount between $1k and $35k. These are Lending Club's hard rules, as seen in accepted loans: FICO ≥ 660 from 2008, DTI < 35, amount ≤ $35k.
- The 74% of FICO-era rejects that fail these rules are excluded. Any policy would decline them; Stage 3 treats them as hard declines.

**Accepted loans:** Stage 1's 36-month population and the same splits: train 2007–2013, validation 2014, test 2015.

**Shared features** (fields both files have and record the same way):

| Feature | Accepted source | Reject source |
|---|---|---|
| `fico` | midpoint of `fico_range_low` / `fico_range_high` | `Risk_Score` |
| `dti` | `dti` | `Debt-To-Income Ratio` (strip `%`) |
| `loan_amnt` | `loan_amnt` | `Amount Requested` |
| `addr_state` | `addr_state` | `State` (recorded, but not a model input since S1-19) |
| `purpose_group` | `purpose` (Lending Club purpose code) | `Loan Title`: used as-is if it is already a purpose code (70% of in-policy rejects); otherwise free text is keyword-mapped to the same 14 codes, and anything unmatched becomes `other` |

- **Employment length is excluded.**
  - 65% of in-policy rejects from 2011 onwards say "< 1 year", against 8% of accepted loans. This looks like a form default or missing-value code in the rejects file.
  - The field is barely predictive among accepted loans (12.8% vs 12.4% default rate).
  - A field recorded differently for the two populations would make the model treat the recording difference as risk.
- Also excluded: zip code (fair-lending concern, consistent with S1-13) and dates (application date ≠ issue date; avoids vintage effects).

## Models

All models use XGBoost with Stage 1's settings and monotonic constraints: PD falls as `fico` rises, and rises with `dti` and `loan_amnt`.

1. **KGB model ("known good/bad"):** shared features, accepted loans only. This is the accepts-only baseline.
2. **Reject-inferred (RI) model:** shared features, trained on accepted loans plus inferred rejects.
   - **No post-hoc calibration on accepted loans.** Calibrating on accepts-only data would pull the correction back out. Its calibration on accepted loans is reported as a check only.
   - **Population weights:** rejects are weighted so that rejects vs accepted in training match the real in-policy applicant mix. The accepted pool is reduced by the 36-month, matured and resolved filters, which would otherwise overstate rejects.

## Methods (and why)

| Method | What it does | Why it's included |
|---|---|---|
| **Accepts-only (KGB)** | No correction | The control. Every method is measured against it. |
| **Fuzzy augmentation** | Each reject enters training twice: as bad with weight PD_KGB, as good with weight 1 − PD_KGB | The industry-standard benchmark reviewers expect. It assumes rejects behave like accepted look-alikes, so it mostly confirms the KGB model; showing that is itself a finding. |
| **Parceling with uplift** (primary) | As fuzzy, but the bad weight is **k × PD_KGB** (capped at 0.95) | Lending Club rejected applicants using far more data than the shared fields, so rejects are likely riskier than accepted look-alikes. k measures that gap, **estimated from data** (experiment below), not assumed. |

**Not included:**
- **Inverse-probability reweighting:** it assumes rejection depends only on the shared fields. That's false here, because Lending Club used the full bureau file. Weights also become unstable where the acceptance rate is low.
- **Hard cutoff:** known to be biased; it adds nothing over fuzzy augmentation.

## Pseudo-Reject Experiment (validation)

Uses accepted loans, whose outcomes are known, to test which method recovers hidden outcomes.

1. **Simulate Lending Club's richer view:** score training-window accepted loans with a Stage 1-spec model (67 features since S1-19; 68 when first run), using out-of-fold predictions (5 folds) to avoid in-sample optimism.
2. **Pseudo-reject:** the riskiest **30%** by that PD are treated as rejects, with outcomes hidden. Sensitivity runs use 20% and 40%.
3. **Estimate k** on the training window: k = actual default rate of pseudo-rejects ÷ mean PD_KGB of pseudo-rejects, where the KGB model is trained on pseudo-accepts only. Also reported by FICO band.
4. **Evaluate out-of-time on 2014:** pseudo-reject the riskiest 30% of 2014 accepted loans using the final Stage 1 model (out-of-sample for 2014). Score every method on:
   - **Bias on 2014 pseudo-rejects:** mean PD vs actual default rate (primary).
   - **Whole 2014 population** (accepted + pseudo-rejects): AUC and decile ECE.
5. **Winner:** the smallest absolute bias on pseudo-rejects, provided its AUC is no more than 0.005 below accepts-only.

The 2015 test set is not used in the experiment.

## Final Run

- Train the winning method on real in-policy rejects (2007–Oct 2013) with the estimated k.
- Run k sensitivity at ×0.8, ×1.0 and ×1.2.
- Report on 2015 accepted loans: AUC and decile ECE for KGB vs RI. This checks that the correction doesn't damage ranking on loans with known outcomes.
- **PD shift report:** mean PD_KGB vs PD_RI for rejects, by FICO band and by DTI band.

## Outputs

- **Code:**
  - `clare/rejects.py`: load, filter and build shared features for both files.
  - `clare/reject_inference.py`: methods, k estimation and the pseudo-reject experiment.
- **Notebook:** `stage-2/stage2-reject-inference.ipynb`, plus `stage-2/README.md`.
- **Artifacts in `artifacts/stage2/`:**
  - `kgb_model.joblib` and `ri_model.joblib`
  - `scored_rejects.parquet`: in-policy rejects with shared features, PD_KGB, PD_RI, application date and an `expansion_pool` flag (Jan–Oct 2013)
  - `experiment.json`: k, bias, AUC and ECE per method and per reject rate
  - `metrics.json`

## Acceptance Criteria

- [x] On 2014 pseudo-rejects, the winning method has lower absolute bias than accepts-only.
- [x] On 2015 accepted loans, the RI model's AUC is within 0.01 of the KGB model's.
- [x] For rejects, mean PD_RI ≥ mean PD_KGB, and PD_RI falls as FICO rises and rises with DTI.
- [x] The artifacts load in a fresh session and reproduce the saved PDs.

## Assumptions and Risks

- **k transfer:** real Lending Club rejects differ from pseudo-rejects (who were in fact approved), so the real gap may be larger. Mitigation: k sensitivity runs and a by-band k diagnostic.
- **Unknown term:** rejected applications have no term field; they are treated as 36-month requests.
- **Score mismatch:** accepted FICO is a range midpoint, while the reject score is a single value. Mean difference around 2 points; accepted as is.
- **Repeat applicants:** the same person may appear several times. The data has no ID to deduplicate, so this is noted as a limitation.
- **Title mapping noise:** 30% of reject titles are free text. Unmatched titles become `other`; the share that maps to a specific code is reported.
- **Weak shared model:** the KGB model will rank worse than Stage 1 (AUC expected well below 0.685). This is why Stage 1 stays the scorer for accepted applicants.

## Follow-up (done)

**S2-01 — Direct uplift for rejects: PD_reject = min(k × PD_KGB, 0.95)**
- **Problem:** parceling still under-predicted 2014 pseudo-rejects by 4.9 pts. The shared features can't tell rejects from accepted look-alikes, so the correction was spread across both groups.
- **Done:** added `uplift` as a 4th method in the pseudo-reject experiment, judged by the same winner rule.
- **Result:**
  - Bias on 2014 pseudo-rejects: −1.0 / −1.0 / −0.9 pts at 20 / 30 / 40% reject rates (parceling: −6.4 / −4.9 / −3.8). **Uplift selected.**
  - Accepted applicants are unchanged (2015 AUC 0.630).
  - Rejects' mean PD is 27.2%; k × 0.8 and × 1.2 give 21.8% and 32.6%.
