# Stage 1 Changes — PRD

**Goal:** Make the Stage 1 PD model correct and reusable enough for the decision engine. Nothing beyond that.

**Status:** S1-01 to S1-18 implemented on 2026-12-05. S1-19 (state removed) implemented on 2026-12-07 after the Stage 5 fair-lending review. Stage 1 is closed.

## Outcome (2015 test set)

| Metric | Before | After |
|---|---|---|
| ROC AUC | 0.6745 | **0.6838** |
| KS | 0.2505 | **0.2647** |
| Brier | 0.1209 | **0.1200** |
| ECE (6 equal-width bins) | 0.0155 | **0.0117** |
| Decile ECE | not measured | **0.0111** |
| Mean PD vs actual | 13.3% vs 14.9% | **13.8% vs 14.9%** |
| Score IV | 0.405 | **0.456** |
| Monthly score PSI | 0.12–0.18 | **0.01–0.03** |

Not directly comparable: "before" included 60-month loans in training and leaked `payment_plan_start_date`. "After" is the current model, without state (S1-19); with state it was AUC 0.6845, decile ECE 0.0105, mean PD 13.9%.

## Essential (done)

**S1-01 — 36-month scope**
- Filter to `term == 36` before the maturity filter; `term` is dropped as a feature (constant).
- Result: 618,584 loans; the validation and test sets now cover the only term the model scores.

**S1-02 — Drop `issue_year`; keep `issue_month`**
- Removing the calendar year cut monthly score PSI from 0.12–0.18 to 0.01–0.03.

**S1-03 — Monotonic constraints**
- PD rises with `loan_amnt` and `effective_dti_capped`; PD falls with `fico_range_low` and `fico_range_high`. `revol_util` is unconstrained.
- Validation AUC cost: 0.0004, within the 0.005 tolerance.
- Loan-amount sweep (1,000 applicants × 15 amounts): 0 PD decreases, vs 1,162 without constraints.

**S1-04 — Artifacts**
- `artifacts/` (gitignored): `pd_model.joblib`, `feature_list.json`, `split.json`, `metrics.json`, `scored_loans.parquet` (65 MB, all splits, PD plus non-feature columns).

**S1-10 — Leakage removed**
- `payment_plan_start_date` and `pymnt_plan` dropped.
- Evidence: loans with a plan start date default at 48.6% vs 13.8% without.

## Recommended (done)

- **S1-05:** `clare/` package with `config`, `data`, `features`, `calibration`, `metrics` and `artifacts` modules. The notebook only orchestrates.
- **S1-06:** `scale_pos_weight` removed. Calibrators fitted on 2014 H1 and compared on 2014 H2 (final method and refit: S1-16, S1-17).
- **S1-07:** `get_xgb_device()` (CUDA with CPU fallback; `CLARE_DEVICE` override), `requirements.txt`, data-download instructions in the root README.
- **S1-08:** both READMEs rewritten to match the code; results table added.
- **S1-09:** CSV loaded once.
- **S1-11:** keep overrides for `collections_12_mths_ex_med` and `is_joint_app`.
  - `is_joint_app` is constant in training: joint applications start in late 2015.
- **S1-12:** used XGBoost's native handling of missing values instead of a 999 fill value.
  - Reason: bureau fields don't exist before about 2012, so a missing value there means "not collected", not "never happened".
  - The Logistic Regression benchmark gets median imputation plus missing-indicator columns.
- **S1-13:** `zip_code` dropped (kept as a non-feature column for Stage 2).
- **S1-14:** `initial_list_status` dropped (100% "f" through 2011, 59% "w" by 2015).
- **S1-15:**
  - Missingness-by-vintage table and per-feature IV screening on training data only. No feature has IV > 0.5; FICO is the top feature at 0.14.
  - 14 late-2015 bureau fields that are > 95% missing in training are dropped.

## Follow-ups (done)

**S1-16 — Sigmoid calibration + PD floor**
- Problem: isotonic gave 627 test loans a PD of exactly 0 (zero expected loss) and 35 a PD ≥ 0.99. Its step function also creates flat regions and jumps in PD, which the loan-size search (then planned for Stage 5, now in the Stage 4 engine) would chase.
- Done:
  - Sigmoid is now the preferred method. An alternative replaces it only if it beats sigmoid's H2 decile ECE by more than 0.005; isotonic beat it by 0.0005, so sigmoid was kept.
  - PDs are floored at 0.05% (Basel III retail minimum).
- Result: PD range 0.39%–78.6%; 0 loans at the floor; test AUC unchanged.

**S1-17 — Vintage drift in mean PD**
- Done: the chosen calibrator is refitted on all of 2014 after the method is chosen. The test set is still untouched.
- Result: 2015 mean PD 13.7% → 13.9% (actual 14.9%); the expected-loss gap is now −6.8% (was −8.6%).
- The rest of the gap comes from the 2015 deterioration and is deferred to Stage 3 as a stress test (PD × 1.0 / 1.1 / 1.2).

**S1-18 — Decile ECE**
- Done: `ece_decile` (10 equal-count bins) is added to every metric table and is the selection criterion. The 6-bin ECE is still reported.
- Result: test decile ECE 0.0105. Every decile's mean PD is within 2 points of its actual default rate. (After S1-19 removed `addr_state`: decile ECE 0.0111, every decile within 2.1 points, deciles 2–6 under-predicting by 1.4–2.1 points.)

## After Stage 5 (done)

**S1-19 — Remove `addr_state`**
- Problem: geography is a redlining proxy. With state as an input, the Stage 5 fair-lending review found the lowest state approval ratio at 0.82 (close to the four-fifths flag) and state effects in PD beyond credit controls.
- Done: `addr_state` is dropped from Stage 1 and from Stage 2's shared features (`SHARED_CATEGORICAL = ["purpose_group"]`). It stays in the scored data as a passthrough column for fair-lending monitoring.
- Result (2015, measured by retraining with state in Stage 5): AUC 0.6838 vs 0.6843; realised NPV $75.7M vs $76.0M (−$0.2M, 0.3%); lowest state approval ratio 0.94 vs 0.84.
- Trade-off: state-level calibration is slightly worse without state (13 states flagged vs 11; mean absolute gap 1.8 vs 1.6 pts). Even approval rates were judged worth more than state-level accuracy.

## Proposals from the demo UI review (2026-12-10, pending)

Found by varying one field at a time in the demo (all else held fixed). They are model behaviours, not UI bugs, and nothing has been changed. Decide each one: Accept, Reject or Later.

| ID | Behaviour seen | Proposal | Effort | Decision |
|---|---|---|---|---|
| S1-20 | Income is not monotone. Strong example: PD 4.4% at $109k income, 5.2% at $300k. Typical example: 6.8% at $109k, 8.9% at $300k | Add `total_effective_income: -1` to `MONOTONE_CONSTRAINTS` and retrain; report the AUC/ECE change | 0.5 d | Pending |
| S1-21 | Enquiries only feed `multiple_recent_inquiries` (more than 1). 3 and 8 enquiries score the same, and on the typical example 3 enquiries score slightly *lower* than 0 | Pass `inq_last_6mths` (capped at 5) as a feature with a +1 constraint, or bucket 0 / 1 / 2–3 / 4+ | 0.5 d | Pending |
| S1-22 | A longer credit history raises PD (Strong: 5.1% with a first line in Jan-1980, 4.2% in Jan-2010). Editing `earliest_cr_line` alone also leaves `mo_sin_old_rev_tl_op` / `mo_sin_old_il_acct` unchanged, so the what-if is internally inconsistent | Check the partial dependence of `months_of_credit_history`; consider a −1 constraint, or drop it in favour of the bureau ages it duplicates | 0.5 d | Pending |
| S1-23 | Employment length is non-monotone (typical example: "< 1 year" 10.9% vs "10+ years" 11.8%) | Treat as ordinal (0–10 years) with a −1 constraint, or leave as is and document it | 0.5 d | Pending |

Not proposed: expected NPV hardly moving with risk at the engine's price is by design (pricing targets the hurdle return). The demo now explains it beside the result.

## Done when

- [x] The validation and test sets cover every term the model scores.
- [x] Model metrics are re-reported on the test set after the changes.
- [x] A Stage 2 notebook can load the model and the scored data without re-running Stage 1 (`clare.artifacts.load_pd_model()`, `load_scored_loans()`).
