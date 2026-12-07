# Pipeline Fixes — PRD

**Goal:** Close the gaps found in the code review of Stages 1–5 (2026-12-07) so the engine is safe to serve and its documentation matches what the code does. Nothing here changes a headline result unless stated.

**Status:** F-01 to F-14 accepted (decided by Claude on the user's instruction) and **implemented, 2026-12-07**. F-15 to F-22 come from a second review and were fixed on the user's instruction the same day. Final run: the whole pipeline, Stages 1–5, re-run from scratch; every metric reproduced exactly; all acceptance checks pass (Stage 2: 5/5, Stage 3: 6/6, Stage 4: 10/10, Stage 5: 9/9) and `pytest` passes (56 tests). See [Implementation results](#implementation-results) and [Second review](#second-review-f-15-to-f-22).

**Source:** a code review of the 17 modules in `clare/`. No notebooks were re-run for the review.

## Summary

| ID | Fix | Priority | Effort | Changes results? | Decision |
|---|---|---|---|---|---|
| F-01 | Explicit route in `decide()`; no silent fallback to the reject model | Before serving | 1 h | No | Accept · Done |
| F-02 | Request schema and one raw-to-engineered input step | Before serving | 1 day | No | Accept: unknown categories are rejected · Done |
| F-03 | Portfolio PD ceiling for engine-priced full applications | Before serving | 3 h | Pricing check only | Accept: option (a) · Done |
| F-04 | Shared model version across artifacts, checked on load | Before serving | 3 h | No | Accept · Done |
| F-05 | Pinned dependencies and a regression test suite | Before serving | 1 day | No | Accept · Done |
| F-06 | Reason codes aligned with the reasons shown | Bug | 15 min | Expansion `reason_codes` only | Accept · Done |
| F-07 | Independent reason-accuracy check | Bug | 1 h | Stage 5 metric wording | Accept · Done |
| F-08 | CECL reserve for the engine book uses the decision PD | Bug | 30 min | Stage 5 B2 reserve figures | Accept · Done |
| F-09 | Document the reject-uplift (k) assumption as the main model risk | Docs | 30 min | No | Accept · Done |
| F-10 | Measure and document right-censoring in the test set | Model risk | 2 h | Possibly 2015 default rate | Accept: measure first · Done (immaterial) |
| F-11 | Document what the profit model leaves out (fees, capital, opex) | Docs | 30 min | No | Accept · Done |
| F-12 | Fairness scope: pre-screened population; zip/state monitoring | Docs + small check | 1 h | No | Accept · Done |
| F-13 | Label Stage 5 policy results as hindsight | Docs | 15 min | No | Accept · Done |
| F-14 | Small fixes: rate-driven reason, CPU device for serving, tuning note | Minor | 1 h | No | Accept · Done |
| F-15 | "Rate too low" reason also given where no price would approve | Bug | 15 min | Stage 4–5 reason counts | Done |
| F-16 | Given rate and installment validated | Bug | 30 min | No | Done |
| F-17 | Validation errors never crash; `decide()` takes one row | Bug | 30 min | No | Done |
| F-18 | Missing FICO or DTI gets its own reason | Bug | 10 min | No | Done |
| F-19 | Provenance covers Stage 2–3 outputs, not only Stage 1 | Gap | 1 h | No | Done |
| F-20 | Loan term required and limited to 36 months | Gap | 20 min | No | Done |
| F-21 | Rejected-applicant DTI limit matches where k was measured (< 35) | Gap | 10 min | No | Done |
| F-22 | Notebook builders kept in the repo | Gap | 10 min | No | Done |

## Before serving

**F-01 — Explicit route; no silent fallback**
- **Problem:** `decide()` picks the route by checking that every Stage 1 feature is a key in the input (`engine.py`, `decide`). An applicant missing one key is scored as a *rejected applicant*: PD × 1.732 and the reject PD ceiling. In an API this is a large, silent error.
- **Fix:**
  - `decide()` takes `route` as a required argument (or infers it only from an explicit field such as `application_type`).
  - For route `"full"`, every Stage 1 feature must be present as a key. A missing *value* (NaN) is allowed, because XGBoost handles it; a missing *key* raises a validation error naming the field.
- **Done when:** a full application with one key removed raises an error instead of returning a shared-route decision.

**F-02 — Request schema and raw input pipeline**
- **Problem:**
  - The engine expects engineered features (`effective_dti_capped`, `months_of_credit_history`, `total_effective_income`, FICO and utilisation fill-ins). A real caller sends raw application fields.
  - Nothing checks types or ranges. FICO 900 or DTI −5 is scored. An unknown category (e.g. a new `purpose`) is one-hot encoded as all zeros without warning.
- **Fix:**
  - A request schema for each route: raw fields, types, allowed ranges and allowed categories, taken from the training data.
  - One function, `prepare_application(raw) -> engineered row`, that calls `engineer_features` so training and serving share the same code.
  - **Decision:** unknown categories are rejected with an error naming the field and the allowed values. Mapping them silently to `other` would hide upstream data problems.
- **Done when:** a raw 2015 application from `accepted_loans.csv`, passed through `prepare_application` and `decide`, matches the engine's backtest decision for that loan. Out-of-range and unknown values are rejected with a clear message.
- **Note:** the schema library (e.g. pydantic) belongs to the serving project; this fix defines the rules and the shared preparation function.

**F-03 — Portfolio limit for engine-priced full applications**
- **Problem:**
  - A full application with no Lending Club rate is priced from Stage 1 PD, and its PD ceiling is `pd_max = 1.0`. Stage 3 set it to 1.0 because the limit never bound at Lending Club's prices.
  - The only brake is the 25.89% rate cap, reached at a PD of about 41–48%. The 2014 pricing check approves 98–100% of loans in every grade, so nothing keeps this route's default rate within the limit. This is the route the service will use most.
  - **Adverse selection.** Stage 1 is calibrated across PD levels, so pricing is right on average at each PD. But it under-prices loans that Lending Club grades F–G (PD 25–28% vs 30–36% actual) and over-prices grade A. Against a better-informed competitor, the engine would win the borrowers it under-prices and lose the ones it over-prices.
- **Options:**
  - **(a) A ceiling chosen on 2014 (recommended).** Set a separate `pd_max_risk_based`: the loosest PD ceiling at which the 2014 book, priced and approved by the engine, keeps its realised default rate ≤ Lending Club's 2014 rate (13.7%). This reuses `choose_pd_max`, with no 2015 data.
  - **(b) Turn on the overlay** (`pd_overlay` 1.2) for this route only. Simpler, but it raises prices rather than limiting risk.
  - **(c) Both.**
- **Done when:** the chosen limit is in `engine.json`, the Stage 4 pricing check reports the approval and default rates under it, and the README states the adverse-selection limitation.
- **Decision: (a).** A ceiling limits risk directly and is chosen on 2014 with the Stage 3 method. The overlay stays a downturn lever, off by default; using it here would raise prices without bounding the default rate.
- **Target revised during implementation:** Lending Club's 2014 rate doesn't bind. The engine-priced 2014 book approves 99.5% at a 13.61% default rate, already below 13.73%, so the ceiling would stay at 1.0. The target is instead the **Stage 3 primary policy's 2014 default rate (12.90%)**: risk-based pricing must not take on more default risk than the policy it replaces. On 2014 the trade-off is (ceiling: approval, default rate, E[NPV]) 0.25: 91.3%, 12.2%, $83.8M · 0.30: 96.2%, 13.0%, $87.8M · 1.0: 99.5%, 13.6%, $90.7M.

**F-04 — Model version across artifacts**
- **Problem:** the reason reference medians, the risk-based rate table, the price-aware coefficients and the reject ceiling all depend on the Stage 1 model. The engine loads every artifact from fixed paths and never checks that they belong together. Retraining Stage 1 without re-running Stages 2–4 would silently mix versions; S1-19 needed a manual re-run of all five stages for this reason.
- **Fix:**
  - Stage 1 writes a `model_version` to `metrics.json`: a hash of the feature list, the model file and the training split.
  - Stages 2–4 copy the version they were built from into their outputs.
  - `DecisionEngine.load()` raises an error if the versions differ.
- **Done when:** loading with a Stage 1 model newer than `engine.json` fails with a message naming the stage to re-run.

**F-05 — Pinned dependencies and tests**
- **Problem:**
  - There is no `tests/` folder.
  - `requirements.txt` uses `>=`, and models are pickled with joblib. A scikit-learn or XGBoost upgrade can break loading or change predictions without warning.
- **Fix:**
  - A pinned `requirements.lock` (exact versions of the environment that produced the artifacts).
  - A `pytest` suite that runs in under a minute on the saved artifacts:
    - **Engine = Stage 3:** on a fixed 2,000-loan 2015 sample, the decisions match `artifacts/stage3/decisions.parquet`.
    - **Single = batch:** `decide()` matches `decide_batch()` on 50 applicants, for both routes.
    - **Reload:** each saved model reproduces its saved PDs.
    - **Economics:** `loan_economics` with PD 0 and no prepayment equals the closed-form annuity NPV; amortisation ends at a zero balance.
    - **Monotonicity:** PD never falls as `loan_amnt` rises; FICO never raises PD.
    - **Regressions:** one test each for F-01, F-02, F-06 and the joint-DTI hard rule.
- **Done when:** `pytest` passes on a clean install from the lock file.

## Bugs

**F-06 — Reason codes and shown reasons disagree**
- **Problem:** in `decide_batch`, when an engine reason leads (risk limit, stress, no price, smaller offer), the shown texts keep the engine reason plus 2 features, but `reason_codes` keeps 3 features. The audit field then lists a reason the applicant never saw. It affects 2013 expansion declines and smaller offers. 2015 declines have no leading engine reason, so Stage 5's check didn't catch it.
- **Fix:** keep `codes[i]` to the features whose texts are shown (`3 − 1` when there is a leading reason).
- **Done when:** for every row, the number of codes equals the number of feature reasons shown, and each code's text appears in `reason_1..3`. Covered by a test in F-05.

**F-07 — Reason-accuracy check is circular**
- **Problem:** Stage 5 C4 checks the engine's texts with the same `reason_text` function the engine uses. The 100% shows consistency, not correctness.
- **Fix:**
  - Add an independent check: for each numeric reason, the stated side ("high"/"low" text) must agree with the applicant's value against the reference median, computed directly from the data and a hand-written side map (not `reason_text`). Monotone features must agree with their constraint direction.
  - Run it on both the 2015 declines and the 2013 expansion declines.
  - Rename the current metric "reason-text consistency".
- **Done when:** both metrics are reported for both populations.

**F-08 — CECL reserve uses a different PD from the decisions**
- **Problem:** Stage 5 B2 builds the engine book's reserve from Stage 1 PD (`B["pd"]`), while the engine approves on the price-aware PD. Stage 1 over-predicts grade A and under-predicts F–G, so the reserve's grade mix doesn't match the book's own risk view.
- **Fix:** use the decision PD (`d4["pd"]`) for the 2015 engine book's reserve. Keep Stage 1 PD for the vintage backtest (B1), which covers loans the engine never decided.
- **Done when:** B2's reserve, the reserve vs profit table and the roll-forward use the decision PD, and the README figures are updated.

## Model risk and documentation

**F-09 — The reject uplift is the main model risk**
- **Problem:** k = 1.732 is measured on pseudo-rejects: the riskiest 30% *by Stage 1*. Lending Club rejected people for other reasons as well (verification, fraud, policy), so the real gap may be larger. The whole expansion result depends on k and can't be validated without reject outcomes. The READMEs mention this, but not as the top risk.
- **Fix:** a short "Model risk register" in the root README listing k first, with its mitigation (× 1.2 stress, risk-limited ceiling) and what would validate it (outcomes from a small test-and-learn approval sample).

**F-10 — Right-censoring in the test set**
- **Problem:** `build_target` keeps only finished loans (fully paid or charged off). Late-2015 loans still "Current" or "Late" when the data was taken are dropped, and late loans lean toward default. Separately, exact matching drops the older "Does not meet the credit policy. Status: …" loans.
- **Fix:**
  - Count, by 2015 issue month, the 36-month loans excluded as unresolved, and their status mix.
  - If material (say > 0.5% of a month's loans), report a sensitivity: treat Late (31–120 days) loans as defaults and recompute the 2015 default rate and both books' realised NPV.
  - **Decision:** the "Does not meet the credit policy" loans (2007–10) stay excluded. They were issued under a different policy, and adding them would change the Stage 1 training set; their count is reported.
- **Done when:** the Stage 1 README states the excluded counts and the sensitivity result.

**F-11 — What the profit model leaves out**
- **Problem:** E[NPV] ignores origination-fee income (Lending Club charged 1–6%), the cost of capital held against loans, and per-loan operating costs beyond the 1% servicing fee. These partly offset each other. The 4.45% hurdle absorbs some of it, but this isn't stated.
- **Fix:** a short section in the Stage 3 README listing each omission, its direction (fees raise NPV; capital and opex lower it) and why the decisions are still sound: they are relative to Lending Club's book under the same assumptions.

**F-12 — Fairness scope**
- **Problem:**
  - 2015 approval gaps are measured only on applicants Lending Club had already approved, so gaps created at Lending Club's own screening are invisible. The rejected-applicant pool is checked by region only.
  - Removing state doesn't remove geography: 13 states and 15 zip3 areas are still miscalibrated.
- **Fix:**
  - Add income band and region checks on the 2013 expansion pool (the data has FICO, DTI, amount, purpose and state; income isn't recorded for rejects, so state and region only).
  - Add a "fairness monitoring" list to the Stage 5 README for the serving project: AIR by region and state and calibration by state, monthly.
  - State the pre-screened scope in the fairness section.

**F-13 — Hindsight labels**
- **Problem:** the stressed PD ceilings and "planning for a mild recession was free" are measured on 2015 outcomes. They are what-ifs, not deployable settings.
- **Fix:** label them "hindsight (2015)" in the Stage 5 README, walkthrough and root README, and repeat why the overlay stays off by default.

**F-14 — Small fixes**
- **Rate-driven declines:** a full application declined as unprofitable *at Lending Club's rate* gets only risk-score reasons. Add an engine reason, "Offered rate too low for the risk", when E[NPV] at the given rate is ≤ 0 but the engine's own risk-based rate is within the cap.
- **CPU for serving:** `DecisionEngine.load(device="cpu")` sets the boosters to CPU, removing the GPU/CPU mismatch warning and the per-call data copy.
- **Tuning note:** the XGBoost settings were fixed, not tuned. Record this in the Stage 1 README as a known limitation; a time-aware tuning run is out of scope here.

## Order of work

1. **F-06, F-08, F-07:** bug fixes, then re-run Stages 4–5.
2. **F-03:** needs a decision; re-run Stage 4.
3. **F-01, F-04, F-05:** code and tests; no re-runs.
4. **F-02:** the input step; the serving project builds on it.
5. **F-09 to F-14:** documentation and the two small checks.

## Out of scope

- The API, drift job, dashboard and logging: the serving project.
- Retraining or tuning any model.
- New data sources (bureau data for rejects, protected attributes or BISG estimates).

## Implementation results

| ID | What was built | Result |
|---|---|---|
| F-01 | `decide(applicant, route, ...)`: route required; `required_fields(route)`; missing keys raise `ApplicationError` | A full application with a key removed raises instead of switching models (test) |
| F-02 | `clare/schema.py`: `build_schema`, `validate_application`, `prepare_applications` (calls `engineer_features`); Stage 4 saves `schema.json` (63 raw fields) and a 300-row raw sample | Raw July-2015 applications → same PDs and decisions as the scored data; FICO 900, unknown purpose, missing DTI and FICO low > high are all reported at once. Policy fields get plausibility bounds (FICO 300–850), so an out-of-policy applicant reaches the hard rules |
| F-03 | `EngineConfig.pd_max_risk_based`, chosen on 2014 | **0.29**: engine-priced 2014 book 95.5% approved at a 12.87% default rate (Stage 3 primary: 12.90%); without it 99.5% at 13.61%. Target revised from Lending Club's rate, which doesn't bind |
| F-04 | `stage1_version()` (hash of model + feature list), `provenance.json` written by every `save_bundle`, `check_provenance()` in `DecisionEngine.load()` | Loading artifacts from a different Stage 1 model raises `StaleArtifactError` naming the stage to re-run |
| F-05 | `requirements.lock`; `tests/` (economics closed form, amortisation, engine = Stage 3 on 2,000 loans, single = batch for both routes, reload, monotonicity, F-01/02/03/04/06/14 and joint-DTI regressions) | 25 tests at first; 48 after the second review, about 5 seconds |
| F-06 | Codes trimmed to the features shown | Every decline's codes equal its feature reasons (test) |
| F-07 | Independent side check in Stage 5 C4; old metric renamed "reason-text consistency" | 100% on 63,230 (2015) and 203,321 (expansion) directional reasons |
| F-08 | Stage 5 B2 reserve on the decision PD | Weighted reserve $202.6M (6.3%), was $210.3M (6.5%); later shortfall $43M |
| F-09 | Model risk register in the root README | k listed first, with mitigation and validation path |
| F-10 | Counts in the Stage 1 README | 147 of 283,173 2015 loans unresolved (0.05%; worst case +0.02 pts on the default rate): no sensitivity needed. 2,749 "Does not meet the credit policy" loans stay excluded |
| F-11 | "What the profit model leaves out" in the Stage 3 README | Fees, capital, opex with direction |
| F-12 | Expansion AIR by state with a credit-mix adjustment; scope statement; monitoring list in the Stage 5 README | 25 of 39 states below 0.8 raw (lowest 0.64), 0.95–1.08 after credit mix |
| F-13 | Hindsight labels in the Stage 5 README, walkthrough and root README | Done |
| F-14 | `REASON_RATE_TOO_LOW`; `load(device=...)`; tuning note in the Stage 1 README | Leads 19,320 of 32,147 2015 declines (30,012 before F-15) |

No headline figure moved: the 2015 backtest ($75.73M), expansion (26,824 loans, $17.7M), sizing range, stress and CECL backtest are unchanged.

## Second review (F-15 to F-22)

A second code scan after F-01 to F-14 found four bugs and four gaps. Each was confirmed against the saved artifacts or a live engine call before it was fixed.

| ID | Problem | Fix | Result |
|---|---|---|---|
| F-15 | The F-14 reason checked only the rate cap, not the 0.29 PD ceiling. 10,692 of the 30,012 applicants told "rate too low" would be declined at any price | Also require PD ≤ `pd_max_risk_based`. Stage 4 re-runs the 2015 decisions with the final engine, since the reason depends on the ceiling set later in the notebook; new acceptance check | 19,320 get the reason, and all 19,320 are approved at the engine's own price |
| F-16 | A given rate wasn't checked: 0.1239 (a fraction) was declined as "rate too low", 1239 was approved; installment never checked | Rate must be 1–40%. Installment must be positive and at most 15% above the amortising payment for the requested amount (51 of 618,584 Lending Club loans are 2–14% above it at their recorded rate, which was modified after issue) | `ApplicationError` naming the field |
| F-17 | Non-numeric input crashed validation with `ValueError`; booleans passed as numbers; `decide()` silently used the first of several rows | `_number()` helper in `schema.py`; every problem reported as `ApplicationError`; `decide()` rejects more than one row | Tests for strings, booleans, lists, infinity |
| F-18 | A missing FICO was declined as "Credit score below the 660 policy minimum" | Separate hard-rule reasons: "No credit score on file", "Debt-to-income ratio not provided" | Test |
| F-19 | Provenance only checked the Stage 1 model. Re-running Stage 2 or 3 (for example a new k) without Stage 4 left a stale reject ceiling and hurdle | `stage_version()` hashes a stage's models and settings; `save_bundle(upstream=...)` records them (Stage 4: Stages 2–3; Stage 5: Stage 4); `check_provenance` compares them with the files on disk | A changed Stage 2 output stops the engine loading (test) |
| F-20 | No loan term in the schema: a 60-month request would be priced as 36 months | `term` required on full applications and must be 36 months (" 36 months", "36 months" and 36 accepted); optional but checked on the shared route | Tests |
| F-21 | Rejected applicants were accepted up to DTI 40, but k was measured on rejects with DTI < 35 | `EngineConfig.max_dti_shared = 35` | Expansion unchanged (its pool is already < 35) |
| F-22 | The Stage 4 and 5 notebook builders lived outside the repo | `tools/build_nb4.py`, `tools/build_nb5.py`, `tools/run_nb.py` | Notebooks can be regenerated from the repo |

**Out-of-time check of F-03:** the 0.29 ceiling was chosen on 2014, the same year Stage 1 was calibrated on. On 2015 the engine-priced book approves 94.7% at a 13.81% default rate, still below Stage 3's 13.91%.

**Figures that moved in the final run:** Stage 4 2015 decline reasons (rate too low 19,320); Stage 5 reason-text consistency 100% of 77,118 (1,514 old texts backwards), side check 100% of 73,254 (2015) and 203,321 (expansion), model-direction share 97.0%. No headline figure changed.

## Final full run (2026-12-07)

Stages 1–5 were re-run from the raw data in order (Stage 1 152 s, Stage 2 68 s, Stage 3 19 s, Stage 4 129 s, Stage 5 89 s), with the Stage 4–5 notebooks regenerated from `tools/`.

- **Reproducible:** every value in every stage's `metrics.json` matched the previous run exactly; only the measured latency moved (24 ms per `decide()` call).
- **Clean:** no cell errors and no warnings in any notebook; every acceptance check passes.
- **Environment:** the installed packages match `requirements.lock` exactly. The README quick start was run as written, for both routes.

Gaps found and fixed in this run:

| Gap | Fix |
|---|---|
| Stage 1 had no automated pass/fail checks, unlike Stages 2–5 | `tests/test_pipeline.py`: Stage 1 criteria from its saved outputs (AUC ≥ 0.68, decile ECE ≤ 0.015, mean PD within 1.5 pts of actual, sigmoid calibration and PD floor, 67 governed features with no state, leakage or Lending Club pricing fields, monotone constraints, time-ordered splits, PDs in range); every later stage's saved acceptance checks all pass; provenance holds across Stages 2–5 |
| `requirements.txt` lacked `nbformat`, `nbclient` and `pytest`, needed by `tools/` and `tests/` | Added (they were already in `requirements.lock`) |
| The Stage 4 walkthrough still said `decide()` picks the route itself (the behaviour F-01 removed), and its code map didn't list the new modules | Rewritten; code map lists `schema.py`, `artifacts.py`, `tools/`, `tests/` |
| The engine docstring didn't describe the input checks; the Stage 5 notebook had no hindsight label | Added |
| The Stage 1–3 walkthroughs didn't mention the fixes; their usage answers were out of date (68 features; state in the reject model; k 1.75; no route) | Each has a "Changes from the fixes PRD" section; usage answers rewritten |

Not verified: a clean install from `requirements.lock` on a new machine (the current environment matches it).

