# Stage 5 — Recession Stress, Lifetime Loss (CECL) and Fair-Lending PRD

**Goal:** Test the Stage 4 engine the way a risk team and a regulator would:
- **Recession stress:** what a downturn does to the book, and what policy would keep it within limits.
- **CECL:** how much the lender must reserve for lifetime losses, and whether that estimate matches what happened.
- **Fair lending:** whether decisions show unexplained gaps across groups.

**Status:** Implemented, including follow-ups S5-F1 to S5-F3 and S1-19 (2026-12-07). Results are in [stage-5/README.md](../stage-5/README.md). · **Effort:** ~4–5 days

## Decisions

- **Scope:** recession stress, lifetime expected credit loss (CECL) and fair-lending checks. The serving project is separate and comes later.
- **S5-01: Scenarios come from loss history, not the unemployment model** (user decision after fitting it).
  - The unemployment ("satellite") model was fitted as planned, but it implies only PD × 1.11 (year effects) to × 1.13 (year + state effects) for a 2008-sized rise in unemployment (+3.35 pts).
    - First run (Stage 1 with state): × 1.03 to × 1.11, and c not significant with year effects only.
    - After S1-19 c is significant (0.036, CI 0.006–0.065) but still small.
  - The reason: year effects absorb the national swing together with Lending Club's underwriting changes, so c is identified only from differences between states.
  - Over 40 years of Federal Reserve card data, unemployment alone explains little: R² 0.13.
    - 2008 was also a housing and credit-supply shock.
    - In 2020 stimulus cut losses even as unemployment hit 13%.
  - The model stays in the notebook as a reported finding. Scenarios use card losses over a 3-year loan life for the worst vintage of each recession, compared with the years before it:

  | Scenario | PD | LGD | Prepayment | Source |
  |---|---|---|---|---|
  | Baseline | Stage 3 values | 0.897 | Stage 3 g(T) | 2007–13 data |
  | Mild | × 1.23 | +5 pts | Stage 3 g(T) | 2001: card loss rate for loans issued in Q3 2001, over their 3-year life (5.96%) vs 1997–2000 (4.84%); FRED `CORCCACBS` |
  | Severe | × 2.02 | +5 pts | slower (2007–08 vintage curve) | 2008–09: card loss rate for loans issued in Q4 2008 (8.33%) vs 2005–07 (4.12%); LGD 0.939 for 2008 vs 0.886 for 2013 |
  | Cross-check | × 1.2 | +5 pts | Stage 3 g(T) | Lending Club's own 2007–08 vintages: actual/predicted 1.21× that of 2012–13 |

- **S5-02: Implementation details.**
  - Expected CECL losses are timed at charge-off (last payment + 5 months), matching realised losses.
  - The reserve roll-forward's survival term counts early payoff as well as default. Without it, payoffs would release reserves the remaining loans still need.
- **S5-03: Check design.**
  - The credit-age check combines the three credit-age features; on its own, one of them gives a misleading answer.
  - Reason-code accuracy uses the model's own direction for each feature (from SHAP), not the raw correlation. For example, loan amount raises PD in the model even though larger loans go to safer borrowers.
  - Joint applications can't be tested: 239 in 2015, none in training.
- **Risk limit stays at the baseline level** (Lending Club's own default rate). A lender's appetite for risk doesn't loosen in a recession.
- **If a scenario breaks the limit, report the tighter PD ceiling that would keep the book within it, and what that costs in baseline NPV.**
- **Fairness uses the dataset's own fields only.** The data has no race, sex or age, so the checks use stand-ins:
  - state and Census region;
  - 3-digit zip code (largest areas only);
  - income band;
  - length of credit history, a rough stand-in for age (age is protected under ECOA);
  - joint vs individual application, a rough stand-in for marital status (also ECOA-protected).

  Results are about these stand-ins, not about protected groups directly.

## Part A — Recession Stress (`clare/macro.py`, `clare/stress.py`)

- **Macro data (`clare/macro.py`):**
  - Monthly unemployment for the 50 states + DC (FRED `{ST}UR`) and national (`UNRATE`), downloaded once.
  - Cached in `data/extra_datasets/macro/`, which is gitignored.
- **Satellite model (reported finding, S5-01), loan level, 2007–2015 36-month loans:**
  - logit(default) = a + b·logit(PD_Stage1) + c·u_life + issue-year effects, where u_life = the state's average unemployment over months 1–24 after issue.
  - Year effects absorb Lending Club's changing lending standards, so c is identified from differences between states within the same year.
  - At the time Stage 1 PD included state, so lasting state differences were not counted twice (state was later removed, S1-19).
  - Confidence intervals are clustered by state.
  - A version with state effects too (identified from within-state changes over time) is reported as a robustness check.
- **Scenario PD:** PD × the scenario multiplier (capped at 0.99). This is applied to whichever PD each book uses (price-aware PD for the 2015 book, reject PD for the expansion).
- **Industry check:** regress card charge-off log-odds on national unemployment over 1985–2025, to show how weak the link is.
- **Measure the remaining scenario inputs from data:** LGD by vintage; f(k) and g(T) for 2007–08 vintages against 2010–13.
- **Stressed default rate:** each book's baseline default rate × the scenario's ratio of stressed to baseline PD.
  - Baseline is the realised rate for Lending Club and 2015 loans, and expected PD for the expansion.
  - This keeps the comparison with the limit like-for-like.
- **Apply each scenario to three books:**
  - 2015 engine book (Stage 4 headline);
  - 2013 expansion (approved rejected applicants);
  - the combined 2013 book.
- **Report per book and scenario:**
  - expected default rate, EL $, E[NPV] $;
  - share of approved loans whose NPV turns negative;
  - whether the default-rate limit is broken;
  - results by grade, by PD band, and by state concentration (top 5 states).
- **Policy response, per scenario:**
  - The tightest PD ceiling (for full applications and rejected applicants separately) that keeps the book's stressed expected default rate within the limit.
  - Its cost: baseline E[NPV] given up and loans no longer approved.
  - Also a "recession policy": approve only if stressed E[NPV] > 0.

## Part B — Lifetime Expected Credit Loss (CECL) (`clare/cecl.py`)

- **Loss curves by vintage (2007–2015):**
  - Cumulative net charge-offs as a % of funded amount, by month on book.
  - Charge-off timing comes from the last payment date. Net loss = exposure at default − net recoveries.
- **Day-1 reserve (allowance) per loan:**
  - Lifetime expected net loss = PD × LGD × EAD, undiscounted, the usual non-cash-flow CECL method.
  - It is spread over months on book using the default timing f(k).
- **Backtest:** each vintage's day-1 reserve vs its realised lifetime net loss.
  - 2014 is the clean check, because its calibration year is the same year.
  - 2015 shows the drift already known from earlier stages.
- **Forecast, then revert:**
  - The scenario applies for the first 12 months (CECL's "reasonable and supportable" forecast period).
  - After that, losses revert in a straight line to the historical average over 12 months.
  - Final reserve = probability-weighted across scenarios (assumption: baseline 60% / mild 30% / severe 10%).
- **Reserve vs profit at origination:**
  - The day-1 reserve as % of funded vs E[NPV] as % of funded, by grade.
  - Shows that a loan with positive NPV still takes an accounting hit at booking, and that this hit grows with risk and in a downturn.
- **Reserve over time (2015 book):** quarterly reserve balance as loans pay down and charge off, using scheduled balances, under baseline and severe.

## Part C — Fair-Lending Checks (`clare/fairness.py`)

- **Approval-rate gaps (adverse impact ratio).** For each grouping, each group's approval rate ÷ the highest group's. Below 0.8 (the four-fifths rule) is flagged.
  - Run on the 2015 engine book and the 2013 expansion.
- **Calibration by group:** predicted PD vs actual default rate.
  - A group the model consistently over-predicts is being penalised.
  - Gaps above 2 points with a confidence interval excluding 0 are flagged.
- **PD gap after controlling for credit risk.** Regress PD on the core credit fields (FICO, DTI, income, amount) plus group.
  - The group coefficient shows how much risk the model attributes to a group beyond those credit fields.
  - Prices are a fixed function of PD and band, so there is no separate price gap to test.
- **Effect of state as an input:** retrain Stage 1 with and without `addr_state`, with the same settings and calibration. Report the change in:
  - AUC and calibration;
  - the number of decisions that flip;
  - 2015 realised NPV;
  - approval-rate gaps by state.

  This answers: is keeping state worth its fair-lending risk? (Answer: no. State was removed, S1-19; the notebook now compares production against a retrain *with* state.)
- **Credit history length as an age stand-in.** Reg B allows age-related inputs in a statistically sound system only if older applicants are not penalised. Check that SHAP effects of credit-history length never raise PD for long histories.
- **Reason-code accuracy.** Each reason must match the applicant's data, e.g. "credit score too low" given only to below-median FICO. Report the share of reasons that fail.

## Outputs

- **Code:** `clare/macro.py`, `clare/stress.py`, `clare/cecl.py`, `clare/fairness.py`.
- **Notebook:** `stage-5/stage5-risk.ipynb` (sections A–C), plus `stage-5/README.md`.
- **Artifacts in `artifacts/stage5/`:**
  - `scenarios.json` (scenario inputs and sources);
  - `stress.parquet`;
  - `cecl_vintage.parquet`;
  - `fairness.parquet`;
  - `with_state_pd_model.joblib` (comparison only);
  - `metrics.json`.

## Acceptance Criteria

- [x] The satellite model is fitted and reported, with a clustered CI and the state-effects robustness check. Scenario multipliers are measured from card-loss history and cross-checked against Lending Club's own crisis loans. Every external figure is cited.
- [x] Stress results for all three books under every scenario, with a breach flag, the stressed PD ceiling and its NPV cost.
- [x] CECL: the 2014 day-1 reserve is within ±10% (0.996×) of realised lifetime net loss; 2015 is reported. Loss curves, scenario-weighted reserve, reserve vs NPV by grade, and reserve over time are produced.
- [x] Fairness: approval-rate gaps and calibration by group for every grouping, with flags. The with/without-state comparison is reported. The credit-history and reason-code checks are reported.
- [x] No scenario or CECL setting is fitted on 2015 outcomes.
- [x] Reason texts match the applicant's data on every 2015 decline reason (S5-F1): 100% of 96,438.
- [x] The downturn overlay is an engine option and is measured (S5-F3).

## Follow-ups (implemented 2026-12-07)

- **S1-19: State removed from the PD models.** In the first run, removing `addr_state` cost $0.5M (0.7%) of realised NPV and AUC 0.0007, and raised the lowest state approval ratio from 0.82 to 0.94. Done in Stage 1 and in Stage 2's shared features, then Stages 1–5 were re-run. After the re-run: realised NPV $75.7M vs $76.0M for a retrain with state; lowest state ratio 0.94 vs 0.84. Cost: state-level calibration is slightly worse (13 states flagged vs 11). Details in the Stage 1 PRD.
- **S5-F1: Direction-aware reason texts.** A numeric feature can raise PD because it is high or low (low bankcard use = thin file). Each feature now has a high and a low text; the engine picks one from the applicant's value against the 2014 median, stored in `engine.json` as `reason_reference`. FICO, DTI and amount are monotone in the model, so they always get their risky-side text. Result: 100% of reasons match the data; the old fixed texts would have stated 1,958 backwards.
- **S5-F3: Downturn overlay.** `EngineConfig.pd_overlay` (default 1.0) multiplies the decision PD (price-aware, risk-based and reject PDs) before pricing and approval. Justified by pre-2015 evidence (2007–08 loans defaulted 1.21× the prediction; the model has under-predicted every out-of-time year). Off by default, because 2015 can't be used to choose it. At × 1.2 on 2015: 217,254 loans, 12.9% default rate, $77.4M realised (vs 250,879, 13.9%, $75.7M).

## Assumptions and Risks

- **Scenarios are what-ifs, not forecasts:** PD and LGD multipliers are applied uniformly. A real recession would hit risky borrowers harder.
- **Card losses stand in for Lending Club losses:** both are unsecured consumer credit, but Lending Club borrowers are not identical to card borrowers. Multipliers are applied uniformly, whereas a real recession hits risky borrowers harder.
- **External data:** FRED unemployment and charge-off series (public). The download is cached so runs can be repeated.
- **CECL simplifications:**
  - The method is based on loss rates, not cash flows.
  - Scenario weights are an assumption.
  - Charge-off timing comes from the last payment date (monthly data isn't available).
- **Fairness is limited to stand-ins.** Results can flag geographic, income or credit-history gaps, but cannot measure gaps for protected groups themselves. That is stated wherever results appear.
- **Removing state doesn't remove geography.** Other features carry regional information: zip3 and state calibration gaps remain, and are monitored rather than corrected.

> **Update (2026-12-07):** the code-review fixes in [fixes-PRD.md](fixes-PRD.md) put the B2 reserve on the decision PD (F-08: weighted 6.3%), added an independent reason side check (F-07), expansion-pool state checks (F-12) and hindsight labels (F-13).
