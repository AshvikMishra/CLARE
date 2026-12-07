# Stage 3 — Expected Loss and Approval Policy PRD

**Goal:** Turn PD into approve/decline decisions that make more money than Lending Club's actual 2015 book at an equal or lower default rate. Prove it on realised 2015 cash flows.

**Status:** Implemented. Results are in [stage-3/README.md](../stage-3/README.md). · **Effort:** ~1.5 days

## Changes Made During Implementation

- **S3-01: Prepayment (payoff timing g(T)).** This replaces the "no prepayment" assumption.
  - The first economics check failed: expected NPV was 1.46× realised on 2014.
  - Cause: 52.5% of repaid loans pay off before month 30, and repaid loans receive only about 80% of scheduled interest.
  - Fix: NPV_repay now averages over the empirical payoff month from 2007–13 (mean 26.5; 39% run the full term).
  - After the fix the ratio is 1.01.
- **S3-02: Default timing by PD band.** f(k) is estimated separately for each of 5 Stage 1 PD bands (cut points 8/12/16/22%).
  - Safer loans default later: an average of 18.3 payments before default in the safest band vs 15.8 in the riskiest.
  - A single pooled f(k) was too harsh on safe loans.
- **S3-03: Price-aware PD for decisions.** The NPV rule is valued with logit(PD) = a + b·logit(PD_Stage1) + c·int_rate, fitted on 2014.
  - Why: Stage 1 excludes Lending Club's grade, so it over-predicts grade A (7.1% vs 5.4%). That flipped thin-margin A loans to negative NPV, and on 2014 the NPV rule lost to the book.
  - The price is known when the accept/decline decision is made.
  - Stage 1 stays independent, and the price-blind policy is reported alongside.
  - Rejected applicants (Stage 4) have no price and use plain PD.
- **Recovery lag:** recoveries arrive 6 months after the last payment (`RECOVERY_LAG_MONTHS`), not at the last payment. The realised-NPV calculation uses the same lag.
- **Measured values:**
  - LGD 0.897 (flat across grades, 0.86–0.91).
  - PD_max = 1.0 (the guard does not bind on 2014).
  - τ = 0.315 (0.325 before S1-19).

## Decisions

- **Economics: balance-sheet lender.**
  - Cash flows are discounted at a **3%/yr cost of funds**, which is the same as charging funding on the outstanding balance.
  - A **1% servicing fee** applies to every payment collected.
  - Sensitivity runs use 2% and 5% cost of funds.
- **Decision rule:** approve if **expected NPV after costs > 0**. Each loan is valued with its own interest rate, so a risky loan priced high enough can still be approved. The original PD-cutoff rule is reported alongside for comparison.
- **Risk limit:** the portfolio default rate must not exceed Lending Club's own book in the same year (2014: 13.7%, 2015: 14.9%).
- **LGD:** a constant measured on 2007–13 charged-off loans (about 0.89).
  - Evidence: LGD is flat across grades (0.87–0.92).
  - 2014–15 recoveries are incomplete (25–28% show zero recovery, against 5% in training), so they are not used for estimation.
- **Scope:** accepted 36-month applicants at their **requested amount**.
  - Loan sizing is Stage 4.
  - Rejects are Stage 4 too: they have no interest rate, so expanding approvals to them needs a pricing rule.
  - Lending Club's hard rules (FICO ≥ 660, DTI < 35) stay as hard declines in front of the policy.

## Data

From `artifacts/scored_loans.parquet`: Stage 1 PD, `int_rate`, `funded_amnt`, `installment`, `total_pymnt`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d` and `issue_date_parsed`.

**Facts checked:**
- `total_pymnt` = principal + interest + late fees + recoveries (exact).
- Funded amount = requested amount for every loan.
- Charged-off loans default around **month 16–17**, with about **58%** of principal still owed.
- 2015 Lending Club book: 283k loans, **$3.62bn** funded, **$237M** raw net cash (6.6%), before funding and servicing costs. Grades F and G lose money even before costs.

## Loan Economics (`clare/economics.py`)

For a loan with amount A, monthly rate r = `int_rate`/12, installment M and 36 months:

- **Balance schedule:** standard amortisation; Bal_m is the balance after m payments.
- **Default timing:** f(k) is the empirical distribution of k, the number of payments made before default. It is measured on 2007–13 charged-off loans, separately for each Stage 1 PD band (S3-02).
- **Payoff timing:** g(T) is the empirical distribution of payoff month T among 2007–13 repaid loans (S3-01).
- **EAD** = Σ_k f(k) × Bal_k (expected exposure at default).
- **EL** = PD × LGD × EAD (the original plan's formula, reported per loan).
- **NPV if the loan repays:**
  - NPV_repay = 0.99 × Σ_T g(T) × [M × annuity(T) + Bal_T × disc(T)] − A.
  - This covers T payments plus the prepaid balance at month T, net of 1% servicing and discounted at 3%/12 per month.
- **NPV if it defaults after k payments:**
  - NPV_default(k) = 0.99 × M × annuity(k) + (1 − LGD) × Bal_k × disc(k + 6) − A.
- **Expected NPV** = (1 − PD) × NPV_repay + PD × Σ_k f(k) × NPV_default(k).
  - PD here is the price-aware PD (S3-03).
- **Realised NPV** (backtest), approximated from the totals because monthly cash flows aren't in the data:
  - Payments other than recoveries are spread evenly from issue to `last_pymnt_d`.
  - Net recoveries (minus the collection fee) arrive 6 months after `last_pymnt_d`.
  - Less 1% servicing, discounted at the same rate.

## Policy (`clare/policy.py`)

1. **Primary policy:** approve if E[NPV] > 0 **and** PD ≤ PD_max.
   - PD_max is the loosest ceiling that keeps the 2014 approved portfolio's default rate ≤ Lending Club's 2014 rate. It is expected to be non-binding; it's a guard.
2. **Comparison policy (original plan):** approve if PD ≤ τ, with τ chosen on 2014 to maximise realised NPV.
3. **Benchmark:** Lending Club's actual book, approving every accepted loan.
4. **Frontier:** approval rate vs default rate vs NPV across E[NPV] hurdles and PD cutoffs on 2014, for the trade-off chart.

Every parameter is chosen on **2014**. **2015 is used only for the final report.**

## Validation and Reporting

- **Economics check (2014):** expected vs realised NPV by PD decile and by grade. Target: total expected NPV within ±10% of realised; no decile with the wrong sign.
- **2015 backtest:** for the primary policy, the PD-cutoff policy and Lending Club's book, report:
  - approval rate and number of loans;
  - funded $;
  - default rate;
  - EL $;
  - expected NPV $ and **realised NPV $**;
  - return on funded capital;
  - results by grade.
- **Stress tests:**
  - PD × 1.1 and × 1.2: Stage 1 under-predicts 2015 by 6.8%.
  - LGD ± 5 pts.
  - Cost of funds 2% and 5%.

  Report how the decisions and realised NPV change.

## Outputs

- **Code:** `clare/economics.py` (amortisation, default timing, EAD, EL, expected and realised NPV) and `clare/policy.py` (rules, threshold search, portfolio metrics).
- **Notebook:** `stage-3/stage3-policy.ipynb`, plus `stage-3/README.md`.
- **Artifacts in `artifacts/stage3/`:**
  - `priced_pd.joblib`: the price-aware PD adjustment.
  - `policy.json`: cost of funds, servicing fee, recovery lag, LGD, f(k) by band, g(T), price-aware coefficients, PD_max, τ.
  - `decisions.parquet`: per 2014–15 loan: PD, EAD, EL, E[NPV], decision under each policy, realised NPV.
  - `metrics.json`

## Acceptance Criteria

- [x] On 2015, the primary policy's **realised NPV beats Lending Club's book**, at a default rate ≤ Lending Club's: **$75.7M vs $67.3M (+$8.4M) at 13.9% vs 14.9%** (after S1-19; $76.1M with state).
- [x] The economics check on 2014 passes: total ratio 1.01, with no decile of the wrong sign.
- [x] No parameter uses 2015 data.
- [x] The primary policy still beats the book under PD × 1.1 (+$10.3M), and the × 1.2 results are reported (+$10.9M).

**Finding outside the criteria:**
- At a **5% cost of funds** the policy's default rate is 15.1%, above Lending Club's 14.9%. The policy still earns $30.3M more than the book.
- Cause: grade A loans turn NPV-negative and are declined.
- Implication: PD_max has to be re-chosen whenever funding costs change.

## Assumptions and Risks

- **Prepayment:** one payoff curve for all loans; prepayment speed was flat across grades in 2007–13 (S3-01).
- **Out-of-time levels:** 2015 expected NPV ($113.2M for the book) is well above realised ($67.3M), because 2015 had more defaults, faster prepayment and incomplete recoveries. The decisions still beat the book, but the dollar levels are not forecasts.
- **Approximate realised timing:** payments are spread evenly, so realised NPV is an approximation. Totals are exact.
- **Rates taken as given:** Lending Club set `int_rate` from its own grade. Stage 3 accepts or declines at that price; it does not re-price.
- **Calibration overlap:** Stage 1's calibrator and the price-aware adjustment were both fitted on 2014, the same year used to choose PD_max and τ. Mild optimism is possible; the 2015 backtest is the clean test.
- **Requested amounts only:** any profit from sizing loans differently is left to Stage 4.
