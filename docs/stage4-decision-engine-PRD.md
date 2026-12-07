# Stage 4 — Decision Engine PRD

**Goal:** A single `decide(applicant)` function that returns a complete credit decision (approve or decline, amount, rate, PD, EL, expected NPV, reason codes). Prove two things:
- Loan sizing adds profit on the 2015 accepted book.
- Lending Club's 2013 rejected applicants hold profitable loans that it turned down.

**Status:** Implemented. Results are in [stage-4/README.md](../stage-4/README.md). · **Effort:** ~2 days

## Changes Made During Implementation

- **S4-01: Sizing is off in the headline** (user decision).
  - The 2015 result of sizing can only be bounded: **−$2.3M** if a smaller loan keeps the borrower's actual outcome, **+$12.8M** if PD falls as much as the model predicts.
  - Smaller loans were never observed, so the data can't say how much of the amount effect is causal.
  - Sizing stays in the engine (`EngineConfig.sizing`) and is reported as a range.
- **S4-02: Expansion applies the Stage 3 risk limit** (user decision).
  - Rejected applicants get a PD ceiling of **0.172**, the loosest that keeps the combined Jan–Oct 2013 book's expected default rate at or below Lending Club's 12.45%.
  - Profit alone would approve 79% of rejected applicants at a 23% expected default rate. That result is reported as the upper bound.
- **S4-03: The DTI hard rule is < 40, not < 35.**
  - Lending Club's 2014–15 limit was 40, and 3.4% of 2015 loans had a DTI of 35–40.
  - Joint applications use the joint DTI, falling back to the individual DTI when the joint figure is missing.
  - In-policy rejected applicants are all below 35, so they are unaffected.
- **Measured values:**
  - Hurdle: 4.45% expected return.
  - Rate cap: 25.89%.
  - The engine matches Stage 3 on 283,025 of 283,026 loans. The one difference is a joint DTI of 43.9 that Lending Club booked above its own limit.

## Decisions

- **Pricing for rejected applicants: risk-based price.**
  - Rate = the lowest rate at which expected return ≥ hurdle h, capped at **25.89%** (Lending Club's highest 36-month rate in 2013).
  - Applicants who can't clear the hurdle under the cap are declined ("unprofitable at any allowed rate").
  - h is set on 2014 as the median expected return of loans the Stage 3 primary policy approved, so new loans earn what the existing book earns.
- **Sizing: scale down only.** Offer the amount between $1k and the requested amount, in $500 steps, with the highest E[NPV].
  - PD is recomputed for each amount, because `loan_amnt` is a model feature.
  - Halving the amount cuts Stage 1 PD by about 13.5% on 2014 loans.
  - The rate stays fixed as the amount changes (Lending Club's rate for accepted loans, the risk-based rate for rejects).
- **Output: full decision record.**
  - Decision, amount, rate, PD, EL, E[NPV] and the PD used.
  - For a decline or a reduced amount, the **top 3 reason codes**: the SHAP features that pushed PD up most, mapped to plain-English text.
- **Expansion: base case plus stress.**
  - A rejected applicant is approved only if E[NPV] > 0 at **k = 1.732 and at k × 1.2 (2.08)**.
  - Results are reported under both values of k.

## How the Engine Works (`clare/engine.py`)

1. **Hard rules:** FICO ≥ 660, DTI < 40 (S4-03), requested amount $1k–35k, 36-month term. Failing any of these is a hard decline with a reason code.
2. **PD, depending on what is known:**
   - Full application with a Lending Club rate: Stage 3 price-aware PD.
   - Full application with no rate: Stage 1 PD.
   - Rejected applicant (4 shared features only): Stage 2 uplift PD.
3. **Price:** the given rate if there is one, otherwise the risk-based rate.
4. **Sizing (optional, S4-01):** search over amounts and keep the one with the highest E[NPV] (Stage 3 economics, default timing by PD band).
5. **Decision:** approve if the best E[NPV] > 0 and PD ≤ PD_max. The ceiling for rejected applicants comes from the risk limit (S4-02). Otherwise decline.
6. **Reasons:** given for every decline and every reduced amount.

- **Interface:**
  - `decide(applicant: dict | DataFrame) -> DecisionRecord`.
  - A vectorised `decide_batch` for backtests.
  - Rules: a single applicant must take under 1 second, and the batch output must match single calls exactly.
- **Configuration:** all settings come from `artifacts/stage3/policy.json` plus a new `artifacts/stage4/engine.json` (hurdle, rate cap, step size, k stress). Nothing is hard-coded.

## Validation and Reporting

- **Consistency:** with sizing off and Lending Club's rate given, `decide_batch` reproduces the Stage 3 primary decisions on 2015 exactly.
- **Sizing backtest (2015):**
  - Realised NPV of downsized loans is approximated by scaling each loan's actual cash flows to the offered amount, keeping its observed outcome.
  - This is **conservative**: a smaller loan has a lower true PD, but the observed default is kept.
  - Report: how many loans were downsized, the $ cut, and the change in expected and realised NPV vs Stage 3.
- **Pricing check (2014 accepted loans):**
  - Compare the risk-based rate with Lending Club's actual rate (correlation, mean gap by grade).
  - The risk-based rate should rank risk the same way Lending Club's grades do.
- **Expansion (Jan–Oct 2013 in-policy rejected applicants, 152,790):**
  - Approvals, $ funded, mean rate, expected default rate, EL and E[NPV] at k and at k × 1.2.
  - Results by FICO and DTI band.
  - A combined view: the 2013 accepted book plus approved rejects.
  - Expected only: these loans were never made, so there is no realised outcome.
- **Reason codes:** distribution of the top reasons among declines. Spot-check that they are sensible (e.g. low FICO is a top reason for low-FICO declines).

## Outputs

- **Code:** `clare/engine.py` (hard rules, PD routing, pricing, sizing, `decide`, `decide_batch`) and `clare/reasons.py` (SHAP reason codes, feature-to-text map).
- **Notebook:** `stage-4/stage4-decision-engine.ipynb`, with example decisions for 3 applicants (approved, downsized, declined), plus `stage-4/README.md`.
- **Artifacts in `artifacts/stage4/`:**
  - `engine.json`
  - `decisions_2015.parquet`: sized decisions on 2015 accepted loans.
  - `expansion_2013.parquet`
  - `metrics.json`

## Acceptance Criteria

- [x] `decide_batch` reproduces the Stage 3 decisions with sizing off. There are 0 mismatches outside the one hard-rule decline, and E[NPV] is within $0.0005.
- [x] ~~With sizing on, 2015 realised NPV (conservative approximation) is ≥ the Stage 3 primary policy's.~~
  - Replaced by S4-01: the range is reported instead (−$2.3M to +$12.8M).
- [x] Every approved reject has E[NPV] > 0 at both k = 1.732 and k = 2.08.
- [x] **Added (S4-02):** the combined 2013 book's expected default rate (12.44%) is ≤ Lending Club's (12.45%).
- [x] Every decline and every downsized loan carries ≥ 1 reason code.
- [x] No setting uses 2015 data.
- [x] A single `decide` call takes about 30 ms and matches `decide_batch`.

**Headline results:**
- 2015 engine: $75.7M realised NPV vs Lending Club's $67.3M.
- 2013 expansion: +26,824 loans (+34.2%), +$17.7M expected NPV ($12.6M under stress).

Figures are after S1-19 (state removed from the PD models, 2026-12-07). With state they were $76.1M, +24,871 loans and +$16.7M.
- Under the stress, the combined book's default rate is 13.0%, above the limit.

## Assumptions and Risks

- **Expansion can't be checked against real outcomes:** its profit rests on the Stage 2 uplift. The k × 1.2 stress and the base-plus-stress approval rule are the safeguard.
- **Effect of loan amount on PD:** `loan_amnt` partly stands in for income and need. Some of the PD drop from downsizing may not happen in reality. Sizing is limited to the requested amount and below to stay within the data.
- **Borrowers accept every offer:** take-up of smaller loans and higher rates is not modelled. Real take-up falls as the rate rises, so expansion volume is an upper bound.
- **The risk limit compares like with unlike:** Lending Club's realised default rate against the rejected applicants' expected PD.
- **Shared-feature PD for rejects** is less accurate than Stage 1 (5 features only), so reject decisions are rougher than accepted ones.
- **Fair-lending:** geography is not a model input (S1-19), so it can never be a decline reason. Reason texts are direction-aware (S5-F1). Formal fairness testing is Stage 5.

> **Update (2026-12-07):** the code-review fixes in [fixes-PRD.md](fixes-PRD.md) changed the API to `decide(applicant, route, ...)` (route required, F-01), added raw-input validation (F-02), a risk-based PD ceiling of 0.29 (F-03), provenance checks (F-04), tests (F-05) and a rate-driven reason (F-14).
