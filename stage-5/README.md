# Stage 5 - Recession Stress, Lifetime Loss (CECL) and Fair-Lending Checks

This stage tests the Stage 4 engine the way a risk team and a regulator would. The PD model has **no economic inputs**: it predicts default under 2007–14 conditions, so recessions are applied from outside as scenarios. Three changes to the engine came out of it and are implemented: state removed from the PD models, direction-aware reason texts, and an optional downturn overlay.

Design and decisions: [docs/stage5-risk-PRD.md](../docs/stage5-risk-PRD.md). Walkthrough: [CLARE Stage 5 — Recession Stress, CECL and Fair-Lending Walkthrough](CLARE%20Stage%205%20—%20Recession%20Stress,%20CECL%20and%20Fair-Lending%20Walkthrough.md).

## Headline

| Area | Finding |
|---|---|
| Unemployment model | Unemployment alone can't size a recession. A 2008-sized rise implies only PD × 1.11–1.13, and over 40 years of card data unemployment explains R² = 0.13 of losses. Scenarios therefore come from loss history. |
| Recession stress | Under a 2008-style scenario (PD × 2.02, LGD +5 pts, slower prepayment), the 2015 engine book goes from **+$122M to −$75M expected NPV**, and 69% of its loans become loss-making. Every book breaks the default-rate limit in every stressed scenario. |
| Recession policy (hindsight, 2015) | Approving only loans still profitable under the **mild** scenario would have earned **$76.2M** in 2015 (vs $75.7M) at a **12.4%** default rate (vs 13.9%). Being cautious was nearly free in 2015, which can't be known in advance. |
| CECL reserve | The 2014 day-1 reserve was within 0.5% of realised losses (0.996×). 2015 was 11% short (0.893×), and 2008 was 33% short. The scenario-weighted reserve for the 2015 engine book, on the engine's decision PD, is **6.3% of funded**. |
| Fair lending | No approval-rate gap below 0.8 for any proxy group in 2015. **State is no longer a model input [S1-19]:** adding it back would earn $0.2M (0.3%) more and lower the lowest state's approval ratio from 0.94 to 0.84. In the 2013 expansion pool, 25 of 39 states fall below 0.8, but after credit mix the ratios are 0.95–1.08. |
| Engine changes | Reason texts state the right side (high or low) for 100% of directional reasons in an independent check (73,254 for 2015 declines, 203,321 for expansion declines); the old fixed texts would have stated 1,514 backwards. A × 1.2 downturn overlay is available (off by default): on 2015 it would have earned $77.4M at a 12.9% default rate (hindsight). |

## A. Recession Stress

**Why not an unemployment model?** I first built one: loan-level default against state unemployment over each loan's life, with year effects and confidence intervals clustered by state. With state removed from Stage 1 the effect is now statistically significant, but small:
- **c = 0.036** (95% CI 0.006–0.065) with year effects only;
- **c = 0.042** (0.013–0.072) with state effects as well.

A 2008-sized rise (3.35 pts over a loan's first 24 months) therefore moves PD by only 11–13%. The year effects absorb the national swing together with Lending Club's underwriting changes, so only differences between states identify c. Over 1985–2025, card charge-offs track unemployment loosely: 2008 was also a housing and credit-supply shock, and in 2020 stimulus cut losses while unemployment hit 13%.

**Scenarios** are therefore measured from Federal Reserve card-loss data (FRED `CORCCACBS`): the loss rate over a 3-year loan life for each recession's worst vintage, compared with the years before.

| Scenario | PD | LGD | Prepayment | Source |
|---|---|---|---|---|
| Mild | × 1.23 | +5 pts | normal | 2001: 5.96% vs 4.84% |
| Severe | × 2.02 | +5 pts | slower (mean payoff month 29.1 vs 26.5) | 2008–09: 8.33% vs 4.12%; LGD 0.939 for 2008 vs 0.886 for 2013 |
| Cross-check | × 1.20 | +5 pts | normal | Lending Club's own 2007–08 vintages defaulted 1.21× what Stage 1 predicts, relative to 2012–13 |

**Stressed books.** Stressed default rate = baseline rate × (stressed PD ÷ baseline PD).

| Book | Baseline | Mild | Severe | Limit |
|---|---|---|---|---|
| 2015 engine book: default rate | 13.9% | 17.1% | 28.1% | 14.9% |
| 2015 engine book: E[NPV] | $121.5M | $67.2M | **−$74.7M** | |
| 2015 Lending Club book: E[NPV] | $113.6M | $44.6M | −$137.4M | |
| 2013 expansion: E[NPV] | $17.7M | $10.2M | −$9.0M | |

- **Severe hits every grade.** All grades lose money; C and D lose the most ($23.5M and $20.2M).
- **Concentration risk:** 43% of funded loans are in five states (CA, TX, NY, FL, IL). A uniform multiplier can't capture a regional downturn.

**Policy response (2015 engine book) — hindsight [F-13].** Each scenario row compares two ways to respond with what actually happened in 2015. These are what-ifs measured on 2015 outcomes, not settings that could have been chosen in advance.

| Scenario | PD ceiling to stay within the limit | Loans dropped | Realised NPV given up | Recession policy (approve if stressed E[NPV] > 0): loans | Realised NPV | Default rate |
|---|---|---|---|---|---|---|
| Mild | 0.205 | 27,618 | **−$3.6M (a gain)** | 200,108 | $76.2M | 12.4% |
| Severe | 0.105 | 126,444 | $22.5M | 78,506 | $43.2M | 9.2% |

In hindsight, planning for a mild recession would have cost nothing in 2015: the loans it drops lost money. Planning for a severe one halves the book and gives up $22.5M. A lender in January 2015 could not have known which case applied, which is why the overlay below stays off by default.

**Downturn overlay [S5-F3].** `EngineConfig.pd_overlay` multiplies the decision PD before pricing and approval. At × 1.2 the real engine approves 217,254 loans in 2015 at a 12.9% default rate and earns **$77.4M** realised (vs $75.7M at a 13.9% default rate). The × 1.2 comes from pre-2015 evidence (2007–08 loans defaulted 1.21× the prediction); it is **off by default** because 2015 can't be used to choose it.

## B. Lifetime Expected Credit Loss (CECL)

The reserve is calculated with the loss-rate method, undiscounted: Σ PD × LGD × EAD, with each loss timed at charge-off (last payment + 5 months).

| Vintage | Day-1 reserve | Realised net loss | Reserve ÷ realised |
|---|---|---|---|
| 2008 (recession) | $1.0M | $1.5M | 0.67 |
| 2013 (training) | $80.1M | $76.3M | 1.05 |
| **2014 (calibration year)** | **$136.3M** | **$136.9M** | **1.00** |
| 2015 (test) | $244.6M | $274.0M | 0.89 |

- **Scenario reserve (2015 engine book):**
  - Method: a 12-month forecast period, then 12 months of straight-line reversion to the historical level; weights 60/30/10.
  - Built on the engine's decision PD (price-aware, mean 11.8%), the PD it approved with [F-08]. On Stage 1 PD (mean 12.3%) the baseline would be $188.3M.
  - Baseline $181.5M (5.7% of funded), weighted **$202.6M (6.3%)**, severe $293.5M (9.1%).
  - Applying the severe scenario for the whole loan life with no reversion would need $387.1M.
- **Reserve vs profit:** in every grade the day-1 reserve is larger than the loan's expected profit (grade A: 2.4% vs 1.7% of funded; grade G: 22.7% vs 6.8%). A profitable loan still reduces reported earnings when it is booked, and riskier loans do so more.
- **Roll-forward:**
  - Quarterly table of reserve, provisions and charge-offs, from 2015 Q1 to 2019 Q4.
  - Total provisions ($224.5M) equal charge-offs plus the closing reserve.
  - Day-1 reserves were $181.5M, so the $43M shortfall appears as extra provisions in 2016–17. That is what an under-predicting PD model does to reported earnings.

## C. Fair Lending (proxy groups only)

The data has no race, sex or age. Results describe proxy groups: region, state, 3-digit zip, income band and credit-history length.

**Scope [F-12].** The 2015 checks cover only applicants Lending Club had already approved, so any gap created at Lending Club's own screening is invisible here. The rejected-applicant pool records FICO, DTI, amount, purpose and state but no income, so it is checked by region and state only.

| Check | Result |
|---|---|
| Approval-rate gaps, 2015 engine (adverse impact ratio, flag below 0.8) | No flags. Lowest: income Q1 0.85, credit history < 5 years 0.94, state 0.94, zip3 0.94, region 0.99 |
| Approval-rate gaps, 2013 expansion [F-12] | Region 0.88–1.00. By state, **25 of 39 states fall below 0.8** (lowest WV 0.64), because overall approval is only 17.6% and small differences in credit mix become large ratios. The shared model has no state input; after credit mix (each applicant's FICO band × DTI band × purpose cell) state ratios are **0.95–1.08**. The gaps come from applicants' credit profiles, which a compliance review would need to accept as business-justified |
| Calibration by group (flag: gap > 2 pts and CI excludes 0) | **13 states and 15 zip3 areas flagged.** Most are under-predicted, so the model is lenient there (AR −5.2 pts, OK −4.3, LA −3.8). Over-predicted, so applicants are penalised: NH +3.8, OR +3.5, SC +2.8, WA +2.5 |
| PD gap after credit controls | Small but still significant for some states (NY +0.4 pts vs CA, MA −0.9). State isn't an input, so this is geography reaching the model through correlated features |
| State as a model input [S1-19] | Production (no state) vs a retrain with state: AUC 0.6838 vs 0.6843; realised NPV $75.7M vs $76.0M; 12,776 decisions differ; lowest state approval ratio **0.94 vs 0.84**; states miscalibrated 13 vs 11 (mean gap 1.8 vs 1.6 pts). State was removed: even approval rates are worth $0.2M and slightly less accurate state-level calibration |
| Credit age as an age proxy | Pass. With the three credit-age features combined, the longest histories lower PD. On its own, `months_of_credit_history` looks like it penalises long histories, which is misleading because the effect is split across correlated features |
| Joint applications (marital-status proxy) | Not testable: 239 in 2015, none in the training years |
| Reason-text consistency [S5-F1] | **100%** of 77,118 feature reasons on 2015 declines match `reason_text`. The old fixed texts would have stated 1,514 backwards (e.g. "High use of bankcard credit" for an applicant with low use). 97.0% of reasons sit on the model's risky side of the median; bankcard use (36%) is risky at both ends |
| Independent side check [F-07] | Each text is read back to the side it claims and compared with a side worked out without the engine: the monotone constraint for FICO, DTI and amount, otherwise the value against the 2014 median. **100%** agree on 73,254 directional reasons for 2015 declines and 203,321 for expansion declines (3 have a missing value and correctly get the neutral text). For monotone reasons the value is also past the 2014 median 98.6% of the time (2015) and 87.6% (expansion), where a FICO near 700 still sits below the model's average rejected applicant |

**Fairness monitoring for the serving project [F-12]:** monthly, on live decisions:
- adverse impact ratio by region, state and 3-digit zip, raw and after credit mix;
- calibration by state and zip3 (mean PD vs realised default rate as loans mature), flagging gaps over 2 points with a CI excluding 0;
- the reason-text side check on every decline;
- applicants turned away before scoring (validation errors, hard rules) by region, since the 2015 checks here can't see them.

## Limitations

- **Card losses stand in for Lending Club losses.** Multipliers are applied uniformly, whereas a real recession hits risky borrowers and some regions harder.
- **The limit compares like with unlike:** a realised baseline default rate scaled by a ratio of model PDs.
- **CECL simplifications:** the reserve is based on loss rates, not cash flows; charge-off timing comes from the last payment date; scenario weights are an assumption.
- **Fair-lending results cover proxy groups only.** Removing state doesn't remove geography: zip3 calibration gaps remain because other features carry regional information.
- **The overlay is a management choice,** not a fitted parameter. 2015 shows it would have helped; that can't be known in advance.

## Outputs (`artifacts/stage5/`, gitignored)

`scenarios.json` (scenario inputs, sources, CECL settings), `stress.parquet`, `cecl_vintage.parquet`, `fairness.parquet`, `with_state_pd_model.joblib` (comparison only) and `metrics.json`.

## How to Run

Run Stages 1–4 first. `stage5-risk.ipynb` downloads the public FRED series once to `data/extra_datasets/macro/`, then runs in about a minute. The notebook is generated by `tools/build_nb5.py`.
