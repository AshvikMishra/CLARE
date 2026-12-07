# CLARE Stage 5 — Recession Stress, CECL and Fair-Lending Walkthrough

Dec 7, 2026 · @Ashvik Mishra

## The big picture

Stage 5 tests the Stage 4 engine the way a bank's risk team and a regulator would. It asks three questions:

1. **What does a recession do to the book?**
2. **How much must be reserved for lifetime losses, and was that estimate right?**
3. **Do decisions show unexplained gaps across groups?**

The answers:
- **Recession.** A 2008-style recession turns the 2015 engine book from **+$121.5M to −$74.7M** expected NPV. In hindsight, planning for a mild recession would have cost nothing in 2015.
- **Reserve.** The CECL day-1 reserve for 2014 loans came within **0.4%** of what they actually lost.
- **Fairness.** No proxy group falls below the four-fifths approval-rate line in 2015. In the 2013 expansion pool many states do, but credit mix explains the gaps (adjusted ratios 0.95–1.08).

Three findings were fed back into the engine:
- state was removed from the PD models;
- reason texts now depend on the applicant's own value;
- a downturn overlay is available as an option.

The PD model has **no economic inputs**. It predicts default under the conditions of 2007–14, so it can't "know" a recession is coming. Every downturn here is applied from outside as a scenario: a multiplier on PD, an add-on to LGD and a slower prepayment curve.

### The approach in three parts

1. **A. Recession stress.**
   - Try to size recessions from unemployment. That fails: unemployment explains too little.
   - Measure scenarios instead from 40 years of Federal Reserve card-loss data.
   - Apply them to the 2015 book and the 2013 expansion, and work out what policy would keep each within the default-rate limit.
2. **B. CECL (lifetime expected credit loss).**
   - Compute the reserve a US lender must book on day one.
   - Backtest it against each vintage's realised losses.
   - Weight it across scenarios and roll it forward quarter by quarter.
3. **C. Fair lending.**
   - Measure approval-rate gaps and calibration gaps across proxy groups (region, state, zip, income, credit-history length).
   - Test what state adds to the model, check credit age as an age proxy, and check that every decline reason matches the applicant's data.

### Four design rules

1. **No setting is fitted on 2015.** Scenarios come from FRED history and Lending Club's 2007–14 loans; CECL settings from 2007–14 and Stage 1–3 inputs. 2015 is only used to see what each choice would have done.
2. **Measure severity, don't assume it.** Scenario multipliers are read off real recessions in card losses, and cross-checked against Lending Club's own 2007–08 loans.
3. **Report what can't be fixed; fix what can.** Regional concentration and proxy-only fairness are reported as limits. Wrong-way reason texts and state as an input were fixed and the pipeline re-run.
4. **Proxies are named as proxies.** The data has no race, sex or age. Every fairness result is about a stand-in group, and says so.

### Where Stage 5 sits in CLARE

| Input or output | What it is | Source |
| --- | --- | --- |
| Stage 1 scored loans | PD for every 2007–15 loan; `addr_state` and `zip_code` kept for monitoring | `artifacts/scored_loans.parquet` |
| Stage 3 economics | LGD 0.897, default timing f(k), payoff timing g(T), `PricedPD` | `artifacts/stage3/policy.json`, `priced_pd.joblib` |
| Stage 4 decisions | 2015 engine decisions and 2013 expansion decisions, with reasons | `artifacts/stage4/decisions_2015.parquet`, `expansion_2013.parquet` |
| FRED series | State and national unemployment; card charge-off rate | `data/extra_datasets/macro/` (downloaded once, gitignored) |
| Stage 5 outputs | Scenarios, stress tables, CECL vintages, fairness tables, metrics | `artifacts/stage5/` |
| Engine changes | `pd_overlay`, direction-aware reasons; state removed from Stages 1–2 | `clare/engine.py`, `clare/reasons.py`, `clare/features.py`, `clare/rejects.py` |

The next project serves the engine as an API with drift monitoring. Stage 5 is the last modelling stage.

## Primer

Stage 3's primer covers E[NPV], LGD and the risk limit. Stage 4's covers routes, risk-based pricing and reason codes. This section adds stress testing, CECL and fair lending.

### Stress testing

A **stress test** asks what a book would earn and lose under a specified bad economy. Banks run them for regulators (CCAR/DFAST in the US) and for their own limits. There are two common ways to build a scenario:
- **Satellite model:** regress default on a macro variable such as unemployment, then plug in a shock. It needs the macro variable to explain losses well.
- **Loss-history multiplier:** measure how much losses rose in past recessions, then apply that ratio. It's simpler and more robust, but uniform: every loan's PD is scaled by the same factor.

Stage 5 tried the first and used the second (A1–A2).

### CECL

**CECL** (Current Expected Credit Loss, US GAAP ASC 326, in force since 2020–23) requires a lender to book a reserve (the "allowance") for the **whole lifetime** expected loss of a loan on the day it's made. The older rule only reserved for losses already incurred. Three consequences:

- A profitable loan still reduces reported earnings when it's booked: the reserve hits the P&L now, the interest arrives later.
- The forecast must cover a **reasonable and supportable** period, then **revert** to historical loss levels. Stage 5 uses 12 months of forecast and 12 months of straight-line reversion.
- If losses come in above the reserve, the shortfall shows up later as extra **provisions**. A model that under-predicts PD makes future earnings worse than planned.

### Fair lending

US fair-lending law (ECOA / Regulation B, the Fair Housing Act) bans discrimination on protected characteristics: race, sex, age, national origin, marital status and others. Two kinds count:
- **Disparate treatment:** using a protected characteristic, or an obvious stand-in for one, directly.
- **Disparate impact:** a neutral-looking rule that falls much harder on a protected group without business justification. The common screen is the **four-fifths rule**: a group's approval rate below 80% of the best group's is a red flag.

Geography is the classic stand-in: **redlining** was declining whole neighbourhoods. A model that prices state or zip can reproduce it.

### Terms

| Term | Meaning | In this project |
| --- | --- | --- |
| Scenario | A specified bad economy applied as PD multiplier, LGD add-on and payoff curve | Baseline, mild, severe, cross-check |
| Satellite model | A regression linking default to a macro variable | logit(default) on logit(PD) + state unemployment + year effects |
| u_life | The borrower's state unemployment averaged over months 1–24 on book | From FRED `{ST}UR` |
| Clustered standard error | An SE that allows errors to be correlated within a group | Clustered by state |
| `CORCCACBS` | US credit-card charge-off rate, all commercial banks, quarterly | FRED; 1985–2025 |
| Episode multiplier | Worst recession vintage's 3-year loss rate ÷ the pre-recession average | Mild × 1.23 (2001), severe × 2.02 (2008–09) |
| Stressed default rate | Baseline rate × (Σ stressed PD ÷ Σ baseline PD) | Compared with the fixed limit |
| Stressed PD ceiling | The loosest PD cut on baseline PD keeping the stressed default rate within the limit | Mild 0.205, severe 0.105 |
| Recession policy | Approve only if E[NPV] > 0 under a scenario | Measured on realised 2015 |
| Downturn overlay | `EngineConfig.pd_overlay`: a multiplier on the decision PD | × 1.2 documented, 1.0 by default [S5-F3] |
| Day-1 reserve (allowance) | Σ PD × LGD × EAD over the loan's life, undiscounted | Loss-rate method |
| Charge-off lag | Months from the last payment to charge-off | 5 (about 150 days past due) |
| Reasonable and supportable (R&S) period | How long a scenario forecast is applied | 12 months |
| Reversion | Straight-line return to the historical loss level after the R&S period | 12 months |
| Roll-forward | Opening reserve + provision − charge-offs = closing reserve, by quarter | 2015 Q1 to 2019 Q4 |
| Provision | The P&L charge that tops the reserve up | Closing − opening + charge-offs |
| Adverse impact ratio (AIR) | A group's approval rate ÷ the highest group's | Flag below 0.8 |
| Calibration gap | Group mean PD − group default rate | Positive = over-predicted = penalised |
| Controlled PD gap | Group effect on logit(PD) after FICO, DTI, income and amount | OLS, PD points at the mean |
| Proxy group | A stand-in for a protected group | Region, state, zip3, income band, credit-history length, joint |
| Reason reference | 2014 median of each numeric feature | Picks a reason's "high" or "low" text [S5-F1] |

### Worked example: one loan in three economies

A $10,000, 36-month loan at 13% with a baseline PD of 15% (band 12–16%):

| Scenario | PD | LGD | Payoff curve | EAD | EL | E[NPV] |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 15.0% | 0.897 | 2007–13 | $5,506 | $741 | **+$467** |
| Mild | 18.5% | 0.947 | 2007–13 | $5,506 | $962 | **+$245** |
| Severe | 30.3% | 0.947 | 2007–08 (slower) | $5,506 | $1,581 | **−$335** |

The same loan is comfortably profitable in a normal year, half as profitable in a mild recession and loss-making in a severe one. Its CECL day-1 reserve is the baseline EL, **$741**: more than its whole expected profit of $467. The appendix shows the scenario reserve for this loan.

## Code map

Stage 5 adds four modules to `clare/` and changes four. The notebook `stage-5/stage5-risk.ipynb` uses them.

| Module | What it holds | Key functions and constants |
| --- | --- | --- |
| `clare/macro.py` (new) | FRED download and caching; unemployment over a loan's life; recession multipliers | `download_macro()`; `load_state_unemployment()`; `load_national()`; `u_life()`; `historical_shock()`; `loss_episode_multiplier()`; `MACRO_DIR` |
| `clare/stress.py` (new) | Satellite model, scenarios, stressed economics, stressed ceilings | `SatelliteModel`; `Scenario`; `stress_pd()`; `stressed_economics()`; `tightest_ceiling()` |
| `clare/cecl.py` (new) | Realised losses, vintage curves, expected-loss matrix, scenario reserve, roll-forward | `realised_losses()`; `vintage_loss_curves()`; `expected_loss_matrix()`; `scenario_weights()`; `allowance()`; `rollforward()`; `RS_MONTHS`; `REVERSION_MONTHS`; `CHARGEOFF_LAG` |
| `clare/fairness.py` (new) | Proxy groups and the fairness checks | `proxy_groups()`; `adverse_impact()`; `calibration_by_group()`; `controlled_pd_gap()`; `retrain_pd()`; `shap_matrix()`; `shap_by_value()`; `reason_consistency()`; `CENSUS_REGION` |
| `clare/engine.py` (changed) | Downturn overlay; reason reference | `EngineConfig.pd_overlay`; `EngineConfig.reason_reference`; `DecisionEngine._overlay()` |
| `clare/reasons.py` (changed) | Direction-aware texts | `REASON_TEXT_DIRECTIONAL`; `MONOTONE_RISKY_SIDE`; `reason_side()`; `reason_text(feature, value, reference)` |
| `clare/features.py`, `clare/rejects.py` (changed) | State removed from both PD models [S1-19] | `addr_state` dropped and kept as a passthrough column; `SHARED_CATEGORICAL = ["purpose_group"]` |

### How the pieces connect

- **`macro.py`** fetches each FRED series as CSV from `fredgraph.csv?id=...` and caches it under `data/extra_datasets/macro/`; only series IDs are sent.
  - `forward_average()` reverses the series to average the *next* 24 months for each issue month.
  - `u_life()` looks up each loan's state and issue month in that table.
  - `loss_episode_multiplier()` takes the charge-off series, averages the next 12 quarters for each candidate vintage, picks the worst vintage and divides by the base-period average.
- **`SatelliteModel`** fits an unpenalised `LogisticRegression` on logit(PD), u_life and year dummies (plus state dummies in the robustness version). It then computes **cluster-robust sandwich SEs** by hand: H⁻¹ B H⁻¹, where B sums the score vectors within each state.
- **`Scenario`** is a dataclass: name, PD multiplier, LGD add-on, slow-prepay flag and source text. `stress_pd()` applies the multiplier (capped at 0.99). The `du` path through the satellite model is kept but unused.
- **`stressed_economics()`** reruns Stage 3's `loan_economics` with a stressed PD, LGD and payoff curve. Default timing f(k) stays keyed to the **baseline** PD band, so a stressed loan defaults when it would have, just more often.
- **`tightest_ceiling()`** scans PD ceilings from 0.02 to 1.0 in 0.005 steps. At each ceiling it computes the stressed default rate of the loans under it, and returns the loosest ceiling that stays within the limit.
- **`cecl.expected_loss_matrix()`** builds a loans × 40 matrix of expected loss by month on book: PD × f(k) × LGD × balance at k. It is shifted right by `CHARGEOFF_LAG − 1` columns so expected losses are booked in the same month as realised ones (last payment + 5).
  - `allowance()` multiplies it by `scenario_weights()`: the multiplier for months 1–12, a straight line back to 1 over months 13–24, then 1.
- **`cecl.rollforward()`** values the reserve at each quarter end. For each live loan the reserve is its remaining expected loss divided by its **survival probability**: the chance it hasn't defaulted or prepaid yet. Without that division, early payoffs would release reserve that the remaining loans still need. Charge-offs are realised net losses dated at charge-off. The provision is the balancing item.
- **`fairness.proxy_groups()`** builds region (Census), state (states with < 1,000 loans pooled), top-30 zip3, income quintile (edges from 2014), credit-history band and joint/individual.
  - `adverse_impact()` and `calibration_by_group()` drop groups under 500 loans.
  - `controlled_pd_gap()` is OLS of logit(PD) on standardised controls plus group dummies, dropping rows with missing controls.
- **`retrain_pd()`** refits Stage 1 with a changed feature list (same XGBoost settings, monotone constraints and sigmoid calibration on 2014). Stage 5 uses it to add state back for comparison.
- **`shap_matrix()`** returns SHAP per raw feature. `shap_by_value()` averages the combined SHAP of chosen features by decile of another. `reason_consistency()` checks whether each reason's applicant sits on the model's risky side of the median; the direction is the sign of the SHAP–value rank correlation.
- Tags such as `[S5-01]`, `[S5-F1]` and `[S1-19]` point to decisions in `docs/stage5-risk-PRD.md` and `docs/stage1-changes-PRD.md`.

## Notebook walkthrough

The notebook has 28 cells (14 markdown, 14 code) and runs in about a minute once the FRED data is cached. Each part below gives what the cell does, the code behind it, why, and what it printed on the last run.

The flow: load Stage 1–4 outputs and FRED → A1 unemployment model (finding) → A2 scenarios → A3 stressed books → A4 policy response → A5 overlay → B1 reserve backtest → B2 scenario reserve and roll-forward → C1 group gaps → C2 controlled gap → C3 state as input → C4 age proxy and reasons → acceptance → save.

### Cell 0: title and scope

Markdown only. It lists the three parts (A, B, C) and states the key point: the PD model has no economic inputs, so recessions are applied as scenarios.

### Cell 1: setup and loading

- Loads Stage 1's scored loans and splits; the Lending Club Jan–Oct 2013 book (the expansion's comparison book); Stage 3's `policy.json` and `PricedPD`; and Stage 4's 2015 decisions and 2013 expansion. It asserts that the Stage 4 rows line up with the 2015 test set.
- Downloads the FRED series if they aren't cached.
- Output: **2015 engine book: 250,879 of 283,026 loans · 2013 expansion: 26,824 approved rejects · Lending Club Jan–Oct 2013 book: 78,435.**

### Cells 2–3: A1, does unemployment explain defaults? (finding)

The plan was a satellite model fitted on all 2007–15 loans:

```python
scored["u_life"] = u_life(scored["issue_date_parsed"], scored["addr_state"], state_u)
sat = {name: SatelliteModel().fit(scored["pd"], scored["u_life"], scored["year"], scored["default_flag"],
                                  scored["addr_state"], state_effects=fe) ...}
```

- **Year effects** absorb Lending Club's changing underwriting, so c is identified from differences between states in the same year. A version with **state effects** too identifies c from changes within a state over time.
- **Shocks** come from national unemployment: the worst rise in the average over a loan's first 24 months. That is **+1.36 pts** for 2001 and **+3.35 pts** for 2008–09.

| Model | c (per pt of unemployment) | 95% CI | PD × for 2001 shock | PD × for 2008–09 shock |
| --- | --- | --- | --- | --- |
| Year effects | 0.036 | 0.006 – 0.065 | 1.04 | 1.11 |
| Year + state effects | 0.042 | 0.013 – 0.072 | 1.05 | 1.13 |

- **c is significant but small.** A 2008-sized rise moves PD by 11–13%. Card losses actually doubled (× 2.02, A2).
- **Why so small:** year effects absorb the national swing together with Lending Club's underwriting changes. Only state-to-state differences are left, and those are modest.
- **The industry check agrees.** Over 1985–2026, card charge-off log-odds regressed on unemployment give a slope of 0.076 and **R² = 0.13**. The scatter plot shows why: 2008 was also a housing and credit-supply shock, and in 2020 stimulus cut losses while unemployment hit 13%.
- The coefficient on logit(PD) is 1.11 (> 1): Stage 1 PDs are slightly too compressed, the same squeeze Stage 3 found by grade.
- Before state was removed from Stage 1, c with year effects was 0.009 and not significant: state in the PD absorbed part of the state-level variation. The conclusion is the same either way.

**Finding:** unemployment can't size a recession here, so scenarios come from loss history [S5-01]. The model stays in the notebook as a reported result.

### Cells 4–5: A2, scenarios

```python
EP = {"2001": loss_episode_multiplier(co, "1997-01-01", "2000-12-31", "2000-01-01", "2002-12-31"),
      "2008-09": loss_episode_multiplier(co, "2005-01-01", "2007-12-31", "2006-01-01", "2009-12-31")}
```

For each recession, find the vintage (issue quarter) whose next 12 quarters had the highest average card charge-off rate, and divide by the pre-recession average:

| Episode | Base period, avg loss rate | Worst vintage | Its 3-year loss rate | Multiplier |
| --- | --- | --- | --- | --- |
| 2001 | 1997–2000, 4.84% | Q3 2001 | 5.96% | **× 1.23** |
| 2008–09 | 2005–07, 4.12% | Q4 2008 | 8.33% | **× 2.02** |

**Lending Club's own vintages** (Stage 1 PD; 2007–13 are training years):

| | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Loans | 251 | 1,562 | 4,716 | 8,466 | 14,101 | 43,470 | 100,422 | 162,570 | 283,026 |
| Default rate | 17.9% | 15.8% | 12.6% | 9.9% | 10.6% | 13.6% | 12.3% | 13.7% | 14.9% |
| Mean PD | 15.5% | 13.7% | 12.2% | 12.0% | 11.7% | 14.1% | 13.0% | 13.7% | 13.8% |
| Actual ÷ predicted | 1.15 | 1.16 | 1.04 | 0.83 | 0.91 | 0.97 | 0.95 | 1.00 | 1.08 |
| LGD | 0.914 | 0.939 | 0.930 | 0.925 | 0.927 | 0.909 | 0.886 | 0.886 | 0.893 |

- **Cross-check:** 2007–08 loans defaulted **1.21×** as much, relative to prediction, as 2012–13 loans, even though they were training data. That lands between the mild and severe card multipliers.
- **LGD:** 0.939 for 2008 vs 0.886 for 2013, **+5.3 pts**, so every stressed scenario adds 5 pts.
- **Prepayment:** loans repaid in 2007–08 paid off later (mean payoff month **29.1 vs 26.5**; full term 54.2% vs 39.4%). Slower prepayment keeps more balance at risk for longer, so the severe scenario uses that curve.

| Scenario | PD | LGD add | Slow prepay | Source |
| --- | --- | --- | --- | --- |
| Baseline | × 1.00 | — | No | Stage 3 economics (2007–13) |
| Mild | × 1.23 | +5 pts | No | 2001 card losses |
| Severe | × 2.02 | +5 pts | Yes | 2008–09 card losses; Lending Club 2008 LGD; 2007–08 payoff curve |
| Cross-check | × 1.20 | +5 pts | No | Lending Club 2007–08 actual ÷ predicted |

### Cells 6–7: A3, stressed books

Four books are valued under every scenario:
- the **2015 engine book**, using the price-aware PD and Lending Club's rate;
- the whole **2015 Lending Club book**;
- the **2013 expansion**, using the uplift PD and risk-based rate;
- the **combined Jan–Oct 2013 book**.

The default-rate limit is Lending Club's actual rate for that year, held fixed: a recession doesn't loosen the limit.

```python
dr15 = y15[m].mean() * p15[m].sum() / pd15[m].sum()     # realised baseline rate x PD ratio
```

| Book | Scenario | Default rate | Limit | Breach | EL | E[NPV] | Share of loans with E[NPV] ≤ 0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2015 engine book | Baseline | 13.9% | 14.9% | No | $181.5M | **$121.5M** | 0% |
| | Mild | 17.1% | 14.9% | Yes | $235.7M | $67.2M | 20% |
| | Severe | 28.1% | 14.9% | Yes | $387.1M | **−$74.7M** | 69% |
| | Cross-check | 16.7% | 14.9% | Yes | $229.9M | $73.0M | 18% |
| 2015 Lending Club book | Baseline | 14.9% | 14.9% | No | $230.0M | $113.6M | 11% |
| | Severe | 30.0% | 14.9% | Yes | $489.9M | −$137.4M | 72% |
| 2013 expansion | Baseline | 12.4% | 12.45% | No | $24.9M | $17.7M | 0% |
| | Mild | 15.3% | 12.45% | Yes | $32.3M | $10.2M | 0% |
| | Severe | 25.1% | 12.45% | Yes | $53.1M | −$9.0M | 81% |
| 2013 combined | Mild / severe | 15.3% / 25.1% | 12.45% | Yes | | | |

- **Every book breaks the limit in every stressed scenario,** including Lending Club's own. A limit set on a normal year can't hold through a recession without tighter approvals.
- **The engine book is more resilient than Lending Club's.** Under severe stress it loses $74.7M against Lending Club's $137.4M, because it already declines the worst loans.
- **The expansion holds up under mild stress** (+$10.2M, no loan loss-making) and loses $9.0M under severe stress.

**By grade (2015 engine book, $M):**

| | A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 15.58 | 37.16 | 41.11 | 21.07 | 5.84 | 0.66 | 0.10 |
| Mild | 9.36 | 22.81 | 23.24 | 9.85 | 1.86 | 0.06 | −0.01 |
| Severe | −6.21 | −13.93 | −23.53 | −20.17 | −8.95 | −1.63 | −0.31 |

Even grade A loses money under severe stress: its margins are thin, and a doubled PD with higher LGD wipes them out.

**Concentration:** the top 5 states (CA, TX, NY, FL, IL) hold **43.3%** of funded. A uniform multiplier assumes every state suffers equally; a regional downturn (oil states in 2015–16, say) would not.

### Cells 8–9: A4, policy response

Two ways to respond to each scenario, both judged on **realised** 2015 cash flows:

1. **Stressed PD ceiling.** `tightest_ceiling()` finds the loosest cut on baseline PD that keeps the stressed default rate within 14.9%.
2. **Recession policy.** Approve only loans with E[NPV] > 0 under the scenario (hard-rule declines stay declined).

| | Mild | Severe | Cross-check |
| --- | --- | --- | --- |
| PD ceiling | 0.205 | 0.105 | 0.220 |
| Loans kept / dropped | 223,261 / 27,618 | 124,435 / 126,444 | 230,107 / 20,772 |
| Expected NPV given up | $11.1M | $65.6M | $7.8M |
| **Realised NPV given up** | **−$3.6M (a gain)** | $22.5M | −$4.0M (a gain) |
| Recession policy: loans | 200,108 | 78,506 | 206,056 |
| Recession policy: realised NPV | **$76.2M** | $43.2M | $77.0M |
| Recession policy: default rate | **12.4%** | 9.2% | 12.6% |
| Expansion PD ceiling (2013 limit) | 0.141 | 0.090 | 0.144 |
| Expansion loans kept | 15,745 | 4,919 | 16,702 |

Headline engine for comparison: 250,879 loans, **$75.7M**, 13.9% default rate.

- **Hindsight (2015) [F-13]: planning for a mild recession was free in 2015.** These are what-ifs measured on 2015 outcomes, not settings that could have been chosen in January 2015. Either response drops loans that actually lost money: the ceiling *gains* $3.6M, and the recession policy earns $76.2M at a default rate 1.5 points lower.
- **Planning for a severe one is expensive.** It halves the book and gives up $22.5M (ceiling) or $32.5M (recession policy) of realised NPV.
- **Why mild caution paid:** 2015 loans performed worse than 2014 predicted (Stage 1 under-predicts 2015 by 7.1%), so a PD buffer corrected a real error. This is hindsight, which is why the overlay below is off by default.

### Cells 10–11: A5, downturn overlay [S5-F3]

The A4 results run outside the engine. A5 runs the **real Stage 4 engine** with `pd_overlay = 1.2` on 2015:

```python
eng_cfg = load_json("engine.json", STAGE4_DIR)
ovl = DecisionEngine.load(config=EngineConfig(**{**eng_cfg, "pd_overlay": 1.2})).decide_batch(
    test, "full", rate=test["int_rate"], installment=test["installment"], reasons=False)
```

| | Headline (overlay 1.0) | Overlay × 1.2 |
| --- | --- | --- |
| Loans approved | 250,879 | 217,254 |
| Default rate | 13.9% | **12.9%** |
| Realised NPV | $75.7M | **$77.4M** |

- The overlay multiplies whichever PD the engine decides on (price-aware, Stage 1 or uplift, and the uplift stress PD) before pricing, the stress test and the ceilings. It matches Stage 3's PD × 1.2 stress test exactly ($77.4M).
- **Why × 1.2:** it comes from pre-2015 evidence. Lending Club's 2007–08 loans defaulted 1.21× the model's prediction (relative to 2012–13), and the model has under-predicted every out-of-time year (2014 at 1.00× after calibration, 2015 at 1.08×).
- **Why off by default:** the 2015 gain is visible only in hindsight. Turning it on is a management decision for a downturn, recorded in `engine.json`. It's not a fitted parameter.

### Cells 12–13: B1, vintage loss curves and day-1 reserve backtest

```python
el = expected_loss_matrix(d, d["pd"], F_BY_BAND, LGD)     # loans x 40 months, losses at charge-off
```

- **Realised net loss** = exposure at default (funded − principal repaid) − net recoveries (recoveries − collection fees), dated at charge-off: last payment + 5 months.
- **Day-1 reserve** = Σ PD × f(k) × LGD × balance at k, using Stage 1 PD, undiscounted.
- The **loss-curve plot** shows cumulative net loss by month on book for each vintage from 2008 to 2015. The 2008 and 2015 curves are drawn heavier: 2015 ends at 7.6% of funded, above 2013–14 (6.0–6.7%).

| Vintage | Sample | Funded | Day-1 reserve | Realised net loss | Reserve ÷ realised | Reserve % funded | Loss % funded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2008 | train | $13.5M | $1.0M | $1.5M | 0.67 | 7.4% | 11.1% |
| 2009 | train | $46.3M | $2.8M | $3.8M | 0.75 | 6.1% | 8.1% |
| 2010 | train | $81.0M | $4.7M | $4.5M | 1.06 | 5.8% | 5.5% |
| 2011 | train | $132.5M | $7.3M | $6.8M | 1.08 | 5.5% | 5.1% |
| 2012 | train | $507.7M | $35.4M | $36.4M | 0.97 | 7.0% | 7.2% |
| 2013 | train | $1,272.1M | $80.1M | $76.3M | 1.05 | 6.3% | 6.0% |
| **2014** | **calibration year** | $2,046.0M | **$136.3M** | **$136.9M** | **0.996** | 6.7% | 6.7% |
| 2015 | test | $3,624.3M | $244.6M | $274.0M | 0.893 | 6.8% | 7.6% |

- **2014 is the clean check:** Stage 1's calibrator was fitted on 2014's default rate, but not on its loss amounts or timing. The reserve lands within 0.4%.
- **2015 is 11% short.** The out-of-time vintage deteriorated (14.9% default rate against 13.8% predicted).
- **2008 is 33% short, even in training.** A recession vintage loses far more than an average-conditions model reserves. That is the case for scenario reserves (B2).

### Cells 14–15: B2, scenario-weighted reserve, reserve vs profit, roll-forward

**Scenario reserve (2015 engine book, $3.21bn funded).** The reserve uses the PD the engine approved with: the price-aware PD at Lending Club's rate, mean 11.8% [F-08]. The B1 vintage backtest stays on Stage 1 PD, the only PD every vintage has. On Stage 1 PD (mean 12.3%) the baseline would be $188.3M.

```python
PD_B = d4.loc[APPR15, "pd"]                                              # decision PD [F-08]
el_b, P_b = expected_loss_matrix(B, PD_B, F_BY_BAND, LGD, band_pd=B["pd"], return_pd_matrix=True)
res[name] = allowance(el_b * (LGD + sc.lgd_add) / LGD, sc.pd_mult)      # multiplier months 1-12, revert 13-24
res["weighted"] = sum(WEIGHTS[k] * res[k] for k in WEIGHTS)              # 60 / 30 / 10
```

| Reserve | Amount | % of funded |
| --- | --- | --- |
| Baseline | $181.5M | 5.65% |
| Mild | $214.6M | 6.68% |
| Severe | $293.5M | 9.13% |
| **Weighted (60/30/10)** | **$202.6M** | **6.30%** |
| Severe for the whole life, no reversion | $387.1M | 12.04% |

- **Reversion matters a lot.** Only a quarter of a loan's expected loss is charged off in months 1–12 (because of the 5-month lag), and half in months 13–24. Reverting from month 13 cuts the severe reserve from $387.1M to $293.5M.
- The weights are an assumption, not an estimate. They are stated in `scenarios.json`.

**Reserve vs expected profit at origination (% of funded):**

| | A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Day-1 reserve | 2.4% | 4.6% | 7.3% | 10.7% | 13.6% | 18.8% | 22.7% |
| Weighted reserve | 2.7% | 5.1% | 8.2% | 11.9% | 15.3% | 21.1% | 25.5% |
| Expected NPV | 1.7% | 3.5% | 5.1% | 6.1% | 6.2% | 6.6% | 6.8% |

On the decision PD the reserve is lower for grades A–B and much higher for F–G than on Stage 1 PD (G: 22.7% vs 14.7%), because the price-aware PD corrects Stage 1's squeeze towards the middle.

In every grade the day-1 reserve exceeds the loan's whole expected profit. Under CECL, **growth reduces reported earnings in the year it happens**, and riskier growth does so more. A lender that doubles originations shows a worse P&L that year even if every loan is profitable.

**Roll-forward (baseline, $M):**

```python
roll = rollforward(B, el_b, P_b, quarters, g_t=G_T)       # 2015 Q1 .. 2019 Q4
```

| Quarter | Opening | Charge-offs | Provision | Closing | Live loans |
| --- | --- | --- | --- | --- | --- |
| 2015 Q1 | 0.0 | 0.0 | 38.1 | 38.1 | 49,872 |
| 2015 Q2 | 38.1 | 0.1 | 41.6 | 79.6 | 104,525 |
| 2015 Q3 | 79.6 | 1.8 | 46.1 | 123.9 | 165,220 |
| 2015 Q4 | 123.9 | 7.2 | 52.5 | 169.2 | 235,769 |
| 2016 Q1 | 169.2 | 15.8 | 0.8 | 154.2 | 223,760 |
| 2016 Q4 | 110.1 | 35.0 | 9.7 | 84.7 | 180,471 |
| 2017 Q1 | 84.7 | 33.6 | 10.5 | 61.6 | 161,419 |
| 2017 Q4 | 27.8 | 14.4 | 3.2 | 16.6 | 111,039 |
| 2018 Q4 | 1.1 | 1.9 | 0.8 | 0.1 | 3,449 |
| 2019 Q4 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |

(Selected quarters; the notebook prints all 20.)

- **2015 provisions ($178M) are the day-1 reserves for new loans.** The reserve peaks at $169M at the end of 2015, when all loans are booked.
- **2016–17 provisions ($40M) are the model's miss.** Charge-offs run ahead of the reserve as 2015 loans default more than predicted, and every quarter needs a top-up.
- **Reconciliation:** total provisions **$224.5M** = charge-offs $224.5M + closing reserve $0.00M (identity gap $0.00). Against $181.5M of day-1 reserves, that is a $43M shortfall recognised over the life of the book.
- The plot shows provisions and charge-offs as bars with the reserve balance as a line.

### Cells 16–17: C1, approval and calibration gaps by proxy group

```python
groups = proxy_groups(test, income_edges=inc_edges)        # income quintile edges from 2014
air_tables[col] = adverse_impact(APPR15, groups[col])
cal_tables[col] = calibration_by_group(test["pd"], y15, groups[col])
```

- **Joint applications** (a marital-status proxy): 239 in 2015 and none in the training years. Too few to test.

**Approval-rate gaps (2015 engine, flag below 0.8):**

| Grouping | Groups | Lowest AIR | Flagged |
| --- | --- | --- | --- |
| Region | 4 | 0.99 | 0 |
| State | 40 | 0.94 | 0 |
| Zip3 (top 30) | 30 | 0.94 | 0 |
| Income quintile | 5 | **0.85** (Q1: 79.8% vs Q5: 94.1%) | 0 |
| Credit history | 5 | 0.94 (< 5 years) | 0 |

- **Income is the largest gap and it's expected:** lower income means a higher DTI and a larger loan relative to income, which are legitimate risk factors. It is still above 0.8.
- **2013 expansion by region:** 0.88 (Midwest) to 1.00 (Northeast). Approval rates are low overall (16–18%), so ratios move more.
- **2013 expansion by state [F-12]:** 25 of 39 states (with at least 500 applicants) fall below 0.8; the lowest is WV at 0.64 (13.6% approved vs 21.3% in MA). With 17.6% approved overall, a 2-point difference in approval rate is already a 0.1 change in the ratio. The shared model has no state input, so the gap can only come from credit mix. The check: each applicant's expected approval is the approval rate of their FICO band × DTI band × purpose cell. Actual ÷ expected by state runs **0.95–1.08**, so the raw gaps come from applicants' credit profiles. Whether those factors are justified is a compliance judgement; the numbers are in `metrics.json`.
- **Scope [F-12]:** the 2015 checks cover only applicants Lending Club had already approved, so gaps created at Lending Club's own screening are invisible. Rejected applicants have no income field, so the expansion pool is checked by region and state only.

**Calibration by group (flag: |gap| > 2 pts and CI excludes 0):**

| Grouping | Most over-predicted | Most under-predicted | Flagged |
| --- | --- | --- | --- |
| Region | −0.4 pts | −1.6 pts | 0 |
| State | +3.8 pts (NH) | −5.2 pts (AR) | **13** |
| Zip3 | +2.1 pts | −4.1 pts | **15** |
| Income quintile | −0.7 pts | −1.6 pts | 0 |
| Credit history | −0.4 pts | −1.6 pts | 0 |

- **Under-predicted (the model is lenient there):** AR −5.2, OK −4.3, LA −3.8, MS −3.6, NV −3.2, NY −2.6, NJ −2.5, AL −2.5, MD −2.3.
- **Over-predicted (applicants are penalised):** NH +3.8, OR +3.5, SC +2.8, WA +2.5.
- Most flags are under-prediction: the whole 2015 vintage is under-predicted by 1.1 pts, so states with worse 2015 performance show up first. An over-predicted state means its applicants pay more and are approved less than their risk justifies. That is the fairness concern, and it is also lost business.

### Cells 18–19: C2, PD gap after controlling for credit risk

```python
C = pd.DataFrame({"fico": ..., "dti": ..., "log_income": ..., "log_amount": ...})
gap_tables = {col: controlled_pd_gap(test["pd"], C, groups[col]) for col in ["region", "state", "credit_history"]}
```

A group coefficient is the risk the model assigns to that group **beyond** FICO, DTI, income and amount, shown as PD points at the average PD. Prices are a fixed function of PD, so this is also the price gap.

| Grouping | Reference | Notable effects (PD points) |
| --- | --- | --- |
| Region | South | Northeast +0.15 (significant), Midwest −0.12, West −0.01 |
| State | CA | NY +0.43, NV +0.21; MA −0.93, OR −0.79, CO −0.73 |
| Credit history | 10–20 years | < 5 years +2.98, 5–10 years +0.77; 20–30 years −0.85, 30+ years −0.58 |

- **The model no longer uses state, yet state effects remain.** These are geography reaching the PD through correlated features: home ownership, balances, credit limits. They are now under 1 PD point. Before S1-19 the Northeast effect was +0.55 pts.
- **Credit history** has the expected shape: short histories are riskier and long ones safer. C4 checks that older histories are never penalised.

### Cells 20–21: C3, should state be a model input? (decided: no, S1-19)

The first run of this notebook compared Stage 1 with and without `addr_state`. Removing it cost little and narrowed state approval gaps, so state was removed from Stage 1 and Stage 2 and the pipeline was re-run [S1-19]. The cell now compares **production (no state)** against a **retrain with state** (`retrain_pd(train, val, add_categorical=["addr_state"])`, with a price-aware PD refitted on 2014):

| | Production (no state) | Retrained with state |
| --- | --- | --- |
| AUC / KS | 0.6838 / 0.2647 | 0.6843 / 0.2642 |
| Brier / decile ECE | 0.1200 / 0.0111 | 0.1200 / 0.0106 |
| Approved | 250,879 | 249,727 |
| Default rate | 13.91% | 13.85% |
| Realised NPV | $75.73M | $75.96M |
| Lowest state approval ratio | **0.94** | **0.84** |
| States miscalibrated | 13 | 11 |
| Mean \|state gap\| | 1.83 pts | 1.57 pts |
| Decisions that differ | — | 12,776 |

- **State is worth $0.23M (0.3%) and 0.0005 AUC.** In exchange it widens the worst state's approval gap from 0.94 to 0.84, near the 0.8 flag.
- **The cost of removing it is calibration:** without state the model can't learn that Arkansas defaults more than Oregon, so two more states are flagged. Those gaps are monitored, not priced.
- **The decision:** even approval across states is worth more than a fraction of a percent of NPV. It also removes the most obvious redlining channel. The first run (Stage 1 with state as production) gave the same picture: −$0.5M and 0.82 → 0.94.

### Cells 22–23: C4, age proxy and reason-code accuracy

**Credit age (an age proxy).** Reg B allows age-related inputs in a statistically sound system only if older applicants are not penalised. Credit age is spread across three correlated features: overall history, oldest revolving account and oldest instalment account. Their SHAP values are combined (30,000 sampled 2015 loans):

| Decile of credit history | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Months | 37–98 | 98–125 | 125–144 | 144–161 | 161–180 | 180–202 | 202–231 | 231–265 | 266–329 | 329–600 |
| Combined SHAP | −0.019 | −0.006 | +0.017 | +0.023 | +0.020 | +0.006 | −0.011 | −0.026 | −0.046 | −0.003 |
| `months_of_credit_history` alone | −0.081 | −0.032 | +0.005 | +0.023 | +0.037 | +0.029 | +0.022 | +0.023 | +0.022 | +0.084 |

- **Pass:** deciles 8–10 have combined SHAP ≤ 0. The longest histories lower PD.
- **The single feature is misleading.** On its own, `months_of_credit_history` looks like it penalises the longest histories (+0.084), but the oldest-account features carry the opposite effect. The three are correlated, and the model splits the effect between them. Checking one feature alone would wrongly fail the test.

**Reason-text consistency [S5-F1].** Every feature reason given to a 2015 decline is re-worded with `reason_text` from the applicant's value and the 2014 median stored in `engine.json`, and must match the text shown. This checks consistency, not correctness: it re-runs the engine's own function.

```python
n_match += reason_text(f, v, REF.get(f)) in given
n_old_wrong += (f in OLD_HIGH_TEXT) and (float(v) <= REF[f])
```

- **100.00% of 77,118 reasons** match. There are fewer than before (96,438) because 19,320 declines now lead with the engine reason "Offered interest rate too low for the risk" [F-14] and carry 2 feature reasons, not 3.
- **1,514** of them would have been stated backwards by the old fixed texts: "High use of bankcard credit" for low use, "High revolving balance" for a low balance, and so on.

**Independent side check [F-07].** Each shown text is read back to the side it claims (the "high" or "low" text from `REASON_TEXT_DIRECTIONAL`) and compared with a side worked out here without `reason_text`: the monotone constraint direction for FICO, DTI and amount (from `MONOTONE_CONSTRAINTS` and `SHARED_MONOTONE`), otherwise the applicant's value against the 2014 median computed from the data.

| Population | Directional reasons | Text states the right side | Value missing (neutral text) | Monotone reasons | Monotone value also past the 2014 median |
| --- | --- | --- | --- | --- | --- |
| 2015 declines | 73,254 | **100%** | 3 | 31,906 | 98.6% |
| 2013 expansion declines | 203,321 | **100%** | 0 | 203,321 | 87.6% |

The last column is information, not a test: a rejected applicant with a FICO near 700 is above the 2014 median of accepted loans but still below the model's average rejected applicant, so FICO can push their PD up.

**Model direction.** For each numeric reason, is the applicant on the model's risky side of the median? The direction is the sign of the rank correlation between the feature's value and its SHAP value.

| Feature | Times given | On the risky side | Model direction |
| --- | --- | --- | --- |
| `fico_range_high` | 17,716 | 95% | lower = riskier |
| `total_effective_income` | 12,445 | 100% | lower = riskier |
| `acc_open_past_24mths` | 11,394 | 100% | higher = riskier |
| `loan_amnt` | 8,159 | 100% | higher = riskier |
| `effective_dti_capped` | 6,031 | 100% | higher = riskier |
| `revol_bal` | 1,385 | 87% | lower = riskier |
| `bc_util` | 861 | **36%** | lower = riskier |
| `mo_sin_old_il_acct` | 643 | 62% | lower = riskier |

- **Weighted by use, 97.0%** of reasons sit on the model's risky side of the median.
- **Bankcard use is risky at both ends:** very low use means a thin or inactive file, and very high use means stretched credit. That is why a fixed "High use of bankcard credit" text was wrong 64% of the time, and why the text now follows the applicant's value.
- **FICO at 95%:** a rejected or declined applicant above the median FICO can still have FICO push PD up, because SHAP compares with the model's average, not the median. FICO is monotone, so the engine always says "Credit score too low" in that case (`MONOTONE_RISKY_SIDE`).

### Cells 24–25: acceptance criteria

All nine pass:

| Check | Result |
| --- | --- |
| Satellite model fitted and reported (clustered CI, state-effects robustness); scenarios measured from loss history and cross-checked | Pass |
| Stress results for all books and scenarios, with breach flags, stressed ceilings and costs | Pass: 20 book–scenario rows, 3 responses |
| CECL: 2014 day-1 reserve within ±10% of realised lifetime loss | Pass: 0.996 |
| CECL: loss curves, scenario-weighted reserve, reserve vs NPV, roll-forward reconciles | Pass: identity gap $0.00 |
| Fairness: approval and calibration gaps for every grouping; with-state model compared; age check run | Pass |
| Reason-text consistency: engine texts match `reason_text` (S5-F1) | Pass: 100% |
| Independent side check on 2015 and expansion declines [F-07] | Pass: 100% of 73,254 and 203,321 |
| Downturn overlay available as an engine option and measured (S5-F3) | Pass: $77.4M at × 1.2 |
| No scenario or CECL setting fitted on 2015 outcomes | Pass |

Breaches by book: every book breaches the limit under mild, severe and cross-check. That is a finding, not a failure.

### Cells 26–27: saving artifacts

`save_bundle(STAGE5_DIR, ...)` writes to `artifacts/stage5/` (gitignored; re-running the notebook recreates it):

| File | Contents |
| --- | --- |
| `scenarios.json` | Scenario definitions and sources, episode multipliers, unemployment shocks, Lending Club cross-check ratio, LGD add-on, CECL weights, R&S and reversion months, charge-off lag |
| `stress.parquet` | Default rate, limit, breach, EL, E[NPV] and loss-making share for every book × scenario |
| `cecl_vintage.parquet` | Funded, day-1 reserve, realised net loss and ratios by vintage |
| `fairness.parquet` | Every group's AIR and calibration row, in long format |
| `with_state_pd_model.joblib` | The comparison model with state (not used by the engine) |
| `metrics.json` | Satellite summaries, industry R², stress, response, CECL, reserves, roll-forward, fairness summaries, overlay, acceptance checks |

## Decision log

The design is in `docs/stage5-risk-PRD.md`. Decisions S5-01 to S5-03 were made during implementation; S1-19, S5-F1 and S5-F3 were follow-ups, implemented after review.

| Decision | Why | Evidence |
| --- | --- | --- |
| **S5-01:** scenarios from loss history, not the unemployment model | Unemployment implies × 1.11–1.13 for 2008; card losses doubled | Satellite c = 0.036; industry R² 0.13 |
| Uniform PD multipliers, + 5 pts LGD, slow prepayment in severe | Measured from FRED and Lending Club's own 2007–08 loans | Mild × 1.23, severe × 2.02, cross-check × 1.21 |
| Limit fixed at the normal year's default rate | A recession shouldn't loosen risk appetite | Every book breaches; ceilings show the cost |
| Policy response judged on realised 2015 | Shows what caution would actually have earned | Mild: +$3.6M from the ceiling |
| Loss-rate CECL, undiscounted, losses at charge-off | Matches how realised losses are measured; simplest defensible method | 2014: 0.996× |
| 12-month R&S + 12-month reversion; 60/30/10 weights | Common practice; weights are a stated assumption | Weighted reserve 6.3% |
| Roll-forward with prepayment survival | Without it, early payoffs release reserve the remaining loans need | Identity reconciles to $0.00 |
| **S5-02:** charge-off lag 5 months in expected losses | Expected and realised losses must land in the same month, or provisions turn negative | First version had negative provisions |
| Proxy groups only, named as proxies | No protected attributes in the data | All results labelled |
| Combine the three credit-age features for the age check | The effect is split across correlated features | Single feature fails misleadingly; combined passes |
| **S5-03:** reason-model direction from the SHAP–value correlation | The marginal default-rate direction is wrong for amount (larger loans go to safer borrowers) | 97.0% on the risky side |
| **S1-19:** remove state from Stages 1–2 | $0.2M (0.3%) for an approval ratio of 0.94 instead of 0.84 | C3 comparison |
| **S5-F1:** direction-aware reason texts, monotone features fixed | Texts must describe the applicant's data (Reg B: specific and accurate) | Independent side check 100%; 1,514 old texts backwards |
| **S5-F3:** `pd_overlay` option, off by default | A downturn lever justified before 2015; 2015 can't choose it | × 1.2: $77.4M at 12.9% |

## Known limitations

- **Card losses stand in for Lending Club losses.** Both are unsecured consumer credit, but Lending Club borrowers are not card borrowers, and the multipliers come from bank-wide aggregates.
- **Uniform multipliers.** A real recession hits risky borrowers, some industries and some regions harder. With 43% of the book in five states, a regional downturn could be worse than the uniform severe case for the same national loss rate.
- **The limit compares like with unlike.** The stressed default rate scales a realised baseline rate by a ratio of model PDs.
- **The policy response uses hindsight.** "Mild caution was free" is true of 2015, a year the model under-predicted. In a year the model over-predicts, the same caution would cost money.
- **CECL is simplified.**
  - It uses the loss-rate method, not discounted cash flows.
  - Charge-off timing comes from the last payment date (monthly payment history isn't in the data).
  - The scenario weights are an assumption.
  - Recoveries for 2014–15 are incomplete, which slightly overstates their realised losses.
- **Fairness covers proxy groups only.** Gaps for protected groups themselves can't be measured. Region and zip are rough stand-ins for race and national origin, and credit history for age.
- **Removing state doesn't remove geography.** 13 states and 15 zip3 areas are still miscalibrated, and small state effects remain through correlated features. They are monitored, not corrected.
- **Joint applications can't be tested** (239 in 2015, none in training).
- **The reason reference is the median, not the model's baseline.** Non-monotone features are worded by comparison with the 2014 median. That is accurate about the applicant's data, but not a counterfactual ("raise X by Y and you'd be approved").

## Questions to expect

**Why not just use an unemployment model like a bank would?** I built one. Over Lending Club's history, unemployment explains little beyond year effects: a 2008-sized rise implies only an 11–13% PD increase. Over 40 years of card data, unemployment alone explains 13% of the variation in losses. Banks' satellite models combine several macro variables (unemployment, house prices, rates, income) fitted on long internal histories, which this data doesn't have. Measuring severity directly from past recessions is the more honest choice.

**Isn't × 2.02 arbitrary?** It's measured. Card charge-offs for loans issued in Q4 2008 averaged 8.33% over three years, against 4.12% in 2005–07. The cross-check from Lending Club's own crisis loans (× 1.21) sits between mild and severe, which is consistent: those were small early vintages, not the worst ones.

**Why does every book breach the limit, including Lending Club's?** The limit is set at a normal year's default rate, and a recession raises default rates everywhere. The point is to show what it would cost to stay within the limit anyway (the stressed ceilings) and which book is more resilient. The engine book loses about half as much as Lending Club's under severe stress.

**Why not turn the overlay on if it earned more?** Because 2015 can't be used to choose a 2015 setting. Before 2015 there was evidence for some buffer (2007–08 loans defaulted 1.21× the prediction), so the option exists and is documented. Using it is a management call about the economy, which the model can't make.

**What is CECL and why does it matter for a lender like this?** A US lender must reserve the whole lifetime expected loss on day one. Here the reserve exceeds the expected profit in every grade, so fast growth lowers reported earnings even when every loan is profitable. And if the PD model under-predicts, the miss shows up years later as extra provisions ($43M for the 2015 book).

**Why is the 2014 reserve so accurate but 2015 is 11% short?** Stage 1's calibrator was fitted on 2014, so its average PD matches 2014's default rate. 2015 loans deteriorated beyond anything in the training data. The reserve shortfall equals the PD under-prediction (13.8% vs 14.9%), plus slightly worse loss severity.

**Doesn't removing state make the model worse?** Slightly. It loses 0.0005 AUC and $0.2M of 2015 NPV, and two more states are miscalibrated. In exchange the worst state's approval ratio goes from 0.84 to 0.94, and the most obvious redlining channel is gone. A lender would rather explain a small accuracy cost to its CFO than a geographic disparity to a regulator.

**If state isn't an input, why are there still state effects in C2?** Other features carry geography: home ownership, balances and credit limits vary by region. Removing a variable doesn't remove its correlates. The remaining effects are under 1 PD point and are monitored.

**How do you know the age check isn't hiding a problem?** The three credit-age features are combined because the model splits one underlying effect between them. With all three combined, the longest-history deciles have negative SHAP: they lower PD. The single-feature view shows the opposite only because the other two features carry the offsetting effect.

**Why did the reason texts need fixing?** The model treats some features as risky at both ends. Very low bankcard use signals a thin or inactive file. A fixed "High use of bankcard credit" text was wrong for 60% of the applicants it was given to. Adverse-action reasons must be specific and accurate, so each text now depends on the applicant's own value.

**What would you add with more data?** Protected attributes (or a BISG race estimate from surname and geography) for a real disparate-impact test; monthly payment histories for exact charge-off timing; regional scenarios; and a multi-variable satellite model fitted on a longer history.

## Appendix: calculations

Values not printed by the notebook were computed with `clare/stress.py`, `clare/cecl.py` and the saved artifacts (`policy.json`, `scenarios.json`): LGD 0.8974, f(k) by PD band, g(T), the 2007–08 payoff curve, 3% cost of funds, 1% servicing and a 6-month recovery lag. All values are current.

### Satellite model to PD multiplier

With mean PD p₀ = 13.6% (all 2007–15 loans), c = 0.0357 and a 2008 shock Δu = 3.35 pts:

```latex
p_s = \sigma\big(\text{logit}(p_0) + c\,\Delta u\big) = \sigma(-1.849 + 0.120) = 15.07\%, \qquad p_s / p_0 = 1.108
```

With c = 0.0423 (state effects) the multiplier is 1.13. The card-loss multiplier is 2.02.

### Episode multipliers

```latex
m = \frac{\text{mean charge-off rate over 12 quarters from the worst vintage}}{\text{mean rate over the base period}}
```

| Episode | Worst vintage | Numerator | Denominator | m |
| --- | --- | --- | --- | --- |
| 2001 | 2001-07-01 | 5.957% | 4.836% (1997–2000) | 1.232 → 1.23 |
| 2008–09 | 2008-10-01 | 8.333% | 4.123% (2005–07) | 2.021 → 2.02 |

Lending Club cross-check: mean of 2007–08 actual ÷ predicted (1.154, 1.158) ÷ mean of 2012–13 (0.966, 0.950) = 1.156 ÷ 0.958 = **1.21**.

### Worked example: one loan's CECL reserve

The $10,000, 13%, PD 15% loan from the primer (installment $336.94):

| Quantity | Value |
| --- | --- |
| Day-1 reserve = PD × LGD × Σ f(k) × balance(k) | **$741** (= baseline EL) |
| Share charged off in months 1–12 / 13–24 / 25–40 | 24.8% / 52.5% / 22.7% |
| Scenario weights, severe | 2.02 for months 1–12; 1.935, 1.85, 1.765 … for months 13–24; 1.0 from month 25 |
| Mild reserve (× 1.23 with reversion, LGD + 5 pts) | $873 |
| Severe reserve (× 2.02 with reversion, LGD + 5 pts) | $1,185 |
| Severe, no reversion = 741 × 2.02 × 0.947 ÷ 0.897 | $1,581 |
| Weighted = 0.6 × 741 + 0.3 × 873 + 0.1 × 1,185 | $825 |

The effective severe multiplier with reversion is 1,185 ÷ 741 = 1.60, not 2.02, because three-quarters of the loss falls after month 12.

### Stressed default rate

```latex
DR_s = DR_{base} \times \frac{\sum_i PD_{s,i}}{\sum_i PD_i}
```

2015 engine book, severe: 0.1391 × 2.02 = 0.281 (the cap at 0.99 doesn't bind). Mild: 0.1391 × 1.23 = 0.171.

### Figures derived from the notebook's tables

| Figure in this doc | Calculation |
| --- | --- |
| Severe stress: engine book loses half as much as Lending Club's | −74.7 vs −137.4 ($M) |
| Mild recession policy: 1.5 pts lower default rate | 13.91% − 12.44% |
| Severe recession policy gives up $32.5M | 75.73 − 43.16 |
| CECL 2014 within 0.4% | 136.346 ÷ 136.946 = 0.996 |
| 2015 provisions $178M; 2016–17 $40M | 38.1 + 41.6 + 46.1 + 52.5; 0.8 + 0.9 + 5.1 + 9.7 + 10.5 + 5.9 + 4.0 + 3.2 |
| $43M reserve shortfall | 224.5 − 181.5 |
| Income Q1 AIR 0.85 | 0.798 ÷ 0.941 |
| State is worth $0.23M (0.3%) | 75.96 − 75.73; ÷ 75.73 |
| Northeast +0.15 PD pts | coefficient 0.0126 × p̄(1 − p̄), p̄ = 0.138 |
| Reasons on the risky side, 97.0% | Σ (times given × share) ÷ Σ times given, all numeric reason features |

## Changes from the fixes PRD

The code review fixes ([docs/fixes-PRD.md](../docs/fixes-PRD.md)) were implemented on 2026-12-07, and Stages 2–5 were re-run. The stress, CECL backtest and 2015 fairness results did not change.

| Fix | What changed in Stage 5 |
| --- | --- |
| Reserve on the decision PD [F-08] | B2 uses the engine's price-aware PD: weighted reserve $210.3M (6.5%) → $202.6M (6.3%); shortfall $36M → $43M; grade G day-1 reserve 14.7% → 22.7% |
| Independent reason check [F-07] | A side check that doesn't use `reason_text`, on 2015 and expansion declines (100% on both). The old metric is renamed "reason-text consistency" |
| Fairness scope [F-12] | Expansion pool checked by state, with a credit-mix adjustment. The scope is stated, and the README lists what to monitor |
| Hindsight labels [F-13] | Policy-response results are labelled hindsight (2015) |
| Rate-driven reason [F-14, F-15] | 19,320 2015 declines now lead with "Offered interest rate too low for the risk", so fewer feature reasons are checked (77,118, was 96,438) |
| Builder and provenance [F-19, F-22] | The notebook is generated by `tools/build_nb5.py`; `provenance.json` records the Stage 4 output version it was built from |

