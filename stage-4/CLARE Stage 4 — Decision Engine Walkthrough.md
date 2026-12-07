# CLARE Stage 4 — Decision Engine Walkthrough

Dec 7, 2026 · @Ashvik Mishra

## The big picture

Stage 4 wraps Stages 1–3 into one call, `decide(applicant)`, which returns a complete credit decision: approve or decline, amount, rate, PD, EL, expected NPV and up to three reason codes. On the 2015 test year the engine reproduces Stage 3 exactly ($75.7M realised NPV against Lending Club's $67.3M). On Lending Club's 2013 rejected applicants it finds **26,824 loans (+34.2% on the Jan–Oct 2013 book) worth an expected $17.7M**, at the book's own default rate.

> **Updated 2026-12-07 (after Stage 5).** State was removed from the PD models [S1-19], reason texts became direction-aware [S5-F1] and the engine gained an optional `pd_overlay` [S5-F3]. All figures here are from the re-run; the "Changes after Stage 5" section lists what moved.

Stage 3 could only accept or decline a loan at the amount and price Lending Club had already set. Two kinds of applicant were out of its reach: an applicant with no Lending Club price, and an applicant Lending Club rejected. Stage 4 adds what those need: a **risk-based price**, a PD for every type of applicant, hard rules, an optional **loan-sizing** search and **reason codes**.

### The approach in three steps

1. **Build one pipeline.** Hard rules → PD → price → (optional) size → decision → reasons. Each step reuses an earlier stage: Stage 1 or 2 for PD, Stage 3 for the economics and the approval rule.
2. **Prove it matches Stage 3.** With Lending Club's rate given and sizing off, the engine must reproduce Stage 3's 2015 decisions loan for loan.
3. **Use it on what Stage 3 couldn't do.** Price and decide 152,790 in-policy rejected applicants from 2013, and measure what offering smaller loans would do on 2015.

### Four design rules

1. **One engine, the same answer every way it is called.** `decide()` for one applicant and `decide_batch()` for a backtest run the same code, and both match Stage 3 when given the same inputs. Nothing is re-implemented for the notebook.
2. **Price to the book's return, not to break-even.** A rejected applicant has no price, so the engine sets the lowest rate that earns what the existing book earns (a 4.45% expected return), capped at the highest rate Lending Club charged.
3. **Never take more risk than the book.** The Stage 3 risk limit carries over: approving rejected applicants must not push the combined book's default rate above Lending Club's. Rejected applicants must also stay profitable if their PD is 20% higher than Stage 2 predicts.
4. **Report what can't be validated as a range, not a headline.** Loans made smaller and loans to rejected applicants were never observed. Sizing is reported as a range and kept out of the headline; expansion is reported as expected, with a stress case.

### Where Stage 4 sits in CLARE

| Input or output | What it is | Source |
| --- | --- | --- |
| Stage 1 PD model | Calibrated PD from the full application (67 features; no geography) | `artifacts/pd_model.joblib` |
| Stage 2 uplift model | PD for rejected applicants from 4 shared features, × k = 1.732 | `artifacts/stage2/ri_model.joblib` |
| Stage 2 rejected applicants | 152,790 in-policy rejects from Jan–Oct 2013 (the expansion pool) | `artifacts/stage2/scored_rejects.parquet` |
| Stage 3 price-aware PD and economics | `PricedPD`; LGD, default timing f(k), payoff timing g(T), PD_max | `artifacts/stage3/priced_pd.joblib`, `policy.json` |
| Stage 3 decisions | The primary policy's 2014 and 2015 decisions, for the hurdle and the consistency check | `artifacts/stage3/decisions.parquet` |
| Engine settings | Hurdle, rate cap, hard rules, stress, PD ceilings, sizing flag, PD overlay, reason reference medians | `artifacts/stage4/engine.json` (new) |

Stage 5 takes the engine as given and tests it under recession scenarios, for lifetime-loss reserves and for fairness. Three of its findings were fed back into the engine.

## Decision engine primer

Stage 1's primer covers PD and calibration, Stage 2's covers selection bias and the uplift k, and Stage 3's covers E[NPV], LGD and the risk limit. This section adds the terms Stage 4 needs.

### Three kinds of applicant, three PDs

What the engine knows about an applicant decides which PD it uses.

| Applicant | What is known | PD used | Price |
| --- | --- | --- | --- |
| Full application with a Lending Club rate | All 67 Stage 1 features and the rate | Stage 3 price-aware PD | Lending Club's rate |
| Full application, no rate | All 67 Stage 1 features | Stage 1 PD | Risk-based |
| Rejected applicant | FICO, DTI, amount, purpose | Stage 2 uplift PD = min(1.732 × shared-feature PD, 0.95) | Risk-based |

The price-aware PD needs a rate, so it can only be used when Lending Club set one. A risk-based price is set *from* the PD, so using the rate to adjust that PD would be circular.

### Terms

| Term | Meaning | In this project |
| --- | --- | --- |
| Hard rule | A policy limit checked before any model; failing one is a decline | FICO ≥ 660, DTI < 40, amount $1k–35k |
| Route | Which feature set and PD model the engine uses | `"full"` (Stage 1 features) or `"shared"` (Stage 2's 4 features) |
| Expected return | E[NPV] ÷ amount lent, over the life of the loan | The quantity risk-based pricing targets |
| Hurdle, h | The expected return a new loan must reach | 4.45%: the median for 2014 loans the Stage 3 primary policy approves |
| Risk-based rate | The lowest rate whose expected return ≥ h, rounded up to 0.01% | 9.0% at PD 5%, 12.5% at PD 14%, 20.3% at PD 30% ($10k loan) |
| Rate cap | The highest rate the engine will charge | 25.89%: Lending Club's highest 36-month rate in 2013 |
| Rate floor | The lowest rate the engine will charge | 5% |
| No allowed price | The risk-based rate would be above the cap | A decline; reached at PD ≈ 41–48% depending on band |
| Stress, k × 1.2 | Reject PD recomputed with k = 2.08 instead of 1.732 | A rejected applicant must have E[NPV] > 0 at both |
| Reject PD ceiling | The highest PD a rejected applicant may have | 0.172: the loosest that keeps the combined 2013 book within the risk limit |
| Expansion pool | Lending Club's in-policy rejected applicants, Jan–Oct 2013 | 152,790 applicants (FICO ≥ 660, DTI < 35, $1k–35k) |
| Combined book | Lending Club's Jan–Oct 2013 loans plus the approved rejected applicants | Default rate limit: 12.45%, Lending Club's actual |
| Loan sizing | Offering a smaller amount if that raises E[NPV] | $1k up to the request, in $500 steps; off in the headline |
| Cautious / model-implied | The two bounds on a smaller loan's realised NPV | Outcome unchanged vs PD falls as the model predicts |
| Reason code | A plain-English reason for a decline or a smaller offer | Engine reason plus the top SHAP features; up to 3 |
| Reason reference | The 2014 median of each numeric feature | Picks the "high" or "low" text for a feature [S5-F1] |
| PD overlay | A multiplier on the decision PD | 1.0 (off) by default; × 1.2 is the documented downturn setting [S5-F3] |
| SHAP value | One feature's contribution to one applicant's model score | Computed by XGBoost on the raw log-odds score |
| Adverse-action notice | The reasons a US lender must give a declined applicant (ECOA / Reg B) | What reason codes imitate |

### How the risk-based price is set

For an applicant with PD p in PD band b, with E[NPV] from the Stage 3 formula:

```latex
r^{*}(p) = \min \{\, r : E[NPV](A, r, p, f_b) \,/\, A \;\ge\; h \,\}, \qquad h = 4.45\%
```

```latex
\text{rate} = \max\big(\lceil r^{*} \rceil_{0.01\%},\; 5\%\big), \qquad \text{decline if rate} > 25.89\%
```

- Expected return doesn't depend on the amount (installment, balances and cash flows all scale with A), so r* is a function of PD and band only. The engine solves it once per band, by bisection on a grid of 2,540 PDs, and interpolates.
- Because the rate is set so expected return equals h, **every risk-based loan has E[NPV] ≈ 4.45% of the amount**, whatever its PD. Risk is paid for through the rate; it shows up in the decision only through the cap, the stress test and the PD ceiling.

### Worked example: one rejected applicant

A July 2013 applicant Lending Club rejected: FICO 760, DTI 16.7, $12,000 requested, purpose "other".

| Step | Result |
| --- | --- |
| Hard rules | Pass: FICO 760 ≥ 660, DTI 16.7 < 40, $12,000 in range |
| PD (shared route) | Shared-feature model 7.95% × k 1.732 = **13.8%** (12–16% band) |
| Risk-based rate | **12.36%**, below the 25.89% cap |
| EL / E[NPV] | $814 / **+$535** (4.46% of $12,000) |
| Stress: PD × 1.2 = 16.5% | E[NPV] **+$370**, still > 0 |
| PD ceiling | 13.8% ≤ 17.2% |
| Decision | **Approve $12,000 at 12.36%** |

The notebook's declined example is a $15,000 applicant with an uplift PD of 32.2%. The engine priced them at 21.36% with E[NPV] +$669, so they were profitable, but their PD was above the 17.2% ceiling. They were declined on the risk limit. The appendix shows the rate at other PDs.

## Code map

Stage 4 adds two modules to the `clare/` package and small changes to three; the notebook `stage-4/stage4-decision-engine.ipynb` uses them.

| Module | What it holds | Key functions and constants |
| --- | --- | --- |
| `clare/engine.py` (new) | Hard rules, PD routing, pricing, sizing, decisions | `EngineConfig`; `DecisionEngine`; `.load()`; `.decide()`; `.decide_batch()`; `.required_rate()`; `ROUTES` |
| `clare/reasons.py` (new) | SHAP reason codes and the feature-to-text map | `top_reasons()`; `reason_text()`; `reason_side()`; `REASON_TEXT_DIRECTIONAL`; `MONOTONE_RISKY_SIDE`; `REASON_TEXT`; `EXCLUDED_REASONS`; `REASON_DOWNSIZED`; `REASON_NO_PRICE`; `REASON_STRESS`; `REASON_RISK_LIMIT` |
| `clare/policy.py` (changed) | The reject PD ceiling | `choose_reject_pd_max()` |
| `clare/calibration.py` (changed) | Calibration split out from scoring | `CalibratedPD.calibrate(raw)` |
| `clare/config.py` (changed) | Stage 4 output folder | `STAGE4_DIR` |
| `clare/schema.py` (new, fixes PRD) | Raw-application validation and feature engineering [F-02, F-17, F-20] | `build_schema()`; `validate_application()`; `prepare_applications()`; `ApplicationError`; `save_schema()`; `load_schema()` |
| `clare/artifacts.py` (changed, fixes PRD) | Provenance of every stage's outputs [F-04, F-19] | `stage1_version()`; `stage_version()`; `check_provenance()`; `StaleArtifactError`; `save_bundle(..., upstream=...)` |
| `tools/` (new, fixes PRD) | Notebook builders and runner [F-22] | `build_nb4.py`; `build_nb5.py`; `run_nb.py` |
| `tests/` (new, fixes PRD) | pytest suite on the saved artifacts [F-05] | `test_engine.py`; `test_schema.py`; `test_economics.py` |

### How the pieces connect

- **`EngineConfig`** is a dataclass holding every setting: hurdle, rate cap and floor, sizing step and amount range, FICO and DTI limits (`max_dti` 40 for full applications, `max_dti_shared` 35 for rejected applicants [F-21]), the allowed range for a given rate (`min_rate`, `max_rate`) [F-16], `k_stress`, the three PD ceilings (`pd_max`, `pd_max_risk_based` [F-03], `reject_pd_max`), the `sizing` flag, `pd_overlay` and `reason_reference`. It is saved as `engine.json`, so nothing is hard-coded in the engine.
- **`DecisionEngine.load(config=None, device=None, check=True)`** reads the Stage 1 model, Stage 2 `ri_model`, Stage 3 `priced_pd` and `policy.json`, plus `engine.json` if it exists. With `check=True` it first runs `check_provenance`, which raises `StaleArtifactError` if any of those outputs came from a different Stage 1 model, or if Stage 4 was built from different Stage 2–3 outputs [F-04, F-19]. `device="cpu"` is for serving [F-14].
- **Fast scoring.** For each route the engine splits the saved pipeline into its preprocessing step and the raw XGBoost booster. It transforms the applicants once, then only changes the `loan_amnt` column for each sizing step and calls `booster.inplace_predict`. `_pd_from_raw` then applies Stage 1's calibration (`CalibratedPD.calibrate`, the one change to `calibration.py`) or Stage 2's uplift (`min(k × p, 0.95)`, with `k × 1.2` under stress). If `pd_overlay` is not 1.0, `_overlay` then multiplies the decision PD (capped at 0.99) before pricing and approval.
- **`_build_rate_table`** runs at load time. For each of the 5 PD bands it bisects (40 iterations, 0.01% to 60%) for the rate where expected return = hurdle, on a grid of PDs. PDs that can't reach the hurdle even at 60% get infinity. **`required_rate`** interpolates that table, rounds up to 0.01% and applies the 5% floor.
- **`_hard_rules`** returns, for each applicant, the list of rules it fails. Joint applications use the joint DTI (`effective_dti_capped`, falling back to `dti` when missing) [S4-03]. A missing FICO or DTI gets its own reason ("No credit score on file") [F-18].
- **`_check_price_inputs`** rejects a given rate outside 1–40% (it must be an annual percentage) and an installment that is not positive or is more than 15% above the amortising payment at that rate [F-16].
- **`decide_batch`** loops over amounts: just the request with sizing off, or the request down to $1k in $500 steps with sizing on. At each amount it scores PD, prices, values the loan with Stage 3's `loan_economics` (one call per PD band), applies the stress and the PD ceiling, and keeps the amount with the highest eligible E[NPV]. Ties go to the larger amount, because steps run from the top down and only a strictly better score replaces the current best.
- **Decline types.** A declined applicant is labelled by the first gate it never passed at any amount: `hard_rule` → `no_price` → `stress` → `risk_limit` → `unprofitable`. The type picks the engine's lead reason.
- **`top_reasons`** asks XGBoost for SHAP contributions (`pred_contribs=True`), sums one-hot columns back to their source feature, drops `issue_month` (and `addr_state`, which is no longer a feature), and keeps the top 3 features that pushed PD **up**. `decide_batch` puts the engine reason first and maps each feature to text with `reason_text(feature, value, reference)`: numeric features have a "high" and a "low" text, chosen by comparing the applicant's value with the 2014 median in `reason_reference` [S5-F1]. FICO, DTI and amount are monotone in the model, so they always get their risky-side text. Duplicates are removed (e.g. `fico_range_low` and `fico_range_high` are both "Credit score too low").
- **`decide(applicant, route, rate=None, installment=None, sizing=None)`** wraps one applicant as a 1-row frame and calls `decide_batch`, so single and batch results are identical by construction. The caller must give the route [F-01]: a missing field raises `ApplicationError` naming it (it used to switch the applicant silently to the rejected-applicant model). More than one row also raises [F-17].
- **Rate-too-low reason [F-14, F-15].** A full application declined as unprofitable at its given rate gets the lead reason "Offered interest rate too low for the risk" only if the engine would approve it at its own price: the risk-based rate is within the cap and above the given rate, and the PD is within `pd_max_risk_based`.
- **`choose_reject_pd_max`** sorts the PDs of rejected applicants the engine would otherwise approve, and keeps the loosest ceiling c with (book defaults + sum of PDs ≤ c) ÷ (book loans + count of PDs ≤ c) ≤ the limit.
- Tags such as `[S4-01]` point to decisions in `docs/stage4-decision-engine-PRD.md`.

## Notebook walkthrough

The notebook has 18 cells in 8 sections and runs in about 2 minutes. Each part below gives what the cell does, the code behind it, why, and what it printed on the last run.

The flow: settings chosen on 2014 and 2013 → engine checked against Stage 3 on 2015 → sizing bounded on 2015 → risk-based pricing checked on 2014 → rejected applicants priced and decided → reasons, examples and latency → acceptance checks → artifacts saved.

### Cell 0: title and scope

Markdown only. It states the goal (`decide(applicant)` returns a full decision), the pipeline, the three PD routes, and the two decisions made during implementation: sizing off in the headline, and the risk limit applied to expansion.

### Cell 1: setup and loading

- `REPO_ROOT = next(...)` walks up to the folder holding `clare/`, as in earlier stages.
- Loads Stage 1's scored loans, Stage 3's decisions and `policy.json`, and Stage 2's scored rejects, keeping the expansion pool.
- Output: 2014 **162,570** · 2015 **283,026** · 2013 rejected applicants (expansion pool) **152,790** · Lending Club Jan–Oct 2013 book **78,435** loans.
- Also computes `REASON_REF`, the 2014 medians of the numeric Stage 1 features plus the shared `fico`, `dti` and `loan_amnt` (64 features), and stores it in `EngineConfig.reason_reference`.

### Cells 2–3: engine settings

```python
appr14 = s3_2014[s3_2014["approve__NPV_gt_0_priced"]]
HURDLE = float((appr14["e_npv_priced"] / appr14["funded_amnt"]).median())        # 0.0445
RATE_CAP = float(scored.loc[scored["issue_date_parsed"].dt.year == 2013, "int_rate"].max())  # 25.89
```

- **Hurdle = 4.45%.** The median expected return of the 2014 loans Stage 3 approves. A new loan priced to it earns what a typical approved loan earns, not just break-even.
- **Rate cap = 25.89%.** The highest 36-month rate Lending Club charged in 2013, the expansion pool's year. No applicant is offered a price Lending Club never charged.
- **Hard rules:** FICO ≥ 660, DTI < 40, $1k–35k. DTI uses Lending Club's 2014–15 limit of 40 [S4-03]; 3.4% of 2015 loans had a DTI of 35–40, and the in-policy rejects are all below 35.
- **PD_max = 1.0** from Stage 3. The reject ceiling starts at 1.0 and is set in section 5.
- **PD overlay = 1.0** (off). Stage 5 measures × 1.2.

### Cells 4–5: consistency with Stage 3

With Lending Club's rate and installment given and sizing off, the engine runs the same steps as the Stage 3 primary policy, plus hard rules.

```python
eng15 = engine.decide_batch(test, "full", rate=test["int_rate"], installment=test["installment"], sizing=False)
```

| Check | Result |
| --- | --- |
| Agreement with Stage 3 | 99.99965%: 283,025 of 283,026 loans |
| Mismatches outside hard rules | 0 |
| Max \|E[NPV] difference\| | < $0.0001 |
| Hard-rule declines | 1 |

The one hard-rule decline is loan 66600886, a grade D joint application with an individual DTI of 33.7 but a joint DTI of **43.9**, above Lending Club's own limit of 40. Stage 3 approved it; the engine declines it with "Debt-to-income ratio at or above the 40% policy limit".

This is what licenses the rest of the notebook: the engine is Stage 3, plus extra levers.

### Cells 6–7: 2015 backtest and loan sizing

**Headline backtest (sizing off):**

| Policy | Loans | Approval rate | Funded | Default rate | $ default rate | Realised NPV | vs book |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lending Club book | 283,026 | 100% | $3.62bn | 14.9% | 14.5% | $67.3M | — |
| Stage 3 primary | 250,880 | 88.6% | $3.21bn | 13.9% | 13.5% | $75.73M | +$8.41M |
| **Engine headline** | **250,879** | **88.6%** | $3.21bn | **13.9%** | 13.5% | **$75.73M** | **+$8.41M** |

The engine is $0.4k below Stage 3: the one hard-rule decline.

**Sizing [S4-01].** With sizing on, the engine tries every amount from the request down to $1k and keeps the one with the highest E[NPV]. It works because `loan_amnt` is a Stage 1 feature: a smaller amount gets a lower PD (halving the amount cuts Stage 1 PD by about 15% on average on 2015 loans). The rate stays at Lending Club's, and the installment scales with the amount.

Result: **278,421 approvals (98.4%), of which 103,764 are offered less than requested, cutting $424.5M of lending.**

A smaller loan was never made, so its realised NPV has to be approximated two ways:
- **Cautious:** keep the borrower's actual outcome and scale their cash flows by offered ÷ funded. A smaller loan gets no credit for lower risk.
- **Model-implied:** the cautious figure plus the model's E[NPV] gain from the lower PD at the smaller amount.

| Group | Loans | Default rate | $ cut | Realised NPV at the request | Cautious | Model-implied |
| --- | --- | --- | --- | --- | --- | --- |
| Declined at the request, approved smaller ("rescued") | 27,542 | 23.1% | $237.8M | $0 (declined) | −$1.88M | +$2.62M |
| Approved at the request, offered less ("shrunk") | 76,222 | 17.4% | $186.7M | $21.25M | $20.79M | $31.46M |
| All sized approvals | 278,421 | 14.8% | $424.5M | $75.73M | $73.38M | $88.56M |
| **vs headline engine** | | | | | **−$2.3M** | **+$12.8M** |

- **The range straddles zero.** If shrinking a loan doesn't change whether the borrower defaults, sizing loses $2.3M: it lends to 27,542 previously declined borrowers who default at 23.1%, and earns less on the loans it shrinks. If PD falls as the model says, sizing gains $12.8M.
- **The data can only show correlation.** Among loans with the same PD, larger 2015 loans did default slightly more:

| PD quintile | Smallest amounts | 2nd | 3rd | Largest amounts |
| --- | --- | --- | --- | --- |
| 1 (safest) | 5.4% | 4.9% | 4.3% | 4.6% |
| 3 | 13.7% | 13.7% | 13.9% | 14.2% |
| 5 (riskiest) | 26.4% | 27.8% | 28.3% | 28.9% |

That shows size and risk move together, but not that shrinking a loan makes it safer: the amount someone asks for partly reflects their income and need. Sizing stays in the engine (`EngineConfig.sizing`) and is off in the headline. This was the user's decision [S4-01].

### Cells 8–9: pricing check (2014)

Every 2014 loan is priced with the risk-based rate from its Stage 1 PD (no Lending Club rate given), then compared with what Lending Club actually charged.

**Risk-based PD ceiling [F-03].** First the engine prices 2014 with no ceiling: it approves 99.5% at a 13.61% default rate, because any PD looks profitable at a high enough rate. The ceiling is the loosest c (in steps of 0.005) at which the approved book's realised 2014 default rate is no higher than the Stage 3 primary policy's 2014 book (12.90%). Lending Club's own 2014 rate (13.73%) doesn't bind, so it couldn't be the target.

```python
S3_DR_2014 = val.loc[s3_2014["approve__NPV_gt_0_priced"], "default_flag"].mean()   # 0.1290
feasible = ceiling_curve.index[ceiling_curve["default_rate"] <= S3_DR_2014]
cfg.pd_max_risk_based = float(feasible.max())                                       # 0.29
rb14 = engine.decide_batch(val, "full", sizing=False, reasons=False)
```

| PD ceiling | Approved | Default rate | E[NPV] |
| --- | --- | --- | --- |
| 0.20 | 81.5% | 10.9% | $75.7M |
| 0.25 | 91.3% | 12.2% | $83.8M |
| **0.29** | **95.5%** | **12.87%** | **$87.3M** |
| 0.35 | 98.4% | 13.4% | $89.7M |
| none | 99.5% | 13.6% | $90.7M |

- **It ranks risk like Lending Club's grades:** correlation **0.587**, rank correlation **0.628** on approved loans.
- **832** loans (0.5%) would need more than the 25.89% cap, and **6,483** are declined by the PD ceiling.

| Grade | Lending Club rate | Risk-based rate | Stage 1 PD | Actual default rate | Approved at risk-based price |
| --- | --- | --- | --- | --- | --- |
| A | 7.45% | 9.80% | 7.2% | 5.4% | 99.9% |
| B | 11.19% | 11.73% | 12.0% | 10.7% | 99.0% |
| C | 14.07% | 13.68% | 16.4% | 17.2% | 94.8% |
| D | 17.03% | 15.25% | 19.8% | 22.2% | 87.8% |
| E | 20.32% | 16.35% | 22.1% | 27.0% | 81.3% |
| F | 24.18% | 17.53% | 24.7% | 29.5% | 71.3% |
| G | 25.73% | 19.00% | 28.4% | 36.3% | 57.5% |

- **The risk-based grid is flatter than Lending Club's.** It charges grade A 2.3 points more and grade G 6.7 points less. This is the Stage 3 finding again: Stage 1 squeezes PD towards the middle, over-predicting grade A and under-predicting F–G.
- **This only matters where there is no Lending Club rate.** Applicants with a rate use the price-aware PD, which corrects most of the squeeze. Rejected applicants are priced from their uplift PD, not Stage 1.
- The cell's scatter plot shows the mean risk-based rate against Lending Club's rate for each sub-grade, with a 45° line.

### Cells 10–11: expansion — 2013 rejected applicants

Each of the 152,790 in-policy rejects gets a Stage 2 uplift PD, a risk-based price, and is approved only if E[NPV] > 0 at k = 1.732 **and** at k × 1.2 = 2.08. Everything here is **expected**: these loans were never made.

**Choosing the reject PD ceiling [S4-02].** First the engine runs with no ceiling. The PDs of everyone it approves go to `choose_reject_pd_max`, which finds the loosest ceiling keeping the combined book within Lending Club's Jan–Oct 2013 default rate:

```python
LC_DR_2013 = float(book13["default_flag"].mean())                      # 0.1245
REJECT_PD_MAX = choose_reject_pd_max(len(book13), book13["default_flag"].sum(), cand["pd"], LC_DR_2013)  # 0.172
```

The ceiling uses 2013 only: the Jan–Oct 2013 book and the 2013 rejects.

| Scenario | Approved | Approval rate | Funded | Mean rate | Expected default rate | Stressed default rate | EL | E[NPV] | Stressed E[NPV] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No risk limit (upper bound) | 118,751 | 77.7% | $1,854M | 16.9% | 23.0% | 27.7% | $233.8M | $82.6M | $33.0M |
| **Risk-limited (headline)** | **26,824** | **17.6%** | **$396M** | **11.8%** | **12.4%** | **14.9%** | $24.9M | **$17.7M** | **$12.6M** |
| Risk-limited + sizing | 51,546 | 33.7% | $508M | 12.6% | 14.1% | 17.0% | $34.2M | $22.6M | $15.7M |

- **The risk limit binds hard.** Profit alone would approve 78% of the pool at a 23.0% expected default rate, which would take the combined book to about 19%. Keeping it at 12.45% costs $64.9M of expected NPV and leaves 26,824 approvals.
- **The ceiling also caps price.** At PD 17.2% the risk-based rate is about 14.0%, so approved rejects pay at most around that; their mean rate is 11.8%.
- **Sizing would break the limit here.** The ceiling was chosen with sizing off. With sizing on, more applicants fit under it at smaller amounts, the added loans' expected default rate rises to 14.1%, and the combined book would sit at about 13.1%. This is one more reason sizing is off.

**Combined Jan–Oct 2013 book:**

| | Loans | Funded | Default rate | Stressed default rate | NPV |
| --- | --- | --- | --- | --- | --- |
| Lending Club book (realised) | 78,435 | $983.6M | 12.45% | 12.45% | $62.1M |
| Approved rejects (expected) | 26,824 | $396.3M | 12.41% | 14.89% | $17.7M |
| **Combined** | **105,259** | **$1,379.8M** | **12.44%** | **13.08%** | **$79.7M** |

- Expansion adds **34.2% more loans** and **40% more lending** at the book's default rate.
- Under the k × 1.2 stress, the combined default rate is 13.1%, 0.6 points over the limit. The stress protects each loan's profitability, not the limit.
- The NPV column mixes Lending Club's realised NPV with the rejects' expected NPV. The sum is a rough indication, not one measured figure.

**Who gets approved.** Approval follows credit quality:

| FICO band | 660–680 | 680–700 | 700–720 | 720–750 | 750–800 | 800+ |
| --- | --- | --- | --- | --- | --- | --- |
| Applicants | 56,771 | 44,065 | 27,193 | 16,045 | 7,101 | 1,615 |
| Approval rate | 1.0% | 5.0% | 25.5% | 57.4% | 89.4% | 98.1% |
| Mean PD | 36.2% | 29.5% | 23.0% | 17.3% | 11.1% | 5.2% |
| E[NPV] of approved, $M | 0.08 | 0.86 | 4.48 | 6.70 | 4.52 | 1.02 |

| DTI band | 0–10 | 10–15 | 15–20 | 20–25 | 25–30 | 30–35 |
| --- | --- | --- | --- | --- | --- | --- |
| Approval rate | 34.2% | 21.1% | 15.2% | 9.9% | 7.8% | 4.6% |
| Mean PD | 21.1% | 24.9% | 28.3% | 30.9% | 34.2% | 37.2% |

Two-thirds of the pool has FICO below 700 and almost none of them are approved. The opportunity Lending Club missed is mainly among rejected applicants with FICO 720+ and low DTI.

### Cells 12–13: reason codes, examples and latency

Every decline and every reduced amount carries up to 3 reasons: the engine reason, if one applies, then the features that pushed PD up most, worded for the side of the median the applicant is on. Geography is not a model input, so it can never be a reason.

**Expansion declines by type** (125,966 in total):

| Risk limit | No allowed price | Stress |
| --- | --- | --- |
| 91,927 | 20,521 | 13,518 |

- **Risk limit:** profitable, even under stress, but PD above 17.2%. Median PD 25.9%, rate 18.4%.
- **No allowed price:** would need more than 25.89% to reach the hurdle. Median PD 49.1%.
- **Stress:** priced, but E[NPV] turns negative at k × 1.2. Median PD 38.4%, rate 24.4%.

**Most common reasons:**

| Expansion declines | Count | 2015 declines (full applications) | Count |
| --- | --- | --- | --- |
| Risk above the portfolio's default-rate limit | 91,927 | Offered interest rate too low for the risk | 19,320 |
| Credit score too low | 89,211 | Credit score too low | 17,716 |
| Debt-to-income ratio too high | 60,458 | Income too low for the requested amount | 12,444 |
| Requested amount too high for the credit profile | 53,652 | Many accounts opened in the last 24 months | 11,394 |
| Loan purpose carries higher risk | 40,636 | Requested amount too high for the credit profile | 8,159 |
| Risk too high to lend at any allowed interest rate | 20,521 | Debt-to-income ratio too high | 6,031 |
| Not profitable under the stressed default assumption | 13,518 | Recent credit inquiry | 2,901 |

- Rejected applicants have only 4 features, so their reasons can only be credit score, DTI, amount or purpose.
- A rejected applicant with a FICO above the 2014 median can still have FICO as a reason: the model's average applicant is the reference for SHAP, not the median. Because FICO is monotone, the text is always "Credit score too low" (an earlier run printed a vague "Credit score" for 17,629 of these; fixed with `MONOTONE_RISKY_SIDE`).
- 2015 declines are all "unprofitable" at Lending Club's rate. For **19,320 of 32,147** the engine would approve the applicant at its own risk-based price (within the rate cap and the 0.29 PD ceiling), so the lead reason is "Offered interest rate too low for the risk" [F-14]. The notebook re-runs them at the engine's price to confirm all 19,320 are approved. A first version gave this reason to 30,012, including 10,692 whose PD is above the ceiling and who would be declined at any price [F-15]. The 2015 decisions are re-run with the final engine at the start of this cell, because the reason depends on the ceiling set in section 4. The feature reasons after it draw on the full bureau file: credit score, income, recent accounts.
- **Codes match what is shown [F-06]:** when an engine reason leads, `reason_codes` keeps only the 2 features whose texts are shown (it used to keep 3).

**Three example decisions,** each through the single-applicant `decide()`, which now needs the route [F-01] (`route="full"` or `route="shared"`):

| | 2015 applicant, approved | 2015 applicant, smaller offer (sizing on) | 2013 rejected applicant, declined |
| --- | --- | --- | --- |
| Route / pricing | full / given | full / given | shared / risk-based |
| Requested → offered | $5,000 → $5,000 | $9,000 → $1,500 | $15,000 → $0 |
| Rate | 12.39% | 14.31% | 21.36% |
| PD | 17.9% | 19.1% | 32.2% |
| EL | $455 | $147 | $2,694 |
| E[NPV] | +$105 | +$59 | +$669 |
| Reason 1 | — | Requested amount is more than the credit profile supports; a smaller loan is offered | Risk above the portfolio's default-rate limit |
| Reason 2 | — | Income too low for the requested amount | Loan purpose carries higher risk |
| Reason 3 | — | Short instalment credit history | Debt-to-income ratio too high |

**Latency and consistency.** Median `decide()` time over 20 calls: **24 ms**. On 50 random 2015 applicants, single calls match `decide_batch` on decision, amount, rate, PD, E[NPV] and first reason.

### Cells 14–15: acceptance criteria

Two criteria were updated from the PRD: sizing is reported as a range instead of required to beat Stage 3 [S4-01], and expansion must meet the risk limit [S4-02]. Three more were added with the fixes PRD (F-02, F-03, F-15). All ten pass:

| Check | Result |
| --- | --- |
| Engine reproduces Stage 3 on 2015 (sizing off), except hard-rule declines | Pass: 0 mismatches, E[NPV] within $0.0001 |
| Sizing range reported (cautious and model-implied) | Pass: −$2.3M to +$12.8M |
| Every approved rejected applicant has E[NPV] > 0 at k and k × 1.2 | Pass: minimums +$44.50 and +$26.49 |
| Combined 2013 book: expected default rate ≤ Lending Club's | Pass: 12.44% vs 12.45% |
| Every decline and reduced amount has ≥ 1 reason | Pass |
| Single `decide()` < 1 second and matches `decide_batch()` | Pass: 24 ms |
| Raw applications validated and engineered to the same decisions; bad input rejected [F-02] | Pass: 300 of 300 match, PD difference 0 |
| Risk-based 2014 book no riskier than the Stage 3 primary book [F-03] | Pass: 12.87% vs 12.90% |
| "Rate too low" given only where the engine's own price would approve [F-15] | Pass: 19,320 of 19,320 |
| No setting uses 2015 data | Pass: hurdle from 2014; rate cap and reject ceiling from 2013; Stage 1–3 inputs pre-2015 |

### Cells 16–17: saving artifacts

`save_bundle(STAGE4_DIR, ...)` writes to `artifacts/stage4/` (gitignored; re-running the notebook recreates it):

| File | Contents | Size |
| --- | --- | --- |
| `engine.json` | `EngineConfig`: hurdle, rate cap and floor, sizing step and range, hard rules, k stress, PD ceilings, sizing flag, PD overlay, reason reference medians. `DecisionEngine.load()` reads it | <0.01 MB |
| `decisions_2015.parquet` | Every 2015 loan: grade, rate, amount, outcome, realised NPV; the headline decision, rate, PD, EL, E[NPV], decline type and reasons; the sized decision with cautious and model-implied realised NPV | 25.32 MB |
| `expansion_2013.parquet` | Every expansion-pool applicant: shared features, decision, risk-based rate, PD and stressed PD, EL, E[NPV] and stressed E[NPV], decline type, reasons | 6.24 MB |
| `metrics.json` | Settings, consistency, backtest, sizing range, pricing check with the risk-based ceiling, expansion scenarios and combined book, latency, raw-input check, acceptance checks | 0.01 MB |
| `schema.json` | Raw-application schema [F-02]: fields, numeric ranges, allowed categories | 0.01 MB |
| `raw_sample_2015.parquet` | 300 raw July-2015 applications, for the tests | 0.08 MB |
| `provenance.json` | Stage 1 model version [F-04] and the Stage 2 and 3 output versions [F-19] these outputs were built from | <0.01 MB |

A reload check builds a fresh engine with `DecisionEngine.load()`: its config matches, and it reproduces the decisions on the first 1,000 rejected applicants.

## Decision log

Stage 4's design decisions are recorded in `docs/stage4-decision-engine-PRD.md`. Three changes were made during implementation, S4-01 to S4-03; the first two were the user's decisions.

| Decision | Why | Evidence |
| --- | --- | --- |
| PD by route: price-aware, Stage 1 or uplift | Use the best PD each applicant's data allows; the price-aware PD needs a rate | Engine = Stage 3 on 283,025 of 283,026 loans |
| Risk-based price: lowest rate with expected return ≥ 4.45% | New loans should earn what the existing book earns, not just break even | Hurdle = median of 2014 Stage 3 approvals |
| Rate cap 25.89% | Never charge a rate Lending Club didn't; set on the expansion pool's year | 832 of 2014's loans would need more |
| Rejected applicants must pass at k and k × 1.2 | k = 1.732 was only validated on pseudo-rejects | 13,518 stress declines |
| Reason codes: engine reason + top 3 SHAP features | Imitate adverse-action notices | Every decline and reduced amount has ≥ 1 reason |
| Direction-aware reason texts [S5-F1] | A low value can be the risky one (thin file); the text must describe the applicant's data | Stage 5: 100% of 96,438 reasons match |
| SHAP on the raw score, not calibrated PD | Calibration is monotone, so the ranking is the same; XGBoost computes it exactly | — |
| One code path for single and batch decisions | Results can't drift between the API and the backtest | 50 of 50 match; 24 ms per call |
| Settings in `engine.json`, not hard-coded | The engine can be reloaded and re-tuned without code changes | Reload check passes |
| **S4-01:** sizing off in the headline | A smaller loan's outcome was never observed; the realised gain is between −$2.3M and +$12.8M | Same-PD larger loans default slightly more, but that is correlation |
| Sizing: down only, $500 steps, rate fixed | Stay within the data: never lend above the request | — |
| **S4-02:** reject PD ceiling 0.172 from the risk limit | Profit alone approves 78% of rejects at a 23% expected default rate | Combined book 12.44% vs limit 12.45% |
| **S4-03:** DTI hard rule < 40, joint DTI for joint applications | Lending Club's 2014–15 limit was 40; 3.4% of 2015 loans have DTI 35–40 | 1 loan declined: joint DTI 43.9 |
| No setting from 2015 | Out-of-time test, as in Stages 1–3 | Hurdle 2014; cap and ceiling 2013 |
| `pd_overlay` option, off by default [S5-F3] | A documented downturn lever; 2015 can't be used to choose it | Stage 5: × 1.2 earns $77.4M at 12.9% default rate |

## Known limitations

- **Expansion can't be validated.** Those loans were never made. The result rests on the Stage 2 uplift, k = 1.732, which was validated only on pseudo-rejects. The k × 1.2 stress and the rule that approvals must survive it are the safeguard, but under the stress the combined default rate is 13.1%, over the limit.
- **Rejected applicants' PDs use 4 features.** The shared-feature model has a 2015 AUC of 0.630 against Stage 1's 0.684, so their decisions are rougher than for full applications.
- **Every offer is assumed to be taken up.** In reality fewer borrowers accept higher rates and smaller amounts. Expansion volume and the sizing gain are upper bounds.
- **The risk limit compares like with unlike.** Lending Club's realised default rate is compared with the rejected applicants' expected PD.
- **Sizing's effect is not causal.** `loan_amnt` partly stands in for income and need, so some of the PD drop from a smaller loan may not happen in reality. The ceiling for rejects was also chosen with sizing off.
- **Risk-based pricing inherits Stage 1's grade squeeze.** Without a Lending Club rate, grade A would be over-priced and F–G under-priced. Rejected applicants are priced from the uplift PD instead.
- **The hurdle declines some profitable applicants.** "No allowed price" means the hurdle can't be reached under the cap, not that E[NPV] is negative: 47% of no-price declines still have E[NPV] > 0 at the cap (the median is −$82).
- **Reason codes describe the model, not the decision rule.** SHAP explains what pushed PD up. A risk-limit or stress decline also depends on the ceiling and k, which the engine reason covers, but the reasons aren't counterfactuals ("raise your FICO by 20 points and you'd be approved").
- **Reasons aren't legally reviewed.** The texts imitate adverse-action notices; they haven't been checked against Reg B. Stage 5 checks that each text matches the applicant's data.
- **The reference is a median, not the model's baseline.** For non-monotone features the "high"/"low" text compares the applicant with the 2014 median, while SHAP compares with the model's average prediction. Stage 5 found 95.7% of reasons on the model's risky side of the median; bankcard use, which is risky at both ends, is the main exception.

## Questions to expect

**Why build an engine if it gives the same 2015 result as Stage 3?** Matching Stage 3 is the proof that it is correct. The value is what Stage 3 couldn't do: price an applicant who has no Lending Club rate, decide on rejected applicants, size loans and give reasons, all through one call.

**Why price to 4.45% instead of break-even?** A loan priced to break even adds risk for no profit. The hurdle is the median expected return of the loans Stage 3 already approves, so a new loan has to earn what a typical existing one earns.

**Why does every risk-based loan have about the same E[NPV] per dollar?** Because the rate is solved for that: risk is paid for through the price. Higher-PD applicants pay more interest, up to the cap. What stops risky applicants is the cap, the stress and the PD ceiling, not E[NPV].

**Why is the reject PD ceiling 17.2% when approved rejects average 12.4%?** The ceiling is the highest PD allowed, not the average. Approved rejects' PDs run from 0.8% up to 17.2% (FICO 800+ approvals average 4.9%), and the average of that mix is 12.4%, just under the 12.45% limit.

**Why does the risk limit cut approvals from 78% to 18%?** The expansion pool's average uplift PD is 28.4%. Pricing can make most of them profitable, but adding them at that PD would push the combined book's default rate to about 19%. Only the safest sixth fit within the limit.

**Is it fair to use the uplift PD for rejects but Stage 1 for accepted applicants?** They have different data. The uplift corrects for the selection bias Stage 2 measured: rejects look like approved applicants on 4 fields but were riskier on fields we can't see. Applying k to full applications would double-count.

**Why is sizing off if the model says it adds $12.8M?** That figure assumes shrinking a loan lowers its PD as much as the model says. If the borrower's outcome doesn't change, sizing loses $2.3M. The data can't tell which is true, so the headline doesn't rely on it.

**Why doesn't the model use state?** A decline "because of your state" can stand in for race or national origin. Stage 5 measured the cost of dropping it: AUC −0.0005 and $0.2M (0.3%) of 2015 realised NPV, while the lowest state approval ratio rises from 0.84 to 0.94. State was removed from Stages 1 and 2 [S1-19].

**Why does a reason say "Little use of bankcard credit"?** The model treats very low bankcard use as risky (a thin or inactive file). The text follows the applicant's own value, so a low-use applicant is never told their use is high [S5-F1].

**What does the 2015 hard-rule decline show?** Lending Club booked a joint application with a joint DTI of 43.9, above its own limit of 40. The engine enforces the rule Lending Club stated.

**How do I get a decision for one applicant?** `DecisionEngine.load(device="cpu").decide(row, route=...)`. For a raw application, first call `clare.schema.prepare_applications` with `schema.json`: it validates the fields and engineers the model inputs. `route="full"` with `rate=` uses the price-aware PD at that rate; without a rate, Stage 1 PD and a risk-based price under the 0.29 ceiling. `route="shared"` takes `fico`, `dti`, `loan_amnt` and `purpose_group` and uses the uplift PD. A missing field raises `ApplicationError`; the engine never picks the route itself.

**What changes if the cost of funds rises?** The economics and the hurdle would need re-running, as Stage 3's 5% scenario showed. The engine reads them from `policy.json` and `engine.json`, so it can be re-tuned without code changes.

## Appendix: calculations

Values not printed by the notebook were computed with `clare/engine.py` and the saved artifacts (`policy.json`, `engine.json`): hurdle 4.45%, rate cap 25.89%, LGD 0.8974, f(k) by PD band, g(T), 3% cost of funds and 1% servicing. All values are today's values.

### Risk-based rate by PD ($10,000, 36 months)

| PD | Band | Risk-based rate | Installment | EAD | EL | E[NPV] | E[NPV] at PD × 1.2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5% | 0–8% | 8.97% | $317.86 | $5,170 | $232 | +$445 | +$400 |
| 8% | 8–12% | 10.05% | $322.91 | $5,226 | $375 | +$446 | +$371 |
| 10% | 8–12% | 10.77% | $326.30 | $5,246 | $471 | +$445 | +$352 |
| 12% | 12–16% | 11.68% | $330.62 | $5,470 | $589 | +$445 | +$327 |
| 14% | 12–16% | 12.45% | $334.30 | $5,491 | $690 | +$446 | +$306 |
| 17.2% | 16–22% | 13.95% | $341.53 | $5,705 | $881 | +$446 | +$266 |
| 20% | 16–22% | 15.10% | $347.14 | $5,737 | $1,030 | +$445 | +$233 |
| 25% | 22%+ | 17.92% | $361.12 | $6,116 | $1,372 | +$446 | +$154 |
| 30% | 22%+ | 20.27% | $373.01 | $6,177 | $1,663 | +$445 | +$86 |
| 35% | 22%+ | 22.71% | $385.59 | $6,241 | $1,960 | +$445 | +$16 |

- E[NPV] is +$445 (4.45%) at every PD: that is what the price is solved for. The rounding up to 0.01% adds up to about $1.
- The stressed column (PD × 1.2 at the same rate) shrinks as PD rises and is close to zero by PD 35% for a $10,000 loan. Above that, a rejected applicant is declined on the stress even though they can be priced.
- The rate passes the 25.89% cap from PD 48.2% (0–8% band), 47.9% (8–12%), 45.8% (12–16%), 44.1% (16–22%) and 41.3% (22%+). Above those, the applicant is declined with no allowed price.

The worked example's 12.36% for PD 13.8% sits between the 12% and 14% rows, as expected.

### Worked example: rejected applicant, $12,000

| Quantity | Value |
| --- | --- |
| Shared-feature PD | 13.77% ÷ 1.732 = 7.95% |
| Uplift PD | 13.77% (band 12–16%) |
| Risk-based rate | 12.36% |
| EAD | $6,586 (54.9% of $12,000) |
| EL = 0.1377 × 0.8974 × $6,586 | $814 |
| E[NPV] | +$534.81 = 4.46% of $12,000 |
| Stressed PD = 1.2 × 13.77% | 16.5% |
| Stressed E[NPV] | +$370.43 |

### Figures derived from the notebook's tables

| Figure in this doc | Calculation |
| --- | --- |
| Engine $0.4k below Stage 3 on 2015 | 75.7306 − 75.7302 = $0.0004M |
| 2015 sizing: 98.4% approved | 278,421 ÷ 283,026 |
| Sizing range vs headline | Cautious 73.384 − 75.730 = −2.35; model-implied 88.564 − 75.730 = +12.83 ($M) |
| Shrunk loans: cautious −$0.5M, model-implied +$10.2M | 20.788 − 21.251; 31.461 − 21.251 |
| Expansion: +34.2% loans, +40% lending | 26,824 ÷ 78,435; 396.28 ÷ 983.56 |
| Risk limit costs $64.9M of expected NPV | 82.61 − 17.66 |
| Combined default rate with no risk limit ≈ 19% | (0.1245 × 78,435 + 0.2304 × 118,751) ÷ (78,435 + 118,751) = 37,125 ÷ 197,186 = 18.8% |
| Combined default rate with sizing on ≈ 13.1% | (9,765 + 0.1413 × 51,546) ÷ (78,435 + 51,546) = 17,048 ÷ 129,981 = 13.1% |
| Two-thirds of the pool below FICO 700 | (56,771 + 44,065) ÷ 152,790 = 66.0% |
| Risk-based rate vs Lending Club: A +2.3 pts, G −6.7 pts | 9.80 − 7.45; 19.00 − 25.73 |
| Expansion decline types sum to 125,966 | 91,927 + 20,521 + 13,518 = 152,790 − 26,824 |
| 47% of no-price declines have E[NPV] > 0 at the cap | Share of `e_npv > 0` for `decline_type == "no_price"` in `expansion_2013.parquet` |

## Changes after Stage 5

Stage 5 fed three changes back into the engine on 2026-12-07; Stages 1–4 were then re-run.

| Change | What moved |
| --- | --- |
| State removed from Stage 1 and Stage 2 [S1-19] | Stage 1: 68 → 67 features, 2015 AUC 0.6845 → 0.6838. Stage 2: 5 → 4 shared features, k 1.753 → 1.732. Engine 2015: $76.07M → $75.73M realised. Expansion: 24,871 → 26,824 loans, $16.7M → $17.7M; reject ceiling 0.168 → 0.172 |
| Direction-aware reason texts [S5-F1] | `reason_text(feature, value, reference)`; reference medians in `engine.json`; monotone features fixed to their risky side |
| `pd_overlay` engine option [S5-F3] | New `EngineConfig` field, default 1.0. No effect on any headline figure |

## Changes from the fixes PRD

The code review fixes ([docs/fixes-PRD.md](../docs/fixes-PRD.md)) were implemented on 2026-12-07 and Stages 2–5 re-run. No headline figure moved: the 2015 backtest, expansion and sizing range are unchanged.

| Fix | What changed |
| --- | --- |
| Explicit route [F-01] | `decide(applicant, route, ...)`: the route is required; a missing field raises `ApplicationError` instead of switching to the rejected-applicant model |
| Raw input [F-02] | `clare/schema.py`: `build_schema`, `validate_application`, `prepare_applications`. The notebook saves `schema.json` and checks 300 raw July-2015 applications reproduce the scored decisions exactly |
| Risk-based PD ceiling [F-03] | `EngineConfig.pd_max_risk_based` = 0.29, set on 2014 (see Cells 8–9) |
| Provenance [F-04] | Every stage writes `provenance.json` with the Stage 1 model hash; `DecisionEngine.load()` raises `StaleArtifactError` on a mismatch |
| Tests [F-05] | `tests/` (56 tests, about 7 seconds) and `requirements.lock` |
| Reason codes [F-06] | Codes list only the features whose texts are shown |
| Rate-driven reason [F-14, F-15] | "Offered interest rate too low for the risk" leads 19,320 2015 declines, only where the engine's own price would approve; `load(device="cpu")` for serving |
| Input checks [F-16 to F-18, F-20, F-21] | Given rate must be 1–40% and the installment must fit it; `decide()` takes one row; missing FICO or DTI has its own reason; raw `term` must be 36 months; rejected applicants need DTI < 35 |
| Upstream versions [F-19] | Stage 4 records the Stage 2 and 3 output versions; re-running either without Stage 4 stops the engine loading |
| Builders in the repo [F-22] | `tools/build_nb4.py`, `tools/build_nb5.py`, `tools/run_nb.py` |

