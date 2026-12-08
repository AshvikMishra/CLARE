# CLARE Stage 6 — Decision Service and Production Replay Walkthrough

Dec 8, 2026 · @Ashvik Mishra

## The big picture

Stages 1–5 built and tested the engine on one year at a time, with the whole year's outcomes known. Stage 6 runs it the way a lender would: **forwards in time, one month at a time, against a competitor, with outcomes arriving late.** It asks four questions:

1. **Can the engine be served as a real API,** with the same answers as the library?
2. **What happens when it competes on price** with the lender whose loans it learned from?
3. **Does monitoring catch the model going wrong,** and does the governance process fix it?
4. **How do funding costs move the engine** through a rate-hiking cycle?

The answers, in short:
- **Service.** FastAPI, with adverse action notices, counteroffers, a decision log and a demo page. API = library on 300 raw applications, batch and single.
- **Competition.** The engine wins the loans Lending Club priced higher, and those loans default far more than the model expects: the **winner's curse**, measured on real outcomes. Using the model to choose loans at Lending Club's price is worth far more than using it to undercut.
- **Monitoring.** From late 2016 Lending Club loans charged off about 30% more than the model expected. Monitoring flagged it; a recalibrated challenger fixed it, but the strict promotion rule delayed the fix by a year.
- **Funding.** The cost of funds rose from about 3.1% to 4.7%; the engine passed it through and lost volume.

### The approach in five parts

1. **A. Service** (`service/`, `clare/serving.py`): the API and demo page around one function, `decide_raw`.
2. **B. Replay** (`clare/replay.py`): 36 months, each deciding that month's applications through `decide_raw`.
3. **C. Monitoring** (`clare/monitoring.py`, `clare/performance.py`): what is known each month, and the checks.
4. **D. Playbook and governance** (`clare/replay.py`, `clare/challenger.py`): actions on red flags, challengers and their promotion test.
5. **E. Valuation** (`clare/performance.py`, `clare/replay.py`): each book's value at the data snapshot.

### Four design rules

1. **One code path.** The API, the replay and the library all call `serving.decide_raw`. If the replay shows something, the service would have done it.
2. **No look-ahead.** Month m uses only what a lender would have known at m. A test cuts the records at m and checks the rebuilt state matches.
3. **Rules before results.** Thresholds, the playbook and the promotion rule were set in the PRD before the replay ran. One addition (the overlay, S6-16) came after the first run exposed a flaw, and is labelled as such.
4. **Honest valuation.** Books are valued on realised cash flows plus an experience-adjusted value of what's still open, with intervals and the early-read caveat for 2017–18.

### Where Stage 6 sits in CLARE

| Stage | Built | Used here |
|---|---|---|
| 1 | PD model | Scores every application; recalibrated by challengers |
| 2 | Reject inference | The shared route of the service (not replayed: post-2013 rejects have no FICO) |
| 3 | Economics and policy | E[NPV], default and payoff timing, loan value along a path |
| 4 | Decision engine | Every decision; risk-based price, PD ceiling, reasons, sizing for counteroffers |
| 5 | Stress, CECL, fairness | Charge-off lag (last payment + 5 months), credit-mix fairness check, the overlay mechanism |

## Primer

Stage 3's primer covers E[NPV] and the risk limit; Stage 4's covers pricing and reason codes; Stage 5's covers CECL and fair lending. This section adds what a lender in production deals with.

### Outcomes arrive late

A 36-month loan's default isn't known for up to three years. A lender judging its model in 2017 sees 2016 loans that are 6–18 months old, and most defaults haven't happened yet. So the raw default rate of a young book always looks good. The fix is to compare **at equal age**:

- Stage 3 measured **when** loans default: f(k), the share of a PD band's defaults whose last payment is in month k.
- With the 5-month charge-off lag, the share of lifetime charge-offs visible by month t is F(t) = Σ f(k) for k ≤ t − 5.
- So the **expected** charge-offs of a loan aged t are PD × F(t), and **actual ÷ expected (A/E)** at equal age is Σ actual ÷ Σ PD × F(t). A/E = 1 means the model is right so far, whatever the age.

The 95% interval uses a normal approximation on the count of charge-offs.

### Population stability (PSI)

PSI compares the distribution of a score or input now with a reference (here 2014), in deciles: Σ (now% − ref%) × ln(now% / ref%). The rule of thumb: below 0.10 stable, 0.10–0.25 watch, above 0.25 investigate. PSI catches **input** drift: a different kind of applicant. It can't catch the same applicants defaulting more, which is what happened in 2017–18.

### The winner's curse

In an auction the winner is often the bidder who over-estimated the prize. In lending the "prize" is the borrower and the "bid" is the rate: the lender offering the lowest rate wins, and it's lowest exactly where that lender under-estimates risk. If a competitor has information you don't, the loans you win are skewed towards the ones you got wrong. Lending Club's grade and rate are its own risk view, and Stage 1 leaves them out on purpose (they are Lending Club's pricing, i.e. leakage for a PD model). So the engine and Lending Club disagree, and the engine wins where it is more optimistic.

### Champion and challenger

The model in use is the **champion**. A **challenger** is a candidate replacement that runs in **shadow**: it scores every application but decides none. A promotion needs evidence on data the challenger wasn't fitted on, and a sign-off. Here the challenger is the champion with its sigmoid re-fitted (**recalibration**): ranking unchanged, levels corrected. That is the smallest change that fixes level drift, and the easiest to govern.

### Adverse action notices

Under the Equal Credit Opportunity Act (Regulation B), a lender that declines must give the **specific principal reasons**. Regulation B's commentary treats more than four as unlikely to help. When a credit score was used, the Fair Credit Reporting Act adds a disclosure of the score, its range and the key factors. The service builds an illustrative notice from the engine's reasons; a lawyer would have to approve the real one.

### Cost of funds and pass-through

A balance-sheet lender borrows to lend. Its **cost of funds** tracks market rates: here the 3-year Treasury (the term of the loans) plus a fixed spread. The engine prices each loan to earn a 4.45% hurdle **over** that cost, so when Treasuries rise, its rates rise. Lending Club is a marketplace whose investors set the return they accept, and its average rate barely moved over 2016–18.

### Terms

| Term | Meaning | In this project |
|---|---|---|
| Snapshot | The date the data was frozen | March 2019 (last payment date in the file) |
| As of m | What a lender would know at month m | `performance.state_as_of(df, m)` |
| Months on book (mob) | Age of a loan at m | From the issue month |
| A/E | Actual ÷ expected charge-offs at equal age | `performance.actual_vs_expected` |
| Market view | A/E on all Lending Club loans aged 12–18 months, scored by the champion | Tracks the model |
| Own book | Loans the engine won, at least 6 months old | Tracks the portfolio |
| Take-up | Whether a borrower accepts the engine's offer | Headline: if the engine's rate ≤ Lending Club's; sensitivity: logistic in the rate gap |
| Overlay | Multiplier on the decision PD | Stage 5 mechanism; set by the playbook here [S6-16] |
| PD ceiling | Highest decision PD the engine approves at its own price | 0.29 from Stage 4; the playbook can lower it |
| Risk-adjusted default rate | Mean model PD of the month's new bookings × own-book A/E | Compared with the 14.9% appetite |
| Challenger | Champion recalibrated on recent seasoned loans | `RecalibratedPD`, fitted by `challenger.fit_recalibration` |
| Strict / relative promotion rule | Challenger's interval must include 1 / champion's must exclude 1 | Strict in the headline, relative as a sensitivity |
| Credit-mix ratio | A group's approval ÷ the approval its FICO × DTI × purpose cells predict | Stage 5 method, `fairness.mix_adjusted_ratio` |
| Path value | Realised cash flows to the snapshot + expected value of the open balance | `performance.path_npv` |
| Experience-adjusted value | Open balances valued at booked PD × the book's own A/E by grade | Headline valuation |
| Serving bundle | The 2.6 MB of files the service needs | `service/model/`, from `tools/export_serving.py` |

## Code map

| Module | What it holds | Key functions and constants |
|---|---|---|
| `clare/serving.py` (new) | The one decision path; notices and counteroffers | `decide_raw()`, `decide_one()`, `counter_offer()`, `adverse_action_notice()` |
| `clare/schema.py` (changed) | Vectorised validator; batch that keeps going past bad rows; fast path for small requests | `validate_frame()`, `prepare_valid()`, `SMALL_BATCH` |
| `clare/engine.py` (changed) | Engine copies with changed settings | `DecisionEngine.with_overrides(cost_of_funds, pd_model, **config)`, `cost_of_funds` |
| `clare/market.py` (new) | Treasury download, funding curve, take-up | `download_treasury()`, `funding_curve()`, `take_up()` |
| `clare/performance.py` (new) | State as of a month, expected charge-offs at equal age, path value | `state_as_of()`, `cumulative_charge_off_share()`, `expected_charged_off()`, `actual_vs_expected()`, `path_npv()`, `SNAPSHOT`, `CHARGE_OFF_LAG` |
| `clare/monitoring.py` (new) | Checks and their thresholds | `THRESHOLDS`, `psi()`, `status_ae()`, `status_appetite()`, `status_air()`, `top_inputs()`, `reason_side_check()` |
| `clare/calibration.py` (changed) | Recalibrated PD on top of a base model | `RecalibratedPD(base, a, b)` |
| `clare/challenger.py` (new) | Fitting and testing challengers | `fit_recalibration()`, `make_challenger()`, `holdout_comparison()`, `AUC_TOLERANCE` |
| `clare/fairness.py` (changed) | Credit-mix ratio | `mix_adjusted_ratio()` |
| `clare/replay.py` (new) | The month loop, playbook, reviews and scorecard | `ReplayConfig`, `prepare_data()`, `run_replay()`, `book_values()`, `scorecard()`, `winners_curse()` |
| `service/app.py` (new) | FastAPI app | endpoints, middleware, lifespan |
| `service/decision_log.py` (new) | Parquet decision log, DuckDB summary | `DecisionLog` |
| `service/static/` (new) | Demo page (HTML, CSS, JS with Plotly) | three tabs |
| `tools/export_serving.py`, `tools/locustfile.py`, `tools/build_nb6.py` (new) | Serving bundle, load test, notebook generator | |

### How the pieces connect

- **`decide_raw`** takes raw applications (dicts or a DataFrame), validates them, engineers the model inputs, calls `engine.decide_batch` and returns one row per input, in order. Rows that fail validation come back `invalid` with their problems. `decide_one` wraps it for one application and adds the notice and the counteroffer.
- **`prepare_valid`** validates column-wise (`validate_frame`, fast for thousands of rows) or row by row for up to 16 rows (`validate_application`, fast for one). A test checks the two give identical messages.
- **`with_overrides`** makes a shallow copy of the engine with a new cost of funds, PD model or settings (ceiling, overlay). A new cost of funds rebuilds the rate table (about 0.5 s); the replay does this once a month.
- **`state_as_of`** turns the snapshot's final status and dates into a state at m. `expected_charged_off` multiplies PD by F(age) for each loan's PD band.
- **`run_replay`**, each month:
  1. builds the month's engine (cost of funds, champion, ceiling, overlay);
  2. decides the month's applications with `decide_raw`;
  3. decides them again with the original model at Lending Club's rate (same engine copy, `pd_overlay=1`), and with the challenger in shadow;
  4. applies take-up;
  5. rebuilds every loan's state as of m and runs the checks;
  6. runs the playbook, then fits or reviews a challenger.
- **`book_values`** values each application along its real path, at the engine's price and at Lending Club's. `scorecard` sums by book and vintage; `winners_curse` compares won and lost loans by grade.
- Tags such as `[S6-09]` point to decisions in `docs/stage6-service-PRD.md`.

## Notebook walkthrough

`stage-6/stage6-replay.ipynb` is generated by `tools/build_nb6.py` and runs in about 15–25 minutes: the headline replay plus two sensitivity replays, about 4 minutes each.

### Cell 0: title and scope

States what is replayed (every 36-month loan of 2016–18), what the engine faces (Lending Club's price, the Treasury curve, its own drift) and the snapshot caveat: 2016 loans are mostly resolved, 2017 half, 2018 barely started.

### Cell 1: setup

Imports and the house chart style. `DecisionEngine.load(device="cpu")` checks the provenance of the Stage 1–4 artifacts, so the replay can't run on a mismatched set.

### Cells 2–3: data

- `load_raw` reads Lending Club's 36-month loans issued 2014–18 from the CSV once and caches them as Parquet (1,434,328 rows).
- `prepare_data` validates every row with the service's validator and engineers the inputs. It also computes each loan's raw booster score once, so a recalibrated model only needs a sigmoid, not a new model run.
- **Output:** loans per year, validation failures (2016: 44, 2017: 311, 2018: 651; almost all "dti is required") and the state mix at the snapshot. In 2018, 87% of loans are still current.
- 2014 is the reference for drift (PSI) and 2014–15 are the first "market data" the replay can learn from.

### Cells 4–5: funding cost

- `download_treasury` caches the monthly mean of FRED `DGS3`. `funding_curve` adds a spread of **2.10%**, chosen so 2014 averages exactly Stage 3's 3%.
- **Output:** a chart of the cost of funds and the Treasury, 2014–18. The cost of funds averages **3.11% in 2016 and 4.73% in 2018** (monthly low 2.9% in mid-2016, high 5.0% in Oct 2018).

### Cells 6–7: the replay

`run_replay` loops over the 36 months; the thresholds are printed first. Each month prints one progress line: applications, cost of funds, approval rate, win rate, market A/E, own-book A/E and the actions taken.

**What to look for in the progress lines:**
- **Jan–Jun 2016:** approval 92–95%, win rate 25–32%, market A/E 0.97–1.00. The model looks fine.
- **Jul 2016:** the first own-book reading, **1.75**. The engine's won loans are already defaulting far faster than the model said.
- **Aug 2016:** own-book A/E 2.11, market A/E 1.00 → overlay × 2.0. The win rate falls from 44% to about 10%.
- **2017:** market A/E climbs through 1.1 (Feb) and 1.25 (Jun). The playbook cuts the ceiling three times (Feb, Jul, Nov). Challengers are fitted and rejected.
- **Jul 2018:** promotion. Market A/E drops to about 0.94. Approvals fall from 55% to 35%, because the ceiling and overlay were set on the old model's PD scale.

### Cells 8–9: monitoring

Four panels:
1. **A/E at equal age:** market (with its 95% band) and own book, with reference lines at 1, 0.9/1.1 and 1.25. The gap between the two lines is the winner's curse; the market line's rise is model drift.
2. **PSI:** PD and the largest of the top-10 inputs, against 2014. Mostly under 0.10; PD PSI briefly amber (0.10–0.12) in 2018. Inputs barely moved, so the drift is in outcomes.
3. **Rates:** Lending Club's mean rate, the engine's mean approved rate and the cost of funds.
4. **Approved and won:** shares of applications.

Then a count of green/amber/red months for every check, and the monthly table with the actions and the **response to every red flag** (for example "appetite: watching (1 of 2 months)", "fairness: fairness review logged").

### Cells 10–11: playbook actions and governance

- **The change log:** every action with its evidence: 5 challenger fits, 4 reviews, 1 promotion, 6 overlay settings, 3 ceiling cuts, 13 fairness reviews.
- **The reviews table:** holdout size, champion and challenger A/E with intervals, and each criterion as True/False.
  - Jul 2016 fails "closer to one" (the challenger is worse).
  - Jul 2017 and Jan 2018 pass "closer" but fail "interval includes one".
  - Jul 2018 passes everything.

### Cells 12–13: the winner's curse

- `winners_curse` compares won and lost loans by Lending Club grade: loans, engine and Lending Club rates, model PD, charge-offs to date, and A/E against the model PD with 95% intervals. `ae_decision_pd` is against the PD the engine actually used (after the overlay).
- **Output:** won loans run at **1.75×** against 1.11× for lost loans, and won is higher in every grade with enough loans. The bar chart shows the gap grade by grade (groups under 500 loans omitted).
- **Reading it:** the engine wins where it's cheaper. It's cheaper where its PD is lower than Lending Club's view, and those are the loans where Lending Club was usually right.

### Cells 14–15: books at the snapshot

- `book_values` values every application two ways (at the engine's price and at Lending Club's) along its real path. `scorecard` sums by book and vintage.
- The headline table: Lending Club's book **$143.3M**, Stage 3 policy at Lending Club's price **$199.7M**, the engine competing on price **$2.6M**, and the smooth take-up variants ($6.4M, $16.8M and $42.1M for scales 0.5, 1 and 2 points).
- `npv_booked_pd_$m` is the same at the booked PD ($204.4M, $242.3M, $8.5M). The ranking is the same; the experience adjustment mostly cuts 2018, which is still open.
- `npv_to_date_$m` is negative for every book because most principal hasn't come back yet. It's the cash position, not the value.

### Cells 16–17: sensitivities

Two full re-runs:
- **Relative promotion rule:** promotions in Jul 2017 and Jul 2018, market A/E red for **1** month instead of 13. The competitive book barely changes (136,609 loans, A/E 1.50, $1.7M).
- **No overlay:** the ceiling alone goes from 0.29 to 0.10 in Aug 2016. The won book is larger and riskier (166,690 loans, A/E 1.68, $7.8M).

### Cells 18–19: the service

- `TestClient` starts the FastAPI app in-process.
- The batch endpoint and **300 single requests** are compared with the library on the 300 raw July-2015 applications saved by Stage 4. Decisions are identical and PDs agree to 1e-9.
- Latency is measured in-process (it includes HTTP handling but not the network). The load test over real HTTP is in the README.
- One declined applicant's response is printed: decline type, rate, PD, three reasons, and a counteroffer ($1,900 at 18.35% instead of the $2,400 requested). The notice's principal reasons follow.

### Cells 20–21: acceptance criteria

Ten checks, all PASS:
- coverage of every 2016–18 loan through `decide_raw`;
- API = library;
- p95 < 100 ms;
- winner's curse with intervals;
- monthly funding and risk-limit reporting;
- every action logged with evidence;
- every red flag answered;
- promotions decided only by the test;
- side check 100%;
- no region below 0.8.

### Cell 22: saving artifacts

`save_bundle` writes `artifacts/stage6/` with its provenance (built from Stage 4, which pins Stages 1–3). `stage6_summary.json` is the compact summary the demo page's replay tab reads; `tools/export_serving.py` copies it into `service/model/`.

## Decision log

| Decision | Chosen | Why |
|---|---|---|
| Framework | FastAPI + Pydantic [S6-01] | Typed requests, automatic OpenAPI docs, async server |
| Front end | One page served by the API [S6-02] | One process to host; Plotly from a CDN |
| Hosting | Render, native Python, no Docker [S6-03] | Vercel's serverless size limit can't fit XGBoost + pandas + SHAP; the user ruled out Docker |
| Serving files | 2.6 MB bundle in the repo | The service needs only the model files, not the 123 MB of stage outputs |
| Decision log | Parquet by month + DuckDB [S6-04] | Append-only, no database server, SQL over the files |
| Replay path | `decide_raw` in-process | Same code as the API without measuring HTTP 988,585 times |
| What is known at m | Rebuilt from the snapshot [S6-08] | One snapshot is all the data has; a test checks it uses nothing after m |
| Competition | Cheaper offer wins, smooth take-up as sensitivity [S6-09] | Price is the one lever that can be measured on this data |
| Funding | 3-year Treasury + fixed spread [S6-10] | The loans' term; spread pins 2014 to Stage 3's 3% |
| Risk appetite | Model PD × own-book A/E | The decision PD hides the winner's curse; the overlaid PD would count it twice |
| Adverse selection | Overlay first, ceiling 2 months later [S6-16] | The ceiling alone cut approvals to 10% in one step |
| Challenger | Recalibration only [S6-13] | Fixes level drift, keeps ranking, smallest change to govern |
| Promotion rule | Strict (interval includes 1); relative as sensitivity | Chosen before the replay; the replay shows its cost |
| Fairness test | Raw, then after credit mix | The raw check alone blocked a correct recalibration |
| Valuation | Experience-adjusted headline, booked PD alongside | Every book runs above its PD; 2018 is mostly open |

## Known limitations

- **One competitor, price only.** Lending Club's rate stands in for the market; real take-up also depends on speed, amount and brand.
- **The engine only sees Lending Club's approved applicants.** It can't win the ones Lending Club turned away, which a real competitor would also see.
- **States are rebuilt from one snapshot;** cured delinquencies are invisible, charge-offs and payoffs are exact.
- **2017–18 are early reads.** Early-age A/E is noisy and front-loaded; the intervals and the booked-PD values show how much rests on it.
- **Policy cut-offs aren't re-derived when the model changes.** After the Jul 2018 promotion the ceiling and overlay bite harder than intended.
- **The overlay, ceiling rule and promotion rule are management choices.** S6-16 was added after the first run, which the PRD records.
- **The service is a demo:** one process, no authentication, a log that resets on the free host's restarts.
