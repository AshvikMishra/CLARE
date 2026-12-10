# Stage 6 — Live Decision Service and Production Replay PRD

**Goal:** Run CLARE the way a lender would. A public decision service anyone can test, and three years of simulated production (2016–2018) in which:
- the engine faces a real competitor (Lending Club's own prices);
- the engine faces a changing funding market (the 2016–18 Fed hiking cycle);
- the model drifts and has to be monitored, challenged and recalibrated.

**What it should demonstrate:**
- **Risk:** monitoring a model whose outcomes arrive late; deciding when to recalibrate; governing model changes.
- **Lending:** adverse action notices; counteroffers; vintage and seasoning analysis; portfolio limits.
- **Markets:** pricing against a competitor, with the winner's curse measured on real outcomes; funding cost passed through to prices.
- **Engineering:** a typed, versioned, logged API; a hosted demo; a replay of about 1M decisions through the same code path; monitoring jobs; load-tested latency.

**Status:** Decisions made 2026-12-08 (Decision column below); implemented 2026-12-08. Changes made during implementation are listed under [Implementation Notes](#implementation-notes). · **Effort:** ~10–12 days.

## Facts This Rests On

Checked on `data/accepted_loans.csv` (36-month loans) on 2026-12-08.

| | 2016 | 2017 | 2018 |
|---|---|---|---|
| Loans issued | 323,495 | 320,419 | 344,671 |
| Charged off by the data snapshot (Mar 2019) | 14.3% | 8.0% | 1.6% |
| Still current at the snapshot | 26.8% | 57.4% | 85.9% |
| Lending Club mean rate | 11.94% | 12.14% | 11.65% |

- **Inputs:** all Stage 1 input fields exist in 2016–18, with the same missing-value rates as in training. For example, `mths_since_last_delinq` is missing for 47–55% of loans in 2016–18 and 48–49% in 2014–15. The model can score these years unchanged.
- **Outcomes arrive late:** 2016 loans are mostly resolved, 2017 is half seasoned, 2018 has barely started. Monitoring therefore has to judge the model on partly seasoned loans, as a real lender does.
- **No rejected applicants in the replay:** rejects after Oct 2013 carry VantageScore, not FICO (Stage 2). The replay is accepted loans only, and the shared route is not replayed.
- **The funding market moved:** the Fed raised rates from 0.25–0.50% (Dec 2015) to 2.25–2.50% (Dec 2018). Stage 3 showed that at a 5% cost of funds, the NPV rule alone lets the book's default rate rise above the limit (15.2% vs 14.9%). The exact Treasury path will be downloaded from FRED during implementation.

## Decisions

The recommended option is first. Decisions by the user, 2026-12-08.

| ID | Proposal | Recommended | Alternatives | Effort | Decision |
|---|---|---|---|---|---|
| S6-01 | Service framework | FastAPI + Pydantic v2 request/response models, OpenAPI docs | Flask; plain Python package only | 1.5 d | Accept |
| S6-02 | Demo front end | One page served by the same FastAPI app (HTML + JS + Plotly): application form, decision, what-if sliders, monitoring tab | Streamlit (faster to build, looks generic, second process) | 1.5 d | Accept |
| S6-03 | Hosting | One Docker image on Hugging Face Spaces (free, Docker support). Image holds only the serving files (a few MB), not the 123 MB release | Render / Fly.io free tier; local Docker only | 0.5 d | **Alternative:** no Docker; Render native Python web service (Vercel's serverless functions can't fit XGBoost + pandas + SHAP under 250 MB) |
| S6-04 | Decision log | Append-only Parquet files by month, queried with DuckDB. Each row: request ID, inputs, output, reasons, model versions, latency | SQLite; Postgres (needs a hosted database) | 0.5 d | Accept |
| S6-05 | Adverse action notice | `/decide` returns a notice for every decline: up to 4 principal reasons, the credit score used and its range, the ECOA statement. Marked illustrative, not legal advice | Reasons only (current behaviour) | 0.5 d | Accept |
| S6-06 | Counteroffer | When a request is declined but a smaller amount is approvable (Stage 4 sizing), return it as a counteroffer, clearly labelled. Off in the replay headline, as in Stage 4 | No counteroffers | 0.5 d | Accept |
| S6-07 | Replay design | Month by month, Jan 2016 → Dec 2018, through the same service code (batch endpoint). Each month: decide that month's applications, update funding cost, run monitoring on what is known *at that month* | Score all 3 years in one batch (simpler, but loses the "as of" discipline) | 2 d | Accept |
| S6-08 | What is known at month m | Rebuild each loan's state as of m from the snapshot: paid off if fully paid with last payment ≤ m; charged off if charged off with last payment + 5 months ≤ m (the Stage 5 convention); delinquent if payments stopped before m − 1 and it later charged off or is late. Cures before the snapshot are invisible (stated limitation) | Use only loans fully resolved by m (much less data, very late signal) | 1 d | Accept |
| S6-09 | Competition | Lending Club's rate is the competing offer. A borrower takes the engine's offer only if its risk-based rate is ≤ Lending Club's. Report won and lost loans separately, with realised default rate against the engine's PD (**winner's curse, measured on real outcomes**). Sensitivity: take-up probability falling smoothly as the rate gap grows | No competition (every approved offer is taken, as in Stage 4) | 1 d | Accept |
| S6-10 | Funding cost | Monthly cost of funds = 3-year Treasury (FRED `DGS3`) + a fixed spread chosen so 2014's average equals Stage 3's 3%. Prices and NPV use the month's cost of funds | Keep a flat 3% (hides the rate cycle); full term-structure model | 0.5 d | Accept |
| S6-11 | Risk limit under rising rates | Keep the 0.29 PD ceiling, and report each month the book's expected default rate against the 14.9% limit. If it breaches for 2 months running, the playbook tightens the ceiling (as Stage 5 does for recessions) and logs the change | Re-solve the ceiling every month (overfits to noise) | 0.5 d | Accept |
| S6-12 | Monitoring set | Population stability (PSI) on PD and the top 10 inputs; actual vs expected charge-offs at the same months on book (vintage curves from Stage 3's default timing); calibration by grade and PD band; approval-rate gaps by region and state; reason side check; latency and error rate. Thresholds below | Fewer checks (PSI + calibration only) | 1.5 d | Accept |
| S6-13 | Recalibration (challenger) | A challenger = Stage 1 model with its sigmoid recalibrated on the most recent vintage that is 12+ months seasoned, using expected cumulative default at that age as the target. It runs in shadow (scores every application, decides nothing) and is promoted only if the criteria below hold. One promotion at most per 6 months | Full retrain on 2007–2015 (bigger change, more governance); no challenger | 1.5 d | Accept |
| S6-14 | Governance pack | Model card + validation summary (purpose, data, performance, limits, monitoring, change log with every promotion and ceiling change), built from the saved metrics | README only | 1 d | Accept |
| S6-15 | Load test | Locust against the hosted service and locally: p50, p95, p99 for single decisions and 1,000-row batches. Target p95 < 100 ms single, locally | None | 0.5 d | **Alternative:** local only |
| S6-16 | Adverse-selection overlay *(added during implementation)* | When the own book's actual ÷ expected is red for 2 months (2,000+ loans), scale the engine's decision PD by own-book A/E ÷ market A/E (both against the current champion), capped at 2, re-set at each review. The market part is model drift, which recalibration fixes; the rest is what winning on price selects. A new overlay restarts the risk-appetite count, so the price response acts before the PD ceiling is cut | Ceiling only (the first full run cut it from 0.29 to 0.10 in one step and approvals fell to 10%) | 0.5 d | Added under the delegated approach choice; for review |

## Part A — Decision Service (`service/`)

- **Endpoints:**
  - `POST /v1/decide`: one raw application plus `route`, and optional `rate`, `installment` and `counteroffer`. Validated with `clare.schema`; returns the decision, amount, rate, PD, EL, E[NPV], reasons, adverse action notice (if declined), model versions and request ID.
  - `POST /v1/decide/batch`: up to 5,000 rows; same output as a table.
  - `GET /v1/health`, `GET /v1/version` (the provenance hashes), `GET /v1/schema` (fields and ranges).
  - `POST /v1/sensitivity`: one field varied, the rest held fixed; optional `rate` prices every point at that rate, so the what-if matches `/v1/decide`. `GET /v1/policy`: hard rules, price limits, hurdle and PD ceilings (used by the demo's hints and charts). *(Added 2026-12-10 with the demo UI rework.)*
- **Errors:** invalid input returns 422 with every problem listed (`ApplicationError.problems`), never a 500. Engine failures return 500 with the request ID and are logged.
- **Same code path:** the service calls `DecisionEngine.decide` / `decide_batch` and nothing else. Results must match the library exactly (tested).
- **Logging:** structured JSON logs (request ID, route, decision, latency, versions) plus the decision log (S6-04). The data has no names or contact details; the demo stores nothing a visitor types beyond the application fields.
- **Public demo safety:** rate limit per IP, a maximum body size, batch disabled on the public instance.
- **Adverse action notice (S6-05):**
  - Regulation B asks for the specific principal reasons; its commentary treats more than four as unlikely to help, and the engine gives up to three. When a score was used, FCRA requires disclosing it with its range and key factors.
  - The notice is assembled from the engine's reason texts. Each "rate too low" decline becomes a priced counteroffer instead, because the engine would approve at its own price.

## Part B — Production Replay, 2016–2018 (`clare/replay.py`)

Each month m, in order:

1. **Market inputs:** cost of funds for m (S6-10); Lending Club's offered rate for each application (S6-09).
2. **Decide** that month's applications through the batch endpoint at two prices: Lending Club's rate (Stage 3 policy, comparable with earlier backtests) and the engine's risk-based rate (the competitive book). The champion decides; the challenger scores in shadow.
3. **Book** the loans won (risk-based) and approved (at Lending Club's rate).
4. **Observe** what is known at m (S6-08), for all loans booked so far.
5. **Monitor** (Part C), and apply the playbook: amber means investigate, red means a logged action.
6. **Govern:** challenger promotion test (S6-13) at most every 6 months; risk-limit check (S6-11).

**Final scorecard at the snapshot:**
- realised NPV to date plus expected NPV of the remaining balances, for each book;
- default rate against expected at equal seasoning;
- won vs lost loans (winner's curse);
- every action the playbook took, and what it changed.

**Leakage rule:** nothing in month m may use outcomes after m. Tests rebuild month m's monitoring from a copy of the data cut at m and check it matches.

## Part C — Monitoring (`clare/monitoring.py`)

| Check | Green | Amber | Red → action |
|---|---|---|---|
| PSI on PD | < 0.10 | 0.10–0.25 | > 0.25 → investigate inputs; consider challenger |
| PSI per top-10 input | < 0.10 | 0.10–0.25 | > 0.25 → data check (pipeline or market change?) |
| Actual ÷ expected charge-offs at equal months on book, latest seasoned vintage (CI) | CI includes 1.00 | outside 0.9–1.1, CI excludes 1 | outside 0.8–1.25 → challenger test |
| Expected default rate of new bookings vs 14.9% limit | under | within 0.5 pts | over for 2 months → tighten ceiling (S6-11) |
| Approval-rate ratio, region and state | ≥ 0.9 | 0.8–0.9 | < 0.8 → fairness review, raw and after credit mix |
| Reason side check | 100% | — | any failure → block release |
| p95 latency / error rate | < 100 ms / < 0.1% | — | over → ops issue |

Thresholds for PSI are the usual industry rule of thumb; the others are set here and recorded in `monitoring.json`.

## Part D — Markets: Competition and Funding

- **Winner's curse (S6-09):** Stage 4 flagged this risk without being able to measure it. In the replay it can be measured:
  - Where the engine's price is below Lending Club's, it wins the loan.
  - Lending Club made every loan, so realised outcomes exist for won and lost loans alike.
  - The test: do won loans default more than the engine's PD said, by grade? If so, by how much, and does the 0.29 ceiling contain it?
- **Funding pass-through (S6-10):** as Treasury yields rise, risk-based rates rise and low-margin loans turn NPV-negative. Report monthly:
  - cost of funds;
  - mean engine rate vs Lending Club's;
  - approval rate;
  - share of declines whose lead reason is "offered rate too low".
- **What a lender would conclude:** a short written section in the README. Who wins on price, what it costs in risk, and how the policy should respond.

## Part E — Governance (`docs/model-card.md`)

- **Champion/challenger promotion criteria (S6-13), on the latest 12+ month-seasoned vintage at equal age:**
  - the challenger's actual ÷ expected is closer to 1 and its CI includes 1;
  - AUC no worse than the champion's by more than 0.005;
  - no proxy group's approval ratio falls below 0.8 that wasn't already below it;
  - reason side check 100%.
- **Every promotion and policy change** gets a change-log entry: date, evidence, what changed, the new provenance hash. The engine's provenance check covers the challenger too.
- **Model card:** intended use, out-of-scope use (rejected applicants after 2013, 60-month loans, other lenders), data, performance by year, known limits (from the README), the monitoring plan.

## Outputs

| Path | Contents |
|---|---|
| `service/` | FastAPI app and front end; `render.yaml` for hosting |
| `clare/replay.py`, `clare/monitoring.py`, `clare/market.py` | Replay loop, monitoring checks, funding curve and competition |
| `stage-6/stage6-replay.ipynb` | Runs the replay; figures and scorecard |
| `stage-6/README.md` + walkthrough | Results, as for earlier stages |
| `artifacts/stage6/` | Decision log, monthly monitoring table, change log, `metrics.json`, provenance |
| `docs/model-card.md` | Governance pack (S6-14) |
| `tests/test_service.py`, `tests/test_replay.py` | API = library, error handling, no-leakage rebuild, notice content |

## Acceptance Criteria

- [x] `/v1/decide` matches `DecisionEngine.decide` exactly on 300 raw 2015 applications (batch and single); invalid input gives 422 with all problems listed
- [x] p95 single-decision latency measured locally and reported (target < 100 ms) · [ ] Hosted demo reachable on Render (`render.yaml` ready; needs the repo connected in Render)
- [x] Replay covers every 2016–18 36-month loan, month by month, through the service code path
- [x] No-leakage test passes: loan states for 4 sampled months rebuilt from records cut at that month match
- [x] Winner's-curse result reported by grade with confidence intervals
- [x] Funding cost path, repricing and the risk-limit check reported monthly
- [x] Every red flag has a logged response (an action, or the stated 2-month wait); every action is in the change log
- [x] Challenger promotion decided only by the stated criteria; the decision and evidence are saved
- [x] Model card complete; all earlier acceptance checks and tests still pass; CI runs the new tests

## Implementation Notes

Changes made while implementing, with the reason for each. The approach choices were delegated ("whichever approach you think is better considering compute efficiency and project demo"); the policy changes below are flagged for review.

**Approach (delegated):**
- **Serving bundle:** the service loads 2.6 MB of model files from `service/model/` (committed), not the 123 MB release. A test checks it decides exactly like the full artifacts.
- **Replay calls the service code in-process,** not over HTTP: `serving.decide_raw` is the function behind `/v1/decide/batch`. HTTP for 988,585 decisions would measure the network, not the engine.
- **Vectorised validator** (`schema.validate_frame`) for the replay (≈0.3 s per 28k rows), and the row validator for requests of up to 16 rows (≈0.2 ms). A test checks both give identical messages.
- **Cached 2014–18 Parquet** (`data/extra_datasets/replay_2014_2018.parquet`) so the 1.6 GB CSV is read once.
- **Shadow challenger decisions without reasons** (reasons are only needed for real declines).

**Policy changes (for review):**
- **S6-16, adverse-selection overlay.** The first full run had only the ceiling: in Aug 2016 it went from 0.29 to 0.10 in one step and approvals fell to 10%. The overlay prices the selection first; the ceiling follows if the appetite is still breached 2 months later. Both A/Es are against the current champion, so a promotion doesn't count the drift twice.
- **Risk-adjusted appetite (S6-11).** The appetite check uses the model PD of new bookings × own-book A/E on the model PD, once that is measurable (2,000+ loans, interval excluding 1). The decision PD alone would hide the winner's curse; the overlaid PD × A/E would count it twice.
- **Fairness after credit mix (S6-12, S6-13).** The promotion test and a monthly review apply the monitoring row's "raw and after credit mix": a group fails only if it is still below 0.8 after FICO × DTI × purpose. The raw check alone rejected the Jul 2018 challenger (A/E 1.00) because tighter ceilings make small states' raw ratios swing.
- **Experience-adjusted valuation.** Open balances are valued at booked PD × the book's own A/E by grade (headline), and at the booked PD (shown alongside).
- **Promotion rule sensitivity.** The strict rule (approved) is the headline; the relative rule (closer to 1 and the champion's interval excludes 1) is reported as a sensitivity.

**Bugs found and fixed:**
- JSON `null` in a categorical field wasn't imputed like NaN, changing 1 in 300 single-request PDs (also `prepare_applications` with dicts). Stage 1–5 results used DataFrames and are unchanged.
- Single-decision latency: 76 ms → 49 ms median by validating small requests row by row and building frames in one step.

## Results

Full results: [stage-6/README.md](../stage-6/README.md).

| | |
|---|---|
| Winner's curse | Won loans A/E 1.75 vs lost 1.11 against the model PD; higher in every grade |
| Books, 2016–18 (experience-adjusted) | Stage 3 policy at Lending Club's price $199.7M; Lending Club's book $143.3M; engine competing on price $2.6M |
| Drift | Market A/E 0.97 → 1.33; challenger promoted Jul 2018 at 1.00; strict rule rejected two better challengers (relative rule: red 1 month instead of 13) |
| Playbook | Overlay × 2.0 (Aug 2016) → × 1.40; ceiling 0.29 → 0.20 → 0.18 → 0.16; 13 fairness reviews, all explained by credit mix |
| Funding | Cost of funds 3.11% (2016) → 4.73% (2018) |
| Service | API = library on 300 applications. Locust over HTTP, one worker: single decision p50 56 ms, p95 78 ms; 1,000-row batch p50 340 ms; 0 failures. At 10 concurrent users one worker saturates at about 14.5 requests a second |

## Out of Scope

- Rejected applicants after Oct 2013 (VantageScore; would need a score mapping)
- 60-month loans
- Real money, real applicants, or storing anything a demo visitor would consider personal
- A full retrain or a new model architecture (only recalibration, S6-13)
- Securitisation and investor reporting

## Assumptions and Risks

- **Point-in-time states are reconstructed** from a single snapshot (S6-08). Loans that were delinquent and then cured look as if they always paid. Early delinquency is therefore slightly understated; charge-offs and payoffs are exact.
- **Competition is simplified:** Lending Club's rate stands in for the whole market, and borrowers choose on price alone in the headline. Real take-up depends on brand, speed and amount too; the smooth take-up sensitivity bounds it.
- **The applicant stream is Lending Club's approved loans:** applicants Lending Club turned away are never seen, as in the 2015 backtest.
- **2017–18 conclusions are early reads:** they rest on partly seasoned loans and will be stated with that caveat and confidence intervals.
- **Regulatory content is illustrative:** the adverse action notice follows the structure of Reg B and FCRA but is not legal advice.
- **Free hosting sleeps when idle** (Render free tier); the README will say so and give the local `uvicorn` command as the fallback.
