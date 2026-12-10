# Stage 6 - Decision Service and Production Replay, 2016–2018

This stage runs CLARE the way a lender would. The Stage 4 engine is served through an API with a demo page. The same code path is then replayed month by month over **every 36-month loan Lending Club issued in 2016–18 (988,585)**, using only what was known each month. In the replay the engine:
- competes with Lending Club on price;
- funds itself through the 2016–18 Fed hiking cycle;
- is monitored every month, with red flags leading to logged actions: a pricing overlay, a tighter PD ceiling, or a recalibrated challenger that has to pass a promotion test.

Design and decisions: [docs/stage6-service-PRD.md](../docs/stage6-service-PRD.md). Governance summary: [docs/model-card.md](../docs/model-card.md). Walkthrough: [CLARE Stage 6 — Decision Service and Production Replay Walkthrough](CLARE%20Stage%206%20—%20Decision%20Service%20and%20Production%20Replay%20Walkthrough.md).

## Headline

| Area | Finding |
|---|---|
| **Winner's curse, measured** | Where the engine's risk-based price beat Lending Club's, the borrower took it. Loans the engine **won** charged off **1.75×** what the model expected, against **1.11×** for the loans it lost. This holds in every grade (B 1.48 vs 1.13, C 1.70 vs 1.28, D 1.85 vs 1.35). Won loans were priced at 12.4% where Lending Club charged 15.2%: Lending Club saw risk the model could not. Stage 4 flagged this risk; Stage 6 measures it on real outcomes |
| **Competing on price doesn't pay** | Value at the March 2019 snapshot (cash realised so far plus the projected value of open balances), 2016–18 books: **Stage 3 policy at Lending Club's price $199.7M** vs Lending Club's own book $143.3M (**+$56.4M**); **engine competing on price $2.6M** on 138,725 loans. Using its model to *choose among* loans at the market price beats using it to *undercut* the market |
| **Monitoring caught the drift** | From late 2016, Lending Club loans charged off more than the model expected at the same age: actual ÷ expected went from 0.97 in early 2016 to 1.33 in 2018. Ranking held (AUC 0.67–0.69). The market check went red for 13 months; the recalibrated challenger fitted in Feb 2018 was promoted in Jul 2018 at 1.00 [0.97, 1.02] against the champion's 1.31, after which the market check read 0.93–0.95 |
| **Governance cost a year** | The strict promotion rule (challenger's interval must include 1) rejected the Jul 2017 and Jan 2018 challengers, which were better (1.16 and 1.13 vs 1.25 and 1.35) but not yet at 1. Under the relative rule (promote if closer and the champion's interval excludes 1), the model is fixed in Jul 2017 and the market check is red for 1 month instead of 13 |
| **Playbook** | Own book red for 2 months in Aug 2016 (A/E 2.11 on the model PD vs 1.00 for the market) → adverse-selection overlay × 2.0 on the decision PD, re-set as evidence came in (× 1.40 from May 2018). Risk-adjusted default rate of new bookings above the 14.9% appetite → PD ceiling 0.29 → 0.20 (Feb 2017) → 0.18 (Jul 2017) → 0.16 (Nov 2017). Every red flag has a logged response: an action, or the stated 2-month wait before one |
| **Funding** | Cost of funds = 3-year Treasury + 2.10% (set so 2014 averages Stage 3's 3%): **3.11% in 2016 → 4.73% in 2018** (monthly 2.9% to 5.0%). The engine passes it through to its rates; Lending Club's average rate barely moved (11.9% → 11.7%) |
| **Service** | FastAPI, `/v1/decide` with adverse action notice and counteroffer, batch endpoint, versions, schema, decision log. API = library on 300 raw applications (batch and single). Single decision p50 56 ms, p95 78 ms over HTTP; 1,000-row batch 340 ms |

## A. The Replay

**Each month, from Jan 2016 to Dec 2018** (`clare/replay.py`):

1. **Market:** that month's cost of funds (match-funded: each loan keeps its origination month's rate).
2. **Decide** the month's applications through `serving.decide_raw` (the API's code path) three ways:
   - the champion at its own risk-based price;
   - the original Stage 1 model at Lending Club's rate (the Stage 3 policy, for continuity with Stages 3–5);
   - the challenger, in shadow.
3. **Compete:** the borrower takes the engine's offer only if its rate is no higher than Lending Club's. Sensitivity: take-up falls smoothly with the rate gap (logistic, scale 0.5, 1 and 2 points).
4. **Monitor** what is known at that month (below), and **act** on red flags.

**What is known at month m** is rebuilt from the March 2019 snapshot. A loan is:
- **paid off** if its last payment ≤ m;
- **charged off** if it charged off and last payment + 5 months ≤ m (the Stage 5 convention);
- **delinquent** if payments stopped before m − 1 and it later charged off or is late;
- **current** otherwise.

A test rebuilds the state from records cut at m and checks it matches. Loans that went delinquent and then cured look as if they always paid, so early delinquency is slightly understated; charge-offs and payoffs are exact.

**Applications:** Lending Club's approved loans. The engine never sees applicants Lending Club turned away. 1,006 rows (0.1%) fail input validation, almost all "dti is required", and are rejected as a live service would reject them.

## B. Monitoring

| Check | 2016–18 |
|---|---|
| Market actual ÷ expected (all Lending Club loans 12–18 months old, scored by the champion) | 0.97–1.00 in H1 2016; above 1.1 from Feb 2017; red (> 1.25) from mid-2017; 1.33 through 2018. Red for 13 months under the strict rule |
| Own book actual ÷ expected (won loans ≥ 6 months old) | 1.75 at first reading (Jul 2016) and 2.11 in Aug 2016, against the decision PD; about 1.5 by late 2018 as the overlay changed what was won. Against the recalibrated champion after Jul 2018: 1.24–1.28 |
| PSI on PD and the top 10 inputs vs 2014 | PD PSI green for 30 months, amber (0.10–0.12) in Jan 2018 and Aug–Dec 2018; never red. The drift is in outcomes, not inputs: similar applicants defaulted more |
| Risk-adjusted expected default rate of new bookings vs 14.9% | Red in Jul–Aug 2016 (25%: model PD 12% × own-book A/E 2.1), then on and off until the third ceiling cut (Nov 2017); green in 2018 except an amber June |
| Approval ratio by region and state | Region never below 0.8. State (raw) below 0.8 in 13 months (May 2017 and all of 2018, lowest 0.73) as tighter ceilings cut approvals to 35–55%; each red month's fairness review found the gaps explained by credit mix (see C) |
| Reason side check | 100% every month |

**Two views of actual vs expected, on purpose.** The market view tracks the *model*: every loan, so it's large and unbiased by the engine's choices. The own-book view tracks the *portfolio*: only loans the engine won, so it shows what competition selects. Recalibration fixes the first; only pricing or the ceiling can fix the gap between them.

## C. The Playbook and Model Governance

| Trigger | Action | Replay |
|---|---|---|
| Own book red 2 months (2,000+ loans) | **Adverse-selection overlay [S6-16]:** decision PD × own-book A/E ÷ market A/E, both against the current champion, cap 2. The market part is model drift (recalibration's job); the rest is what winning on price selects | Aug 2016 × 2.0; × 1.75, 1.89, 1.67, 1.51, then × 1.40 from May 2018 |
| Risk-adjusted default rate of new bookings over 14.9% for 2 months | Tighten the PD ceiling to the loosest that would have kept the last 2 months under the limit. A new overlay restarts the count, so pricing acts first | 0.29 → 0.20 → 0.18 → 0.16 |
| Market A/E red, or PD PSI red, or a scheduled review | Fit a challenger: champion recalibrated on loans issued 24–12 months earlier, against the expected charge-offs at each loan's age | 5 fitted |
| Review (January, July), challenger ≥ 3 months in shadow | Promotion test (below); at most one promotion per 6 months | 4 reviews, 1 promotion |
| Approval ratio below 0.8 for a region or state | Fairness review: raw, then after credit mix (FICO × DTI × purpose, the Stage 5 method); unexplained gaps escalate to compliance | 13 reviews, all explained by credit mix (lowest adjusted ratio 0.88) |

**Promotion test,** on loans issued after the challenger's fit window. All must hold:
- its actual ÷ expected is closer to 1 than the champion's **and** its 95% interval includes 1;
- AUC no more than 0.005 below the champion's (recalibration preserves ranking, so equal);
- no state or region newly below a 0.8 approval ratio **after credit mix** (FICO × DTI × purpose, as in Stage 5);
- reason side check 100%.

| Review | Champion A/E | Challenger A/E | Result |
|---|---|---|---|
| Jul 2016 | 0.992 [0.964, 1.020] | 1.030 [1.002, 1.059] | Rejected: worse |
| Jul 2017 | 1.254 [1.231, 1.278] | 1.160 [1.137, 1.182] | Rejected: closer, but its interval excludes 1 |
| Jan 2018 | 1.354 [1.323, 1.384] | 1.128 [1.100, 1.156] | Rejected: same reason |
| Jul 2018 | 1.308 [1.278, 1.338] | **0.997 [0.971, 1.023]** | **Promoted** |

**The fairness check needed credit mix.** At a 0.16 PD ceiling, a challenger that raises PDs by about 30% pushes several small states below a 0.8 raw approval ratio (AL, AR, MI, MS, NV in Jul 2018). The model has no state input; after credit mix their lowest ratio is 0.93, so the gap comes from applicants' credit profiles. The raw check alone would have blocked a correct recalibration. The PRD's monitoring row already required "raw and after credit mix"; the promotion test and the monthly review now apply it.

**Policy thresholds belong to a model.** After the Jul 2018 promotion, the recalibrated PDs are about 30% higher, but the 0.16 ceiling and the × 1.40 overlay were set on the old model's scale. Approvals fell from 55% to 35% and the win rate from 12% to 4–5%. A real change process re-derives PD cut-offs with the new model; this playbook doesn't, and the late-2018 book is smaller for it.

## D. Markets: Competition and Funding

**The winner's curse** (2016–18, outcomes at the snapshot; actual ÷ expected against the model PD at equal age):

| Lending Club grade | Won: loans | Won: A/E | Lost: loans | Lost: A/E | Won: engine rate vs Lending Club |
|---|---|---|---|---|---|
| B | 27,037 | 1.48 [1.43, 1.54] | 183,964 | 1.13 [1.11, 1.14] | 10.1% vs 11.0% |
| C | 67,694 | 1.70 [1.67, 1.73] | 52,684 | 1.28 [1.26, 1.30] | 12.3% vs 14.2% |
| D | 33,594 | 1.85 [1.82, 1.89] | 3,967 | 1.35 [1.29, 1.41] | 13.9% vs 18.4% |
| E | 8,360 | 1.89 [1.83, 1.94] | 15 | — | 14.8% vs 22.8% |
| All | 138,725 | **1.75 [1.73, 1.76]** | 456,717 | **1.11 [1.10, 1.12]** | 12.4% vs 15.2% |

- **Why:** Lending Club's grade and rate carry information the model leaves out (by design: they are Lending Club's own pricing, and Stage 1 excludes them as leakage). Where the engine priced a loan well below Lending Club, Lending Club usually knew something. The model's own grade miscalibration (Stage 4: it under-prices what Lending Club grades F–G) is part of the same story.
- **Lost loans** were the ones the engine over-priced (12.5% vs Lending Club's 9.1%, mostly grade A–B). They charged off close to the market level.
- **The overlay helps risk, not value.** It cut the won book's A/E from 1.68 (no overlay) to 1.51, and the ceilings did the rest of the risk work. Neither made competing on price worth much (below).

**Funding.** The 3-year Treasury rose from 0.8% (Jul 2016) to 2.9% (Oct 2018). The engine's rates for the same risk rose with it (the 4.45% hurdle is over the cost of funds): its mean approved rate went from about 12.0% to 12.9% while Lending Club's stayed near 12%. With the overlay and ceilings on top, it won 25–44% of applications in 2016 before the overlay and 4–12% in 2018.

## E. Books at the Snapshot

Value = realised cash flows to March 2019, discounted at each loan's origination cost of funds, plus the expected value of balances still open. Open balances are valued at the booked PD times the book's own actual ÷ expected by grade (**experience-adjusted**, the headline): every book here runs above its PD. Values at the booked PD are shown for comparison.

| 2016–18 book | Loans | Funded | Default rate to date | A/E | Value, booked PD | **Value, experience-adjusted** |
|---|---|---|---|---|---|---|
| Lending Club's book | 988,585 | $12.76B | 7.8% | 1.29 | $204.4M | **$143.3M** |
| Stage 3 policy at Lending Club's price | 782,991 | $9.45B | 8.2% | 1.34 | $242.3M | **$199.7M** |
| Engine competing on price (headline) | 138,725 | $1.69B | 12.5% | 1.51 | $8.5M | **$2.6M** |
| — smooth take-up, scale 0.5 pts | 143,811 | $1.75B | 12.2% | 1.48 | $12.4M | $6.4M |
| — smooth take-up, scale 1 pt | 157,480 | $1.91B | 11.5% | 1.42 | $23.3M | $16.8M |
| — smooth take-up, scale 2 pts | 189,521 | $2.31B | 10.2% | 1.31 | $50.6M | $42.1M |

- **Stage 3 at Lending Club's price** beats Lending Club's book in every vintage (2016 $58.5M vs $48.8M; 2017 $74.6M vs $69.3M; 2018 $66.6M vs $25.2M). Its default rate to date is slightly higher (8.2% vs 7.8%) because it lends at Lending Club's higher-rate grades where the margin covers the risk.
- **Smoother take-up helps the engine** because it also wins some loans where its price is slightly *above* Lending Club's, which are the over-priced, safer loans. Under any take-up, competing on price is worth a fraction of choosing at the market price.
- **2017–18 are early reads.** 2018 loans are 3–14 months old at the snapshot; their A/E is high partly because early defaults come first. The experience adjustment and the intervals say how much rests on that.
- **Path value differs from Stage 3's method.** Stage 3 spreads a payoff's payments evenly; here each loan follows its actual path, which values prepayments lower. On 2015 loans the path method gives $62.4M where Stage 3 gives $67.3M for Lending Club's book, so compare books within a stage, not across stages.

**Sensitivities** (full replay re-run):

| | Promotions | Months market A/E red | Engine book: loans | A/E | Value |
|---|---|---|---|---|---|
| Headline (strict rule, overlay on) | Jul 2018 | 13 | 138,725 | 1.51 | $2.6M |
| Relative promotion rule | Jul 2017, Jul 2018 | 1 | 136,609 | 1.50 | $1.7M |
| No overlay (ceiling only: 0.29 → 0.10 in one step, Aug 2016) | Jul 2018 | 13 | 166,690 | 1.68 | $7.8M |

The relative rule fixes the model a year earlier, which matters most for monitoring and reserves. It changes the competitive book little: a better-calibrated PD raises prices across the board, but it doesn't add the information Lending Club has.

## What a Lender Would Conclude

1. **Don't compete on price with this model.** The loans you win are the ones a better-informed competitor priced higher. Use the model to choose which loans to make at the market price; that is where it adds value (+$56M over 2016–18 here).
2. **Watch your own book, not just the market.** The model looked well calibrated on the market in 2016 (A/E ≈ 1.0) while the book it was winning ran at 2×. Only the own-book view showed it.
3. **Separate drift from selection.** Market A/E is the model's drift (recalibrate); own-book A/E ÷ market A/E is selection (price or limit). The overlay uses exactly that split.
4. **Write promotion rules for the error you fear most.** The strict rule avoids promoting a model that is still wrong, and kept one that was more wrong for a year. A rule that promotes the better of two imperfect models, with a fast follow-up review, would have served better here.
5. **Funding costs are a competitive variable.** A lender that passes rate rises through, against a marketplace whose investors absorb them, loses volume when rates rise.

## Service

`service/app.py` (FastAPI), with the demo page at `/`:

| Endpoint | |
|---|---|
| `POST /v1/decide` | One raw application (or the 4-field shared route). Returns decision, amount, rate, PD, EL, E[NPV], monthly payment, reasons, model versions and request ID. Declines carry an **adverse action notice** (up to 4 principal reasons, the score used with its range and key factors, ECOA and FCRA statements; marked illustrative) and, if asked, a **counteroffer**: the largest smaller amount the engine would approve, labelled as such |
| `POST /v1/decide/batch` | Up to 5,000 rows; bad rows come back `invalid` with their problems, the rest are decided. Disabled on the public instance |
| `POST /v1/sensitivity` | PD, rate and decision as one field varies (what-if sliders) |
| `GET /v1/health`, `/v1/version`, `/v1/schema`, `/v1/examples`, `/v1/monitoring`, `/v1/log/summary` | Status, provenance hashes, field ranges, sample applicants, the replay summary, and a DuckDB summary of the decision log |

- **Invalid input → 422** listing every problem; engine failures → 500 with the request ID; never a stack trace.
- **Decision log:** every decision is appended to Parquet files by month (`logs/decisions/`), with inputs, output, versions and latency.
- **Public safety:** per-IP rate limit, body-size limit, batch off.
- **Serving bundle:** `service/model/` (2.6 MB, committed) holds only the files decisions need: the PD model, Stage 2 uplift model, Stage 3 policy, Stage 4 settings and schema. `tools/export_serving.py` writes it; a test checks it gives the same decisions as the full artifacts.
- **Same code path:** the API, the replay and the library all call `serving.decide_raw`. Tests check API = library on 300 raw applications, batch and single.

**Bug found by the API:** a missing category sent as JSON `null` was not imputed (the training imputer only treats NaN as missing), which changed the PD for 1 in 300 test applicants. It also affected `prepare_applications` with a list of dicts (Stage 4 Quick Start). Stage 1–5 results used DataFrames and are unchanged. Fixed, with a regression test.

**Load test** (`tools/locustfile.py`, Locust over HTTP against one uvicorn worker on a laptop CPU, 60 s each):

| Scenario | Requests | p50 | p95 | p99 | Failures |
|---|---|---|---|---|---|
| Single decisions, one user at a time | 501 | **56 ms** | **78 ms** | 120 ms | 0 |
| 1,000-row batches, one at a time | 97 | 340 ms | 480 ms | 540 ms | 0 |
| 10 users, singles and batches mixed: singles | 825 | 560 ms | 700 ms | 780 ms | 0 |
| 10 users, singles and batches mixed: batches | 32 | 2.5 s | 2.6 s | 2.8 s | 0 |

- **The p95 < 100 ms target is met** for a single decision without a queue.
- **One worker is one CPU core.** At 10 concurrent users it serves about 14.5 requests a second, so requests queue (and wait behind batches). Scaling is more workers or instances, and batches on a separate queue.
- **Getting single requests fast:** a row-by-row validator for small requests (60× faster than the column-wise one, same messages, tested) and building frames in one step. In-process median went from 76 ms to 49 ms.
- **A batch is about 0.34 ms per application,** 160× cheaper per decision than a single request: most of a single request's time is fixed overhead (validation, pandas, the model call).

## Limitations

- **Lending Club's rate stands in for the whole market,** and borrowers choose on price alone in the headline. Smooth take-up bounds this.
- **Applicants Lending Club turned away are never seen.** The engine can't win loans Lending Club declined.
- **Point-in-time states are reconstructed** from one snapshot; cures are invisible.
- **2017–18 are early reads,** as above.
- **The overlay, the ceiling rule and the promotion rule are management choices,** chosen before the replay and documented in the PRD (S6-16 added during implementation, after the first run cut the ceiling to 0.10 in one step).
- **Fairness is checked on proxies only,** as in Stage 5.
- **Regulatory text is illustrative,** not legal advice.

## Outputs

`artifacts/stage6/` (gitignored; in the release): `decisions.parquet` (every replayed application: decisions at both prices, shadow decision, take-up, outcome, value), `monitoring.parquet` (36 months × every check), `change_log.json`, `reviews.json`, `scorecard.parquet`, `winners_curse.parquet`, `champion_final.joblib`, `stage6_summary.json` (for the demo page), `metrics.json` and `provenance.json`.

## How to Run

```bash
python tools/build_nb6.py stage-6/stage6-replay.ipynb && python tools/run_nb.py stage-6/stage6-replay.ipynb   # ~25 min
python tools/export_serving.py                       # refresh service/model/ (copies the replay summary)
uvicorn service.app:app --port 8000                  # http://127.0.0.1:8000 and /docs
```

The replay needs the Lending Club CSV (it builds a 2014–18 Parquet cache once) and downloads the 3-year Treasury series from FRED once. Each full replay takes about 4 minutes on a laptop CPU. The service only needs `requirements-serve.txt` and `service/model/`.

**Deploying:** `render.yaml` describes a free Render web service (native Python, no Docker). Connect the GitHub repo in Render and it builds from that file. The free tier sleeps when idle; the first request after a sleep takes about a minute.
