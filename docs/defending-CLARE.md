# Defending CLARE: Likely Questions and Answers

Questions a reviewer, interviewer or credit-risk practitioner is likely to ask, with short answers and where the evidence lives. Every figure comes from the saved results (`artifacts/*/metrics.json`) and the stage READMEs. If a figure here disagrees with a README, the README wins.

## Numbers Worth Knowing

| What | Figure | Where |
|---|---|---|
| Data | Lending Club 36-month loans; train 2007–13, calibrate 2014, test 2015 (283,026 loans) | Stage 1 |
| PD model (2015) | AUC 0.684 (Lending Club's interest rate as a score: 0.678), KS 0.265, decile ECE 0.011; Brier 0.120 vs 0.127 for the base rate; mean PD 13.8% vs 14.9% actual; 67 features | Stage 1 |
| Reject inference | Uplift k = 1.732; bias on hidden 2014 rejects −10.3 → −0.9 pts; rejects' mean PD 16.0% → 27.8% | Stage 2 |
| Approval policy (2015 realised) | $75.7M vs Lending Club's $67.3M (+$8.4M, +12.5%; 95% CI +$7.1M to +$9.7M); default rate 13.9% vs 14.9%; approves 88.6%. Best naive grade or rate rule: +$0.3M | Stage 3 |
| Economics inputs | LGD 0.897; 3% cost of funds; 1% servicing; prepayment curve (39% run full term) | Stage 3 |
| Engine | Hurdle 4.45%; rate cap 25.89%; PD ceilings 0.29 (engine-priced), 0.172 (rejected applicants); ~25 ms per in-process call (p50 56 ms over HTTP) | Stage 4 |
| Expansion (2013, expected) | +26,824 loans (+34%), +$17.7M E[NPV]; $12.6M if reject PDs are 20% higher | Stage 4 |
| Severe recession | PD × 2.02, LGD +5 pts: 2015 book E[NPV] +$122M → −$75M | Stage 5 |
| CECL reserve ÷ realised loss | 2014 1.00 (calibration year), 2015 0.89, 2008 0.67 | Stage 5 |
| Fairness | No 2015 proxy group below 0.8; expansion: 25 of 39 states below 0.8 raw, 0.95–1.08 after credit mix | Stage 5 |
| Winner's curse (2016–18) | Loans won on price: A/E 1.75 vs 1.11 for loans lost; won priced 12.4% where Lending Club charged 15.2% | Stage 6 |
| Production replay value (2016–18) | Stage 3 policy at Lending Club's price $199.7M vs Lending Club's book $143.3M (realised to March 2019 plus the projected value of open balances); engine competing on price $2.6M | Stage 6 |
| Model drift | Market A/E 0.97 (early 2016) → 1.33 (2018); challenger promoted Jul 2018 at 1.00 | Stage 6 |

## The Whole Project

**Q: What is CLARE, in one sentence?**
A credit decision engine that estimates default risk, prices the loan, approves it only if its expected profit after funding and servicing costs is positive, and explains every decline. Each step is backtested on what actually happened to Lending Club's loans.

**Q: How do you know the results aren't overfitted?**
Every split is by time. Everything is fitted or chosen on 2007–2014; 2015 is touched only for the final test. Where a 2015 result looks attractive but could only be chosen with hindsight (the recession policy, the downturn overlay), it is labelled as hindsight and the setting stays off.

**Q: What's the weakest part?**
The expansion result. It is an expected value for applicants Lending Club rejected, so no outcome exists to check it against. It rests on the Stage 2 uplift k, which was measured on pseudo-rejects (risk register #1 in the README). The second weakest is the data itself: one lender, 2007–2015, no full recession in training.

**Q: What went wrong along the way?**
Two code reviews found 22 issues (`docs/fixes-PRD.md`). Three good examples:
- the engine silently fell back to the 4-feature reject model when a field was missing;
- 1,514 decline reasons said the opposite of the truth (e.g. "High use of bankcard credit" for someone with low use);
- re-running one stage could leave later stages built on old models.

All are fixed and covered by tests: reasons are now direction-aware with an independent side check (100% agree), the route is required, and every stage records the versions of the stages it was built from.

## Stage 1: PD Model

**Q: Why leave out Lending Club's grade and interest rate?**
They are Lending Club's own risk assessment. Using them would make the model a copy of Lending Club's view, and the rate is set after Lending Club has assessed the applicant. The PD is meant to be an independent view from borrower data available at application. The rate is used later, in Stage 3, where it is legitimately known: the policy decides whether to accept a loan at a given price.

**Q: AUC 0.684 is not high. Is the model good enough?**
It ranks at least as well as Lending Club's own price: the interest rate used as a risk score has AUC 0.678 on the same 2015 loans, and the model 0.684 without seeing grade or rate. It is in the published out-of-time range for Lending Club (Boston Fed WP 19-16 reports XGBoost AUC 0.66–0.69 at 12 months ahead), and it beats the logistic regression benchmark (0.672). Dollar decisions need calibrated levels as well as ranking: by risk decile every decile is within 2.1 points (decile ECE 0.011). The weaknesses are the level (13.8% predicted vs 14.9% actual in 2015, so deciles 2–6 under-predict by 1.4–2.1 points) and the grade tails (grade E 24.8% predicted vs 32.8% actual). And Brier 0.120 is only 5% better than predicting the base rate (0.127): ranking is the scarce part. Profit is where it shows: the Stage 3 policy beats Lending Club by $8.4M, against $0.3M for the best naive grade or rate rule.

**Q: Why does it under-predict 2015, and why not fix it?**
Defaults rose from 2014 to 2015, and calibration is fitted on 2014. Recalibrating on 2015 would use the test year. The consequences are reported, not hidden: Stage 3 shows the cautious direction would have paid, and Stage 5 shows a $43M reserve shortfall that follows from it.

**Q: Why monotone constraints?**
So that a higher FICO score can never raise PD and a higher DTI or larger loan can never lower it. Without them, noisy data can produce decisions that are impossible to justify to an applicant or a regulator. They also make reason codes for those features unambiguous. The tests check this property directly.

**Q: Why was state removed?**
Geography is a classic redlining proxy. Stage 5 compared the model with and without state: AUC 0.6843 vs 0.6838, realised NPV $76.0M vs $75.7M, lowest state approval ratio 0.84 vs 0.94. A cost of about $0.2M bought clearly more even approval rates. State is still kept as a column for monitoring.

## Stage 2: Reject Inference

**Q: What problem does it solve?**
Stage 1 only learns from approved loans. Rejected applicants are riskier in ways the model never sees, so an accepts-only model is too optimistic about them. Stage 2 measures and corrects that bias for the rejected applicants.

**Q: How can you validate it without reject outcomes?**
With a pseudo-reject experiment. On 2014 accepted loans, the riskiest 30% are treated as "rejected" and their outcomes hidden. Each method then predicts their default rate, which is known (23.2%). Accepts-only predicts 12.9% (−10.3 pts). Direct uplift predicts 22.3% (−0.9 pt). The uplift k is stable at 1.71–1.82 across reject rates of 20–40%.

**Q: Isn't that experiment too kind?**
Yes, and the README says so. Pseudo-rejects are rejected for risk alone; Lending Club also rejected for verification, fraud and policy reasons the data doesn't show, so the real gap may be larger. The engine therefore also requires rejected applicants to be profitable at k × 1.2. The only true validation would be lending to a small, capped sample of rejects.

**Q: Why uplift rather than parceling?**
Parceling retrains on the 4 shared fields, which can't tell a reject from an accepted look-alike, so its correction is spread over both groups and rejects get only part of it (bias −4.6 pts). Uplift applies the correction only to known rejects, and the engine always knows who was rejected.

## Stage 3: Expected Loss and Approval Policy

**Q: Why approve on expected NPV instead of a PD cutoff?**
Because the rate matters as much as the risk. A 20% PD loan at 25% interest can be profitable; a 7% PD loan at 6% may not be. On 2015 the NPV rule earned $75.7M against $74.8M for the original PD-cutoff plan (PD ≤ 0.315), at a lower default rate (13.9% vs 14.1%).

**Q: How is NPV calculated?**
Per loan:

E[NPV] = (1 − PD) × value if repaid + PD × value if it defaults

- The repaid value accounts for prepayment: only 39% of loans run the full term, and prepayment cuts interest income.
- The default value uses when defaults happen, LGD 0.897, and a 6-month recovery lag.
- Cash flows are discounted at the 3% cost of funds, net of a 1% servicing fee.

On 2014, expected and realised profit agreed (ratio 1.01). Before prepayment was modelled, the ratio was 1.46.

**Q: What is the price-aware PD, and isn't using the rate leakage?**
Stage 1 over-predicts grade A (7.2% vs 5.4%) and under-predicts grade E. Lending Club's price carries information Stage 1 lacks. A two-parameter logistic adjustment, fitted on 2014, combines Stage 1's PD with the rate. It isn't leakage, because the decision is "accept this loan at this price": the price is known at decision time. It adds $2.8M on 2015.

**Q: Is "+$8.4M vs Lending Club" a fair comparison?**
It's a like-for-like comparison: same loans, same cash-flow valuation, out of time. The engine can only decline loans Lending Club made; the 32,146 it declines realised −$8.4M at a 22.5% default rate. Two caveats:
- It's not a forecast: expected NPV for the 2015 book was $113.6M but realised $67.3M, because 2015 was worse than predicted.
- The profit model leaves out origination fees, capital and operating costs, so the dollar levels are not a full P&L. The comparison holds because both sides are valued the same way.

**Q: Why LGD 0.897, and why not use 2014–15 recoveries?**
LGD is dollar-weighted from 2007–13 charged-off loans and is flat across grades. In 2014–15 recoveries were still incomplete when the data was collected (25–28% show zero recovery vs 5% earlier), so using them would overstate losses.

**Q: What did the stress tests teach you?**
- Under-predicting PD is the costly direction: inflating PDs by 10–20% would have earned more in 2015.
- At a 5% cost of funds, the NPV rule declines low-rate grade A loans and the book's default rate rises above Lending Club's. So the NPV rule alone does not control risk, which is why Stage 4 adds PD ceilings.

## Stage 4: Decision Engine

**Q: Walk me through a decision.**
`decide(applicant, route)` runs five steps:

1. **Hard rules:** FICO ≥ 660, DTI < 40 (35 for rejected applicants), amount $1k–35k.
2. **PD:** price-aware PD if a rate is given, Stage 1 PD if not, and the Stage 2 uplift PD for rejected applicants.
3. **Price:** the given rate, or a risk-based rate.
4. **Size (optional).**
5. **Approve** if E[NPV] > 0 and PD is under the route's ceiling, with up to 3 reasons for any decline.

Inputs are validated first. The engine raises `ApplicationError` with every problem listed, never a silent fallback.

**Q: How does it set a rate?**
It picks the lowest rate whose expected return reaches 4.45% (the median for the 2014 book Stage 3 approves), capped at 25.89% (Lending Club's highest 2013 rate). The engine-priced book also has a PD ceiling of 0.29. Without it, the rate cap is the only brake and the engine approves 99.5% of 2014 applicants. 0.29 is the loosest ceiling that keeps the engine-priced book no riskier than the Stage 3 book (12.9% default rate).

**Q: What is the adverse-selection risk?**
Stage 1 under-prices loans Lending Club grades F–G and over-prices grade A. Against a competitor with better information, the engine would win the borrowers it under-prices and lose the ones it over-prices. The PD ceiling limits this; realised defaults of engine-priced loans by grade would need monitoring.

**Q: Why is loan sizing off?**
Offering less than requested lowers the model's PD, but a smaller loan was never made, so its outcome is unknown. The 2015 effect can only be bounded: −$2.3M to +$12.8M. It's also unclear how much of the size–risk link is causal: requested amount partly reflects income and need. Quoting it in the headline would be quoting a model's opinion of itself.

**Q: How confident are you in the +$17.7M expansion?**
Not very, and it's presented that way: expected, not realised. The safeguards:
- rejected applicants must stay profitable at k × 1.2 (expected NPV is $12.6M under that stress);
- their PD is capped at 0.172, so the combined book stays at Lending Club's default rate;
- every offer is assumed to be taken up, so the volume is an upper bound.

**Q: How do reason codes work, and how do you know they're right?**
They combine the engine's own reason (hard rule, risk limit, "offered interest rate too low for the risk") with the features that pushed PD up most, measured with SHAP. The wording depends on which side of the 2014 median the applicant is on.

An independent check rebuilds each reason's direction without the engine (from the monotone constraints or the median) and agrees on 100% of 73,254 reasons for 2015 declines. "Rate too low" is only shown when the engine would approve the applicant at its own price; it leads 19,320 of 32,147 2015 declines.

**Q: How do you stop mismatched model versions being used together?**
Each stage saves `provenance.json`: a hash of the Stage 1 model and feature list, plus hashes of the upstream stages it read. `DecisionEngine.load()` refuses to load if any of them differs from what's on disk.

## Stage 5: Stress, CECL and Fairness

**Q: Why not model default on unemployment?**
It was tried first. The effect is statistically significant but small: a 2008-sized unemployment rise moves PD by only 11–13%. Over 40 years of Fed card data, unemployment explains R² = 0.13 of losses, because 2008 was also a housing and credit-supply shock, and in 2020 stimulus cut losses while unemployment hit 13%. So the scenarios are taken from loss history instead: mild × 1.23 (2001), severe × 2.02 (2008–09).

**Q: What happens in a severe recession?**
The 2015 engine book's expected NPV goes from +$122M to −$75M, 69% of loans become loss-making, and every grade loses money. Every book breaks the default-rate limit in every stressed scenario. With hindsight, a mild-recession policy would have earned $76.2M in 2015 (vs $75.7M) at a 12.4% default rate. Nobody could have known that in January 2015, so it's reported as hindsight, not as a result.

**Q: What is CECL, and how good is your reserve?**
CECL requires a lender to reserve, on day 1, for all expected lifetime losses on a loan. Here the reserve is Σ PD × LGD × EAD. Against what was later realised, it was:
- 1.00× in 2014, which is the calibration year, so close to in-sample;
- 0.89× in 2015, the honest out-of-time figure;
- 0.67× in 2008.

For the 2015 engine book, the day-1 reserve was $181.5M against $224.5M of eventual provisions: a $43M shortfall that would have hit 2016–17 earnings. The scenario-weighted reserve is 6.3% of funded.

**Q: How can you check fair lending without race, sex or age?**
Only on proxy groups (region, state, zip3, income band, credit-history length), using the adverse impact ratio: each group's approval rate ÷ the highest group's, flagged below 0.8.
- **2015:** no group is flagged.
- **2013 expansion pool:** 25 of 39 states fall below 0.8 raw. Overall approval there is only 17.6%, so small differences in credit mix become large ratios. Comparing applicants with the same FICO band, DTI band and purpose, the ratios are 0.95–1.08.

That is an argument a compliance review would have to accept, not a pass. Removing state doesn't remove geography: zip3 calibration gaps remain because other features carry regional information.

**Q: Why is the downturn overlay off by default?**
The × 1.2 comes from pre-2015 evidence (2007–08 loans defaulted 1.21× the prediction), and on 2015 it would have earned $77.4M at a 12.9% default rate. Switching it on because 2015 shows it helped would be choosing a setting with hindsight. It's a management lever, documented and available.

## Stage 6: Decision Service and Production Replay

**Q: What does the replay actually do?**
It runs every 36-month loan Lending Club issued in 2016–18 (988,585) through the API's code path, one month at a time, using only what was known that month. Each month it prices the loans, competes with Lending Club's rate, updates the cost of funds from the 3-year Treasury, rebuilds every earlier loan's state as of that month, runs the monitoring checks, and acts on red flags. Outcomes come from the March 2019 snapshot.

**Q: How do you know there's no look-ahead?**
A loan's state at month m uses only dates up to m: paid off if the last payment is on or before m, charged off only once last payment + 5 months has passed. A test cuts the records at m (no final statuses or later payments) and checks the rebuilt state matches. Challengers are fitted on loans issued 24–12 months before they are fitted, and tested only on loans issued after their fit window.

**Q: What is the winner's curse result?**
Where the engine's price was below Lending Club's, it won the loan. Lending Club made every loan, so outcomes exist for won and lost loans alike. Won loans charged off 1.75× the model PD; lost loans 1.11×. It holds in every grade. The engine priced won loans at 12.4% where Lending Club charged 15.2%. Lending Club's grade and rate carry information the model deliberately leaves out, and where the two disagreed most Lending Club was usually right.

**Q: So is the model bad?**
It ranks as well as it did on 2015 (AUC 0.67–0.69 on 2016–17 holdouts). What it can't do is beat a lender that sees more. Using it to choose among loans at Lending Club's price added $56M over Lending Club's own book in 2016–18. Using it to undercut Lending Club made $2.6M. That is the main lesson of the stage.

**Q: Why two kinds of actual vs expected?**
The market view (every Lending Club loan, scored by the model) tracks the model; the own-book view (only loans the engine won) tracks the portfolio. In 2016 the market view was about 1.0 while the own book ran at 2×. The gap between them is selection, not model drift, and recalibration can't fix it. The overlay uses that split: decision PD × own-book A/E ÷ market A/E.

**Q: Why did it take until Jul 2018 to fix the drift?**
The promotion rule requires the challenger's 95% interval to include 1. The Jul 2017 and Jan 2018 challengers were clearly better (1.16 and 1.13 vs the champion's 1.25 and 1.35) but not yet at 1, so they were rejected. With a rule that promotes the better model when the champion is clearly off, the fix comes in Jul 2017 and the market check is red for 1 month instead of 13. I kept the strict rule as the headline because it was chosen before the replay, and report the other as a sensitivity.

**Q: The fairness check nearly blocked the right model. Isn't that a problem?**
At a 0.16 PD ceiling, a recalibration that raises PDs by about 30% pushed five small states below 0.8 on raw approval ratios. The model has no state input; after credit mix (FICO × DTI × purpose, the Stage 5 method) the ratios are fine. So the check is now raw, then credit mix, as the monitoring plan specified, both at reviews and in every month the monitor goes red (13 months, all explained by credit mix). A real lender would also run a less-discriminatory-alternative search.

**Q: How are books valued when most 2018 loans are still open?**
Realised cash flows to the snapshot, plus the expected value of each open balance from the Stage 3 economics on the remaining balance and term. The headline scales the remaining PD by each book's own actual ÷ expected by grade, because every book ran above its PD. At the booked PD the ranking is the same (Stage 3 policy $242M, Lending Club $204M, engine $8.5M).

**Q: Is the service real?**
It's a FastAPI app with typed requests, 422s that list every problem, request IDs, a Parquet decision log queried with DuckDB, rate limiting, an adverse action notice and a counteroffer. It runs on 2.6 MB of model files and is described by `render.yaml` for Render. It serves the original Stage 1 model; the replay's recalibrated champion is saved separately, because the Stage 1–5 results are built on the original.

**Q: What did building the API catch?**
A missing category sent as JSON null wasn't imputed like NaN, which changed 1 in 300 test PDs for single requests. Stage 1–5 results used DataFrames and were unaffected. It's fixed, with a regression test, and the notebook now checks all 300 single requests against the library.

## Hard Questions

**Q: Would you lend real money with this?**
Not as it is. It needs:
- data from the lender's own applicants and a period that includes a downturn;
- outcomes from a capped test-and-learn sample of approved rejects;
- a proper disparate-impact review with protected-attribute data, or a regulator-accepted proxy method;
- a pricing strategy that doesn't undercut a better-informed lender (Stage 6).

**Q: What would you do next?**
- Price against the market rather than from cost: use the competitor's rate as an input to the offer, so the engine only undercuts where its information is better.
- Add point-in-time economic inputs, so recessions and the 2017–18 drift are partly in the model rather than handled by recalibration.
- A promotion rule that takes the better of two imperfect models with a fast follow-up review, and calibration monitoring by state and zip as Stage 5 listed.

**Q: Why should I trust any of the numbers?**
- Each stage saves acceptance checks, and all of them pass.
- 95 tests run in CI against the published models, including single-call = batch, API = library, no look-ahead in the replay, monotonicity, closed-form economics checks, and that the engine reproduces Stage 3's decisions on 2015.
- A full re-run from raw data reproduces every metric exactly.
