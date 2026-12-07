# Stage 3 - Expected Loss and Approval Policy

Turns PD into approve/decline decisions for a **balance-sheet lender** (3%/yr cost of funds, 1% servicing fee) and backtests them on **realised** 2015 cash flows against Lending Club's actual book.

Design and decisions: [docs/stage3-policy-PRD.md](../docs/stage3-policy-PRD.md).

## Headline (2015 out-of-time backtest, 283,026 loans)

| Policy | Approval rate | Default rate | Realised NPV | vs Lending Club |
|---|---|---|---|---|
| Lending Club book (approve all) | 100% | 14.9% | $67.3M | — |
| **NPV > 0, price-aware PD (primary)** | **88.4%** | **13.9%** | **$76.1M** | **+$8.8M (+13%)** |
| NPV > 0, price-blind (Stage 1 PD) | 79.4% | 14.0% | $72.1M | +$4.8M |
| PD cutoff ≤ 0.325 (original plan) | 96.9% | 14.2% | $74.2M | +$6.9M |

- **The primary policy earns 13% more at a 1-point lower default rate.** The 32,785 loans it declines realised **−$8.8M** with a 22.7% default rate.
- **By grade:** it keeps nearly all the profit in grades A and B, adds money in C and D, and cuts the losses in E–G from −$4.0M to −$1.1M.
- **Every parameter was chosen on 2014.** On 2014 the primary policy realised $87.2M vs $86.6M for the book: a smaller gain, because 2014 had fewer bad loans to avoid.

## Economics

For each loan, using its own rate, installment and PD:

$$E[NPV] = (1 - PD)\sum_T g(T)\,NPV_{repay}(T) + PD\sum_k f(k)\,NPV_{default}(k)$$

| Input | Value | Source |
|---|---|---|
| LGD | **0.897** (dollar-weighted) | 2007–13 charged-off loans. Flat across grades (0.86–0.91). 2014–15 recoveries are incomplete (25–28% show zero recovery vs 5%), so they are not used. |
| Default timing f(k) | Average 15.8–18.3 payments before default, by PD band | 2007–13 charged-off loans. Safer loans default later. |
| Payoff timing g(T) | Average payoff month 26.5; 39% run the full term | 2007–13 repaid loans. **Prepayment** cuts interest income. |
| Recovery lag | 6 months after the last payment | Assumption: charge-off at about 120 days past due, then collection |
| EAD, EL | EAD = expected balance at default; **EL = PD × LGD × EAD** | Per loan |

**Realised NPV** applies the same cash-flow logic to each loan's actual payment totals. Payments are spread evenly up to the last payment date, because monthly cash flows aren't in the data; the totals are exact.

**Economics check (2014):** expected $87.5M vs realised $86.6M (ratio 1.01), and every PD decile has the same sign for expected and realised. Before prepayment was modelled the ratio was 1.46, which is how prepayment was found to matter.

## Price-Aware PD

Stage 1 deliberately leaves out Lending Club's grade and rate, so it is an independent risk view. It therefore **over-predicts grade A (7.1% vs 5.4% actual) and under-predicts grade E (22.1% vs 27.0%)**: Lending Club's price carries information Stage 1 doesn't have. For grade A's thin margins (7.5% rate), that over-prediction flips good loans to negative NPV.

The policy decides whether to accept a loan **at a known price**, so the price is legitimate decision-time information. A 2-parameter adjustment is fitted on 2014:

$$\text{logit}(PD_{priced}) = -1.196 + 0.786\,\text{logit}(PD_{Stage1}) + 0.0605\,\text{int\_rate}$$

- **Effect:** on 2014, grade A goes from 7.1% to 5.9% (actual 5.4%) and grade E from 22.1% to 27.5% (actual 27.0%).
- **On 2015:** this adds $4.0M over the price-blind policy.
- **Scope:** Stage 1 is unchanged. Stage 4's rejected applicants have no price and keep the plain PD.

## Stress Tests (2015, PD_max held at the 2014 value)

| Scenario | Approval rate | Default rate | Policy realised NPV | Lending Club | Beats Lending Club by |
|---|---|---|---|---|---|
| Base | 88.4% | 13.9% | $76.1M | $67.3M | +$8.8M |
| PD × 1.1 | 82.5% | 13.3% | $77.6M | $67.3M | +$10.3M |
| PD × 1.2 | 76.3% | 12.8% | $78.2M | $67.3M | +$10.9M |
| LGD − 5 pts | 91.1% | 14.1% | $74.8M | $67.3M | +$7.5M |
| LGD + 5 pts | 85.4% | 13.6% | $77.1M | $67.3M | +$9.7M |
| Cost of funds 2% | 94.3% | 14.1% | $113.2M | $108.2M | +$5.0M |
| Cost of funds 5% | 55.2% | **15.1%** | $18.0M | −$12.3M | +$30.3M |

- **Being more conservative would have paid off in 2015.** Stressed PDs earn more, because 2015 loans performed worse than 2014 predicted. Under-predicting PD is the costly direction.
- **At a 5% cost of funds the risk limit breaks.** Low-rate grade A loans turn NPV-negative and are declined, leaving a riskier, higher-yield mix. Default rate rises to 15.1%, above Lending Club's 14.9%. Profit still beats the book by $30.3M (the book loses money at that funding cost), but **PD_max must be re-chosen whenever funding costs change.** The NPV rule alone does not control risk.

## Limitations

- **Expected profit is not a forecast out-of-time:** 2015 expected NPV ($113.2M for the book) is well above realised ($67.3M). Three reasons:
  - higher 2015 default rates than predicted (Stage 1 under-predicts by 6.8%);
  - faster prepayment;
  - incomplete 2015 recoveries.

  The decisions still beat the book, but the expected dollar levels should not be quoted as forecasts.
- **Grade-level economics:** even with the price-aware PD, 2014 expected vs realised is off by grade (A ×0.72, E ×1.79). The totals and decile signs are right, so the decisions are sound, but per-grade profit estimates are rough.
- **Prepayment and recovery lag are pooled:** one payoff curve for all loans (prepayment was flat across grades in 2007–13) and a fixed 6-month recovery lag.
- **Calibration overlap:** Stage 1's calibrator and the price-aware adjustment were both fitted on 2014, the year used for selection. The 2015 backtest is the clean test.
- **Requested amounts and Lending Club's prices are taken as given.** Loan sizing is Stage 4.

## Outputs (`artifacts/stage3/`, gitignored)

| File | Contents |
|---|---|
| `priced_pd.joblib` | `PricedPD`; `.predict(pd_stage1, int_rate)` |
| `policy.json` | Cost of funds, servicing fee, recovery lag, LGD, default timing by PD band, payoff timing, price-aware coefficients, PD_max, τ |
| `decisions.parquet` | Every 2014–15 loan: Stage 1 and price-aware PD, EAD, EL, E[NPV] (priced and blind), realised NPV, each policy's decision |
| `metrics.json` | Economics check, 2014 selection, 2015 backtest, stress tests, acceptance checks |

## How to Run

Run Stage 1 first (it writes `artifacts/scored_loans.parquet`), then `stage3-policy.ipynb` top to bottom (about 20 seconds). Stage 3 doesn't depend on Stage 2.
