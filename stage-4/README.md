# Stage 4 - Decision Engine

A single call, `decide(applicant)`, returns a complete credit decision: approve or decline, amount, rate, PD, EL, expected NPV and up to 3 reason codes. It runs the earlier stages in one pipeline:

hard rules → PD → price → (optional) loan size → decision → reasons

Design and decisions: [docs/stage4-decision-engine-PRD.md](../docs/stage4-decision-engine-PRD.md).

## Headline

| Result | Value |
|---|---|
| 2015 backtest (realised NPV) | **$76.1M vs Lending Club's $67.3M (+$8.8M)** at a 13.9% vs 14.9% default rate, identical to Stage 3 |
| Consistency with Stage 3 | Same decision on 283,025 of 283,026 loans. The one exception is a hard-rule decline: Lending Club booked a joint DTI of 43.9 against its own limit of 40 |
| 2013 expansion (expected) | **+24,871 loans (+31.7%) and +$16.7M expected NPV ($12.0M if reject PDs are 20% higher)**. The combined book's default rate stays at Lending Club's 12.4% |
| Loan sizing (2015) | Can only be bounded: **−$2.9M to +$12.7M** vs the headline. Off in the headline |
| Latency | About 30 ms per `decide()` call. Results match the vectorised `decide_batch()` |

## How the Engine Decides

| Step | What happens |
|---|---|
| Hard rules | FICO ≥ 660, DTI < 40 (joint applications use the joint DTI), amount $1k–35k. Failing one is a decline with that rule as the reason. |
| PD | Full application with a Lending Club rate: Stage 3 price-aware PD. Full application without a rate: Stage 1 PD. Rejected applicant (5 shared features): Stage 2 uplift PD (k = 1.753). |
| Price | A given rate is used as is. Otherwise the **risk-based rate** is the lowest rate whose expected return reaches **4.45%** (the median for the 2014 book Stage 3 approves), rounded up to 0.01% and capped at **25.89%** (Lending Club's highest 2013 rate). |
| Size (optional) | Tries the requested amount down to $1k in $500 steps, re-scoring PD at each one, and keeps the amount with the highest E[NPV]. |
| Decision | Approve if E[NPV] > 0 and PD ≤ the ceiling (1.0 for full applications; **0.168** for rejected applicants, from the risk limit). Rejected applicants must also stay profitable at k × 1.2. |
| Reasons | For every decline and every reduced amount: the engine reason (hard rule, no allowed price, stress, risk limit, amount reduced) plus the features that pushed PD up most (SHAP). |

```python
from clare.engine import DecisionEngine
engine = DecisionEngine.load()                       # Stage 1-3 artifacts + artifacts/stage4/engine.json
engine.decide(applicant_row, rate=12.39, installment=167.0)   # full application at a known price
engine.decide(reject_row)                            # shared features only: risk-based price, uplift PD
engine.decide_batch(frame, route="full", rate=..., sizing=True)
```

## Expansion: 2013 Rejected Applicants (expected)

These are Lending Club's in-policy rejected applicants from Jan–Oct 2013: 152,790 people with FICO ≥ 660, DTI < 35 and $1k–35k requested.

| Scenario | Approved | Funded | Mean rate | Expected default rate | Stressed default rate | E[NPV] | Stressed E[NPV] |
|---|---|---|---|---|---|---|---|
| No risk limit (upper bound) | 120,788 (79%) | $1,934M | 16.9% | 23.2% | 27.8% | $86.2M | $34.1M |
| **Risk-limited (headline)** | **24,871 (16%)** | **$375M** | **11.8%** | **12.4%** | **14.9%** | **$16.7M** | **$12.0M** |
| Risk-limited + sizing | 42,919 (28%) | $462M | 12.5% | 13.9% | 16.7% | $20.6M | $14.4M |

- **The risk limit binds hard.** Profit alone would approve 79% of rejected applicants at a 23% default rate. Keeping the combined book at Lending Club's 12.4% caps a rejected applicant's PD at 16.8%.
- **Approvals follow credit quality.** 1% of FICO 660–680 applicants are approved, against 88% of FICO 750–800, and approval falls as DTI rises.
- **Under the stress** (k × 1.2) the combined book's default rate rises to 13.0%, 0.6 pts above the limit.
- **Why expansion is still profitable:** Lending Club's own book made $62.1M realised. The approved rejected applicants add an expected $16.7M on top.

## Loan Sizing: Why It's Off in the Headline

Sizing offers less than requested when that raises E[NPV]: the model's PD falls as the amount falls (halving a loan cuts PD by about 13.5%). With sizing on, 103,041 of 283,026 2015 loans get a smaller offer. A smaller loan was never actually made, so its 2015 result can only be bounded:

| Group | Loans | Default rate | Cautious (outcome unchanged) | Model-implied |
|---|---|---|---|---|
| Declined at the request, approved smaller | 27,466 | 23.3% | −$2.3M | +$2.3M |
| Approved at the request, offered less | 75,575 | 17.6% | $20.0M (vs $20.6M at request) | $31.0M |
| **Total vs headline** | | | **−$2.9M** | **+$12.7M** |

- Among loans with the same PD, larger 2015 loans did default slightly more (top quintile: 26.3% for the smallest amounts vs 28.9% for the largest). That shows size and risk move together, but not that shrinking a loan makes it safer: requested amount partly reflects income and need.
- The engine keeps sizing as an option (`EngineConfig.sizing`). The figures to quote are the headline without it.

## Pricing Check (2014)

The risk-based rate (from Stage 1 PD) ranks risk much as Lending Club's grades do: correlation 0.59, rank correlation 0.64. Its grid is flatter, though: grade A 9.8% vs Lending Club's 7.5%, grade G 19.0% vs 25.7%. This comes from the Stage 3 finding that Stage 1 over-predicts grade A and under-predicts F–G. Applicants with a known Lending Club rate use the price-aware PD, so this only affects pricing for rejected applicants and new applicants.

## Reason Codes

- **Most common for expansion declines:** risk limit, credit score too low, DTI too high, requested amount too high.
- **Most common for 2015 declines:** credit score too low, many accounts opened in the last 24 months, income too low for the amount.
- **Excluded:** geography (`addr_state`) is never given as a reason, because "declined because of your state" is a fair-lending red flag.
- **Method:** contributions are SHAP values on the model's raw score. The calibration is monotone, so the ranking matches calibrated PD.

## Limitations

- **Expansion is unvalidatable:** those loans were never made. The results rest on the Stage 2 uplift (k = 1.753, validated only on pseudo-rejects); the k × 1.2 stress and the stress approval rule are the safeguard.
- **Rejected applicants' PD uses only 5 features**, so their decisions are rougher than for full applications.
- **Every offer is assumed taken up:** fewer borrowers accept higher rates and smaller amounts in reality, so expansion volume is an upper bound.
- **The risk limit compares like with unlike:** Lending Club's realised default rate against the rejected applicants' expected PD.
- **Risk-based pricing inherits Stage 1's grade miscalibration** (see Pricing check).

## Outputs (`artifacts/stage4/`, gitignored)

| File | Contents |
|---|---|
| `engine.json` | Engine settings (hurdle, rate cap, hard rules, stress, PD ceilings, sizing flag). `DecisionEngine.load()` reads it. |
| `decisions_2015.parquet` | Every 2015 loan: headline decision, rate, PD, EL, E[NPV], reasons, realised NPV, plus the sized decision with cautious and model-implied realised NPV |
| `expansion_2013.parquet` | Every 2013 expansion-pool applicant: decision, risk-based rate, PD (base and stressed), E[NPV] (base and stressed), reasons |
| `metrics.json` | Settings, consistency, backtest, sizing range, pricing check, expansion, latency, acceptance checks |

## How to Run

Run Stages 1, 2 and 3 first, then `stage4-decision-engine.ipynb` top to bottom (about 2 minutes).
