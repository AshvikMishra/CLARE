# Stage 4 - Decision Engine

A single call, `decide(applicant)`, returns a complete credit decision: approve or decline, amount, rate, PD, EL, expected NPV and up to 3 reason codes. It runs the earlier stages in one pipeline:

hard rules → PD → price → (optional) loan size → decision → reasons

Design and decisions: [docs/stage4-decision-engine-PRD.md](../docs/stage4-decision-engine-PRD.md).

## Headline

| Result | Value |
|---|---|
| 2015 backtest (realised NPV) | **$75.7M vs Lending Club's $67.3M (+$8.4M)** at a 13.9% vs 14.9% default rate, identical to Stage 3 |
| Consistency with Stage 3 | Same decision on 283,025 of 283,026 loans. The one exception is a hard-rule decline: Lending Club booked a joint DTI of 43.9 against its own limit of 40 |
| 2013 expansion (expected) | **+26,824 loans (+34.2%) and +$17.7M expected NPV ($12.6M if reject PDs are 20% higher)**. The combined book's default rate stays at Lending Club's 12.4% |
| Loan sizing (2015) | Can only be bounded: **−$2.3M to +$12.8M** vs the headline. Off in the headline |
| Risk-based pricing (2014) | Under a PD ceiling of **0.29** [F-03], the engine-priced 2014 book approves 95.5% at a 12.9% default rate, no riskier than the Stage 3 book it replaces (99.5% at 13.6% without the ceiling) |
| Serving | About 25 ms per in-process `decide()` call (p50 56 ms over HTTP, Stage 6), matching `decide_batch()`. Raw applications are validated and engineered by `clare.schema` [F-02]; the engine refuses to load artifacts built from a different Stage 1 model [F-04] |

## How the Engine Decides

| Step | What happens |
|---|---|
| Hard rules | FICO ≥ 660, DTI < 40 (joint applications use the joint DTI; rejected applicants < 35, the range the uplift k was measured on [F-21]), amount $1k–35k. Failing one is a decline with that rule as the reason; a missing FICO or DTI gets its own reason [F-18]. |
| PD | Full application with a Lending Club rate: Stage 3 price-aware PD. Full application without a rate: Stage 1 PD. Rejected applicant (4 shared features): Stage 2 uplift PD (k = 1.732). |
| Price | A given rate is used as is. Otherwise the **risk-based rate** is the lowest rate whose expected return reaches **4.45%** (the median for the 2014 book Stage 3 approves), rounded up to 0.01% and capped at **25.89%** (Lending Club's highest 2013 rate). |
| Size (optional) | Tries the requested amount down to $1k in $500 steps, re-scoring PD at each one, and keeps the amount with the highest E[NPV]. |
| Decision | Approve if E[NPV] > 0 and PD ≤ the route's ceiling: 1.0 for full applications at Lending Club's rate (Stage 3), **0.29** for full applications priced by the engine [F-03], **0.172** for rejected applicants (risk limit). Rejected applicants must also stay profitable at k × 1.2. |
| Reasons | For every decline and every reduced amount: the engine reason (hard rule, no allowed price, stress, risk limit, amount reduced, offered rate too low [F-14]) plus the features that pushed PD up most (SHAP), worded for the side the applicant is on (e.g. "Little use of bankcard credit (thin credit file)"). |

```python
from clare.config import STAGE4_DIR
from clare.engine import DecisionEngine
from clare.schema import load_schema, prepare_applications

engine = DecisionEngine.load(device="cpu")           # Stage 1-3 artifacts + engine.json; checks provenance
X = prepare_applications([raw_app], load_schema(STAGE4_DIR / "schema.json"))   # validate + engineer
engine.decide(X, route="full", rate=12.39, installment=167.0)   # full application at a known price
engine.decide(X, route="full")                                  # full application, risk-based price
engine.decide(reject_row, route="shared")            # fico, dti, loan_amnt, purpose_group: uplift PD
engine.decide_batch(frame, route="full", rate=..., sizing=True)
```

`route` is required [F-01]. The engine raises `ApplicationError` (never a plain crash) when:
- a field of the route is missing; it never switches an applicant to the rejected-applicant model on its own;
- `decide()` gets more than one row (use `decide_batch()`) [F-17];
- a given rate is outside 1–40% (it must be an annual percentage, 12.39 not 0.1239), or the installment is not positive or is more than 15% above the amortising payment at that rate [F-16];
- the raw application's `term` is not 36 months [F-20].

## Expansion: 2013 Rejected Applicants (expected)

These are Lending Club's in-policy rejected applicants from Jan–Oct 2013: 152,790 people with FICO ≥ 660, DTI < 35 and $1k–35k requested.

| Scenario | Approved | Funded | Mean rate | Expected default rate | Stressed default rate | E[NPV] | Stressed E[NPV] |
|---|---|---|---|---|---|---|---|
| No risk limit (upper bound) | 118,751 (78%) | $1,854M | 16.9% | 23.0% | 27.7% | $82.6M | $33.0M |
| **Risk-limited (headline)** | **26,824 (18%)** | **$396M** | **11.8%** | **12.4%** | **14.9%** | **$17.7M** | **$12.6M** |
| Risk-limited + sizing | 51,546 (34%) | $508M | 12.6% | 14.1% | 17.0% | $22.6M | $15.7M |

- **The risk limit binds hard.** Profit alone would approve 78% of rejected applicants at a 23% default rate. Keeping the combined book at Lending Club's 12.4% caps a rejected applicant's PD at 17.2%.
- **Approvals follow credit quality.** 1% of FICO 660–680 applicants are approved, against 89% of FICO 750–800, and approval falls as DTI rises.
- **Under the stress** (k × 1.2) the combined book's default rate rises to 13.1%, 0.6 pts above the limit.
- **Why expansion is still profitable:** Lending Club's own book made $62.1M realised. The approved rejected applicants add an expected $17.7M on top.

## Loan Sizing: Why It's Off in the Headline

Sizing offers less than requested when that raises E[NPV]: the model's PD falls as the amount falls (halving a loan cuts PD by about 15% on average). With sizing on, 103,764 of 283,026 2015 loans get a smaller offer. A smaller loan was never actually made, so its 2015 result can only be bounded:

| Group | Loans | Default rate | Cautious (outcome unchanged) | Model-implied |
|---|---|---|---|---|
| Declined at the request, approved smaller | 27,542 | 23.1% | −$1.9M | +$2.6M |
| Approved at the request, offered less | 76,222 | 17.4% | $20.8M (vs $21.3M at request) | $31.5M |
| **Total vs headline** | | | **−$2.3M** | **+$12.8M** |

- Among loans with the same PD, larger 2015 loans did default slightly more (top quintile: 26.4% for the smallest amounts vs 28.9% for the largest). That shows size and risk move together, but not that shrinking a loan makes it safer: requested amount partly reflects income and need.
- The engine keeps sizing as an option (`EngineConfig.sizing`). The figures to quote are the headline without it.

## Pricing Check (2014)

The risk-based rate (from Stage 1 PD) ranks risk much as Lending Club's grades do: correlation 0.59, rank correlation 0.63 on approved loans. Its grid is flatter, though: grade A 9.8% vs Lending Club's 7.5%, grade G 19.0% vs 25.7%. This comes from the Stage 3 finding that Stage 1 over-predicts grade A and under-predicts F–G. Applicants with a known Lending Club rate use the price-aware PD, so this only affects pricing for rejected applicants and new applicants.

**Risk-based PD ceiling [F-03].** Without a ceiling the only brake is the 25.89% rate cap, and the engine approves 99.5% of 2014 applicants at a 13.6% default rate. The ceiling is the loosest one at which the engine-priced 2014 book is no riskier than the Stage 3 primary book (12.90%). Lending Club's own 2014 rate (13.73%) was not used, because it doesn't bind.

| PD ceiling | Approved | Default rate | E[NPV] |
|---|---|---|---|
| 0.25 | 91.3% | 12.2% | $83.8M |
| **0.29 (chosen)** | **95.5%** | **12.9%** | **$87.3M** |
| 0.35 | 98.4% | 13.4% | $89.7M |
| none | 99.5% | 13.6% | $90.7M |

Under the ceiling, 6,483 loans are declined on PD and 832 need more than the rate cap. Approval falls with grade: A 99.9%, B 99.0%, C 94.8%, D 87.8%, E 81.3%, F 71.3%, G 57.5%.

## Reason Codes

- **Most common for expansion declines:** risk limit, credit score too low, DTI too high, requested amount too high.
- **Most common for 2015 declines:** "Offered interest rate too low for the risk" leads 19,320 of 32,147 [F-14, F-15]: the engine would approve them at its own risk-based price (within the rate cap and the 0.29 PD ceiling). The other 12,827 would be declined at any price, so they get only feature reasons: mostly credit score too low, income too low for the amount, and many accounts opened in the last 24 months.
- **Codes match what is shown [F-06]:** `reason_codes` lists only the features whose texts appear, so a decline led by an engine reason has at most 2 codes.
- **No geography:** state is not a model input [S1-19], so "declined because of your state" can't happen.
- **Direction-aware text** [S5-F1]: a feature's text depends on the applicant's value against the 2014 median (stored in `engine.json` as `reason_reference`). Low bankcard use reads "Little use of bankcard credit (thin credit file)", not "High use of bankcard credit". FICO, DTI and amount are monotone in the model, so they always get their risky-side text ("Credit score too low").
- **Method:** contributions are SHAP values on the model's raw score. The calibration is monotone, so the ranking matches calibrated PD.

## Limitations

- **Expansion is unvalidatable:** those loans were never made. The results rest on the Stage 2 uplift (k = 1.732, validated only on pseudo-rejects); the k × 1.2 stress and the stress approval rule are the safeguard.
- **Rejected applicants' PD uses only 4 features**, so their decisions are rougher than for full applications.
- **Every offer is assumed taken up:** fewer borrowers accept higher rates and smaller amounts in reality, so expansion volume is an upper bound.
- **The risk limit compares like with unlike:** Lending Club's realised default rate against the rejected applicants' expected PD.
- **Risk-based pricing inherits Stage 1's grade miscalibration** (see Pricing check). Stage 1 is calibrated across PD levels, but it under-prices loans Lending Club grades F–G and over-prices grade A. Against a better-informed competitor the engine would win the borrowers it under-prices (**adverse selection**). The 0.29 PD ceiling limits the damage; realised default rates of engine-priced loans by grade should be monitored.

## Outputs (`artifacts/stage4/`, gitignored)

| File | Contents |
|---|---|
| `engine.json` | Engine settings (hurdle, rate cap, hard rules, stress, PD ceilings, sizing flag, `pd_overlay` (default 1.0, off), reason reference medians). `DecisionEngine.load()` reads it. |
| `decisions_2015.parquet` | Every 2015 loan: headline decision, rate, PD, EL, E[NPV], reasons, realised NPV, plus the sized decision with cautious and model-implied realised NPV |
| `expansion_2013.parquet` | Every 2013 expansion-pool applicant: decision, risk-based rate, PD (base and stressed), E[NPV] (base and stressed), reasons |
| `metrics.json` | Settings, consistency, backtest, sizing range, pricing check (with the risk-based ceiling curve), expansion, latency, raw-input check, acceptance checks |
| `schema.json` | Raw-application schema [F-02]: required fields, valid numeric ranges, allowed categories. Used by `clare.schema.prepare_applications` |
| `raw_sample_2015.parquet` | 300 raw July-2015 applications, used by the tests |
| `provenance.json` | The Stage 1 model version these outputs were built from [F-04], plus the versions of the Stage 2 and 3 outputs used [F-19]. Also written by Stages 2, 3 and 5 |

## How to Run

Run Stages 1, 2 and 3 first, then `stage4-decision-engine.ipynb` top to bottom (about 2 minutes). The notebook is generated by `tools/build_nb4.py`; edit that, then `python tools/build_nb4.py` and `python tools/run_nb.py stage-4/stage4-decision-engine.ipynb`.
