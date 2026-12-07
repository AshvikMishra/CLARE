# CLARE Stage 3 — Expected Loss and Approval Policy Walkthrough

Dec 7, 2026 · @Ashvik Mishra

> **Update, Dec 7, 2026 (after Stage 5) [S1-19].** Stage 1 was re-trained without state and Stage 3 re-run. The economics (LGD 0.897, f(k), g(T)) are unchanged. The primary policy now approves **88.6%** of the 2015 book and realises **$75.7M vs $67.3M (+$8.4M)** at a 13.9% default rate, against $76.1M (+$8.8M) in this walkthrough. Price-aware coefficients: −1.213 + 0.782·logit(PD) + 0.0613·rate; τ = 0.315. Under PD × 1.2 the policy earns $77.4M. Current figures are in [README.md](README.md).

## The big picture

Stage 3 turns PD into approve/decline decisions and checks them against what the loans actually earned. On the 2015 test year the primary policy approves 88.4% of Lending Club's book and realises $76.1M of NPV against the book's $67.3M (+$8.8M, +13%), at a 13.9% default rate against 14.9%.

A PD on its own doesn't say whether to lend. A 20% PD loan at 25% interest can be worth making; a 7% PD loan at 6% interest may not be. Stage 3 values every loan in dollars from its own rate, payment and PD, and approves it if the expected value after funding and servicing costs is positive.

### The approach in three steps

1. **Measure the loss inputs on old loans.** LGD, when defaulted loans stop paying (default timing) and when repaid loans pay off (prepayment) are all measured on 2007–2013 loans, which have complete outcomes.
2. **Value every loan.** Combine those inputs with each loan's rate, installment and a price-aware PD into an expected NPV. Check on 2014 that expected NPV matches what loans actually earned.
3. **Choose and backtest the policy.** Approve if expected NPV > 0. Every parameter is chosen on 2014; the 2015 backtest is reported once, on realised cash flows.

### Four design rules

1. **Decide in dollars, not in PD.** The rule is expected NPV > 0, so a loan's price counts. A PD cutoff ignores it and is kept only as a comparison.
2. **Judge on realised cash, not on the model's own forecast.** A policy scored on the expected NPV it was chosen with would always look good. The backtest uses each loan's actual payments and recoveries.
3. **Out-of-time, vault untouched.** Loss inputs come from 2007–2013, every parameter is chosen on 2014, and 2015 is used only for the final report. This repeats Stage 1's split.
4. **The economics must reconcile before the policy is trusted.** Total expected NPV on 2014 must be within ±10% of realised, and no PD decile may have expected and realised NPV of opposite sign. The first attempt failed this check, which is how prepayment was found to matter.

### Where Stage 3 sits in CLARE

| Input or output | What it is | Source |
| --- | --- | --- |
| Stage 1 PD | Calibrated PD for every accepted loan | `artifacts/scored_loans.parquet` |
| Loan terms and outcomes | `int_rate`, `funded_amnt`, `installment`, `total_pymnt`, `recoveries`, `last_pymnt_d` | Same file, carried through from Stage 1 |
| Price-aware PD | Stage 1 PD adjusted by the loan's interest rate, used for decisions | `artifacts/stage3/priced_pd.joblib` |
| Loss inputs and thresholds | LGD, default timing, payoff timing, PD_max, τ | `artifacts/stage3/policy.json` |

Stage 3 doesn't use Stage 2. It decides on accepted applicants at the amount and price Lending Club set. Stage 4 uses the same economics to size loans and to price and approve rejected applicants, who have Stage 2 reject PDs but no Lending Club price.

## Lending economics primer

Stage 1's primer covers PD, expected loss, calibration and out-of-time validation. Stage 2's covers selection bias. This section adds the terms Stage 3 needs.

### How the lender makes or loses money

The lender in Stage 3 is a **balance-sheet lender**: it funds loans with its own borrowed money and keeps them. Lending Club itself mostly passed loans to investors, but a balance-sheet view makes the trade-off concrete.

- It pays a **3% a year cost of funds** on the money lent. In the cash-flow maths this appears as discounting every future payment at 3%/12 per month.
- It pays a **1% servicing fee** on every borrower payment collected.
- A loan that repays earns its interest, less those costs. A loan that defaults stops paying partway through; the lender then recovers a small share of what was still owed.

### Terms

| Term | Meaning | In this project |
| --- | --- | --- |
| LGD, loss given default | Share of the balance at default that is never recovered | 0.897, dollar-weighted, 2007–13 charged-off loans |
| EAD, exposure at default | Balance still owed when a loan defaults | Expected balance at default, averaged over default timing; about 58% of the funded amount |
| EL, expected loss | PD × LGD × EAD | Reported per loan; not the decision rule |
| Default timing, f(k) | Share of defaulted loans that made k payments before defaulting | Measured separately in 5 Stage 1 PD bands; average 15.8–18.3 payments |
| Payoff timing, g(T) | Share of repaid loans that paid off in month T | Average month 26.5; 39.4% run the full 36 months |
| Prepayment | Paying a loan off early | Cuts interest income: repaid loans received about 80% of scheduled interest |
| Recovery lag | Time from the last payment to the recovery cash | 6 months: charge-off at about 120 days past due, then collection |
| NPV, net present value | Discounted cash received minus the amount lent | At 3% a year, after 1% servicing |
| Expected NPV, E[NPV] | NPV averaged over repay and default outcomes, weighted by PD | The decision quantity |
| Realised NPV | NPV of the cash a loan actually paid | The backtest quantity |
| Break-even PD | The PD at which E[NPV] = 0 for a given loan | Rises with the interest rate: about 6% at a 6% rate, 22% at 12% |
| Price-aware PD | Stage 1 PD adjusted by the loan's interest rate | logit(PD) = −1.196 + 0.786·logit(PD_Stage1) + 0.0605·int_rate |
| PD_max | A PD ceiling on top of the NPV rule, chosen so the portfolio default rate stays at or below Lending Club's | 1.0 on 2014, so the ceiling doesn't bind |
| τ, PD cutoff | Approve if Stage 1 PD ≤ τ: the original plan's rule | 0.325, chosen on 2014 to maximise realised NPV |
| Risk limit | Portfolio default rate ≤ Lending Club's in the same year | 13.7% in 2014, 14.9% in 2015 |
| Lending Club book | Approve every loan Lending Club approved | The benchmark |

### The expected NPV formula

For a loan of amount A with monthly installment M, balance Bal_k after k payments, and the inputs above:

```latex
E[NPV] = (1 - PD)\,\underbrace{\sum_T g(T)\,NPV_{repay}(T)}_{\text{loan repays}} \;+\; PD\,\underbrace{\sum_k f(k)\,NPV_{default}(k)}_{\text{loan defaults}}
```

```latex
NPV_{repay}(T) = 0.99\,[\,M \cdot \text{annuity}(T) + Bal_T \cdot \text{disc}(T)\,] - A
```

```latex
NPV_{default}(k) = 0.99\,M \cdot \text{annuity}(k) + (1 - LGD)\,Bal_k \cdot \text{disc}(k + 6) - A
```

- annuity(T) is today's value of 1 paid at the end of each of months 1 to T; disc(t) is today's value of 1 paid in month t. Both use 3%/12 per month.
- A repaid loan pays T installments, then the remaining balance at month T. T = 36 is a loan that runs to term.
- A defaulted loan pays k installments; 6 months later, the lender recovers (1 − LGD) of the balance.
- 0.99 is the 1% servicing fee.

### Worked example

A $10,000, 36-month loan at 12%, with PD 14%:

| Quantity | Value |
| --- | --- |
| Installment | $332.14 |
| EAD | $5,475 |
| EL = 0.14 × 0.897 × $5,475 | $688 |
| NPV if it repays (averaged over payoff month) | +$1,082 |
| NPV if it defaults (averaged over default month) | −$3,871 |
| E[NPV] = 0.86 × 1,082 + 0.14 × (−3,871) | **+$388: approve** |
| Break-even PD = 1,082 ÷ (1,082 + 3,871) | 21.8% |

At a 6% rate the same loan earns only +$285 if it repays, and its break-even PD falls to 6.4%. That is why a few points of PD error matter most for grade A. The full calculation is in the appendix.

## Code map

Stage 3 adds two modules to the `clare/` package; the notebook `stage-3/stage3-policy.ipynb` calls them in order.

| Module | What it holds | Key functions and constants |
| --- | --- | --- |
| `clare/economics.py` | Amortisation, loss inputs, expected and realised NPV | `monthly_installment()`; `balance_schedule()`; `payments_before_default()`; `default_timing()`; `payoff_timing()`; `estimate_lgd()`; `loan_economics()`; `realised_npv()`; `PD_BANDS`; `pd_band()`; `default_timing_by_band()`; `economics_frame()` |
| `clare/policy.py` | Price-aware PD, approval rules, threshold search, portfolio metrics | `PricedPD`; `portfolio_metrics()`; `npv_policy()`; `choose_pd_max()`; `choose_pd_cutoff()`; `frontier()`; `compare_by()` |
| `clare/config.py` (changed) | Stage 3 output folder and lender economics | `STAGE3_DIR`; `COST_OF_FUNDS = 0.03`; `SERVICING_FEE = 0.01`; `RECOVERY_LAG_MONTHS = 6` |

### How the pieces connect

- **`balance_schedule`** returns every loan's balance after 0 to 36 payments as one matrix, so the whole book is valued with matrix products and no per-loan loop.
- **`payments_before_default`** counts the months from issue to `last_pymnt_d`. It feeds default timing for charged-off loans, payoff timing for repaid loans, and the realised-NPV timing.
- **`estimate_lgd`** is dollar-weighted: 1 − total net recoveries ÷ total exposure at default, where exposure = funded amount − principal repaid and net recoveries = recoveries − collection fee. It also returns the zero-recovery share, which is how incomplete 2014–15 recoveries were spotted.
- **`loan_economics`** implements the formulas above for one f(k). With `g_t=None` every loan runs to term, which is the original plan's no-prepayment assumption.
- **`economics_frame`** splits loans by Stage 1 PD band (cut points 8/12/16/22%) and calls `loan_economics` with that band's f(k). The PD used for valuation (price-aware) and the PD used to pick the band (Stage 1) are passed separately.
- **`realised_npv`** spreads each loan's actual borrower payments (`total_pymnt − recoveries`) evenly from month 1 to the last payment month, adds net recoveries 6 months later, and applies the same fee and discounting. Monthly cash flows aren't in the data; the totals are exact.
- **`PricedPD`** is a 2-input logistic regression on logit(Stage 1 PD) and `int_rate`, effectively unregularised (`C=1e6`). `.predict(pd_stage1, int_rate)` returns the price-aware PD.
- **`choose_pd_max`** scans ceilings from 0.05 to 1.0 and keeps the loosest one whose NPV-approved portfolio meets the risk limit. **`choose_pd_cutoff`** scans τ from 0.03 to 0.50 and keeps the one with the highest realised NPV under the same limit.
- **`portfolio_metrics`** summarises any approval mask: loans, approval rate, funded $, default rate, mean PD, EL, expected and realised NPV, realised return.
- Tags such as `[S3-01]` point to decisions in `docs/stage3-policy-PRD.md`.

## Notebook walkthrough

The notebook has 20 cells in 9 sections and runs in about 20 seconds. Each part below gives what the cell does, the code behind it, why, and what it printed on the last run.

The flow: loss inputs from 2007–13 → price-aware PD fitted on 2014 → every 2014 and 2015 loan valued → economics checked and policy chosen on 2014 → policy backtested and stressed on 2015.

### Cell 0: title and scope

Markdown only. It states the goal (beat Lending Club's 2015 book on realised NPV at an equal or lower default rate), the lender view (3% cost of funds, 1% servicing), the primary policy and its two comparisons, and the rule that 2015 is used only for the final report.

### Cell 1: setup and loading

- `REPO_ROOT = next(...)` walks up to the folder holding `clare/`, as in Stages 1 and 2.
- Loads `scored_loans.parquet` from Stage 1 and splits it.
- Output: train (2007–13) **172,988** · 2014 **162,570** · 2015 **283,026** loans. Cost of funds 3%, servicing fee 1%, recovery lag 6 months.

### Cells 2–3: LGD, default timing and prepayment

**LGD.** `estimate_lgd` on 2007–13 charged-off loans gives **0.897**. The same function by split shows why later years aren't used:

| Split | LGD | Exposure at default ÷ funded | Zero-recovery share | Defaults |
| --- | --- | --- | --- | --- |
| 2007–13 | 0.897 | 0.581 | 5.0% | 21,508 |
| 2014 | 0.886 | 0.571 | 24.6% | 22,315 |
| 2015 | 0.893 | 0.585 | 28.0% | 42,132 |

A quarter of 2014–15 defaults show no recovery at all, against 5% earlier. Those loans charged off close to when the data was pulled, so collection wasn't finished.

LGD by grade (2007–13) is flat, so one LGD is used for every loan:

| A | B | C | D | E | F | G |
| --- | --- | --- | --- | --- | --- | --- |
| 0.911 | 0.901 | 0.896 | 0.896 | 0.885 | 0.863 | 0.897 |

**Default timing by Stage 1 PD band [S3-02].** `default_timing_by_band` builds a separate f(k) for each band:

| Stage 1 PD band | Defaults | Mean payments before default |
| --- | --- | --- |
| 0–8% | 1,461 | 18.3 |
| 8–12% | 3,312 | 18.2 |
| 12–16% | 4,375 | 17.5 |
| 16–22% | 5,553 | 16.8 |
| 22%+ | 6,807 | 15.8 |

Safer loans that default do so later, after repaying more. One pooled f(k) would be too harsh on safe loans. Bands use Stage 1 PD rather than grade, because every applicant has a Stage 1 PD, including Stage 4's rejects.

**Payoff timing [S3-01].** `payoff_timing` on 2007–13 repaid loans: mean payoff month **26.5**, and **39.4%** run the full term. 2014 repaid loans pay off even faster (25.2, 33.8%), printed for reference but not used.

### Cells 4–5: price-aware PD [S3-03]

Stage 1 deliberately leaves out Lending Club's grade and interest rate, so its PD is an independent view of risk. Lending Club priced loans with information Stage 1 doesn't have, so the price itself carries risk information.

```python
priced = PricedPD().fit(val["pd"], val["int_rate"], val["default_flag"])
```

Fitted on 2014: **logit(PD_priced) = −1.196 + 0.786 · logit(PD_Stage1) + 0.0605 · int_rate**.

Mean PD against the actual default rate by grade:

| Year | Grade | Loans | Actual | Stage 1 PD | Price-aware PD |
| --- | --- | --- | --- | --- | --- |
| 2014 | A | 35,333 | 5.4% | 7.1% | 5.9% |
| 2014 | B | 53,460 | 10.7% | 12.0% | 11.0% |
| 2014 | C | 44,042 | 17.2% | 16.4% | 16.3% |
| 2014 | D | 20,510 | 22.2% | 19.8% | 21.8% |
| 2014 | E | 7,066 | 27.0% | 22.1% | 27.5% |
| 2015 | A | 70,118 | 5.4% | 7.3% | 5.8% |
| 2015 | B | 91,725 | 11.9% | 12.3% | 10.5% |
| 2015 | C | 77,423 | 19.4% | 17.0% | 16.2% |
| 2015 | D | 32,711 | 26.2% | 21.0% | 22.4% |
| 2015 | E | 9,443 | 32.8% | 24.9% | 28.5% |

- Stage 1 squeezes PD towards the middle: too high for grade A, too low for grades D–G. The price-aware PD fixes most of that on 2014.
- The fix matters most for grade A. A 6% loan breaks even at a PD of about 6.4%; Stage 1's average for grade A is 7.1%, the actual rate 5.4%. Stage 1 alone would decline good grade A loans.
- On 2015 both PDs under-predict grades C–E, because 2015 loans defaulted more than any earlier year. The price-aware PD is still closer.
- Using the price is legitimate because the decision is whether to accept a loan **at that price**. Stage 1 itself is unchanged, and a price-blind policy is reported alongside.

### Cells 6–7: loan economics

```python
def value(df, pd_use, pd_scale=1.0, lgd=LGD, cof=COST_OF_FUNDS):
    p = np.clip(np.asarray(pd_use, dtype=float) * pd_scale, 0, 0.99)
    out = out.join(economics_frame(out, p, F_BY_BAND, lgd, G_T, band_pd=out["pd"], cof=cof))
    ...
    out["r_npv"] = realised_npv(out, cof=cof)
```

- `value` attaches EAD, EL, E[NPV] and realised NPV to every loan. Its `pd_scale`, `lgd` and `cof` arguments are reused by the stress tests.
- Default timing bands always use Stage 1 PD, whichever PD values the loan.
- Each year is valued twice: **priced** (price-aware PD, the primary policy) and **blind** (Stage 1 PD).

Six sample 2015 loans show what the columns mean. For example, a grade B loan of $10,000 at 8.49% with a price-aware PD of 10.3% had an EAD of $5,377, an EL of $495 and an E[NPV] of +$122. It defaulted, and its realised NPV was −$5,723. Single loans are a coin toss; the policy is judged in aggregate.

### Cells 8–9: economics check (2014)

Before the economics are used for decisions, they must reproduce what 2014 loans actually earned.

| Valuation | Expected NPV | Realised NPV | Ratio | Within ±10% | Decile signs match |
| --- | --- | --- | --- | --- | --- |
| Priced (primary) | $87.5M | $86.6M | 1.010 | Yes | Yes |
| Blind | $87.3M | $86.6M | 1.008 | Yes | No (decile 10) |

By PD decile, priced valuation (1 = safest), $M:

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expected | 7.67 | 9.15 | 10.18 | 10.68 | 10.91 | 10.75 | 10.08 | 8.90 | 7.02 | 2.15 |
| Realised | 8.81 | 10.70 | 11.38 | 11.14 | 10.55 | 10.83 | 8.27 | 8.00 | 5.57 | 1.35 |

- **This check failed at first.** With no prepayment, expected NPV was 1.46 × realised. 52.5% of repaid loans pay off before month 30, and repaid loans receive only about 80% of the scheduled interest. Adding g(T) brought the ratio to 1.01 [S3-01].
- **By grade, the priced valuation is still off:** expected ÷ realised is 0.72 for grade A and 1.79 for grade E. Totals and decile signs are right, so decisions are sound, but per-grade profit estimates are rough. The blind valuation is worse (A 0.53, E 2.68).
- The price-aware adjustment was fitted on 2014, so this check is in-sample for its two parameters. The blind valuation passes the total check without it, though its riskiest decile has the wrong sign.

### Cells 10–11: policy selection (2014)

```python
LC_DR_2014 = float(val["default_flag"].mean())               # 0.1373, the risk limit
PD_MAX = {name: choose_pd_max(d, LC_DR_2014) for name, d in V.items()}
TAU, tau_curve = choose_pd_cutoff(V["blind"], LC_DR_2014)
```

- **PD_max = 1.0** for both valuations: the NPV rule alone already keeps the 2014 default rate under Lending Club's, so the ceiling doesn't bind. It stays in the rule as a guard.
- **τ = 0.325.** The cutoff with the highest realised 2014 NPV under the risk limit.

2014 results (selection year):

| Policy | Approval rate | Default rate | Expected NPV | Realised NPV | Realised return |
| --- | --- | --- | --- | --- | --- |
| Lending Club book | 100% | 13.7% | $87.5M | $86.6M | 4.23% |
| **NPV > 0, price-aware (primary)** | **93.1%** | **12.9%** | $90.1M | **$87.2M** | 4.57% |
| NPV > 0, price-blind | 88.1% | 12.9% | $93.1M | $85.8M | 4.74% |
| PD cutoff ≤ 0.325 | 97.5% | 13.2% | $89.2M | $87.7M | 4.40% |

- On 2014 the gains are small. 2014 had fewer bad loans to avoid, and τ was chosen on 2014's realised NPV, so the cutoff's lead here is in-sample.
- The price-blind policy **loses** to the book on 2014: it declines thin-margin grade A loans that Stage 1 thinks are riskier than they are. This is what led to S3-03.
- The cell plots realised NPV against approval rate for a range of E[NPV] hurdles (−$1,500 to +$1,500) and Stage 1 PD cutoffs, with the book as a reference line.

### Cells 12–13: 2015 backtest

The final out-of-time result. No parameter has seen 2015.

| Policy | Loans | Approval rate | Funded | Default rate | EL | Expected NPV | Realised NPV | Realised return | vs book |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lending Club book | 283,026 | 100% | $3.62bn | 14.9% | $230.4M | $113.2M | $67.3M | 1.86% | — |
| **NPV > 0, price-aware (primary)** | **250,241** | **88.4%** | $3.21bn | **13.9%** | $181.0M | $121.3M | **$76.1M** | 2.37% | **+$8.8M** |
| NPV > 0, price-blind | 224,621 | 79.4% | $2.89bn | 14.0% | $164.8M | $117.7M | $72.1M | 2.49% | +$4.8M |
| PD cutoff ≤ 0.325 | 274,167 | 96.9% | $3.51bn | 14.2% | $219.9M | $105.1M | $74.2M | 2.12% | +$6.9M |

- **All three policies beat the book at a lower default rate.** The primary policy beats it by the most.
- **The declined loans are where the gain comes from.** The primary policy declines 32,785 loans; together they realised **−$8.8M** at a 22.7% default rate.
- **Expected NPV is not a forecast.** The book was expected to earn $113.2M and realised $67.3M, because 2015 defaulted more, prepaid faster and has incomplete recoveries. The decisions held up; the dollar levels did not.

By grade, 2015 (approval rate, realised NPV in $M):

| Grade | Book NPV | Primary: approval | Primary: NPV | Blind: approval | Blind: NPV | Cutoff: approval | Cutoff: NPV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 21.96 | 87.5% | 21.40 | 72.3% | 19.52 | 100% | 21.97 |
| B | 31.05 | 91.1% | 31.65 | 79.7% | 30.07 | 99.5% | 31.27 |
| C | 17.17 | 88.1% | 20.03 | 81.6% | 20.56 | 96.5% | 18.48 |
| D | 1.16 | 86.5% | 4.06 | 86.2% | 3.93 | 90.3% | 3.45 |
| E | −2.89 | 80.3% | −0.62 | 85.6% | −1.09 | 79.9% | −0.71 |
| F | −0.90 | 76.2% | −0.44 | 90.6% | −0.72 | 67.2% | −0.29 |
| G | −0.24 | 64.9% | −0.01 | 88.2% | −0.14 | 51.4% | 0.01 |

- The primary policy keeps almost all of grades A and B's profit, adds $5.7M in C and D, and cuts E–G's losses from −$4.0M to −$1.1M.
- The price-blind policy declines 28% of grade A and loses $2.4M there. It also declines fewer E–G loans than the primary, because Stage 1 under-predicts those grades. Both are the S3-03 problem.
- The cell's bar chart shows each policy's realised NPV and default rate.

### Cells 14–15: stress tests

Each scenario re-values 2015 under a changed assumption, re-makes the primary policy's decisions with PD_max held at the 2014 value, and measures realised NPV. Cost-of-funds scenarios also re-measure the book's realised NPV at that rate.

| Scenario | Approval rate | Default rate | Policy realised NPV | Book realised NPV | Beats book by | Default rate ≤ book |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 88.4% | 13.9% | $76.1M | $67.3M | +$8.8M | Yes |
| PD × 1.1 | 82.5% | 13.3% | $77.6M | $67.3M | +$10.3M | Yes |
| PD × 1.2 | 76.3% | 12.8% | $78.2M | $67.3M | +$10.9M | Yes |
| LGD − 5 pts | 91.1% | 14.1% | $74.8M | $67.3M | +$7.5M | Yes |
| LGD + 5 pts | 85.4% | 13.6% | $77.1M | $67.3M | +$9.7M | Yes |
| Cost of funds 2% | 94.3% | 14.1% | $113.2M | $108.2M | +$5.0M | Yes |
| Cost of funds 5% | 55.2% | **15.1%** | $18.0M | −$12.3M | +$30.3M | **No** |

- **PD × 1.1 and × 1.2** reflect Stage 1 under-predicting 2015 by 6.8%. Both earn more than the base, because 2015 performed worse than 2014 predicted. Under-predicting PD is the costly direction.
- **LGD ± 5 points** moves the result by about $1M either way. The policy is not sensitive to LGD.
- **At a 5% cost of funds the risk limit breaks.** Low-rate grade A loans turn NPV-negative and are declined, which leaves a riskier, higher-yield mix with a 15.1% default rate. The policy still earns $30.3M more than the book, which loses money at that funding cost. PD_max has to be re-chosen whenever the cost of funds changes.

### Cells 16–17: acceptance criteria

All six checks pass:

| Check | Result |
| --- | --- |
| 2015: primary policy realised NPV beats the book | Pass: $76.1M vs $67.3M |
| 2015: primary policy default rate ≤ the book's | Pass: 13.9% vs 14.9% |
| 2014 economics check: total within ±10% | Pass: ratio 1.010 |
| 2014 economics check: no PD decile with opposite signs | Pass |
| Primary policy still beats the book under PD × 1.1 | Pass: +$10.3M |
| No parameter uses 2015 data | Pass: loss inputs from 2007–13; adjustment, PD_max and τ from 2014 |

Reported alongside: under PD × 1.2 the policy beats the book by $10.9M.

### Cells 18–19: saving artifacts

`save_bundle(STAGE3_DIR, ...)` writes to `artifacts/stage3/` (gitignored; re-running the notebook recreates it):

| File | Contents | Size |
| --- | --- | --- |
| `priced_pd.joblib` | `PricedPD`; `.predict(pd_stage1, int_rate)` | <0.01 MB |
| `policy.json` | Cost of funds, servicing fee, recovery lag, LGD and its details, PD bands, f(k) by band, g(T), price-aware coefficients, PD_max, τ, 2014 risk limit | 0.01 MB |
| `decisions.parquet` | Every 2014 and 2015 loan: grade, rate, amount, outcome, Stage 1 and price-aware PD, EAD, EL, E[NPV] priced and blind, realised NPV, and each policy's decision | 28.63 MB |
| `metrics.json` | Economics check, 2014 selection table, 2015 backtest, stress tests, acceptance checks | 0.01 MB |

A reload check loads `priced_pd` fresh and rescores 2015: max PD difference 0.00.

## Decision log

Stage 3's design decisions are recorded in `docs/stage3-policy-PRD.md`. Three changes were made during implementation, S3-01 to S3-03, each prompted by a check that failed.

| Decision | Why | Evidence |
| --- | --- | --- |
| Balance-sheet lender: 3% cost of funds, 1% servicing | Makes funding cost explicit, so a thin-margin loan can be worth declining | Sensitivity at 2% and 5% |
| Approve if E[NPV] > 0, not on PD alone | Each loan's own price counts: a risky loan priced high enough can still be approved | Beats the PD cutoff by $1.9M on 2015 |
| Risk limit: default rate ≤ Lending Club's same year | Profit must not come from taking more risk than the book | 13.7% (2014), 14.9% (2015) |
| One LGD, 0.897, from 2007–13 | Flat across grades; later recoveries are incomplete | Grades 0.86–0.91; zero-recovery 5% vs 25–28% |
| Recovery lag 6 months | Charge-off at about 120 days past due, then collection | Assumption; used in both expected and realised NPV |
| **S3-01:** model prepayment with payoff timing g(T) | The no-prepayment economics over-stated NPV 1.46× | Ratio 1.46 → 1.01 on 2014 |
| **S3-02:** default timing by Stage 1 PD band | Safer loans default later; one pooled f(k) was too harsh on them | 18.3 vs 15.8 payments, safest vs riskiest band |
| **S3-03:** price-aware PD for decisions | Stage 1 over-predicts grade A and flipped thin-margin loans to negative NPV; the price-blind policy lost to the book on 2014 | Grade A 7.1% → 5.9% (actual 5.4%); +$4.0M over price-blind on 2015 |
| Stage 1 left unchanged; price-blind policy reported alongside | Keep an independent risk view, and show what the price adds | — |
| Default timing bands use Stage 1 PD, not grade | Every applicant has a Stage 1 PD, including Stage 4's rejects | — |
| PD_max kept as a guard though it doesn't bind | Protects the risk limit if economics change | PD_max = 1.0; the 5% scenario shows why |
| PD cutoff kept as a comparison | The original plan's rule | τ = 0.325 |
| Judge on realised NPV, not expected | Expected NPV would grade the model on its own forecast | Book: expected $113.2M vs realised $67.3M on 2015 |
| Accepted 36-month loans at the requested amount and Lending Club's price | Sizing and rejects need a pricing rule, which is Stage 4 | Funded = requested for every loan |
| Every parameter on 2014; 2015 for reporting only | Out-of-time test, as in Stages 1 and 2 | — |

## Known limitations

- **Expected profit is not a forecast out-of-time.** On 2015 the book's expected NPV was $113.2M against $67.3M realised: 2015 defaulted more than predicted (Stage 1 under-predicts by 6.8%), prepaid faster, and its recoveries are incomplete. The decisions still beat the book, but the expected dollar levels should not be quoted.
- **Per-grade profit is rough.** Even with the price-aware PD, 2014 expected ÷ realised is 0.72 for grade A and 1.79 for grade E. Totals and decile signs are right.
- **Pooled prepayment and a fixed recovery lag.** One payoff curve for all loans (prepayment was flat across grades in 2007–13) and a 6-month lag for every recovery.
- **Realised timing is approximate.** Payments are spread evenly up to the last payment date. Totals are exact; the timing within a loan is not.
- **2015 recoveries are incomplete.** 28% of 2015 defaults show no recovery, so realised NPV is slightly understated for every policy, the book included.
- **Calibration overlap.** Stage 1's calibrator and the price-aware adjustment were both fitted on 2014, the year used to choose PD_max and τ. The 2015 backtest is the clean test.
- **Prices and amounts taken as given.** Lending Club set `int_rate` from its own grade. Stage 3 accepts or declines at that price and amount; it doesn't re-price or re-size.
- **The risk limit depends on funding costs.** At a 5% cost of funds the policy's default rate rises above the book's. PD_max must be re-chosen when the cost of funds changes.
- **Accepted applicants only.** Rejected applicants have no price, so they can't be valued until Stage 4 adds a pricing rule.

## Questions to expect

**Why not just approve everyone below a PD cutoff?** A cutoff ignores price. A 25% PD loan at 25% interest is worth making (break-even PD about 50%), and a 7% PD loan at 6% is not (break-even about 6%). The NPV rule beats the cutoff by $1.9M on 2015.

**Isn't using the interest rate leakage?** No. The rate is set before the accept/decline decision, and the question is whether to lend at that rate. Stage 1, the independent risk view, still excludes it.

**Why does the price-blind policy lose money in grade A?** Stage 1 puts grade A's PD at 7.1% against an actual 5.4%. At a 6% rate the break-even PD is about 6.4%, so that error flips good loans to negative NPV. The blind policy declines 28% of grade A.

**Why is EL reported if it isn't the decision rule?** It was the original plan's formula and is a standard risk measure. It ignores interest income, so it can't tell a profitable risky loan from an unprofitable one.

**Why is 2015's expected NPV so far above realised?** 2015 loans defaulted more than 2014's economics predict, prepaid faster, and many of their recoveries hadn't arrived when the data was pulled. That hits every policy, so the comparison between them still holds.

**Why does stressing PD upwards make more money?** 2015 was worse than predicted. A more pessimistic PD declines more of the loans that went on to default. Under-predicting PD is the costly direction.

**Why does a 5% cost of funds break the risk limit?** Low-rate grade A loans can't cover 5% funding, so they turn NPV-negative and are declined. What remains is riskier and higher-yield. The NPV rule maximises profit; it doesn't control risk on its own.

**Why is PD_max 1.0? Is the ceiling doing anything?** Not at a 3% cost of funds: the NPV rule already keeps the default rate below the book's. It is a guard for conditions like the 5% scenario.

**Why measure LGD only on 2007–13?** A quarter of 2014–15 defaults show zero recovery against 5% earlier, because collection wasn't finished. Measuring LGD on them would overstate it.

**What does a decision look like for one loan?** `priced_pd.predict(pd_stage1, int_rate)` gives the price-aware PD; `economics_frame` with the f(k), g(T) and LGD from `policy.json` gives E[NPV]; approve if E[NPV] > 0 and PD ≤ PD_max.

**How does this feed Stage 4?** Stage 4 reuses the same economics for different loan sizes and for rejected applicants. Rejects have Stage 2 reject PDs but no Lending Club price, so they keep the plain PD and need a pricing rule.

## Appendix: calculations

The worked example and break-even PDs are not printed by the notebook. They were computed with `clare/economics.py` and the saved `artifacts/stage3/policy.json`: LGD 0.8974, payoff timing g(T), default timing f(k) by PD band, 3% cost of funds and 1% servicing. All values are today's values.

### Worked example: $10,000, 36 months, 12% rate, PD 14%

A PD of 14% falls in the 12–16% band, so that band's f(k) is used.

**Installment.** Monthly rate r = 12% ÷ 12 = 0.01.

```latex
M = \frac{A\,r}{1 - (1 + r)^{-36}} = \frac{10{,}000 \times 0.01}{1 - 1.01^{-36}} = \$332.14
```

**EAD.** The balance after k payments, averaged over when loans in this band default (17.5 payments on average):

```latex
EAD = \sum_k f(k)\,Bal_k = \$5{,}475
```

**EL** = PD × LGD × EAD = 0.14 × 0.8974 × $5,475 = **$688**

**NPV if the loan repays.** Repaid loans pay off in month 26.5 on average; 39.4% run the full term.

| Component | Value |
| --- | --- |
| Installments up to the payoff month | $8,476.63 |
| Balance paid off early at the payoff month | $2,716.95 |
| Total received | $11,193.58 |
| × 0.99 for servicing | $11,081.65 |
| − $10,000 lent | **+$1,081.65** |

**NPV if the loan defaults,** averaged over f(k):

| Component | Value |
| --- | --- |
| Installments paid before default, × 0.99 | $5,593.42 |
| Recovery: (1 − 0.8974) × balance at default, 6 months later | $535.15 |
| − $10,000 lent | **−$3,871.42** |

**Expected NPV:**

```latex
E[NPV] = 0.86 \times 1{,}081.65 + 0.14 \times (-3{,}871.42) = 930.22 - 542.00 = +\$388.22
```

**Break-even PD.** Setting (1 − p) × R + p × D = 0, where R is the NPV if the loan repays and D the NPV if it defaults, gives p = R ÷ (R − D):

```latex
p^{*} = \frac{1{,}081.65}{1{,}081.65 + 3{,}871.42} = 21.8\%
```

### Break-even PD at other rates ($10,000 loan)

| Rate | Default-timing band | Installment | NPV if repaid | NPV if defaulted | Break-even PD |
| --- | --- | --- | --- | --- | --- |
| 6% | 0–8% | $304.22 | +$284.65 | −$4,147.09 | 6.4% |
| 6% | 12–16% | $304.22 | +$284.65 | −$4,357.89 | 6.1% |
| 12% | 12–16% | $332.14 | +$1,081.65 | −$3,871.42 | 21.8% |
| 25% | 0–8% | $397.60 | +$2,931.00 | −$2,453.10 | 54.4% |
| 25% | 12–16% | $397.60 | +$2,931.00 | −$2,734.80 | 51.7% |

For grade A, Stage 1's mean PD of 7.1% is above the 6.4% break-even of a 6% loan, while the actual default rate, 5.4%, is below it. That gap is why S3-03 was needed.

### Figures derived from the 2015 backtest tables

| Figure in this doc | Calculation ($M) |
| --- | --- |
| NPV rule beats the PD cutoff by $1.9M | 76.07 − 74.19 = 1.88 |
| Primary adds $5.7M in grades C and D | (20.03 − 17.17) + (4.06 − 1.16) = 2.86 + 2.90 = 5.76 |
| E–G losses cut from −$4.0M to −$1.1M | Book: −2.89 − 0.90 − 0.24 = −4.03; primary: −0.62 − 0.44 − 0.01 = −1.07 |
| Price-blind loses $2.4M in grade A | 21.96 − 19.52 = 2.44 |
| Price-blind declines 28% of grade A | 1 − 0.723 = 0.277 |
| Blind valuation's riskiest decile has the wrong sign | Expected −0.70 vs realised +0.16 (2014) |

## Changes from the fixes PRD

A code review of all five stages ([docs/fixes-PRD.md](../docs/fixes-PRD.md), Dec 7, 2026) changed nothing in the Stage 3 economics or policy ($75.7M vs $67.3M on 2015). It added:

| Fix | What it means for Stage 3 |
| --- | --- |
| What the profit model leaves out [F-11] | Origination fees (1–6% at Lending Club) would raise NPV; capital held against loans and operating costs beyond the 1% servicing fee would lower it. Decisions stay sound because the policy and Lending Club's book are valued under the same assumptions, but the dollar levels are not a full P&L. Table in the README |
| A second PD ceiling [F-03] | `pd_max` here (1.0) applies when Lending Club's rate is known. Stage 4 adds a ceiling for loans it prices itself (0.29), chosen so the engine-priced 2014 book is no riskier than this policy's 2014 book (12.90%). Out-of-time on 2015 it holds: 13.81% vs this policy's 13.91% |
| Rate-driven reason [F-14, F-15] | When the engine reproduces this policy on 2015, a loan declined at Lending Club's rate that the engine would approve at its own price is told "Offered interest rate too low for the risk" (19,320 of 32,147 declines) |
| Model version [F-04, F-19] | Stage 3's `provenance.json` records the Stage 1 model; Stage 4 records a hash of `priced_pd.joblib` and `policy.json`. Re-running Stage 3 means re-running Stages 4–5 |
