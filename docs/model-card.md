# Model Card: CLARE Probability-of-Default Model and Decision Engine

Governance summary for the PD model (Stage 1), its use in the decision engine (Stages 2–4) and how it is monitored and changed in production (Stage 6). Figures are from the saved metrics of each stage; Stage 6 figures come from the 2016–18 production replay.

| | |
|---|---|
| **Model** | XGBoost binary classifier with monotonic constraints, sigmoid-calibrated to PD |
| **Version** | Stage 1 model `7ad8bf722faa` (hash of the model file, checked at load); engine settings in `artifacts/stage4/engine.json` |
| **Champion after the replay** | Stage 1 recalibrated in Feb 2018, promoted Jul 2018 (`artifacts/stage6/champion_final.joblib`). The served model (`service/model/`) is the original Stage 1 model, as in the Stage 1–5 results |
| **Owner** | Portfolio project, not a production system. No real applicants have been scored |
| **Code** | `clare/` (library), `service/` (API), `stage-*/` notebooks (evidence) |

## Intended Use

- **Use:** estimate the probability that a 36-month unsecured personal loan charges off, for a full Lending Club-style application, at the moment of decision. The engine then uses the PD to price the loan, decide whether to approve it, and explain declines.
- **Decisions it supports:** approve or decline; risk-based rate; optional loan sizing (off in the headline); adverse action reasons.
- **Users:** a credit risk team evaluating the engine; reviewers of this project.

**Out of scope:**
- 60-month loans (different risk and prepayment; not modelled).
- Applicants Lending Club rejected after Oct 2013: their records carry VantageScore, not FICO (Stage 2). The shared 4-field route is calibrated on 2007–13 rejects only.
- Other lenders' populations, secured lending, small business.
- Real credit decisions. Adverse action notices are illustrative, not legal advice.

## Data

| | |
|---|---|
| Source | Lending Club accepted loans 2007–2018 (`accepted_2007_to_2018Q4.csv`, snapshot March 2019) |
| Training | 2007–2013 issue years, 36-month, resolved loans; "does not meet the credit policy" loans excluded |
| Calibration | 2014 (full year) |
| Out-of-time test | 2015: 283,026 loans |
| Production replay | 2016–2018: 988,585 loans (1,006 fail input validation and are rejected as a live service would) |
| Label | Charged off or defaulted = 1; fully paid = 0 |
| Inputs | 67 features from the application and credit report. Lending Club's grade, rate and any post-origination field are excluded (leakage audit, Stage 1); state and other geography are excluded [S1-19] |

## Performance

| Period | AUC | Calibration | Source |
|---|---|---|---|
| 2014 (calibration year, H2) | 0.682 | decile ECE 0.007 | Stage 1 |
| 2015 (out of time) | **0.684** | KS 0.265 · Brier 0.120 · decile ECE 0.011 · mean PD 13.8% vs 14.9% actual | Stage 1 |
| Loans issued Feb–Jul 2015 (Jul 2016 review) | 0.693 | actual ÷ expected at equal age 0.99 [0.96, 1.02] | Stage 6 |
| Feb–Jul 2016 (Jul 2017 review) | 0.684 | 1.25 [1.23, 1.28] | Stage 6 |
| Sep 2016–Jan 2017 (Jan 2018 review) | 0.671 | 1.35 [1.32, 1.38] | Stage 6 |
| Mar–Jul 2017 (Jul 2018 review) | 0.680 | 1.31 [1.28, 1.34]; recalibrated challenger 1.00 [0.97, 1.02] | Stage 6 |

**Reading:** ranking held steady across 2015–18 (AUC 0.67–0.69). The **level** drifted: from late 2016, Lending Club loans charged off about 30% more than the model expected at the same age. The ranking still holds, so recalibration fixes the level without a retrain.

## Use in the Engine

- **Price:** the risk-based rate is the lowest rate whose expected return reaches the 4.45% hurdle over the cost of funds (Stage 4), capped at 25.89%.
- **Approve:** if E[NPV] > 0 and PD ≤ the ceiling (0.29 for engine-priced full applications; the playbook can lower it).
- **Explain:** up to three SHAP-based reasons per decline, with the direction checked against the applicant's values (100% in every month of the replay).

## Known Limits

| Limit | Effect | Where measured |
|---|---|---|
| No economic inputs | PD reflects 2007–14 conditions; a 2008-style recession takes the 2015 book from +$122M to −$75M expected NPV | Stage 5 |
| Level drift after 2016 | Market actual ÷ expected rose to 1.33 by 2018; caught by monitoring, fixed by the Jul 2018 recalibration | Stage 6 |
| Grade miscalibration | Under-predicts what Lending Club grades F–G, over-predicts grade A | Stage 4 |
| **Adverse selection on price** | Loans the engine wins against Lending Club charge off **1.75×** the model PD, against 1.11× for loans it loses; higher in every grade | Stage 6 |
| Selected population | Trained on approved loans only; reject inference (Stage 2) is assumption-based (k = 1.732) | Stage 2 |
| Proxies only for fairness | No protected attributes in the data; checks use region, state and other proxies | Stage 5, Stage 6 |

## Monitoring Plan

Run monthly (`clare/monitoring.py`; thresholds in `THRESHOLDS`, results in `artifacts/stage6/monitoring.parquet`):

| Check | Amber | Red → action |
|---|---|---|
| PSI on PD and the top 10 inputs vs 2014 | 0.10 | 0.25 → data check; fit a challenger |
| Market actual ÷ expected at equal age (loans 12–18 months old) | outside 0.9–1.1 and interval excludes 1 | outside 0.8–1.25 → fit a challenger |
| Own book actual ÷ expected (won loans ≥ 6 months old) | as above | 2 red months → adverse-selection overlay [S6-16] |
| Risk-adjusted expected default rate of new bookings vs 14.9% | within 0.5 pts | 2 months over → tighten the PD ceiling |
| Approval ratio by region and state | 0.9 | 0.8 → fairness review, raw and after credit mix |
| Reason side check | — | any failure → block release |
| Input validation rejects / service errors | 1% | 0.1% errors → ops issue |

## Change Control

- **Challenger:** the champion's sigmoid recalibrated on the most recent 12-month window of loans at least 12 months old, fitted against the expected charge-offs at each loan's age. It runs in shadow, scoring every application without deciding any.
- **Promotion test** at the January and July reviews, on loans issued after the challenger's fit window. All must hold:
  - its actual ÷ expected is closer to 1 than the champion's, **and** its 95% interval includes 1;
  - AUC no more than 0.005 below the champion's;
  - no region or state newly below a 0.8 approval ratio after credit mix (FICO × DTI × purpose);
  - reason side check 100%.
- **Cadence:** at most one promotion per 6 months.
- **Logging:** every promotion, rejection, overlay and ceiling change is logged with its evidence (`artifacts/stage6/change_log.json`). The engine refuses to load artifacts built from a different Stage 1 model (provenance hashes).

**Replay record (2016–18):**
- Four challengers were reviewed. Three were rejected:
  - Jul 2016: worse than the champion.
  - Jul 2017 and Jan 2018: closer to 1 but still outside it (1.16 and 1.13).
- One was promoted in Jul 2018, at 1.00 [0.97, 1.02] against the champion's 1.31.
- The strict rule kept the drifting champion for a year. The relative-rule sensitivity (promote when closer to 1 and the champion's interval excludes 1) promotes in Jul 2017 too, and cuts the months with red market A/E from 13 to 1. See the Stage 6 README.

## Validation Evidence

- Out-of-time test (2015) and production replay (2016–18) on realised outcomes.
- 95 tests (`tests/`). They cover:
  - leakage rules;
  - the economics in closed form;
  - API = library on 300 raw applications;
  - no look-ahead in the replay;
  - recalibration recovering a known shift;
  - each stage's saved acceptance checks.
- CI runs them on every push against the published artifacts.
- Reviewer questions with answers: [defending-CLARE.md](defending-CLARE.md).
