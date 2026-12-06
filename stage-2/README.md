# Stage 2 - Reject Inference

Stage 1 learns only from approved loans. This stage measures how optimistic an accepts-only model is about rejected applicants and builds a bias-corrected PD for them. Stage 1's PD remains the scorer for applicants with full bureau data. The reject PD lets Stages 3–5 estimate what approving some rejected applicants would earn.

Design and decisions: [docs/stage2-reject-inference-PRD.md](../docs/stage2-reject-inference-PRD.md).

## Key Results

Pseudo-reject experiment, evaluated out-of-time on 2014 accepted loans whose riskiest 30% had their outcomes hidden:

| Method | Mean PD of hidden rejects (actual 23.2%) | Bias | Population AUC | Population decile ECE |
|---|---|---|---|---|
| Accepts-only (KGB) | 12.7% | −10.6 pts | 0.617 | 0.034 |
| Fuzzy augmentation | 12.7% | −10.6 pts | 0.618 | 0.034 |
| Parceling (k = 1.75) | 18.4% | −4.9 pts | 0.624 | 0.012 |
| **Direct uplift (k = 1.75), selected** | **22.2%** | **−1.0 pt** | **0.653** | **0.015** |

- **Accepts-only is badly optimistic about rejects**, and fuzzy augmentation doesn't fix it. That is expected: fuzzy assumes rejects behave like their accepted look-alikes.
- **The uplift k is stable:** 1.74 / 1.75 / 1.80 at 20 / 30 / 40% reject rates, and 1.70–1.79 across FICO bands with enough data. A single k is defensible.
- **Uplift wins at every reject rate** (bias −1.0 / −1.0 / −0.9 pts vs parceling's −6.4 / −4.9 / −3.8).
  - Parceling retrains on the 5 shared fields, which can't tell a reject from an accepted look-alike, so its correction is spread across both groups. Accepted look-alikes' PD rises from 9.3% to 11.7%, while rejects get only part of the uplift.
  - Uplift applies the correction only to known rejects. The decision engine always knows who was rejected.
  - Uplift's higher population AUC comes from using that rejection status; parceling's is slightly better calibrated across the whole population (ECE 0.012 vs 0.015).
- **Rejected applicants' mean PD:** accepts-only 15.5% → **27.2%** with uplift.
- **Shared-feature model vs Stage 1** (2015 AUC): 0.630 vs 0.685, so Stage 1 stays the scorer for accepted applicants.

## Data

- **Rejected applications:** 27.6M → 1.39M in the FICO era (Jan 2007–Oct 2013) → **362,501 in-policy**: FICO 660–850, DTI < 35, $1k–$35k.
  - After Oct 2013 the score is VantageScore 2.0 and can't be compared with FICO.
  - The 74% of rejects outside Lending Club's hard rules are left to Stage 3 as hard declines.
- **Accepted loans:** Stage 1's scored 36-month loans and splits (train 2007–13, validation 2014, test 2015).
- **Shared features:** FICO, DTI, amount, state and purpose.
  - Purpose: accepted loans use the purpose code. Reject titles are already a code 70% of the time; 19% are keyword-mapped and 11% become `other`.
  - **Employment length is excluded:** 65% of in-policy rejects say "< 1 year", against 8% of accepted loans. That is a recording artifact, not risk.
- **Population weight** (parceling only): Lending Club issued 200,976 loans in the window, against 362,501 in-policy rejects (1.8 rejects per loan). Rejects are weighted 0.751 so the training mix matches that ratio.

## Method

1. **KGB (accepts-only) model:** XGBoost on the shared features with Stage 1's settings and monotonic constraints (PD falls as FICO rises; rises with DTI and amount). No post-hoc calibration. 2015 accepted AUC 0.630, decile ECE 0.011.
2. **Pseudo-reject experiment** (validation without real reject outcomes):
   1. Score 2007–13 accepted loans with a Stage 1-spec model using out-of-fold predictions (AUC 0.682).
   2. Hide the outcomes of the riskiest 30% (20% and 40% as sensitivity runs).
   3. Estimate **k = actual default rate ÷ the accepts-only model's mean PD** on those pseudo-rejects.
   4. Evaluate every method out-of-time on 2014 accepted loans with their riskiest 30% treated as pseudo-rejects (Stage 1 ranking).
   5. Winner: the smallest |bias| on pseudo-rejects with population AUC no more than 0.005 below accepts-only.
3. **Methods compared:**
   - accepts-only;
   - fuzzy augmentation (each reject enters as bad with weight PD and good with weight 1 − PD);
   - parceling (bad weight min(k × PD, 0.95), retrained);
   - **direct uplift:** reject PD = min(k × KGB PD, 0.95), accepted applicants unchanged.
4. **Final reject PD:** uplift with k = 1.753, applied to the KGB PD of the real in-policy rejects.

**Methods not used:**
- Inverse-probability reweighting assumes rejection depended only on the shared fields; Lending Club used the full bureau file.
- Hard cutoff is known to be biased.

## Final Model Checks (real rejects; 2015 accepted loans for AUC)

| Model | 2015 accepted AUC | 2015 accepted mean PD (actual 14.9%) | Rejects' mean PD |
|---|---|---|---|
| KGB (accepts only) | 0.630 | 13.8% | 15.5% |
| Parceling, k × 1.0 | 0.628 | 19.4% (over-predicts) | 24.3% |
| Uplift, k × 0.8 | 0.630 (unchanged) | 13.8% (unchanged) | 21.8% |
| **Uplift, k × 1.0 (selected)** | **0.630 (unchanged)** | **13.8% (unchanged)** | **27.2%** |
| Uplift, k × 1.2 | 0.630 (unchanged) | 13.8% (unchanged) | 32.6% |

- **PD shift for rejects:** a uniform ×1.75. In absolute terms it is largest where risk is highest: +15.2 pts at FICO 660–680, +14.7 pts at DTI 30–35.
- **Expansion pool** (152,790 in-policy rejects, Jan–Oct 2013): reject PD median 26.4%, 10th–90th percentile 14.2%–43.3%.
- **Acceptance criteria:** all 5 pass (bias reduced, accepted AUC unchanged, mean PD up, PD monotone across FICO and DTI bands). The saved model reloads and reproduces PDs exactly.

## Limitations

- **k transfer:** k is measured on pseudo-rejects, who were in fact approved by Lending Club. Real rejects were declined using information we can't see, so their gap may be larger. 27.2% is likely a lower bound, and Stage 3 should also test k × 1.2.
- **Uniform uplift:** one k for everyone. The by-FICO-band diagnostic supports this where data is sufficient (1.70–1.79); the 750+ bands are too thin to estimate separately.
- **Ranking within rejects** comes from the 5-field KGB model (AUC about 0.63). Uplift fixes the level of reject PDs, not their ranking.
- **Unknown term:** rejected applications have no term field; they are treated as 36-month requests.
- **Repeat applicants:** there is no ID to deduplicate rejects.
- **Out-of-period:** the expansion pool is scored as of 2013. Stages 3–5 backtest on 2015.

## Outputs (`artifacts/stage2/`, gitignored)

| File | Contents |
|---|---|
| `ri_model.joblib` | **Selected reject PD** (`UpliftPD`: KGB × k, capped at 0.95). **Use for rejected applicants only.** |
| `kgb_model.joblib` | Accepts-only `SharedPD` model |
| `parcel_model.joblib` | Parceling model, kept for comparison |
| `scored_rejects.parquet` | 362,501 in-policy rejects: shared features, `pd_kgb`, `pd_ri` (uplift), `pd_parcel`, `app_date`, `expansion_pool` |
| `experiment.json` | Pseudo-reject results for all 4 methods, k by reject rate and by FICO band, winner |
| `metrics.json` | Filtering counts, reject weight, baseline and final metrics, acceptance checks |

All models are called with `.predict_pd(df)` on a frame with `fico, dti, loan_amnt, addr_state, purpose_group`.

## How to Run

Run Stage 1 first (it writes `artifacts/`), then run `stage2-reject-inference.ipynb` top to bottom (about 2 minutes on a laptop GPU). It needs `data/extra_datasets/rejected_loans.csv`.
