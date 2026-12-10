# Stage 1 - Probability of Default (PD)

Estimates the probability that a 36-month Lending Club loan is charged off, using only information available at origination. The calibrated PD feeds the downstream decision engine (reject inference, approval policy, profit optimisation, loan allocation).

$$
\hat{p}(x) = P(\text{Default}=1 \mid x,\ t=0)
$$

## Results (2015 out-of-time test set, 283,026 loans)

| Model | ROC AUC | KS | Brier | Decile ECE | ECE (6 equal-width bins) | Mean PD vs actual |
|---|---|---|---|---|---|---|
| Logistic Regression benchmark | 0.672 | 0.252 | 0.237 | 0.328 | 0.328 | 47.6% vs 14.9% |
| XGBoost, raw | 0.684 | 0.265 | 0.120 | 0.017 | 0.018 | 13.2% vs 14.9% |
| **XGBoost + sigmoid calibration (selected)** | **0.684** | **0.265** | **0.120** | **0.011** | **0.012** | **13.8% vs 14.9%** |

- **Rank ordering:** the riskiest decile defaults at 31.5% and the safest at 3.2%; the riskiest 30% of loans capture 51% of defaults. The score's IV is 0.46, stable at 0.38–0.47 across all 12 months of 2015.
- **Calibration by decile:** in every decile, predicted PD is within 2.1 points of the actual default rate (e.g. decile 1: 31.2% predicted vs 31.5% actual). Deciles 2–6 all under-predict, by 1.4–2.1 points: the level gap below.
- **Calibration by Lending Club grade** (not a model input) is compressed: grade A 7.3% predicted vs 5.4% actual, grade E 24.8% vs 32.8%, grade F 28.7% vs 42.4%. Lending Club's grade carries information the model doesn't have; Stage 3's price-aware PD uses it where the price is known, and Stage 6 measures what it costs when competing on price.
- **Against Lending Club's own price:** Lending Club's interest rate, used as a risk score on the same 2015 loans, has AUC 0.678. The model reaches 0.684 (95% CI 0.681–0.686) without grade or rate.
- **Brier in context:** predicting the 2015 base rate for every loan gives Brier 0.127, so 0.120 is a 5.3% improvement. Most of the Brier score is irreducible noise; the ranking (AUC/KS) is where the model earns its keep.
- **PD range:** 0.4%–83.6%. No loan is predicted certain to repay or default.
- **Stability:** monthly score PSI against training is 0.01–0.03, well inside the "stable" band (< 0.10). Input CSI over 2015 is stable (0.01–0.08) for four of the top five SHAP features. The fifth, `acc_open_past_24mths`, is red (1.64), entirely from missingness: it was not collected for 2007–2011 loans (20% of training) and is always present in 2015. With missing values left out its CSI is 0.06. That is a change in data collection, not in applicants, and it is why Stage 6 monitors against 2014.
- **Monotonic constraints** cost 0.0006 validation AUC. They remove 1,427 cases in a loan-amount sweep where PD fell as the amount rose (0 remain).
- The Logistic Regression benchmark uses `class_weight="balanced"`, so its probabilities are deliberately not calibrated. It is a ranking benchmark only.

## Data and Scope

- **Source:** Lending Club accepted loans 2007–2018Q4 (`data/accepted_loans.csv`, 2.26M rows × 151 columns). See the root README for download instructions.
- **Target:** Fully Paid → 0, Charged Off → 1. Current, Late and other unresolved statuses are excluded.
- **Scope: 36-month loans only.** Loans are kept only if issued at least 36 months before the latest resolved issue date (Dec 2018), which leaves 2007-06 to 2015-12. A 60-month loan from 2014–2015 could not mature before the data ends, so 60-month PDs could never be validated out-of-time.
- **Rows:** 2,260,701 raw → 1,345,310 resolved → 1,020,743 with 36-month terms → **618,584 matured**. Default rate 13.9%.
- **Unresolved loans dropped from the test year [F-10]:** loans still open when the data was taken (last payment March 2019) have no outcome. In 2015 only **147 of 283,173** 36-month loans (0.05%) are unresolved: 72 Current, 61 Late (31–120 days), 9 In Grace, 5 Late (16–30 days). Almost all are from late 2015 (October 16, November 27, December 98; December is 0.32% of its 30,339 loans). Counting every one of them as a default would raise the 2015 default rate by at most 0.02 points, so the censoring is immaterial and no sensitivity run was needed.
- **"Does not meet the credit policy" loans are excluded [F-10]:** 2,749 loans from 2007–10 (352, 831, 565, 1,001 by year; 2,438 of them 36-month) carry the status "Does not meet the credit policy. Status: Fully Paid / Charged Off" (1,988 paid, 761 charged off, a 27.7% default rate). They were issued under a different credit policy and stay out of training (about 1.4% of the training rows would have come from them).

## Temporal Split

| Partition | Vintages | Rows | Default rate | Used for |
|---|---|---|---|---|
| Train | 2007–2013 | 172,988 | 12.4% | Fitting the models; walk-forward CV |
| Validation H1 | Jan–Jun 2014 | 71,955 | 13.2% | Fitting candidate calibrators for comparison |
| Validation H2 | Jul–Dec 2014 | 90,615 | 14.1% | Scoring the candidate calibrators |
| Validation (full) | 2014 | 162,570 | 13.7% | Final fit of the chosen calibrator |
| Test (vault) | 2015 | 283,026 | 14.9% | Final reporting only |

No random shuffling is used anywhere. Walk-forward `TimeSeriesSplit` (5 folds) on the training years gives a CV AUC of 0.667 ± 0.011. The early folds have little data and almost no post-2012 bureau fields.

## Feature Selection

Selection is **governance-first**: a column is a model input only if it is known at the moment of the lending decision. The audit table in the notebook gives every column a kept/dropped decision and a reason. Rules apply in order:

1. **Keep overrides:** fields a name token would wrongly drop (`collections_12_mths_ex_med`, `is_joint_app`).
2. **Explicit drops:**
   - Post-origination fields: payments, recoveries, `last_fico_*`, and the hardship plan fields `pymnt_plan` / `payment_plan_start_date`. Loans with a plan start date default at 48.6% vs 13.8% without.
   - Values set after approval: `funded_amnt`, `installment`.
   - **Lending Club's own risk outputs** (`grade`, `sub_grade`, `int_rate`): using them would copy their model and is circular.
   - Identifiers and free text.
   - `zip_code`: a fair-lending proxy concern and sparse.
   - `addr_state` [S1-19]: geography is a redlining proxy. Stage 5 showed that removing it costs 0.0005 AUC and $0.2M (0.3%) of 2015 realised NPV, and raises the lowest state approval ratio from 0.84 to 0.94. It is kept as a column for fair-lending monitoring.
   - `initial_list_status`: an investor-allocation decision.
   - `issue_year`: does not generalise to unseen years.
   - `term`: constant in scope.
3. **Name tokens:** `hardship`, `settlement`, `recovery`, `collection`, `*_pymnt`, `sec_app`, `_joint`.
4. **Sparse in training:** 14 bureau fields that Lending Club introduced in late 2015 are more than 95% missing in 2007–2013 and are dropped. This is decided on training data only.

**Engineered features:**
- Joint-aware `total_effective_income` and `effective_dti` (DTI capped at 50).
- `months_of_credit_history`.
- Missing FICO and revolving utilisation are filled conservatively and flagged.
- Binary flags: `multiple_recent_inquiries`, `has_public_record`, `has_recent_delinquency`, `has_mortgage_history`.

**Final feature set:** 67 features (62 numeric, 5 categorical).

**Supporting evidence** (notebook Section 4, training data only):
- Every feature has an Information Value (IV). None exceeds 0.5, the threshold at which a feature is checked for leakage.
- FICO is the strongest single feature (IV 0.14). Most features are individually weak, as expected for a lender that already screened its applicants.
- A missingness-by-vintage table shows which fields exist from which year.

## Model

- **Missing values:** XGBoost receives missing numeric values as-is and learns where to send them at each split. Here a missing value can mean "never happened" or "not yet collected" (pre-2012 vintages), so no single fill value would be correct. Categoricals use most-frequent imputation and one-hot encoding.
- **XGBoost:** 300 trees, depth 5, learning rate 0.05, `hist`, GPU if available. No class reweighting, which would distort probabilities.
- **Monotonic constraints:**

  | Feature | Constraint | Reason |
  |---|---|---|
  | `loan_amnt` | PD ↑ | The Stage 4 engine can search over loan amount (optional sizing); a bigger loan must never look safer |
  | `effective_dti_capped` | PD ↑ | Standard underwriting relationship |
  | `fico_range_low`, `fico_range_high` | PD ↓ | FICO is built to rank-order risk |
  | `revol_util` | **Unconstrained** | Risk is U-shaped near 0% utilisation (thin or inactive files) |

- **Calibration:** the model is trained once on 2007–2013. Calibration never sees training rows, and the 2015 test set is never used for any choice.
  1. **Compare:** raw, Platt (sigmoid) and isotonic calibrators are fitted on 2014 H1 and scored on 2014 H2. The main criterion is **decile ECE** (10 equal-count bins). Equal-width ECE puts most loans into 2–3 bins because PDs cluster below 0.35.
  2. **Choose:** sigmoid is preferred.
     - It has 2 parameters, so it is hard to overfit and easy to explain.
     - It never outputs exactly 0 or 1.
     - It keeps PD smooth, which Stage 4's loan-size search needs.
     - An alternative replaces it only if it beats sigmoid's decile ECE by more than 0.005. Isotonic was no better (0.0068 vs 0.0067), so **sigmoid was selected**.
     - Isotonic, which this rule rejected, can give loans a PD of exactly 0 (zero expected loss); in an earlier run it did so for 627 test loans.
  3. **Refit:** the sigmoid calibrator is refitted on all of 2014, the most recent data before the test set. This raised the 2015 mean PD from 13.6% to 13.8% (actual 14.9%).
  - **PD floor:** every PD is clipped to at least 0.05%, the Basel III minimum for retail exposures. The floor is not binding today (the lowest PD is 0.40%); it is a guard.

## Explainability and Monitoring (SR 11-7)

- **Conceptual soundness:** the top SHAP drivers are FICO, income, loan amount, accounts opened in the past 24 months, DTI, recent bankcard and inquiry activity, and revolving utilisation. Each is an established credit-risk driver with the expected direction.
- **Discrimination vs calibration:** reported separately (AUC/KS/IV/deciles vs ECE/Brier/mean PD).
- **Out-of-time discipline:** three time-ordered partitions; the test set is touched only at the end.
- **Ongoing monitoring:** monthly score PSI, CSI on the top 5 numeric SHAP features, and monthly IV. Bins are training deciles with open outer edges and a separate bin for missing values, so out-of-range values and changes in missingness count as drift (`clare.metrics.psi`, the same function Stage 6 uses; an earlier version dropped both). Recalibration trigger: PSI > 0.25.

## Limitations

- **Mean PD under-predicts the 2015 default rate** (13.8% vs 14.9%, −7.1% on expected loss).
  - Default rates rose across vintages (12.4% → 13.7% → 14.9%). A calibrator fitted on 2014 cannot anticipate the 2015 deterioration without using 2015 data, which would be leakage.
  - This is handled in Stage 3 as a stress test: expected loss and profit are reported at PD × 1.0, 1.1 and 1.2.
- **36-month only:** 60-month loans are out of scope.
- **Constant features in training:** joint applications (`is_joint_app`, `application_type`) only appear from late 2015, so the model cannot use them yet.
- **Survivorship:** the model is trained only on approved loans. Stage 2 (reject inference) addresses this.
- **Hyperparameters were fixed, not tuned [F-14]:** 300 trees, depth 5, learning rate 0.05 were chosen up front and never searched. A time-aware tuning run (train on earlier years, score on later ones) might add some AUC; it is out of scope because every later stage would have to be re-run.

## Outputs (`artifacts/`, gitignored, recreated by the notebook)

| File | Contents |
|---|---|
| `pd_model.joblib` | Calibrated model. `clare.artifacts.load_pd_model().predict_pd(df)` |
| `feature_list.json` | Features, numeric/categorical split, monotonic constraints, dropped sparse fields |
| `split.json` | Scope, filters, split definition, row counts |
| `metrics.json` | Test metrics, CV AUC, constraint cost, calibration choice |
| `scored_loans.parquet` | All 618,584 loans: split, PD, raw PD, model features, plus non-feature fields for later stages (`int_rate`, `grade`, payments, recoveries, `zip_code`, `addr_state`, `title`) |

## How to Run

1. Install the dependencies: `pip install -r requirements.txt` (from the repo root).
2. Place the data as described in the root README.
3. Run `stage1-pd-model.ipynb` top to bottom (about 3 minutes on a laptop GPU). The notebook imports shared logic from the repo-root `clare/` package. Set `CLARE_DEVICE=cpu` to force CPU.
