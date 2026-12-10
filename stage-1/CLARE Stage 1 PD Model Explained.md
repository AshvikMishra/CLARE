# CLARE Stage 1: PD Model Explained

Dec 6, 2026 · @Ashvik Mishra

> **Updated Dec 11, 2026.** Every figure below is from the current model and the latest notebook run: **67 features (62 numeric, 5 categorical)**, with `addr_state` removed after Stage 5 [S1-19] (geography is a redlining proxy; removing it cost AUC 0.0005 and $0.2M (0.3%) of 2015 realised NPV, and raised the lowest state approval ratio from 0.84 to 0.94). The first build had 68 features and slightly different numbers (test AUC 0.6845, decile ECE 0.0105); those appear only where the decision log records them. The PSI/CSI section uses the corrected stability index, which counts missing and out-of-range values.

## The big picture

Stage 1 builds a **Probability of Default (PD) model**. It takes what a lender knows about an applicant on the day they apply and outputs the chance the loan will end in charge-off. On the locked 2015 test year the final model scores AUC 0.684, slightly above Lending Club's own interest rate used as a risk score (0.678), and its average predicted PD is 13.8% against an actual 14.9%.

The data is Lending Club's public loan book: 2.26 million loans issued 2007–2018. After cleaning, 618,584 matured 36-month loans remain, described by 67 features.

### Four design rules

1. **No leakage.** A column is used only if the lender would know it at the moment of decision. Every column gets an audit row explaining why it was kept or dropped.
2. **Out-of-time validation.** Train on 2007–2013, tune on 2014, test once on 2015. This copies real use: a model built on the past always scores the future.
3. **Monotonic constraints.** PD can only rise with loan amount and debt-to-income, and only fall with credit score. Later stages search over loan sizes, and a model where borrowing more looks safer would break that search.
4. **Calibrated probabilities.** A PD of 0.12 must mean that about 12% of such loans default, not just "riskier than 0.10". Downstream stages compute expected loss as PD × LGD × EAD, so any bias in PD flows straight into money figures.

### Where Stage 1 sits in CLARE

Stage 1 produces the PD model and a file of every loan with its PD. Later stages consume it:

| Stage | Uses from Stage 1 |
| --- | --- |
| Stage 2: reject inference | Shared fields (FICO range, `dti`, `loan_amnt`, `purpose`) to build the rejected-applicant model, and Stage 1 PD to pick pseudo-rejects |
| Stage 3: loss given default | Recoveries and payment fields carried in the scored file |
| Stages 3–4: pricing | `int_rate`, `grade` carried in the scored file |
| Stage 4: decision engine (optional loan sizing) | The PD model, which must be monotonic in `loan_amnt` |

## Finance primer

A lender earns interest on loans that are repaid and loses money on loans that default. The PD model estimates the second risk, so pricing and sizing can be set against it.

### How a Lending Club loan works

Lending Club (LC) was a US online lender. A borrower applies for an unsecured personal loan, LC assigns a risk grade and an interest rate, and investors fund the loan. The borrower repays in fixed monthly instalments over 36 or 60 months. Each loan ends one of two ways:

- **Fully Paid**: every instalment was paid, or the borrower paid off early. Label 0.
- **Charged Off**: the borrower stopped paying, and after several months of missed payments LC wrote the loan off as uncollectable. Label 1. This is the "default" being predicted.

Loans still running (Current, Late, In Grace Period) have no final outcome yet, so they cannot be labelled.

### Expected loss: why PD has to be accurate

Banks break credit risk into three parts and multiply them:

```latex
\text{Expected Loss} = PD \times LGD \times EAD
```

| Term | Meaning | Example |
| --- | --- | --- |
| PD, Probability of Default | Chance the loan defaults over its life | 0.10 |
| LGD, Loss Given Default | Share of the money owed that is lost after recoveries, if it defaults | 0.70 |
| EAD, Exposure at Default | Amount owed at the moment of default | $8,000 |
| EL, Expected Loss | Average loss to budget for on this loan | 0.10 × 0.70 × $8,000 = $560 |

If PD is 10% too low on average, every expected-loss and profit figure built on it is 10% too optimistic. That is why Stage 1 cares about calibration, not just ranking.

### Credit terms used in the features

| Term | What it is | Why it predicts default |
| --- | --- | --- |
| FICO score | A credit score from 300 to 850 built by Fair Isaac from a person's credit report. LC records it as a 4-point range (`fico_range_low`, `fico_range_high`). | It summarises past repayment behaviour. Lower scores default far more often. |
| DTI, debt-to-income | Monthly debt payments, excluding mortgage and the new LC loan, divided by monthly income, as a percentage. DTI of 20 means 20% of income already goes to debts. | Higher DTI leaves less room to absorb a shock, so repayment is more fragile. |
| Annual income | Self-reported yearly income, sometimes verified by LC. | More income means more capacity to repay. |
| Verification status | Whether LC confirmed the income (`Verified`), confirmed its source (`Source Verified`), or did not check (`Not Verified`). | Shows how much to trust the stated income. LC also tended to verify riskier-looking files, so the signal is mixed. |
| Revolving credit | Credit you can reuse up to a limit, mainly credit cards. **Bankcard** (`bc_`) fields are the credit-card subset. | Heavy card use is an early sign of strain. |
| Revolving utilisation (`revol_util`) | Revolving balance divided by revolving limit, as a percentage. | Near 100% means the borrower is maxed out. Near 0% can mean a thin file, so the relationship is not a straight line. |
| Instalment credit (`il`) | Loans with fixed payments and an end date: car loans, student loans, mortgages. | Shows the borrower's broader debt load. |
| Tradeline (`tl`) / account | One credit account on the report. | Counts of accounts opened recently show credit-seeking. |
| Inquiry (`inq`) | A hard credit check, made when someone applies for credit. | Many recent inquiries signal someone shopping for credit, often under pressure. |
| Delinquency (`delinq`) | Being 30 or more days late on a payment. `dpd` means days past due. | Past lateness predicts future lateness. |
| Public record (`pub_rec`) | Bankruptcies, tax liens and court judgments on the credit report. | Serious past financial distress. |
| Collections | A debt handed to a collection agency. | Severe past non-payment. |
| Credit history length | Time since the borrower's first credit account (`earliest_cr_line`). | Longer histories give more evidence of reliable behaviour. |
| Joint application | Two borrowers apply together; LC then reports joint income and joint DTI. | The combined finances, not the primary applicant's alone, carry the repayment. |
| Grade / sub-grade | LC's own risk rating, A1 (safest) to G5 (riskiest). It set the interest rate (`int_rate`). | Predictive, but it is LC's model output. Using it would just copy LC's model. |
| Hardship plan / debt settlement | Arrangements made after a borrower runs into trouble: paused or reduced payments, or settling for less than owed. | They only exist once trouble has happened, so they leak the outcome. |

### Time and maturity terms

| Term | Meaning |
| --- | --- |
| Origination | The moment the loan is approved and funded. The model may only use what is known then. |
| Term | Length of the loan: 36 or 60 months. Stage 1 uses 36-month loans only. |
| Vintage | The cohort of loans issued in the same period, such as "the 2014 vintage". |
| Maturity | When a loan reaches the end of its term. A loan is "mature" once it has had its full term to default. |
| Right-censoring | Recent loans have not had time to default yet, so they look safer than they are. Stage 1 avoids it by keeping only matured vintages. |

### Regulation and governance terms

| Term | Meaning | Where it shows up |
| --- | --- | --- |
| Basel III PD floor | International banking rules set a minimum PD of 0.05% for most retail exposures, so no loan is treated as risk-free. | Every PD is clipped to at least 0.0005. |
| Fair lending | US law (the Equal Credit Opportunity Act and Fair Housing Act) bans discrimination on race, sex and similar traits, including through proxies. | `zip_code` is dropped because location can stand in for race (redlining). |
| SR 11-7 | US Federal Reserve and OCC guidance on model risk management (2011). It asks for conceptual soundness, ongoing monitoring and outcomes analysis. | The SHAP check that drivers make economic sense, and the PSI/CSI monitoring. |
| Disparate impact | A neutral-looking rule that harms a protected group more than others. | The reason proxy fields are treated with caution. |

## Machine learning primer

The task is **binary classification with probability output**: for each loan, predict P(default = 1). Three things are judged separately: how well the model **ranks** risk, whether its probabilities are **calibrated**, and whether it stays **stable** over time.

### Data handling terms

| Term | Meaning | In this project |
| --- | --- | --- |
| EDA, exploratory data analysis | A first look at the raw data: types, missing values, distributions, oddities. | Section 0 uses it to find leakage fields, identifiers and constant columns. It never looks at the target. |
| Target / label | The value being predicted. | `default_flag`: 1 = Charged Off, 0 = Fully Paid. |
| Feature | An input column. | 67 features after the audit. |
| Leakage | A feature that contains information from after the prediction moment. It makes test scores look great and fails in production. | Payment totals, recoveries, hardship and settlement fields are all dropped for this reason. |
| Cardinality | Number of distinct values in a column. | High-cardinality text (`emp_title` has about 513,000 values, `title` about 63,000, `desc` about 124,000) is dropped: too sparse to learn from and full of typos. Identifiers (`id`, `url`) are unique per row and carry no pattern. |
| Imputation | Filling missing values. | Median fill for logistic regression, most-frequent fill for categoricals, deliberate risky fills for FICO and utilisation. |
| Missing indicator | A 0/1 column marking where a value was missing. | Added for logistic regression and for FICO and `revol_util`, so "missing" can carry its own signal. |
| One-hot encoding | Turning a category into 0/1 columns, one per value. | Applied to the 5 categorical features, such as `purpose` and `home_ownership`. |
| Standard scaling | Rescaling a number to mean 0, standard deviation 1. | Logistic regression only. Tree models do not need it. |
| Pipeline / ColumnTransformer | scikit-learn objects that chain preprocessing and model, and apply different steps to different columns. | Preprocessing is fitted on training rows only, so no test information leaks in. |

### Splitting and validation terms

| Term | Meaning | In this project |
| --- | --- | --- |
| Train / validation / test | Train fits the model; validation tunes choices; test is scored once at the end. | 2007–2013 / 2014 / 2015. |
| Out-of-time split | Splitting by date instead of at random. | A random split would let the model see 2015 conditions during training. |
| Vault | A test set locked away until the final report. | 2015 is not used for any decision. |
| Cross-validation (CV) | Repeating train/score on several data slices to check stability. | `TimeSeriesSplit` with 5 folds: each fold trains on earlier rows and scores the next block, never the reverse. |

### Model terms

| Term | Meaning |
| --- | --- |
| Logistic regression | A linear model: it adds up weighted features and passes the total through the S-shaped sigmoid to get a probability. Simple and transparent. Used here as the benchmark. |
| Decision tree | A flowchart of yes/no splits ("FICO below 680?") ending in a prediction. Handles non-linear effects and interactions. |
| Gradient boosting | Builds hundreds of small trees in sequence. Each new tree corrects the errors the previous trees still make. |
| XGBoost ("Extreme Gradient Boosting") | A fast, widely used gradient boosting library. It handles missing values natively: at each split it learns which branch missing values should follow. The production model. |
| Monotonic constraint | A rule that a feature can only push predictions in one direction. `+1` means PD can only rise as the feature rises; `-1` means it can only fall. |
| Class imbalance | Defaults are about 14% of loans. Reweighting the rare class (`class_weight`, `scale_pos_weight`) helps some models rank, but it inflates the probabilities. |
| GPU / CUDA | Training on an NVIDIA graphics card. Same model, faster training. |

XGBoost settings used:

| Setting | Value | Meaning |
| --- | --- | --- |
| `n_estimators` | 300 | Number of trees |
| `learning_rate` | 0.05 | How much each tree's correction counts. Small values learn slowly but generalise better. |
| `max_depth` | 5 | Maximum splits from root to leaf. Limits how complex each tree's interactions get. |
| `min_child_weight` | 5 | Stops splits that would create tiny, noisy leaves |
| `subsample` | 0.9 | Each tree sees a random 90% of rows, which reduces overfitting |
| `colsample_bytree` | 0.9 | Each tree sees a random 90% of features |
| `objective` | `binary:logistic` | Predict a probability for a 0/1 target |
| `tree_method` | `hist` | Bins numbers into histograms for fast training |

### Calibration terms

| Term | Meaning |
| --- | --- |
| Calibration | Whether predicted probabilities match observed frequencies. Of loans given PD 0.20, about 20% should default. |
| Platt scaling (sigmoid) | Fits a two-parameter logistic regression on the logit of the model's raw score: PD = sigmoid(a × logit(raw) + b). Smooth and hard to overfit. Chosen here. |
| Isotonic regression | Fits a step function that only goes up. Flexible, but produces flat steps and needs more data. |
| Logit | log(p / (1 − p)), the log-odds. It maps probabilities from 0–1 onto the whole number line. |
| Calibration-in-the-large | Average predicted PD versus actual default rate. The single most important calibration number for expected loss. |
| Reliability diagram | Plot of mean predicted PD against actual default rate per bin. A perfectly calibrated model sits on the diagonal. |

### Metrics

| Metric | What it measures | How to read it | Stage 1 test value |
| --- | --- | --- | --- |
| ROC AUC | Ranking. The chance that a random defaulter gets a higher score than a random non-defaulter. | 0.5 = coin flip, 1.0 = perfect. 0.65–0.72 is typical for application-only consumer credit. Lending Club's interest rate scores 0.678 on the same loans. | 0.684 |
| ROC curve | True positive rate against false positive rate as the cut-off moves. | Further from the diagonal is better. | Plotted |
| KS statistic | Largest gap between the cumulative score distributions of defaulters and non-defaulters. | A credit-industry ranking metric. 0.2–0.3 is reasonable for this kind of data. | 0.265 |
| Brier score | Mean squared error of the probabilities. Rewards both ranking and calibration. | Lower is better. Predicting the base rate for everyone gives about 0.127 here. | 0.120 |
| ECE, expected calibration error | Group loans into bins by PD, take the gap between actual and predicted default rate in each bin, average weighted by bin size. | Lower is better. Under 0.03 is treated as usable. | — |
| Decile ECE | ECE with 10 equal-count bins. Stricter than equal-width bins, where most loans fall into 2–3 bins and errors can hide. | The main calibration metric here. | 0.0111 |
| Average precision | Area under the precision-recall curve. Focuses on how well the riskiest-ranked loans are actually defaulters. | Compare with the base rate (0.149). | about 0.26 |

### Feature evidence and explainability terms

| Term | Meaning | How to read it |
| --- | --- | --- |
| WOE, weight of evidence | For one bin of a feature: ln(share of all good loans in the bin / share of all bad loans in the bin). | Positive = safer than average, negative = riskier, 0 = average. |
| IV, information value | Sum over bins of (share of goods − share of bads) × WOE. One number for how well a feature separates good from bad loans. | Under 0.02 not predictive, 0.02–0.1 weak, 0.1–0.3 medium, 0.3–0.5 strong, over 0.5 suspicious for a single raw feature (check for leakage). |
| SHAP | A method that splits each prediction into contributions from each feature, based on game theory. Averaging the absolute contributions ranks features by importance. | Used to check that the top drivers make economic sense. |
| PSI, population stability index | Compares the distribution of the model score now with its distribution in training, bin by bin (training deciles, open outer edges, missing values in their own bin). | Under 0.10 stable, 0.10–0.25 moderate shift, over 0.25 significant shift. |
| CSI, characteristic stability index | The same calculation applied to one input feature instead of the score. | Same bands as PSI. Shows which input is drifting. |

## Code map

Reusable logic lives in the `clare/` package. The notebook `stage-1/stage1-pd-model.ipynb` calls it in order and explains each step.

| Module | What it holds | Key functions and constants |
| --- | --- | --- |
| `clare/config.py` | Paths, split years, thresholds, shared XGBoost settings, device detection | `XGB_PARAMS`; `TERM_MONTHS = 36`; `TRAIN_YEARS = 2007–2013`; `VAL_YEAR = 2014`; `TEST_YEAR = 2015`; `CAL_SELECT_START_MONTH = 7`; `CALIBRATION_PREFERRED = "sigmoid"`; `CALIBRATION_MATERIALITY = 0.005`; `MAX_TRAIN_MISSING = 0.95`; `get_xgb_device()` |
| `clare/data.py` | Loading, target, scope, split | `load_accepted()`; `build_target()` labels loans and applies the term and maturity filters; `temporal_split()` splits by year and checks each part has both classes |
| `clare/features.py` | Feature engineering and the leakage audit | `engineer_features()`; `audit_features()`; `drop_sparse_in_train()`; the rule tables `EXPLICIT_DROP`, `TOKEN_DROP`, `KEEP_OVERRIDE`; `MONOTONE_CONSTRAINTS`; `PASSTHROUGH_COLS`; `safe_onehot_name()` |
| `clare/calibration.py` | Calibrated PD wrapper | `CalibratedPD` with `.fit()`, `.predict_pd()`, `.predict_proba()`; `METHODS = (raw, sigmoid, isotonic)`; `PD_FLOOR = 0.0005` |
| `clare/metrics.py` | All evaluation and monitoring metrics | `metric_row()`; `ks_statistic()`; `expected_calibration_error()`; `ece_decile()`; `feature_iv()`; `woe_iv_from_score()`; `feature_screening_table()`; `missing_by_year()`; `psi()` (shared with Stage 6 monitoring) |
| `clare/artifacts.py` | Saving and loading outputs | `save_stage1_artifacts()`; `load_pd_model()`; `load_scored_loans()`; `load_json()` |

### How the pieces connect

- `get_xgb_device()` checks whether XGBoost was built with CUDA, then trains a 1-tree model on 20 random rows as a smoke test. Success returns `"cuda"`, anything else `"cpu"`. The `CLARE_DEVICE` environment variable overrides it.
- `CalibratedPD` holds an already-trained pipeline plus a small calibrator. `.fit()` trains only the calibrator. `.predict_pd()` selects the 67 features itself, so callers can pass a frame with extra columns.
- `safe_onehot_name()` turns one-hot names like `emp_length_< 1 year` into `emp_length_lt 1 year`, because XGBoost rejects `<`, `[` and `]` in feature names. It is a named function rather than a lambda so the fitted pipeline can be saved with joblib.
- The tags in comments, such as `[S1-03]`, point to decisions recorded in `docs/stage1-changes-PRD.md`.

## Notebook walkthrough

The notebook has 32 cells in 13 sections. Each part below gives what the cell does, the code behind it, why, and what it printed on the last run.

&#91;embedded content: Stage 1 pipeline · 4 data filters, 4 modelling steps, 1 final test\]

Read the top row left to right (data filters), then the second row right to left (modelling), ending in the single test on 2015.

### Cell 0: title and scope

Markdown only. It states the scope: **36-month loans only (S1-01)**. Resolved outcomes in the data run to late 2018. A 60-month loan issued in 2015 cannot finish its term by then, so its PD could never be checked. Leaving 60-month loans out keeps every prediction verifiable.

### Cell 1: setup and loading

- `REPO_ROOT = next(...)` walks up from the notebook's folder until it finds `clare/`, then adds that folder to `sys.path`, so `import clare` works from a subfolder.
- Imports the split years, thresholds and helper functions from `clare`.
- `get_xgb_device()` picks GPU (`cuda`) or CPU (S1-07). It printed `cuda`.
- `load_accepted()` reads the CSV once with `low_memory=False`, which stops pandas guessing column types chunk by chunk (S1-09).
- Output: **2,260,701 rows × 151 columns**.

### Cells 2–3: EDA

Four helper functions profile the raw data. They never look at the target, because feature-versus-outcome analysis on all years would leak 2015 into decisions.

| Function | What it reports |
| --- | --- |
| `basic_info` | Type, % missing, distinct values and samples per column |
| `analyze_numerical` | Summary statistics plus median, skew, kurtosis and IQR |
| `analyze_categorical` | Top-5 counts per text column; all values if 20 or fewer |
| `detect_issues` | Flags columns more than 50% missing, constant, or with distinct values above 90% of rows |

Findings that drive the audit later:

- `member_id` is 100% missing.
- `hardship_*` and `settlement_*` fields are about 99% missing, because they exist only for loans that got into trouble. That makes them leakage.
- `id` and `url` are unique per row (identifiers).
- `policy_code` is constant.
- `emp_title` (about 513,000 values) and `desc` (about 124,000) are free text with very high cardinality.
- `sec_app_*` co-applicant fields are about 95% missing.

### Cells 4–5: cleaning and target

`build_target()` in `clare/data.py` applies three filters and logs row counts:

| Step | Rule | Rows left |
| --- | --- | --- |
| Raw | — | 2,260,701 |
| 1. Resolved only | `loan_status` is Fully Paid (0) or Charged Off (1) | 1,345,310 |
| 2. Scope | Term is 36 months | 1,020,743 |
| 3. Maturity | Issued on or before 36 months before the latest resolved issue date (Dec 2018 → Dec 2015) | 618,584 |

It also parses `issue_d` ("Dec-2015") into `issue_date_parsed` and adds `issue_year` and `issue_month`. Result: loans issued June 2007 to December 2015, with a **13.9% default rate**.

The maturity filter guards against right-censoring: without it, recent vintages look safe only because their defaults have not happened yet. A small bias remains because step 1 drops loans still running, which in the newest vintages are mostly performing loans.

### Cells 6–7: feature engineering and leakage audit

`engineer_features()` builds features with a clear credit meaning:

- **Joint applications:** `is_joint_app` flags them, and `total_effective_income` and `effective_dti` take the joint values for joint applications and the individual values otherwise.
- **`effective_dti_capped`:** DTI clipped at 50. Above that is a policy hard-stop or a data error.
- **FICO:** missing values are filled with 550/554 (subprime, not average) and flagged with `fico_is_missing`. No score should not look like an average score.
- **`revol_util`:** the "%" is stripped; missing values become 90% (assumed risky) and get a `revol_util_missing` flag.
- **`months_of_credit_history`:** months from `earliest_cr_line` to the issue date (days / 30.44), clipped to 0–600.
- **Flags:** `multiple_recent_inquiries` (more than 1 in 6 months), `has_public_record`, `has_recent_delinquency`, `has_mortgage_history`.

`audit_features()` asks every column one question: *would the lender know this at decision time?* Rules run in order and the first match wins:

1. `loan_status` → dropped (it is the target's source).
2. `KEEP_OVERRIDE` → kept. `is_joint_app` and `collections_12_mths_ex_med` would be caught by the `_joint` and `collection` name tokens by mistake (S1-11).
3. `EXPLICIT_DROP` → dropped with a stated reason.
4. `TOKEN_DROP` → dropped if the name contains `settlement`, `recovery`, `collection`, `last_pymnt`, `next_pymnt`, `hardship`, `sec_app` or `_joint`.
5. Raw date columns → dropped.
6. Engineered features → kept.
7. Everything else → kept as "available at origination".

Result: **165 columns audited, 81 kept**. The cell also prints the evidence for S1-10: loans with a `payment_plan_start_date` default at **48.6% versus 13.8%** without one.

### Cells 8–9: missingness by vintage

`missing_by_year()` shows the share missing per feature per year. Lending Club added bureau fields over time: `acc_open_past_24mths` is 100% missing in 2007–2011, 14% in 2012 and 0% from 2013. For those years "missing" means *not collected*, not *zero*. So these fields are not filled with 0; XGBoost handles the gaps natively (S1-12).

### Cells 10–11: three-way time split

`temporal_split()` sorts by issue date, splits by year, and checks no part is empty or single-class.

| Partition | Period | Rows | Default rate |
| --- | --- | --- | --- |
| Train | 2007–2013 | 172,988 | 12.4% |
| Validation | 2014 | 162,570 | 13.7% |
| Calibrator comparison: fit | Jan–Jun 2014 | 71,955 | 13.2% |
| Calibrator comparison: score | Jul–Dec 2014 | 90,615 | 14.1% |
| Test (vault) | 2015 | 283,026 | 14.9% |

`drop_sparse_in_train()` then drops features more than 95% missing **in training years only**. 14 fields go, all introduced around late 2015 (`all_util`, `il_util`, `inq_fi`, `inq_last_12m`, `max_bal_bc`, `mths_since_rcnt_il`, `open_acc_6m`, `open_act_il`, `open_il_12m`, `open_il_24m`, `open_rv_12m`, `open_rv_24m`, `total_bal_il`, `total_cu_tl`). **67 final features.**

The default rate climbs every period, from 12.4% to 14.9%. That drift explains the small under-prediction in Section 9.

### Cells 12–13: feature screening evidence

`feature_screening_table()` computes missing rate, distinct values, IV and the default rate when missing, on training data only. Numeric features are cut into 10 quantile bins with missing values in their own bin; categoricals keep their top 30 values. WOE uses +0.5 smoothing so empty bins do not produce log(0).

Result: 2 medium (the two FICO bounds), 21 weak, 44 not predictive, **none above 0.5**. A single feature above 0.5 would suggest leakage.

The table is evidence, not a filter. Every origination-safe feature stays and XGBoost weighs them. A feature with low IV alone can still matter through interactions: `loan_amnt` has IV 0.006 but is the third most important feature by SHAP, because a $30,000 loan means different things at $40,000 and $200,000 of income.

### Cells 14–15: preprocessing

| Model | Numeric columns | Categorical columns |
| --- | --- | --- |
| XGBoost | Passed through with missing values intact | Most-frequent fill, then one-hot |
| Logistic regression | Median fill plus a missing-indicator column, then standard scaling | Most-frequent fill, then one-hot |

`.set_output(transform="pandas")` keeps readable column names so constraints and SHAP can refer to features by name. There are 62 numeric and 5 categorical features (`application_type`, `emp_length`, `home_ownership`, `purpose`, `verification_status`).

Monotonic constraints (S1-03): `loan_amnt +1`, `effective_dti_capped +1`, `fico_range_low -1`, `fico_range_high -1`. `revol_util` is left free on purpose: risk is U-shaped near 0% utilisation.

### Cells 16–17: modelling

Three models are trained on 2007–2013:

1. Logistic regression benchmark, with `class_weight="balanced"`.
2. XGBoost without constraints.
3. XGBoost with monotonic constraints, the production model.

XGBoost gets no `scale_pos_weight` (S1-06). Reweighting inflates probabilities and calibration would have to undo it; ranking does not need it.

- The XGBoost settings are imported from `clare/config.py` (`XGB_PARAMS`, shared with Stage 2), not redefined in the notebook.
- **Walk-forward CV** on training years (5 folds): AUC **0.667 ± 0.011**, rising from 0.654 to 0.678 as each fold has more history.
- **Cost of constraints:** validation AUC 0.6806 without, 0.6801 with, a cost of **0.0006**. That is inside the 0.005 tolerance, so the constrained model is used.

### Cells 18–19: monotonicity check

The cell takes 1,000 validation applicants, sets each one's `loan_amnt` to 15 values from $1,000 to $35,000, and counts every step where PD falls as the amount rises.

- Constrained model: **0 decreases in 14,000 steps**.
- Unconstrained model: **1,427 decreases**.

The Stage 4 engine can search for the best loan size (optional sizing). A model where lending more looks safer would push it toward oversized loans.

### Cells 20–21: calibration

`CalibratedPD` wraps the trained XGBoost and fits only a small calibrator on a separate window. Every PD is clipped to \[0.0005, 0.9995\], the Basel III floor (S1-16).

1. **Compare** raw, sigmoid and isotonic: fit on 2014 H1, score on 2014 H2.
2. **Choose:** sigmoid is preferred. It is smooth (no flat steps for Stage 4's loan-size search), has 2 parameters and never outputs 0 or 1. Another method wins only if its decile ECE is better by more than 0.005.
3. **Refit** the chosen calibrator on all of 2014 (S1-17), the most recent data before the test year.

| Method (scored on 2014 H2) | AUC | Brier | Decile ECE | Mean PD | Actual |
| --- | --- | --- | --- | --- | --- |
| Raw | 0.6821 | 0.1153 | 0.0093 | 0.1331 | 0.1413 |
| Sigmoid | 0.6821 | 0.1152 | 0.0067 | 0.1374 | 0.1413 |
| Isotonic | 0.6820 | 0.1152 | 0.0068 | 0.1371 | 0.1413 |

Isotonic was no better than sigmoid (0.0068 vs 0.0067), let alone by the 0.005 margin, so **sigmoid** was selected. Refitting on all of 2014 moved the 2015 mean PD from 0.1362 to 0.1383, closer to the actual 0.1489. AUC barely changes because calibration keeps the order of scores and only fixes their level.

### Cells 22–23: evaluation on the 2015 vault

The first and only use of the test set.

| Model | AUC | KS | Brier | Decile ECE | Mean PD (actual 0.149) |
| --- | --- | --- | --- | --- | --- |
| Logistic regression benchmark | 0.672 | 0.252 | 0.237 | 0.328 | 0.476 |
| XGBoost raw | 0.684 | 0.265 | 0.120 | 0.017 | 0.132 |
| XGBoost + sigmoid (selected) | 0.684 | 0.265 | 0.120 | 0.0111 | 0.138 |

The logistic regression's mean PD of 0.476 comes from `class_weight="balanced"`, which trains as if half of loans default. It is a fair ranking benchmark, not a calibration one. No loan hit the 0.05% floor; PDs range from 0.004 to 0.836. For scale: predicting the 2015 base rate for every loan gives Brier 0.127, so the model's 0.120 is a 5.3% improvement.

Decile table (1 = riskiest 10% of 2015 loans):

| Decile | Actual default rate | Mean predicted PD | Share of all defaults caught (cumulative) |
| --- | --- | --- | --- |
| 1 | 31.5% | 31.2% | 21.1% |
| 2 | 24.1% | 22.0% | 37.3% |
| 3 | 20.0% | 18.1% | 50.8% |
| 4 | 17.3% | 15.4% | 62.4% |
| 5 | 14.9% | 13.2% | 72.4% |
| 6 | 12.8% | 11.4% | 81.0% |
| 7 | 10.5% | 9.6% | 88.0% |
| 8 | 8.3% | 7.9% | 93.6% |
| 9 | 6.3% | 6.1% | 97.8% |
| 10 | 3.2% | 3.5% | 100% |

Default rates fall steadily down the deciles, so ranking holds across the whole range. The riskiest 30% of loans contain 51% of defaults. Predictions sit 1.4–2.1 points under actuals in deciles 2–6, the same drift seen in the mean. Split by Lending Club grade instead, which the model never sees, calibration is compressed: grade A 7.3% predicted vs 5.4% actual, grade E 24.8% vs 32.8%, grade F 28.7% vs 42.4%. Lending Club's grade holds information the model lacks; Stage 3 and Stage 6 deal with the consequences. The cell also draws a reliability diagram, a PD histogram and ROC curves.

### Cells 24–25: interpretation

The focus is calibration-in-the-large, because expected loss uses PD directly.

- Raw under-predicts by 1.7 points; the selected model by **1.1 points**, an expected-loss error of **−7.1%**.
- Cause: default rates rose each year (12.4% → 13.7% → 14.9%). The calibrator learned 2014's level and 2015 was worse. This is real population drift, and the reason calibration should be refreshed regularly.
- Decile ECE 0.0111 is under 0.03, so the PDs are usable for risk decisions.

### Cells 26–27: illustrative applicants

Five real 2015 rows have key fields overwritten to span the risk range. They show how the model responds; they are **not** validation evidence. Risk bands come from 2015 PD percentiles.

| Band | PD range | Share of loans | Actual 2015 default rate |
| --- | --- | --- | --- |
| Low | under 0.071 | safest 20% | 4.7% |
| Moderate | 0.071–0.142 | next 40% | 11.6% |
| High | 0.142–0.247 | next 30% | 20.5% |
| Very High | 0.247 and above | riskiest 10% | 31.5% |

| Candidate | Income | DTI | FICO | Utilisation | History (months) | PD | Band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Prime | $180,000 | 8 | 760 | 15% | 300 | 0.030 | Low |
| Balanced | $95,000 | 16 | 710 | 30% | 120 | 0.068 | Low |
| Rebuilder | $65,000 | 21 | 660 | 5% | 80 | 0.101 | Moderate |
| Risky | $38,000 | 35 | 620 | 85% | 24 | 0.251 | Very High |
| Stretch | $52,000 | 28 | 670 | 60.5% | 48 | 0.270 | Very High |

"Stretch" scores worse than "Risky" despite a higher FICO. Only the listed fields were overwritten; the rest, such as loan amount and recent account openings, come from the real applicant behind each row, and the purpose differs (`small_business` has the highest default rate of any purpose, 21.9% in training). This is a good example of why single-field intuition can mislead.

### Cells 28–29: WOE, SHAP, PSI/CSI monitoring

**WOE/IV of the final score.** The 2015 PDs are cut into 10 equal bins. The bin labels look like `(0.999, 28303.5]` because the code bins on ranks to break ties, so labels are rank ranges, not PDs. WOE falls steadily from +1.66 (safest bin) to −0.97 (riskiest). **IV = 0.456.** The "over 0.5 is suspicious" rule is for single raw features, not a model score that combines 67 of them. Monthly IV stays between 0.38 and 0.47 all year.

**SHAP.** Run on 5,000 test rows using the uncalibrated XGBoost. Sigmoid calibration keeps the order of scores, so the feature ranking is the same. Top 10: `fico_range_high`, `total_effective_income`, `loan_amnt`, `acc_open_past_24mths`, `effective_dti_capped`, `mths_since_recent_bc`, `mths_since_recent_inq`, `num_tl_op_past_12m`, `revol_util`, `purpose_credit_card`. Every one has a clear credit story, which is the SR 11-7 conceptual soundness check.

**PSI and CSI.** Each month of 2015 is compared with the training distribution, using training deciles with open outer edges and a separate bin for missing values (`clare.metrics.psi`, the same function Stage 6 uses). PSI on the score was 0.008–0.025, well under the 0.10 stable line. Over 2015, four of the top five numeric SHAP features had CSI 0.01–0.08 (stable). The fifth, `acc_open_past_24mths`, scores 1.64 (red) every month, and all of it is missingness: Lending Club didn't collect the field before 2012, so it is missing for 20.3% of training loans and for none in 2015. With missing values left out, its CSI is 0.056. That is a change in data collection, not in applicants, which is why Stage 6 monitors against 2014, when every field was collected. (An earlier version of the index dropped missing and out-of-range values and reported a maximum CSI of 0.097.)

Inputs and the score stayed stable while the default rate rose. PSI cannot detect that kind of drift, which is why outcomes must be monitored too.

### Cells 30–31: saving artifacts

`save_stage1_artifacts()` writes to `artifacts/` (S1-04):

| File | Contents |
| --- | --- |
| `pd_model.joblib` (0.8 MB) | The whole `CalibratedPD`: pipeline, calibrator and floor. Load with `load_pd_model()`, then call `.predict_pd(df)`. |
| `feature_list.json` | Features, numeric/categorical split, constraints, sparse drops |
| `split.json` | Scope, split years, cleaning row counts |
| `metrics.json` | Calibration comparison, CV AUC, constraint cost, test metrics, IV |
| `scored_loans.parquet` (70 MB) | All 618,584 loans: split, `pd_raw`, `pd`, the 67 features and pass-through columns for later stages (`int_rate`, `grade`, recoveries, payments, `zip_code`, `addr_state`, `title`) |

## Feature dictionary

The model uses 67 features; 84 columns were dropped by the audit and 14 more for being empty in the training years. The features that matter most are FICO, income, loan amount, recent account openings and DTI. Together they cover the five classic credit questions: capacity to repay, past behaviour, size of the ask, appetite for new credit, and existing burden.

**How to read the tables.** IV is computed on 2007–2013 training data (the bands are in the ML primer). SHAP rank is the position among the top 20 model drivers on 2015 data; a dash means outside the top 20. ↑ means higher values mean more risk, ↓ less risk. "Mono" marks a monotonic constraint.

**Name decoder.** `mo_sin` / `mths_since` = months since; `rcnt` = most recent; `old` = oldest; `tl` = tradeline (credit account); `bc` = bankcard (credit card); `il` = instalment loan; `rev` = revolving; `actv` = active; `op` = open; `sats` = satisfactory (in good standing); `dpd` = days past due; `hi_cred_lim` = credit limit or original loan amount; `ex_mort` = excluding mortgage.

### Capacity and the size of the loan

| Feature | IV | SHAP rank | Direction | What it is and why it is kept |
| --- | --- | --- | --- | --- |
| `total_effective_income` | 0.089 | 2 | ↓ | Annual income, joint income for joint applications. The second most important driver: income is the capacity to repay. |
| `loan_amnt` | 0.006 | 3 | ↑ mono | Amount requested. In raw data bigger loans default slightly less (13.1% in the smallest fifth, 11.1% in the largest) because LC gave them to higher earners. Holding income fixed, more debt means more risk; the constraint enforces that, and the Stage 4 engine needs it to search loan sizes safely. |
| `effective_dti_capped` | 0.039 | 5 | ↑ mono | Debt-to-income, joint where relevant, capped at 50. Existing burden on income. |
| `emp_length` | 0.013 | — | ↓ slightly | Years in current job, 0 to 10+. Job stability. |
| `home_ownership` | 0.029 | 15 (RENT) | Renters riskier | MORTGAGE 10.5% default in training, OWN 13.1%, RENT 14.3%. Mortgage holders have passed another lender's checks. |
| `verification_status` | 0.002 | — | Mixed | Whether LC checked income. Verified loans default slightly more because LC chose to verify riskier-looking files. |
| `purpose` | 0.031 | 10 (credit\_card) | Varies | Stated use. Paying off credit cards (10.5%) is safest; small business (21.9%) is riskiest. |

### Credit score and history length

| Feature | IV | SHAP rank | Direction | What it is and why it is kept |
| --- | --- | --- | --- | --- |
| `fico_range_high`, `fico_range_low` | 0.140 each | 1 (high) | ↓ mono | The 4-point FICO band at application. Highest IV of any feature and the top SHAP driver. The two are almost identical, so the model mostly uses one. |
| `months_of_credit_history` | 0.018 | 18 | ↓ | Months since the first credit account. More history, more evidence. |
| `mo_sin_old_rev_tl_op` | 0.022 | 17 | ↓ | Months since the oldest revolving account was opened. |
| `mo_sin_old_il_acct` | 0.014 | — | ↓ | Months since the oldest instalment loan was opened. |

### Credit seeking: recent applications and new accounts

| Feature | IV | SHAP rank | Direction | What it is and why it is kept |
| --- | --- | --- | --- | --- |
| `acc_open_past_24mths` | 0.038 | 4 | ↑ | Accounts opened in the past 2 years. Rapid credit-taking often signals cash-flow strain. |
| `num_tl_op_past_12m` | 0.030 | 8 | ↑ | Accounts opened in the past 12 months. |
| `mths_since_recent_inq` | 0.028 | 7 | ↓ | Months since the latest hard inquiry. A very recent inquiry means active credit shopping. |
| `multiple_recent_inquiries` | 0.021 | 12 | ↑ | Engineered: more than 1 inquiry in 6 months. |
| `mths_since_recent_bc` | 0.030 | 6 | ↓ | Months since the latest credit card was opened. |
| `mo_sin_rcnt_tl` | 0.027 | 16 | ↓ | Months since any account was opened. |
| `mo_sin_rcnt_rev_tl_op` | 0.028 | — | ↓ | Months since the latest revolving account was opened. |

### Revolving and credit-card use

| Feature | IV | SHAP rank | Direction | What it is and why it is kept |
| --- | --- | --- | --- | --- |
| `revol_util` | 0.038 | 9 | ↑, U-shaped near 0 | Revolving balance over limit. Left unconstrained because 0% use can mean a thin file: training default rate is 11.9% at 0%, 7.3% at 5–10%, 15.1% at 80–100%. |
| `bc_open_to_buy` | 0.066 | 11 | ↓ | Unused credit-card limit. A cushion for shocks. |
| `total_bc_limit` | 0.057 | 13 | ↓ | Total credit-card limit. Other lenders' trust in the borrower. |
| `bc_util` | 0.032 | — | ↑ | Credit-card balance over credit-card limit. |
| `percent_bc_gt_75` | 0.033 | 20 | ↑ | Share of credit cards above 75% of their limit. |
| `total_rev_hi_lim` | 0.037 | — | ↓ | Total revolving limit. |
| `revol_bal` | 0.011 | — | ↓ weakly | Total revolving balance in dollars. Weakly lower risk at the top, as balances track income. |
| `num_rev_tl_bal_gt_0`, `num_actv_rev_tl` | 0.014 each | — | ↑ | Revolving accounts carrying a balance / active. |
| `num_actv_bc_tl`, `num_bc_tl`, `num_bc_sats` | 0.002–0.004 | — | Weak | Counts of active / total / good-standing credit cards. |
| `num_op_rev_tl`, `num_rev_accts` | 0.001–0.002 | — | Weak | Counts of open / total revolving accounts. |

### Overall balances and limits

| Feature | IV | SHAP rank | Direction | What it is and why it is kept |
| --- | --- | --- | --- | --- |
| `tot_hi_cred_lim` | 0.054 | — | ↓ | Total credit limits across all accounts. Overall creditworthiness as judged by other lenders. |
| `avg_cur_bal` | 0.048 | 19 | ↓ | Average balance per account. High often means a mortgage, which tracks stability. |
| `tot_cur_bal` | 0.044 | — | ↓ | Total balance on all accounts. |
| `total_bal_ex_mort` | 0.014 | — | ↓ | Total balance excluding mortgage. Larger balances come with larger incomes and limits, so risk falls as it rises (13.9% to 10.5% across fifths). |
| `total_il_high_credit_limit` | 0.009 | — | ↓ weakly | Total original amount of instalment loans. |
| `num_il_tl` | 0.008 | 14 | ↓ | Number of instalment loans. More loans managed means more track record (14.5% to 11.2% across fifths). |
| `has_mortgage_history` | 0.018 | — | ↓ | Engineered: at least one mortgage account. |
| `total_acc`, `open_acc`, `num_sats` | 0.001–0.011 | — | Weak | Counts of all / open / good-standing accounts. Context for the ratio features. |

### Derogatory history: delinquency, public records, collections

All have low IV because these events are rare among approved loans; LC already screened most such applicants out. Observed effects are small: a recent delinquency moves the training default rate from 12.4% to 12.8%, a public record from 12.3% to 13.3%. They stay because they are origination-safe and the model can use them in combination. The direction column gives what credit logic expects.

| Feature | IV | Expected direction | What it is |
| --- | --- | --- | --- |
| `has_recent_delinquency` | 0.000 | ↑ | Engineered: any 30+ days late in the past 2 years |
| `mths_since_last_delinq` | 0.001 | ↓ | Months since the last late payment |
| `mths_since_recent_bc_dlq`, `mths_since_recent_revol_delinq` | under 0.001 | ↓ | Months since the last late credit-card / revolving payment |
| `mths_since_last_major_derog` | 0.002 | ↓ | Months since a 90+ days late rating |
| `num_tl_30dpd`, `num_tl_120dpd_2m` | under 0.001 | ↑ | Accounts currently 30 / 120 days late |
| `num_tl_90g_dpd_24m`, `num_accts_ever_120_pd` | 0.001 | ↑ | Accounts 90+ days late in 2 years / ever 120+ days late |
| `pct_tl_nvr_dlq` | 0.001 | ↓ | Share of accounts never late |
| `acc_now_delinq`, `delinq_amnt` | under 0.006 | ↑ | Accounts currently late / amount past due |
| `has_public_record`, `mths_since_last_record` | under 0.002 | ↑ / ↓ | Engineered public-record flag / months since the last one |
| `pub_rec_bankruptcies`, `tax_liens` | 0.001 / 0.006 | ↑ | Bankruptcies / tax liens on file |
| `collections_12_mths_ex_med`, `chargeoff_within_12_mths`, `tot_coll_amt` | under 0.002 | ↑ | Collections in 12 months excluding medical / charge-offs in 12 months / total ever owed to collectors |

### Other kept features

| Feature | IV | Notes |
| --- | --- | --- |
| `issue_month` | 0.001 | Calendar month of issue, for seasonality. Month repeats every year, unlike year. |
| `revol_util_missing` | 0.000 | Engineered flag for a missing utilisation value. |
| `application_type`, `is_joint_app`, `fico_is_missing` | 0.000 | **Constant in the training years**: every 2007–2013 loan is individual with a FICO score. They are origination-safe but the model cannot learn from them yet. |

### Dropped columns and why

| Reason | Count | Columns |
| --- | --- | --- |
| Post-origination performance (leakage) | 17 | `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `collection_recovery_fee`, `out_prncp`, `out_prncp_inv`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`, `debt_settlement_flag_date`, `orig_projected_additional_accrued_interest`. Recorded while or after the loan ran; they reveal the outcome. |
| Hardship programme (leakage) | 10 | `hardship_flag`, `hardship_reason`, `hardship_status`, `hardship_amount`, `hardship_dpd`, `hardship_start_date`, `hardship_end_date`, `hardship_last_payment_amount`, `hardship_loan_status`, `hardship_payoff_balance_amount`. Exist only after a borrower reports trouble. |
| Debt settlement (leakage) | 6 | `debt_settlement_flag`, `settlement_amount`, `settlement_date`, `settlement_percentage`, `settlement_status`, `settlement_term`. Exist only after default is near. |
| Payment plan (leakage, S1-10) | 2 | `pymnt_plan`, `payment_plan_start_date`. Loans with a plan default at 48.6% vs 13.8%. |
| Set after approval | 3 | `funded_amnt`, `funded_amnt_inv`, `installment`. Decided by the lender after the PD decision; the instalment also depends on the rate. |
| LC's own grade and price | 3 | `grade`, `sub_grade`, `int_rate`. LC's model output, so using them would copy LC's model; later stages set price, so price cannot be an input. |
| Identifiers | 3 | `id`, `member_id`, `url`. Unique per loan, no pattern to learn. |
| Free text / high cardinality | 3 | `emp_title` (\~513,000 values), `title` (\~63,000), `desc` (\~124,000). Too sparse and messy to encode. |
| Fair-lending proxy (S1-13) | 1 | `zip_code`. Can stand in for race; \~900 sparse values. |
| Geography (S1-19) | 1 | `addr_state` (IV 0.013). A redlining proxy; removing it cost AUC 0.0005 and 0.3% of 2015 realised NPV and narrowed state approval gaps (lowest ratio 0.84 → 0.94). Kept in the scored data for fair-lending monitoring. |
| LC investor decision (S1-14) | 1 | `initial_list_status`. How LC sold the loan to investors, not a borrower trait, and its mix drifts over time. |
| Calendar year (S1-02) | 1 | `issue_year`. The model cannot learn an effect for a year it has never seen. |
| Constant after scope (S1-01) | 1 | `term`. Always 36. |
| Constant or near-constant | 5 | `policy_code`, `disbursement_method`, `hardship_type`, `deferral_term`, `hardship_length`. No variation, no signal. |
| Replaced by engineered features | 10 | `annual_inc`, `annual_inc_joint`, `dti`, `dti_joint`, `effective_dti`, `earliest_cr_line`, `inq_last_6mths`, `pub_rec`, `delinq_2yrs`, `mort_acc`. Their information lives in the engineered versions. |
| Secondary applicant | 11 | `sec_app_*` co-borrower fields (FICO, inquiries, accounts, utilisation, etc.). Exist only for joint loans from late 2015, none in training. One more, `sec_app_collections_12_mths_ex_med`, is caught by the `collection` token. |
| Raw joint fields | 2 | `revol_bal_joint`, `verification_status_joint`. Folded into `is_joint_app` and the effective income and DTI. |
| Raw dates | 2 | `issue_d`, `issue_date_parsed`. Used for splitting and derived features, not as inputs. |
| Target source | 1 | `loan_status`. The label itself. |
| Introduced after training years (S1-15) | 14 | `all_util`, `il_util`, `inq_fi`, `inq_last_12m`, `max_bal_bc`, `mths_since_rcnt_il`, `open_acc_6m`, `open_act_il`, `open_il_12m`, `open_il_24m`, `open_rv_12m`, `open_rv_24m`, `total_bal_il`, `total_cu_tl`. More than 95% empty in 2007–2013, so nothing to learn from. |

## Decision log

Eighteen changes (S1-01 to S1-18) were made and recorded in `docs/stage1-changes-PRD.md`. Together they lifted test AUC from 0.6745 to 0.6845 (0.6838 after S1-19 removed `addr_state`) and cut monthly score PSI from 0.12–0.18 to 0.01–0.03. The before figures are not directly comparable: they included 60-month loans and the leaking `payment_plan_start_date`.

| ID | Decision | Why | Evidence |
| --- | --- | --- | --- |
| S1-01 | 36-month loans only; `term` dropped | 60-month 2015 loans cannot mature before the data ends, so their PDs could not be checked | 618,584 loans in scope |
| S1-02 | Drop `issue_year`, keep `issue_month` | A year the model has never seen has no learned effect, and year values drift by construction | Monthly PSI fell from 0.12–0.18 to 0.01–0.03 |
| S1-03 | Monotonic constraints on loan amount, DTI, FICO | Economic sense; the Stage 4 loan-size search needs PD to rise with amount | AUC cost 0.0006; 0 vs 1,427 violations (0.0004 and 1,162 in the first build) |
| S1-04 | Save model, specs, metrics and scored loans | Later stages load results without re-running Stage 1 | `artifacts/` |
| S1-05 | Logic moved into the `clare/` package | Reuse across stages; the notebook only orchestrates | — |
| S1-06 | No `scale_pos_weight`; calibrators compared on 2014 H1 → H2 | Reweighting distorts probabilities; comparison needs unseen data | Calibration table |
| S1-07 | GPU detection with CPU fallback | Runs on any machine | `get_xgb_device()` |
| S1-08 | READMEs rewritten to match the code | Documentation accuracy | — |
| S1-09 | CSV loaded once | Memory and speed | — |
| S1-10 | Drop `pymnt_plan`, `payment_plan_start_date` | Post-origination leakage | 48.6% vs 13.8% default |
| S1-11 | Keep overrides for `is_joint_app`, `collections_12_mths_ex_med` | Name tokens dropped them by mistake | — |
| S1-12 | XGBoost handles missing values natively (no 999 fill) | Before \~2012 a missing bureau field means not collected | Missingness-by-year table |
| S1-13 | Drop `zip_code` as a feature | Fair-lending proxy risk, \~900 sparse values; kept as a non-feature column for Stage 2 | — |
| S1-14 | Drop `initial_list_status` | LC investor decision, not a borrower trait | 100% "f" through 2011, 59% "w" by 2015 |
| S1-15 | Training-only IV screening; drop 14 fields >95% missing in training | Evidence without leakage; fields that did not exist cannot be learned | No IV > 0.5; FICO top at 0.14 |
| S1-16 | Sigmoid preferred; PD floor 0.05% | Isotonic gave 627 test loans PD = 0 and 35 a PD ≥ 0.99, with flat steps the loan-size search would chase | PD range 0.40%–83.6%, none at the floor |
| S1-17 | Refit the chosen calibrator on all of 2014 | Use the most recent pre-test data against vintage drift | Expected-loss gap −8.5% → −7.1% |
| S1-18 | Decile ECE as the selection metric | Equal-width bins hide miscalibration where most PDs sit | Test decile ECE 0.0111; every decile within 2.1 points |

## Known limitations

- **Mean PD is 1.1 points low on 2015** (13.8% vs 14.9%) because 2015 loans performed worse than any earlier vintage. Stage 3 will stress-test PD × 1.0 / 1.1 / 1.2.
- **AUC of 0.684 is modest.** It is typical for application-only data without full bureau files, and it matches LC's own interest rate as a ranking (0.678). The model does not use LC's grade, which embeds LC's own extra information; by grade, calibration is compressed (grade E 24.8% predicted vs 32.8% actual).
- **Three kept features are constant in training:** `application_type`, `is_joint_app`, `fico_is_missing`. Joint applications only began in late 2015, so the model treats every applicant as individual.
- **Approved loans only.** The model never sees applicants LC rejected, so its PDs for applicant types LC usually turned down are uncertain. Stage 2 (reject inference) addresses this.
- **A small censoring bias remains** in the newest vintages, because loans still running at data end are excluded.
- **Some fills are not native-missing.** FICO (550), `revol_util` (90%) and credit history (0 months) are filled before modelling on purpose, with flags, to treat missing as risky.

## Questions to expect

**Why not use a random train/test split?** Credit models are used on future applicants. A random split mixes 2015 conditions into training and overstates performance.

**Why not use LC's grade or interest rate? They are very predictive.** They are LC's own model output. Using them would copy LC's model instead of building one, and later stages set the price, so price cannot also be an input.

**Why is the IV of the final score (0.456) fine when 0.5 is "suspicious"?** The 0.5 warning applies to a single raw feature, where it suggests leakage. A model score combines 67 features, so a strong IV is expected.

**Why does loan amount rank third in SHAP but have almost no IV?** IV looks at one feature alone. Loan amount matters relative to income: the model learns the interaction that IV cannot see.

**Why do bigger loans look safer in the raw data but the model forces PD up with amount?** LC gave big loans to high earners, so raw data mixes amount with income. Holding the borrower fixed, more debt cannot reduce risk; the constraint encodes that, at a cost of 0.0006 AUC.

**Why sigmoid over isotonic?** Isotonic was no better on 2014 H2 (decile ECE 0.0068 vs 0.0067), and it would have needed to beat sigmoid by the 0.005 materiality margin. Sigmoid is smooth, has 2 parameters and never outputs 0 or 1; in the first build isotonic gave 627 loans a PD of exactly 0.

**Why is the logistic regression so badly calibrated?** It was trained with `class_weight="balanced"`, which treats defaults as half the data. It is a ranking benchmark only.

**Why does calibration not change AUC?** Both calibrators preserve the order of scores. AUC depends only on order, so only the probability levels change.

**Why is SHAP run on the uncalibrated model?** Calibration is an order-preserving transform, so the ranking of drivers is the same; the raw tree model is what SHAP's fast tree method works on.

**Why is one feature's CSI red if nothing changed?** `acc_open_past_24mths` is missing for every pre-2012 training loan (20% of training) and present for every 2015 loan. The index counts that change in missingness, as it should; with missing values left out the CSI is 0.056. It reflects data collection, not applicants, so Stage 6 monitors against 2014.

**If PSI is stable, why did default rates rise?** PSI measures input and score distributions, not outcomes. The same kinds of applicants defaulted more in 2015, likely because of the economy and LC's growth. That is why outcomes are monitored as well.

**Why drop `zip_code` and `addr_state`?** ZIP code can stand in for race at neighbourhood level and has \~900 sparse values. State was kept at first as the coarser option, but Stage 5 showed it still widened state approval gaps (lowest ratio 0.84) for almost no accuracy (AUC 0.0005), so it was removed too [S1-19]. Other features still carry some regional information, which the fair-lending monitoring watches.

**Why keep features with IV under 0.02?** Selection is governance-first: every origination-safe feature stays, and XGBoost weighs them. Weak features alone can help in combination, and constrained, regularised trees limit overfitting.

**What does a PD of 0.20 mean in money?** On an $8,000 exposure with 70% loss given default, expected loss is 0.20 × 0.70 × $8,000 = $1,120. Later stages set price so interest covers that loss plus costs.

**How would someone use the model?** `from clare.artifacts import load_pd_model`, then `load_pd_model().predict_pd(df)` on a DataFrame holding the 67 features. For raw application fields, run them through `clare.schema.prepare_applications` first: it validates them and builds the engineered features with the same code used in training. In production the model is used through the Stage 4 engine, `DecisionEngine.load().decide(...)`.

## Changes from the fixes PRD

A code review of all five stages ([docs/fixes-PRD.md](../docs/fixes-PRD.md), Dec 7, 2026) changed nothing in the Stage 1 model or its results. It added:

| Fix | What it means for Stage 1 |
| --- | --- |
| Censoring measured [F-10] | Only 147 of 283,173 2015 loans (0.05%) were still open when the data was taken; counting all of them as defaults would move the 2015 default rate by at most 0.02 points. The 2,749 "Does not meet the credit policy" loans (2007–10, 27.7% default rate) stay excluded. Both are in the README |
| Tuning note [F-14] | The XGBoost settings (300 trees, depth 5, learning rate 0.05) were fixed, not searched. A time-aware tuning run is a known, out-of-scope improvement |
| Model version [F-04] | Every later stage records a hash of `pd_model.joblib` and `feature_list.json`. Re-training Stage 1 means re-running Stages 2–6; the engine refuses to load a mix |
| Raw input [F-02] | `clare/schema.py` turns raw application fields into the engineered features with `engineer_features`, so training and serving share one code path. On 300 raw July-2015 applications it reproduces the scored PDs exactly |
| Tests [F-05] | `tests/` checks, among others, that PD never falls as the amount rises and never rises with FICO (the monotone constraints) |
