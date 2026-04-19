# Stage 1 - Probability of Default (PD)

## Project Overview
Stage 1 implements the core credit risk model for estimating borrower default probability at loan origination and passing calibrated probabilities into downstream decisioning.

Primary objective:

$$
\hat{p}(x) = P(\text{Default}=1 \mid x,\ t=0)
$$

This is a production-oriented pipeline, not a toy workflow. It is designed around governance, leakage control, temporal validation, calibration quality, and operational monitoring standards expected in regulated lending environments.

## Problem Framing
The model supports origination-time underwriting by answering a business-critical question: given only information available when the loan is booked, what is the borrower-level Probability of Default (PD)?

Two distinct performance dimensions are treated explicitly:
- **Discrimination**: the model's ability to rank bad loans above good loans (ROC AUC, KS, decile lift).
- **Calibration**: the model's ability to produce probabilities that match observed default frequencies (ECE, Brier, calibration curves).

This separation is central for banking use cases where PD is consumed directly for policy thresholds, pricing, portfolio segmentation, and downstream loss modeling.

## Dataset and Assumptions

### Data Source
- Input dataset: ../data/accepted_loans.csv
- Notebook implementation: ./test-stage-1.ipynb

### Target Definition
- Keep only unambiguous terminal statuses:
  - Fully Paid -> 0
  - Charged Off -> 1
- Remove ambiguous/intermediate statuses to avoid contamination and target ambiguity.

### Time and Maturity Assumptions
- Parse issue date into issue_date_parsed.
- Remove recent vintages without sufficient time to realize defaults, reducing right-censoring bias.
- Derive issue_year and issue_month as permissible origination-time predictors.

### Feature Availability and Governance Constraints
Each candidate variable is audited with four governance fields:
- Feature
- Available at Origination?
- Kept?
- Reason

This enforces explicit traceability for all include/exclude decisions.

## Methodology

### Leakage Prevention and Red-Flag Removals
To resolve regulatory and risk review flags, the pipeline removes high-risk feature groups before modeling:
- **Target leakage and post-origination fields**: payment progression, delinquency progression, hardship, and settlement fields (for example hardship_*, settlement_*, next_pymnt_d, total_pymnt, recoveries).
- **Known proxy leakage**: removed direct risk labels and pricing outcomes such as grade and int_rate.
- **Zero-variance columns**: fields such as policy_code and hardship_length.
- **100% missing columns**: fields such as member_id.
- **High-cardinality free text**: fields such as emp_title, title, and desc.

In place of leakage-prone shortcuts, the model relies on deeper, origination-safe credit proxies such as months_of_credit_history and multiple_recent_inquiries.

### Joint Applicant Feature Engineering
Joint-loan fields are largely sparse (approximately 95% missing) because most observations are individual applicants. Instead of dropping this signal entirely:
- Create is_joint_app.
- Coalesce individual and joint fields into robust aggregates:
  - total_effective_income
  - effective_dti
- Drop raw joint fields after consolidation.

### Modeling Setup
- Time-aware split: sort by issue_date_parsed and use first 80% for training, last 20% for out-of-time testing.
- Confirm both classes appear in each split.
- If dataset size exceeds threshold, apply sampling only on training data using stratified class preservation; never sample the test partition.

Two model families are trained:
- **Benchmark Logistic Regression**:
  - Numeric: median imputation + standard scaling
  - Categorical: most-frequent imputation + one-hot encoding
- **XGBoost**:
  - Numeric: median imputation only
  - Categorical: most-frequent imputation + one-hot encoding
  - Class imbalance handling via:

$$
	ext{scale\_pos\_weight} = \frac{\#\text{negatives}}{\#\text{positives}}
$$

### Probability Calibration
Raw model scores are calibrated using training-only procedures:
- Platt scaling (sigmoid)
- Isotonic regression

Implementation uses CalibratedClassifierCV(cv=5, ensemble=False).

### Risk Banding
Risk segmentation uses dynamic percentile-based thresholds at the 20th, 60th, and 90th percentiles. This replaces static cutoffs and better adapts to population drift and vintage effects.

## Validation Strategy
Validation is intentionally designed to satisfy model risk management expectations and avoid optimistic bias:
- **No random shuffle for primary validation**: strict future-vintage out-of-time evaluation.
- **Cross-validation on train only**: 5-fold StratifiedKFold to assess training stability (AUC mean and standard deviation).
- **Benchmark controls**: compare benchmark Logistic Regression against raw XGBoost, sigmoid-calibrated XGBoost, and isotonic-calibrated XGBoost.
- **Leakage discipline**: all preprocessing, fitting, and calibration are constrained to training folds/partitions.

## Model Performance and Interpretation
Out-of-time evaluation includes:
- ROC AUC
- KS statistic (maximum cumulative separation)
- Brier score
- Expected Calibration Error (custom implementation)
- Decile rank-ordering and lift/capture behavior

Visual diagnostics include:
- Calibration curve with conservative binning for finance-grade stability
- Predicted probability distribution histogram
- ROC comparison across benchmark and calibrated variants

Model selection is based on discrimination-calibration trade-offs:
- Confirm rank-order strength (AUC/KS/lift)
- Compare calibration quality (ECE/Brier)
- Check overconfidence/underconfidence
- Flag potential isotonic overfitting
- Apply ECE/Brier/AUC tie-break logic for final method choice

## Risk Segmentation and Business Interpretation
Stage 1 includes mock candidate scoring to translate model output into underwriting narrative:
- Score five synthetic borrower profiles
- Report raw PD, calibrated PD, and risk band
- Demonstrate policy-facing interpretation by applicant archetype

### Term-Length Effect in PD Modeling
Term is a dominant signal in fitted models (for example, global SHAP ranks cat__term_ 36 months among top features). This is economically intuitive: 60-month loans carry greater exposure horizon and adverse selection risk than 36-month loans.

Observed behavior is consistent with life-of-loan target definition:
- 60-month candidates (for example CAND_002 and CAND_004) more frequently map to High/Very High risk bands with PD above 20%.
- Comparable 36-month candidates map to lower PD ranges.

This is historically accurate for total default risk, but introduces a policy trade-off: applicants may be penalized for requested tenor in addition to intrinsic credit quality.

## SR 11-7 Alignment and Model Risk Monitoring
The pipeline is designed to align with Federal Reserve SR 11-7 model risk principles:
1. **Conceptual soundness and explainability**: SHAP is used to validate whether top drivers (such as total_effective_income and term) are economically defensible.
2. **Discrimination vs calibration governance**: rank-order quality (ROC AUC, WOE/IV, decile lift, KS) is explicitly separated from absolute PD calibration quality (ECE, Brier).
3. **Out-of-time validation discipline**: performance is assessed on future vintages to reflect deployment reality.
4. **Ongoing monitoring**: Population Stability Index (PSI) on scores and Characteristic Stability Index (CSI) on top SHAP drivers are tracked on rolling monthly windows, with recalibration triggers (for example PSI > 0.25).

## Limitations and Risks
- **Term-driven risk inflation**: life-of-loan target naturally increases PD for longer-tenor loans.
- **Isotonic overfitting risk**: non-parametric calibration may overfit in sparse probability regions.
- **Data representativeness risk**: temporal and macro regime shifts can degrade stability even under strict OOT testing.
- **Feature scope constraints**: excluding high-cardinality text fields avoids sparse-noise and leakage risk but may leave unmodeled soft information.

## Future Improvements
Potential next iterations, depending on policy goals:
1. Remove term from predictors to emphasize pure borrower creditworthiness (with expected discrimination trade-off).
2. Train term-specific models (36-month and 60-month) so applicants are benchmarked against same-tenor peers.
3. Redefine target to fixed-horizon default (for example default within first 18 months) to standardize exposure window across terms.

## Key Outputs
- Leakage-safe binary PD model
- Out-of-time validation metrics
- Calibrated probabilities (sigmoid and isotonic)
- Feature availability governance audit table
- Inline model diagnostics and calibration visuals
- Mock applicant scoring table
- Global and monthly WOE, SHAP, PSI, and CSI diagnostics

## How to Run
1. Open test-stage-1.ipynb.
2. Ensure the data path ../data/accepted_loans.csv is available.
3. Run notebook cells sequentially from data loading through scoring and diagnostics.

## Operating Notes
- Stage 1 is the reference PD component for downstream allocation logic in later stages.
- Future modifications should preserve origination-time feature integrity, temporal validation discipline, and calibration governance.

