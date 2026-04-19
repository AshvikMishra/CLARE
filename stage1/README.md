# Stage 1 - Probability of Default (PD)

This folder contains the Stage 1 credit risk model that estimates the probability a borrower defaults.

Core objective:

$$
\hat{p}(x) = P(\text{Default}=1 \mid x,\ t=0)
$$

The model is designed for origination-time decisioning and produces calibrated probabilities that can be passed into Stage 2.

## Recent Governance & Audit Updates

To pass regulatory and risk-business review, ensuring survival against real-world scrutiny, this model pipeline has successfully resolved several critical audit flags:
- **Removed Feature Leakage**: Stripped target-leaking fields (`grade`, `int_rate`, post-origination fields) and safely parameterized models with robust deep credit proxies (`months_of_credit_history`, `multiple_recent_inquiries`).
- **Dynamic Percentile Risk Banding**: Transitioned from naive hardcoded thresholds to dynamic percentile-based thresholds (20th, 60th, 90th) that continuously adapt to population shifts and offset survival bias.
- **Industry Standard Discrimination Metrics**: Included KS Statistic operations and Decile Rank-Ordering reports to evaluate cumulative maximum separation ("Capture Rate / Lift") across risk tiers.
- **Benchmark Evaluation Controls**: Properly compared raw and calibrated XGBoost against an explicit, stable Logistic Regression baseline.

## SR 11-7 Compliance & Model Risk Management (MRM)
This pipeline aligns with the Federal Reserve's SR 11-7 guidance on Model Risk Management by explicitly capturing and mitigating key model risks:
1. **Conceptual Soundness via Explainability**: Implements **SHAP (Shapley Additive exPlanations)** to structurally map and validate global feature importance (e.g., proving `total_effective_income` and `term` intuitively drive risk), ensuring the "black box" operates on sound credit principles.
2. **Rank-Ordering & Calibration Validation**: Differentiates between raw discrimination (ROC AUC, **WOE/IV**) and probability accuracy. SR 11-7 requires models to correctly reflect absolute outcomes; we use Platt Scaling (Sigmoid) and Isotonic Regression to strictly calibrate Probabilities of Default, measured by heavily penalized Expected Calibration Error (ECE) and Brier scores.
3. **Out-of-Time Testing & Stability**: Models are completely decoupled from random shuffling. Performance is validated using strict future-vintage out-of-time testing.
4. **Ongoing Monitoring Metrics (Drift)**: We proactively capture population and prediction stability using **Population Stability Index (PSI)** on output scores and **Characteristic Stability Index (CSI)** on top SHAP drivers across rolling monthly windows, providing explicit thresholds for when model deterioration triggers recalibration (PSI > 0.25).

## What Stage 1 Produces

- A leakage-safe binary PD model.
- Out-of-time validation metrics.
- Calibrated probabilities (sigmoid and isotonic).
- A feature availability audit for governance.
- Mock applicant scoring examples for business interpretation.
- Global and Monthly WOE, SHAP, and PSI/CSI drift diagnostics.

### Note on Term-Length Risk Modeling
In the generated models (e.g. `Raw XGBoost`, `Sigmoid Calibrated`), loan `term` emerges as a top predictive feature (the global SHAP analysis ranks `cat__term_ 36 months` as the #2 most impactful feature). Historically, 60-month loans exhibit significantly higher default rates than 36-month loans due to increased time exposure to life events and adverse borrower selection. 

**Model Output Behavior**:
Because the model correctly learns to predict "Life-of-Loan Default" based on historical performance, 60-month candidates receive inherently higher Probabilities of Default (PD). As seen in the mock candidate scoring, 60-month applicants (e.g., `CAND_002`, `CAND_004`) frequently fall into "High" or "Very High" risk bands with PDs > 20%, whereas similar 36-month candidates fall into lower bounds.

**Limitations & Options for Future Iterations**:
While this behavior is historically correct for total default risk, it inherently penalizes borrowers simply for requesting longer terms. Depending on the underwriting goals, future variations could address this by:
1. **Dropping the `term` feature**: Evaluates borrowers strictly on creditworthiness (FICO, DTI, etc.) at the expense of total predictive power.
2. **Term-Specific Models**: Breaking the training pipeline into two separate models (one for 36-month, one for 60-month), allowing candidates to be evaluated only against peers with the same loan duration.
3. **Fixed Time-Horizon Targets**: Changing the target from "Life of Loan" to "Default within First 18 Months," giving both term lengths an identical time window to fail.

## Main Notebook

- `test-stage-1.ipynb`: end-to-end implementation of Stage 1.

## Step-by-Step Pipeline

1. **Load Raw Loan Data**
	- Read `../data/accepted_loans.csv`.
	- Standardize target source column (`loan_status`) for clean filtering.

2. **Define Strict Target Labels**
	- Keep only:
	  - `Fully Paid` -> 0
	  - `Charged Off` -> 1
	- Drop all ambiguous statuses to avoid label leakage.

3. **Apply Maturity Window**
	- Parse issue date to create `issue_date_parsed`.
	- Remove recent loans that have not had enough time to realize default outcomes.
	- This reduces right-censoring bias.

4. **Create Origination-Time Date Features**
	- Derive `issue_year` and `issue_month`.
	- These are allowed as origination-time predictors.

5. **Run Feature Availability Audit**
	- Build a governance table with:
	  - `Feature`
	  - `Available at Origination?`
	  - `Kept?`
	  - `Reason`
	- Explicitly drop post-origination and leakage-prone fields.

6. **Enforce Leakage Context and Red Flag Removals**
	- **Target Leakage / Post-Origination**: Drop all fields indicating payment, missing payments, hardship plans, or debt settlement (e.g., `hardship_*`, `settlement_*`, `next_pymnt_d`, `total_pymnt`, `recoveries`). These are strictly post-origination events.
	- **Constant Columns (Zero Variance)**: Drop variables like `policy_code` or `hardship_length` that offer no variance and cannot differentiate bad loans from good loans.
	- **100% Missing Columns**: Drop metadata like `member_id` that provide zero information.
	- **High Cardinality / Free Text**: Drop fields like `emp_title`, `title`, and `desc` which create massive sparse matrices or require advanced NLP beyondtabular analysis.

7. **Joint-Applicant Feature Engineering**
	- Joint application fields (e.g., `sec_app_*`, `*_joint`) are mostly missing (~95%) because most loans are individual.
	- Instead of dropping them, create an `is_joint_app` flag.
	- Coalesce individual and joint values into single robust predictors: `total_effective_income` and `effective_dti`.
	- Drop the raw joint fields afterward.

8. **Time-Aware Split (Out-of-Time)**
	- Sort by `issue_date_parsed`.
	- Use first 80% as train, last 20% as test.
	- Confirm both classes exist in both partitions.
	- No random split when valid time is available.

8. **Training-Only Sampling Cap**
	- If training rows exceed threshold, sample only the training set.
	- Use stratified sampling to preserve class balance.
	- Test set remains untouched.

9. **Build Model-Specific Preprocessing**
	- Logistic Regression pipeline:
	  - Numeric: median imputation + standard scaling
	  - Categorical: most-frequent imputation + one-hot encoding
	- XGBoost pipeline:
	  - Numeric: median imputation only (no scaling)
	  - Categorical: most-frequent imputation + one-hot encoding

10. **Handle Class Imbalance for XGBoost**
	 - Compute:
		$$
			ext{scale\_pos\_weight} = \frac{\#\text{negatives}}{\#\text{positives}}
		$$
	 - Pass this value into `XGBClassifier`.

11. **Train and Cross-Validate**
	 - Fit baseline Logistic Regression and raw XGBoost on train only.
	 - Run 5-fold `StratifiedKFold` CV on train data for robust AUC stability check.
	 - Report CV AUC mean and standard deviation.

12. **Calibrate Probabilities**
	 - Fit two calibrators on training data only:
		- Sigmoid
		- Isotonic
	 - Use `CalibratedClassifierCV(cv=5, ensemble=False)`.

13. **Evaluate on Out-of-Time Test Set**
	 - Report:
		- ROC AUC
		- KS Statistic (Kolmogorov-Smirnov maximum separation)
		- Brier score
		- ECE (Expected Calibration Error, custom implementation)
	 - Run Decile Rank-Ordering (Lift) Analysis on Best Predicted Probabilities.
	 - Compare Benchmark Logistic Regression against Raw, Sigmoid, and Isotonic methods.

14. **Visual Diagnostics**
	 - Calibration curve with low bin count (finance-friendly stability).
	 - Probability distribution histogram.
	 - ROC comparison chart for discrimination sanity check.

15. **Interpretation and Model Selection**
	 - Check overconfidence/underconfidence behavior.
	 - Check Brier and ECE improvements after calibration.
	 - Flag potential isotonic overfit behavior.
	 - Select best calibration method using ECE/Brier/AUC tie-break logic.

16. **Mock Candidate Scoring**
	 - Score five synthetic borrower profiles.
	 - Output raw PD, calibrated PD, and risk band.
	 - Demonstrates how model outputs map into real underwriting narratives.

## Key Outputs

- Model quality summary in notebook output (AUC, Brier, ECE).
- Feature availability audit table in notebook output.
- Calibration and distribution plots inline.
- Mock-candidate prediction table inline.

## Paths Used

- Data: `../data/accepted_loans.csv`
- Notebook: `./test-stage-1.ipynb`

## Operating Notes

- Stage 1 is the reference PD component for downstream allocation logic.
- Any future changes should preserve origination-time feature integrity and out-of-time validation discipline.

