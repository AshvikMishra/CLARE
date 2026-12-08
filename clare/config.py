"""Project-wide paths, constants and runtime settings."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ACCEPTED_PATH = DATA_DIR / "accepted_loans.csv"
REJECTED_PATH = DATA_DIR / "extra_datasets" / "rejected_loans.csv"
# Saved model outputs. CLARE_ARTIFACTS_DIR points the service at the committed serving bundle (service/model) [S6-03].
ARTIFACTS_DIR = Path(os.environ.get("CLARE_ARTIFACTS_DIR", REPO_ROOT / "artifacts"))

RANDOM_STATE = 42

# XGBoost settings shared by every PD model (Stage 1 and Stage 2). Device is added at runtime.
XGB_PARAMS = dict(
    n_estimators=300, learning_rate=0.05, max_depth=5, min_child_weight=5,
    subsample=0.9, colsample_bytree=0.9, objective="binary:logistic", eval_metric="auc",
    tree_method="hist", random_state=RANDOM_STATE,
)

STAGE2_DIR = ARTIFACTS_DIR / "stage2"
STAGE3_DIR = ARTIFACTS_DIR / "stage3"
STAGE4_DIR = ARTIFACTS_DIR / "stage4"
STAGE6_DIR = ARTIFACTS_DIR / "stage6"

# Stage 3 lender economics (balance-sheet lender).
COST_OF_FUNDS = 0.03        # annual; cash flows are discounted at this rate
SERVICING_FEE = 0.01        # share of every borrower payment
RECOVERY_LAG_MONTHS = 6     # recoveries arrive this long after the last payment (charge-off ~120 days past due, then collection)

# Scope: 36-month loans only (S1-01). 60-month loans cannot mature inside the
# validation/test vintages, so their PDs could never be validated out-of-time.
TERM_MONTHS = 36

# Temporal split. Test (2015) is the locked vault, touched only for final reporting.
TRAIN_YEARS = tuple(range(2007, 2014))  # 2007-2013
VAL_YEAR = 2014
TEST_YEAR = 2015

# Validation is split in two for calibration (S1-06):
# months < CAL_SELECT_START_MONTH fit the calibrator, the rest select the method.
CAL_SELECT_START_MONTH = 7

# Calibration policy [S1-16]: sigmoid is preferred (2 parameters, smooth, never 0 or 1,
# so Stage 5's loan-size search sees no flat steps or jumps). Another method replaces it
# only if it beats sigmoid's decile ECE on 2014 H2 by more than this margin.
CALIBRATION_PREFERRED = "sigmoid"
CALIBRATION_MATERIALITY = 0.005

# Features with more missing values than this in the training years are dropped (S1-15).
MAX_TRAIN_MISSING = 0.95


def get_xgb_device() -> str:
    """Return "cuda" if XGBoost can train on a GPU here, else "cpu" (S1-07).

    Set the CLARE_DEVICE environment variable to force a device.
    """
    override = os.environ.get("CLARE_DEVICE")
    if override:
        return override
    try:
        import numpy as np
        import xgboost as xgb

        if not xgb.build_info().get("USE_CUDA"):
            return "cpu"
        X = np.random.rand(20, 2)
        y = np.arange(20) % 2
        xgb.XGBClassifier(n_estimators=1, device="cuda").fit(X, y)
        return "cuda"
    except Exception:
        return "cpu"
