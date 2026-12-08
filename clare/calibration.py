"""Post-hoc probability calibration on a held-out time window (S1-06)."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
METHODS = ("raw", "sigmoid", "isotonic")

# Minimum PD [S1-16]: the Basel III floor for retail exposures (0.05%).
# A PD of 0 would mean zero expected loss, so any loan size would look riskless.
PD_FLOOR = 0.0005


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class CalibratedPD:
    """A fitted model pipeline plus a calibrator fitted on a separate window.

    The pipeline is already trained on the training years; only the calibrator
    is fitted here, so calibration never sees training rows.

    method:
      "raw"      - no calibration
      "sigmoid"  - Platt scaling: logistic regression on the logit of the raw score
      "isotonic" - monotone step function from raw score to PD
    """

    def __init__(self, pipeline, features, method="sigmoid", pd_floor=PD_FLOOR):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.pipeline = pipeline
        self.features = list(features)
        self.method = method
        self.pd_floor = pd_floor
        self.calibrator_ = None

    def raw_score(self, X):
        return self.pipeline.predict_proba(X[self.features])[:, 1]

    def fit(self, X_cal, y_cal):
        p = self.raw_score(X_cal)
        y = np.asarray(y_cal)
        if self.method == "sigmoid":
            self.calibrator_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.calibrator_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def predict_pd(self, X):
        """Calibrated probability of default for each row of X (extra columns are ignored).

        Clipped to [pd_floor, 1 - pd_floor] so no loan is ever certain to repay or default.
        """
        return self.calibrate(self.raw_score(X))

    def calibrate(self, p):
        """Map raw model scores to calibrated, floored PDs (used by the Stage 4 engine's fast path)."""
        p = np.asarray(p, dtype=float)
        if self.method == "sigmoid":
            p = self.calibrator_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            p = self.calibrator_.predict(p)
        return np.clip(p, self.pd_floor, 1 - self.pd_floor)

    def predict_proba(self, X):
        pd_ = self.predict_pd(X)
        return np.column_stack([1 - pd_, pd_])


class RecalibratedPD:
    """A champion PD model with its calibration adjusted on recent outcomes [S6-13].

    PD' = sigmoid(a + b * logit(PD_base)). The booster and features are the base model's (shared, not
    copied), so the engine's fast path and reason codes are unchanged; only the PD level and slope move.
    Ranking is unchanged when b > 0, so AUC is identical. Recalibrations can be stacked (base may itself
    be a RecalibratedPD).
    """

    def __init__(self, base, a: float, b: float, label: str = ""):
        self.base = base
        self.a, self.b = float(a), float(b)
        self.label = label
        self.pipeline = base.pipeline
        self.features = base.features
        self.pd_floor = base.pd_floor
        self.method = "recalibrated"

    def raw_score(self, X):
        return self.base.raw_score(X)

    def calibrate(self, p):
        q = 1.0 / (1.0 + np.exp(-(self.a + self.b * _logit(self.base.calibrate(p)))))
        return np.clip(q, self.pd_floor, 1 - self.pd_floor)

    def predict_pd(self, X):
        return self.calibrate(self.raw_score(X))

    def predict_proba(self, X):
        pd_ = self.predict_pd(X)
        return np.column_stack([1 - pd_, pd_])

    def describe(self) -> dict:
        chain = self.base.describe() if isinstance(self.base, RecalibratedPD) else {"base": "Stage 1 sigmoid"}
        return {"label": self.label, "a": self.a, "b": self.b, "on_top_of": chain}
