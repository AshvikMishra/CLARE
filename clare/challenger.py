"""Champion/challenger recalibration with immature outcomes [S6-13].

A lender can't wait 3 years for loans to mature before correcting its PD level. Instead it fits the
calibration to loans that are partly seasoned, comparing charge-offs so far with what the model expects
by that age: P(charged off by month-on-book t) = PD' x F(t), with F from Stage 3's default timing
(`performance.cumulative_charge_off_share`). Only two numbers are fitted (intercept and slope on the
logit of the current champion's PD), by maximum likelihood.

Promotion test (all must hold), on loans issued after the challenger's fit window, as known at the review:
  1. the challenger's actual/expected is closer to 1 than the champion's, and its 95% interval includes 1;
  2. AUC no worse than the champion's by more than 0.005 (identical in practice: recalibration keeps ranking);
  3. no proxy group's approval ratio falls below 0.8 under the challenger's shadow decisions unless it was
     already below 0.8 under the champion's;
  4. the reason side check passes (100%) on the challenger's declines.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from .calibration import RecalibratedPD, _logit
from .performance import actual_vs_expected, expected_charged_off

AUC_TOLERANCE = 0.005


def fit_recalibration(pd_champion, charged_off, mob, cum_share: dict) -> tuple[float, float]:
    """(a, b) maximising the likelihood of charge-offs-to-date under PD' = sigmoid(a + b logit(PD)) x F(mob)."""
    p0 = np.asarray(pd_champion, dtype=float)
    y = np.asarray(charged_off, dtype=float)
    F = expected_charged_off(np.ones_like(p0), mob, cum_share, band_pd=p0)   # F(mob) by the champion's band
    x = _logit(p0)
    keep = F > 0
    x, y, F = x[keep], y[keep], F[keep]

    def nll(theta):
        q = 1.0 / (1.0 + np.exp(-(theta[0] + theta[1] * x))) * F
        q = np.clip(q, 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    res = minimize(nll, x0=[0.0, 1.0], method="L-BFGS-B", bounds=[(-3, 3), (0.2, 3.0)])
    return float(res.x[0]), float(res.x[1])


def make_challenger(champion, pd_champion, charged_off, mob, cum_share: dict, label: str) -> RecalibratedPD:
    a, b = fit_recalibration(pd_champion, charged_off, mob, cum_share)
    return RecalibratedPD(champion, a, b, label=label)


def holdout_comparison(pd_champion, pd_challenger, charged_off, mob, cum_share: dict) -> dict:
    """Criteria 1-2 on a holdout: A/E (with interval) and AUC for both models, at equal age."""
    y = np.asarray(charged_off, dtype=bool)
    out = {}
    for name, p in (("champion", pd_champion), ("challenger", pd_challenger)):
        ae = actual_vs_expected(y, expected_charged_off(p, mob, cum_share, band_pd=pd_champion))
        ae["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
        out[name] = ae
    ch, cp = out["challenger"], out["champion"]
    out["closer_to_one"] = bool(abs(ch["ae"] - 1) < abs(cp["ae"] - 1))
    out["interval_includes_one"] = bool(ch["lo"] <= 1 <= ch["hi"])
    out["auc_ok"] = bool(ch["auc"] >= cp["auc"] - AUC_TOLERANCE)
    return out
