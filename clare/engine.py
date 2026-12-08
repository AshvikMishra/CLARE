"""Stage 4 decision engine: hard rules -> PD -> price -> loan size -> decision -> reason codes.

`DecisionEngine.decide(applicant)` returns one complete credit decision; `decide_batch` runs the
same logic vectorised for backtests (the two give identical results).

PD routing (by what is known about the applicant):
  full application + Lending Club rate  -> Stage 3 price-aware PD   (route "full", rate given)
  full application, no rate             -> Stage 1 PD               (route "full", rate=None)
  rejected applicant, 4 shared features -> Stage 2 uplift PD        (route "shared")
The route is always given by the caller [F-01]: a missing field never silently switches an applicant
to the rejected-applicant model.

Pricing: a given rate is used as is. Otherwise the rate is risk-based: the lowest rate whose
expected return reaches the hurdle (the median expected return of the 2014 book Stage 3
approves), rounded up to 0.01%, capped at the highest rate Lending Club charged.

Sizing (optional, `EngineConfig.sizing`): amounts from the request down to $1k in $500 steps (never
above the request). PD is re-scored at each amount because loan_amnt is a model feature; the
amount with the highest E[NPV] is kept (ties go to the larger amount). Off in the headline: its
realised gain depends on how much of the loan-amount effect is causal, which the data can't show.

Risk limit: approval also needs PD <= a ceiling chosen so the portfolio default rate stays at or
below Lending Club's: pd_max (full application at Lending Club's rate), pd_max_risk_based (full
application priced by the engine, set on 2014 [F-03]) or reject_pd_max (rejected applicants).

Loading checks that the Stage 2-4 artifacts were built from the current Stage 1 model [F-04], and that
Stage 4 was built from the current Stage 2-3 outputs [F-19].

Input checks (all raise ApplicationError): the route's fields must be present [F-01]; decide() takes one
row [F-17]; a given rate must be an annual % in [min_rate, max_rate] and the installment must fit it
[F-16]. Hard rules give a missing FICO or DTI its own reason [F-18], and rejected applicants need
DTI < max_dti_shared (35), the range the uplift k was measured on [F-21]. Raw applications are
validated and engineered by `clare.schema.prepare_applications` before they reach the engine [F-02].
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .artifacts import check_provenance, load_json, load_model, load_pd_model
from .config import STAGE2_DIR, STAGE3_DIR, STAGE4_DIR
from .economics import loan_economics, monthly_installment, pd_band
from .reasons import (REASON_DOWNSIZED, REASON_NO_PRICE, REASON_RATE_TOO_LOW, REASON_RISK_LIMIT, REASON_STRESS,
                      reason_text, top_reasons)
from .schema import ApplicationError

ROUTES = ("full", "shared")


@dataclass
class EngineConfig:
    hurdle: float = 0.0445           # target expected return for risk-based pricing (set on 2014)
    rate_cap: float = 25.89          # % - highest 36-month rate Lending Club charged in 2013
    rate_floor: float = 5.0          # % - lowest rate offered
    step: float = 500.0              # sizing step, $
    min_amount: float = 1000.0
    max_amount: float = 35000.0
    min_fico: float = 660.0
    max_dti: float = 40.0            # Lending Club's 2014-15 limit (full applications)
    max_dti_shared: float = 35.0     # rejected applicants: the uplift k was measured on rejects with DTI < 35 [F-21]
    min_rate: float = 1.0            # % - a given rate outside [min_rate, max_rate] is an input error [F-16]
    max_rate: float = 40.0
    k_stress: float = 1.2            # reject uplift stress: approve rejects only if E[NPV] > 0 at k x this
    approve_hurdle: float = 0.0      # approve if E[NPV] > this
    pd_max: float = 1.0              # Stage 3 PD ceiling (full applications at Lending Club's rate)
    pd_max_risk_based: float = 1.0   # PD ceiling for full applications priced by the engine (set on 2014) [F-03]
    reject_pd_max: float = 1.0       # PD ceiling for rejected applicants: keeps the combined book within the risk limit
    sizing: bool = False             # offer smaller amounts (off in the headline: its gain can't be validated)
    pd_overlay: float = 1.0          # downturn overlay on the decision PD (Stage 5 option, off by default) [S5-F3]
    reason_reference: dict = field(default_factory=dict)  # feature -> 2014 median, for direction-aware reasons

    @classmethod
    def load(cls, out_dir=STAGE4_DIR):
        saved = load_json("engine.json", out_dir)
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in saved.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


class DecisionEngine:
    def __init__(self, pd_model, priced_pd, ri_model, policy: dict, config: EngineConfig | None = None):
        self.pd_model = pd_model          # Stage 1 CalibratedPD
        self.priced_pd = priced_pd        # Stage 3 PricedPD
        self.ri_model = ri_model          # Stage 2 UpliftPD
        self.config = config or EngineConfig(pd_max=float(policy["pd_max"]["priced"]))
        self.lgd = float(policy["lgd"])
        self.f_by_band = {int(b): np.asarray(f) for b, f in policy["default_timing_by_band"].items()}
        self.g_t = np.asarray(policy["payoff_timing"])
        self.econ_kwargs = dict(cof=policy["cost_of_funds"], servicing=policy["servicing_fee"],
                                recovery_lag=policy["recovery_lag_months"])
        self._models = {
            "full": self._model_parts(pd_model.pipeline, pd_model.features),
            "shared": self._model_parts(ri_model.kgb.pipeline, ri_model.features),
        }
        self._build_rate_table()

    @classmethod
    def load(cls, config: EngineConfig | None = None, device: str | None = None, check: bool = True):
        """Engine from saved Stage 1-3 artifacts (and Stage 4's engine.json if config is None and it exists).

        device: "cpu" or "cuda" for prediction (None keeps the training device). Use "cpu" for serving:
                single applicants are faster on the CPU and the input needs no copy to the GPU.
        check:  verify that the Stage 2-4 artifacts were built from the current Stage 1 model [F-04].
        """
        stages = [STAGE2_DIR, STAGE3_DIR]
        if config is None and (STAGE4_DIR / "engine.json").exists():
            config = EngineConfig.load()
            stages.append(STAGE4_DIR)   # also checks Stage 4 was built from the current Stage 2-3 outputs [F-19]
        if check:
            check_provenance(*stages)
        engine = cls(load_pd_model(), load_model("priced_pd", STAGE3_DIR), load_model("ri_model", STAGE2_DIR),
                     load_json("policy.json", STAGE3_DIR), config)
        if device is not None:
            for parts in engine._models.values():
                parts["booster"].set_param({"device": device})
        return engine

    def with_overrides(self, cost_of_funds: float | None = None, pd_model=None, **config_changes):
        """A copy of the engine with a different funding cost, Stage 1 PD model or settings [S6-10, S6-13].

        The copy shares the fitted models (nothing is reloaded). cost_of_funds (annual, e.g. 0.045) changes
        the discount rate of every NPV and therefore the risk-based rate table; pd_model swaps the calibrated
        Stage 1 PD (e.g. a recalibrated challenger, which must use the same booster). The original is unchanged.
        """
        import copy
        from dataclasses import replace
        new = copy.copy(self)
        new.config = replace(self.config, **config_changes)
        new.econ_kwargs = dict(self.econ_kwargs)
        if cost_of_funds is not None:
            new.econ_kwargs["cof"] = float(cost_of_funds)
        if pd_model is not None:
            new.pd_model = pd_model
        if cost_of_funds is not None or "hurdle" in config_changes:
            new._build_rate_table()
        return new

    @property
    def cost_of_funds(self) -> float:
        return float(self.econ_kwargs["cof"])

    # --- model plumbing ---------------------------------------------------------------------------
    @staticmethod
    def _model_parts(pipeline, features) -> dict:
        pre = pipeline[:-1]
        categorical = next(cols for name, _, cols in pipeline[0].transformers_ if name == "cat")
        return {"pre": pre, "booster": pipeline[-1].get_booster(), "features": list(features),
                "categorical": list(categorical)}

    def _transform(self, X: pd.DataFrame, route: str):
        parts = self._models[route]
        Z = parts["pre"].transform(X[parts["features"]])
        return Z.to_numpy(dtype=np.float32), list(Z.columns)

    def _pd_from_raw(self, raw, route, k_scale=1.0):
        """Model PD from raw booster probabilities: Stage 1 calibrated PD, or Stage 2 uplift PD."""
        if route == "full":
            return self.pd_model.calibrate(raw)
        kgb = self.ri_model.kgb
        p = np.clip(raw, kgb.pd_floor, 1 - kgb.pd_floor)
        return np.minimum(self.ri_model.k * k_scale * p, self.ri_model.max_pd)

    def _overlay(self, p):
        """Optional downturn overlay on the decision PD (1.0 = off)."""
        o = self.config.pd_overlay
        return p if o == 1.0 else np.minimum(np.asarray(p) * o, 0.99)

    # --- economics and pricing --------------------------------------------------------------------
    def _economics(self, amount, rate, pd_, bands, installment=None) -> pd.DataFrame:
        out = np.full((len(amount), 4), np.nan)
        for b in np.unique(bands):
            m = bands == b
            e = loan_economics(amount[m], rate[m], pd_[m], self.f_by_band[int(b)], self.lgd, g_t=self.g_t,
                               installment=None if installment is None else installment[m], **self.econ_kwargs)
            out[m] = e[["ead", "el", "e_npv", "e_return"]].to_numpy()
        return pd.DataFrame(out, columns=["ead", "el", "e_npv", "e_return"])

    def _build_rate_table(self, iters: int = 40):
        """Required rate (%) per PD band so that expected return = hurdle; inf if unreachable at 60%."""
        grid = np.concatenate([np.linspace(0.0005, 0.6, 2400), np.linspace(0.6, 0.95, 141)[1:]])
        self._pd_grid, self._rate_table = grid, {}
        ones = np.ones_like(grid)
        for b, f in self.f_by_band.items():
            ret = lambda r: loan_economics(ones, r, grid, f, self.lgd, g_t=self.g_t, **self.econ_kwargs)["e_return"].to_numpy()
            lo, hi = np.full_like(grid, 0.01), np.full_like(grid, 60.0)
            reachable = ret(hi) >= self.config.hurdle
            for _ in range(iters):
                mid = (lo + hi) / 2
                up = ret(mid) < self.config.hurdle
                lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
            self._rate_table[b] = np.where(reachable, hi, np.inf)

    def required_rate(self, pd_, bands) -> np.ndarray:
        """Risk-based rate (%): hurdle-meeting rate, rounded up to 0.01%, at least the floor (may exceed the cap)."""
        out = np.empty(len(pd_))
        for b in np.unique(bands):
            m = bands == b
            table = self._rate_table[int(b)]
            r = np.interp(pd_[m], self._pd_grid, np.where(np.isinf(table), 1e6, table))
            out[m] = r
        out = np.ceil(out * 100 - 1e-9) / 100
        return np.maximum(out, self.config.rate_floor)

    # --- hard rules -------------------------------------------------------------------------------
    def _hard_rules(self, X, route) -> list[list[str]]:
        c = self.config
        fico = ((X["fico_range_low"] + X["fico_range_high"]) / 2 if route == "full" else X["fico"]).to_numpy(float)
        # Joint applications are judged on the joint DTI (as Lending Club did); engineered as effective_dti_capped.
        # A joint application with no joint DTI recorded falls back to the individual DTI.
        dti = (X["effective_dti_capped"].fillna(X["dti"]) if route == "full" else X["dti"]).to_numpy(float)
        amt = X["loan_amnt"].to_numpy(float)
        max_dti = c.max_dti if route == "full" else c.max_dti_shared
        fails = [[] for _ in range(len(X))]
        for i in np.flatnonzero(np.isnan(fico)):
            fails[i].append("No credit score on file")                      # [F-18]
        for i in np.flatnonzero(fico < c.min_fico):
            fails[i].append(f"Credit score below the {c.min_fico:.0f} policy minimum")
        for i in np.flatnonzero(np.isnan(dti)):
            fails[i].append("Debt-to-income ratio not provided")
        for i in np.flatnonzero(dti >= max_dti):
            fails[i].append(f"Debt-to-income ratio at or above the {max_dti:.0f}% policy limit")
        for i in np.flatnonzero(~((amt >= c.min_amount) & (amt <= c.max_amount))):
            fails[i].append(f"Requested amount outside ${c.min_amount:,.0f}-${c.max_amount:,.0f}")
        return fails

    # --- decisions --------------------------------------------------------------------------------
    def decide_batch(self, X: pd.DataFrame, route: str = "full", rate=None, installment=None,
                     sizing: bool | None = None, stress: bool | None = None, reasons: bool = True) -> pd.DataFrame:
        """Decisions for every row of X.

        X: engineered Stage 1 features (route "full", as in scored_loans) or Stage 2 shared features
           (route "shared"). Must include loan_amnt (the request) and the hard-rule fields.
        rate: offered rate in % per row (route "full" only; uses the price-aware PD). None = risk-based price.
        installment: Lending Club's installment at the requested amount (scaled pro rata when sizing).
        sizing: search smaller amounts (default: config.sizing).
        stress: also require E[NPV] > 0 at k x k_stress (default: on for route "shared").
        """
        if route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}")
        if rate is not None and route != "full":
            raise ValueError("a given rate needs the full application (price-aware PD)")
        c = self.config
        stress = (route == "shared") if stress is None else stress
        sizing = c.sizing if sizing is None else sizing
        if route == "shared":
            pd_ceiling = c.reject_pd_max
        else:
            pd_ceiling = c.pd_max if rate is not None else c.pd_max_risk_based
        n = len(X)
        req = X["loan_amnt"].to_numpy(float)
        rate = None if rate is None else np.asarray(rate, dtype=float)
        installment = None if installment is None else np.asarray(installment, dtype=float)
        self._check_price_inputs(req, rate, installment)
        hard = self._hard_rules(X, route)
        eligible = np.array([not h for h in hard])

        Z, columns = self._transform(X, route)
        amt_col = columns.index("loan_amnt")
        booster = self._models[route]["booster"]

        best = {k: np.full(n, np.nan) for k in ("amount", "rate", "pd", "pd_model", "ead", "el", "e_npv",
                                               "e_return", "pd_stress", "e_npv_stress")}
        best_score = np.full(n, -np.inf)
        at_request = {}
        any_priced = np.zeros(n, dtype=bool)     # some amount had a rate within the cap
        any_stress_ok = np.zeros(n, dtype=bool)  # some priced amount survived the stress
        any_in_limit = np.zeros(n, dtype=bool)   # some priced, stress-surviving amount within the PD ceiling

        n_steps = int((c.max_amount - c.min_amount) // c.step) + 1 if sizing else 1
        for s in range(n_steps):
            amt = req - s * c.step
            idx = np.flatnonzero(eligible & (amt >= c.min_amount))
            if len(idx) == 0:
                break
            Zs = Z[idx].copy()
            Zs[:, amt_col] = amt[idx]
            raw = booster.inplace_predict(Zs)
            pd_model = self._pd_from_raw(raw, route)
            bands = pd_band(pd_model)
            if rate is not None:
                pd_val = self._overlay(self.priced_pd.predict(pd_model, rate[idx]))
                r = rate[idx]
                priced = np.ones(len(idx), dtype=bool)
            else:
                pd_val = self._overlay(pd_model)
                r = self.required_rate(pd_val, bands)
                priced = r <= c.rate_cap
                r = np.minimum(r, c.rate_cap)
            inst = None if installment is None else installment[idx] * amt[idx] / req[idx]
            econ = self._economics(amt[idx], r, pd_val, bands, inst)
            npv_stress = np.full(len(idx), np.nan)
            pd_s = np.full(len(idx), np.nan)
            if stress:
                pd_s = (self._overlay(self._pd_from_raw(raw, route, k_scale=c.k_stress)) if route == "shared"
                        else np.minimum(pd_val * c.k_stress, 0.99))
                npv_stress = self._economics(amt[idx], r, pd_s, bands, inst)["e_npv"].to_numpy()
            ok = priced & ((npv_stress > 0) if stress else True)
            any_priced[idx] |= priced
            any_stress_ok[idx] |= ok
            ok = ok & (pd_val <= pd_ceiling)
            any_in_limit[idx] |= ok
            vals = {"amount": amt[idx], "rate": r, "pd": pd_val, "pd_model": pd_model,
                    "ead": econ["ead"].to_numpy(), "el": econ["el"].to_numpy(), "e_npv": econ["e_npv"].to_numpy(),
                    "e_return": econ["e_return"].to_numpy(), "pd_stress": pd_s, "e_npv_stress": npv_stress}
            if s == 0:
                at_request = {k: (idx, v.copy()) for k, v in vals.items()}
            score = np.where(ok, econ["e_npv"].to_numpy(), -np.inf)
            better = score > best_score[idx]
            upd = idx[better]
            best_score[upd] = score[better]
            for k, v in vals.items():
                best[k][upd] = v[better]

        approve = eligible & (best_score > c.approve_hurdle)
        out = pd.DataFrame({"decision": np.where(approve, "approve", "decline"), "route": route,
                            "pricing": "given" if rate is not None else "risk_based",
                            "amount_requested": req}, index=X.index)
        # Approved: values at the chosen amount. Declined: values at the requested amount, for reporting.
        for k in best:
            col = np.full(n, np.nan)
            if k in at_request:
                ridx, rv = at_request[k]
                col[ridx] = rv
            col[approve] = best[k][approve]
            out[k if k != "amount" else "amount_offered"] = col
        out.loc[~approve, "amount_offered"] = 0.0
        out["downsized"] = approve & (out["amount_offered"].to_numpy() < req)

        decline_type = np.full(n, "", dtype=object)
        decline_type[~eligible] = "hard_rule"
        rest = ~approve & eligible
        decline_type[rest & ~any_priced] = "no_price"
        decline_type[rest & any_priced & ~any_stress_ok] = "stress"
        decline_type[rest & any_stress_ok & ~any_in_limit] = "risk_limit"
        decline_type[rest & (decline_type == "")] = "unprofitable"
        out["decline_type"] = decline_type

        # A known-rate application declined as unprofitable, which the engine would approve at its own
        # risk-based price: the given rate is too low for the risk [F-14].
        rate_too_low = np.zeros(n, dtype=bool)
        if rate is not None and "pd_model" in at_request:
            ridx, pm = at_request["pd_model"]
            pv = self._overlay(pm)
            rb = self.required_rate(pv, pd_band(pm))
            unprof = decline_type[ridx] == "unprofitable"
            # ...and only if the engine would approve it at its own price: within the cap AND the risk-based
            # PD ceiling [F-15]. Otherwise a higher rate wouldn't help, and the reason would mislead.
            rate_too_low[ridx] = (unprof & (rb <= c.rate_cap) & (rb > rate[ridx])
                                  & (pv <= c.pd_max_risk_based))

        codes = [[] for _ in range(n)]
        texts = [list(h) for h in hard]
        if reasons:
            need = np.flatnonzero(rest | out["downsized"].to_numpy())
            shap = top_reasons(booster, Z[need], columns, self._models[route]["categorical"], n=3)
            for i, feats in zip(need, shap):
                lead = {"no_price": REASON_NO_PRICE, "stress": REASON_STRESS,
                        "risk_limit": REASON_RISK_LIMIT}.get(decline_type[i])
                if rate_too_low[i]:
                    lead = REASON_RATE_TOO_LOW
                if out["downsized"].iat[i]:
                    lead = REASON_DOWNSIZED
                seen = [lead] if lead else []
                for f in feats:
                    value = X[f].iat[i] if f in X.columns else None
                    t = reason_text(f, value, c.reason_reference.get(f))
                    if t not in seen:
                        seen.append(t)
                        codes[i].append(f)
                texts[i] = seen[:3]
                # Codes list only the feature reasons actually shown [F-06].
                codes[i] = codes[i][:3 - (1 if lead else 0)]
        for j in range(3):
            out[f"reason_{j + 1}"] = [t[j] if len(t) > j else "" for t in texts]
        out["reason_codes"] = ["|".join(cs) for cs in codes]
        return out

    def _check_price_inputs(self, req, rate, installment):
        """A given rate must be an annual % (12.39, not 0.1239) and the installment must fit it [F-16]."""
        c, problems = self.config, []
        if rate is not None:
            if rate.shape != req.shape:
                problems.append(f"rate needs one value per applicant ({len(req)}), got {rate.size}")
            else:
                bad = ~((rate >= c.min_rate) & (rate <= c.max_rate))
                if bad.any():
                    problems.append(f"rate must be an annual percentage in [{c.min_rate:g}, {c.max_rate:g}] "
                                    f"(e.g. 12.39); got {rate[bad][:3].tolist()}")
        if installment is not None:
            if rate is None:
                problems.append("installment needs a rate")
            elif installment.shape != req.shape:
                problems.append(f"installment needs one value per applicant ({len(req)}), got {installment.size}")
            elif not problems:
                # Lending Club may fund less than requested, so the installment can be lower. It can be a little
                # higher: 51 of 618,584 Lending Club loans (0.008%) are 2-14% above the formula at their recorded
                # rate (rates modified after issue). 15% headroom keeps them and still catches unit errors.
                cap = monthly_installment(req, rate) * 1.15
                bad = ~((installment > 0) & (installment <= cap))
                if bad.any():
                    problems.append("installment must be positive and no more than the amortising payment for the "
                                    f"requested amount at the given rate; got {installment[bad][:3].tolist()}")
        if problems:
            raise ApplicationError(problems)

    def required_fields(self, route: str) -> list[str]:
        """Model features plus the fields the hard rules read, for a route."""
        if route not in ROUTES:
            raise ApplicationError(f"route must be one of {ROUTES}, got {route!r}")
        extra = ["dti"] if route == "full" else []
        return list(dict.fromkeys(self._models[route]["features"] + extra))

    def decide(self, applicant, route: str, rate: float | None = None,
               installment: float | None = None, sizing: bool | None = None) -> dict:
        """One applicant (dict, Series or 1-row DataFrame) -> decision record (dict).

        route is required [F-01]: "full" (engineered Stage 1 features) or "shared" (a rejected
        applicant's fico, dti, loan_amnt, purpose_group). Every field of the route must be present as a
        key; a missing value (None/NaN) is allowed where the model handles it.
        """
        X = applicant if isinstance(applicant, pd.DataFrame) else pd.DataFrame([dict(applicant)])
        if len(X) != 1:
            raise ApplicationError(f"decide() takes one applicant, got {len(X)} rows; use decide_batch()")  # [F-17]
        missing = [f for f in self.required_fields(route) if f not in X.columns]
        if missing:
            raise ApplicationError(f"route {route!r} needs these fields, which are missing: {missing}")
        rec = self.decide_batch(X, route, rate=None if rate is None else [rate],
                                installment=None if installment is None else [installment], sizing=sizing)
        return rec.iloc[0].to_dict()
