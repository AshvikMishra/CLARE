"""Stage 6 production replay: run the engine month by month through 2016-2018 as a lender would [S6-07].

Each month m, using only what was known at m:
  1. market: the month's cost of funds (3y Treasury + spread) [S6-10];
  2. decide that month's applications through `serving.decide_raw` (the API's code path) at the engine's
     risk-based price; the same applications are also decided at Lending Club's price (the Stage 3 policy,
     for continuity with earlier backtests), and by the challenger in shadow;
  3. competition: the borrower takes the engine's offer only if its rate is no higher than Lending Club's
     (headline), or with smooth take-up (sensitivity) [S6-09];
  4. monitor: drift, actual vs expected at equal age (market data and own book), risk appetite, approval
     gaps, reason side check, operations [S6-12];
  5. playbook: red flags lead to logged actions: tightening the PD ceiling [S6-11], an adverse-selection
     pricing overlay [S6-16], or bringing forward a challenger [S6-13]; challengers are tested for promotion at
     the January and July reviews.

Risk appetite is judged on the risk-adjusted expected default rate of new bookings: their model PD times the
own book's actual/expected on the model PD, once that is measurable (2,000+ loans, interval excluding 1). A PD
the own book is known to under-run can't be trusted to show the appetite is met. (The overlay below changes
which loans are won and their price, not their risk, so it is not applied a second time here.)

Adverse-selection overlay [S6-16]: when the own book runs red for 2 months, the engine's decision PD is scaled
by own-book A/E / market A/E, both against the current champion's PD, capped at 2. The market part is the
model's general drift, which recalibration fixes; the rest is what winning on price against a better-informed
lender selects. The overlay is reset at each review. When the overlay changes, the risk-appetite count restarts: the pricing
response gets two months to work before the PD ceiling is cut.

Applications are Lending Club's approved 36-month loans: applicants Lending Club turned away are not seen.
"Market data" is every Lending Club loan issued before m (Lending Club published its loan book), as known
at m: it tracks the model. "Own book" is the loans the engine won: it tracks the portfolio.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .challenger import holdout_comparison, make_challenger
from .config import ACCEPTED_PATH, DATA_DIR
from .fairness import CENSUS_REGION, mix_adjusted_ratio
from .market import funding_curve, take_up
from .monitoring import (AMBER, GREEN, RED, THRESHOLDS, psi, psi_categorical, reason_side_check, status_ae,
                         status_air, status_appetite, status_psi, top_inputs)
from .performance import (SNAPSHOT, cumulative_charge_off_share, expected_charged_off, actual_vs_expected,
                          final_outcome, loan_dates, path_npv, state_as_of)
from .schema import prepare_valid
from .serving import decide_raw

REPLAY_CACHE = DATA_DIR / "extra_datasets" / "replay_2014_2018.parquet"
# Lending Club's own decision and the loan's outcome: never shown to the engine as application fields.
NOT_APPLICATION = ["id", "issue_d", "loan_status", "last_pymnt_d", "total_pymnt", "total_rec_prncp", "recoveries",
                   "collection_recovery_fee", "funded_amnt", "int_rate", "installment", "grade", "sub_grade", "lc_rate"]
OUTCOME_COLS = ["id", "issue_d", "term", "loan_status", "last_pymnt_d", "total_pymnt", "total_rec_prncp", "recoveries",
                "collection_recovery_fee", "funded_amnt", "int_rate", "installment", "grade", "sub_grade",
                "addr_state", "zip_code"]


@dataclass
class ReplayConfig:
    start: str = "2016-01-01"
    end: str = "2018-12-01"
    take_up_scales: tuple = (0.5, 1.0, 2.0)      # smooth take-up sensitivity, percentage points
    review_months: tuple = (1, 7)                # challenger promotion reviews (January, July)
    min_months_between_promotions: int = 6
    min_shadow_months: int = 3
    fit_window: tuple = (24, 12)                 # challenger fit: loans issued 24 to 12 months before the fit
    market_ae_window: tuple = (18, 12)           # model A/E: loans issued 18 to 12 months before m
    own_book_min_age: int = 6                    # own-book A/E: loans at least 6 months on book
    fairness_months: int = 3
    fairness_min_n: int = 500
    ceiling_grid: tuple = tuple(np.round(np.arange(0.29, 0.099, -0.01), 2))
    promotion_rule: str = "strict"               # "strict": challenger closer to 1 AND its interval includes 1
                                                 # "relative": closer to 1 AND the champion's interval excludes 1
    overlay: bool = True                         # adverse-selection overlay [S6-16]
    overlay_cap: float = 2.0
    min_own_book: int = 2000


def load_raw(schema: dict, rebuild: bool = False) -> pd.DataFrame:
    """2014-2018 36-month Lending Club loans: raw application fields plus outcomes (cached as Parquet)."""
    if REPLAY_CACHE.exists() and not rebuild:
        return pd.read_parquet(REPLAY_CACHE)
    cols = list(dict.fromkeys(schema["fields"] + schema["joint_fields"] + OUTCOME_COLS))
    df = pd.read_csv(ACCEPTED_PATH, usecols=cols, low_memory=False)
    df = df[df["term"].astype(str).str.strip() == "36 months"]
    df = df[pd.to_datetime(df["issue_d"], format="%b-%Y") >= "2014-01-01"].reset_index(drop=True)
    REPLAY_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(REPLAY_CACHE, index=False)
    return df


@dataclass
class ReplayData:
    raw: pd.DataFrame            # every 2014-18 loan, raw fields + outcomes
    X: pd.DataFrame              # engineered inputs for valid rows (index = row of raw)
    errors: dict                 # row -> validation problems
    issue: pd.Series             # issue month per row
    outcome: pd.DataFrame        # state at the snapshot and payments made
    dates: pd.DataFrame          # issue / last payment / charge-off month
    raw_score: pd.Series         # booster probability for valid rows
    base_pd: pd.Series           # Stage 1 PD (original calibration) for valid rows


def prepare_data(engine, schema: dict, raw: pd.DataFrame) -> ReplayData:
    issue = pd.to_datetime(raw["issue_d"], format="%b-%Y")
    raw = raw.assign(lc_rate=pd.to_numeric(raw["int_rate"].astype(str).str.rstrip("%"), errors="coerce"))
    X, errors = prepare_valid(raw, schema, issue)
    Z, _ = engine._transform(X, "full")
    score = engine._models["full"]["booster"].inplace_predict(Z)
    raw_score = pd.Series(score, index=X.index)
    base_pd = pd.Series(engine.pd_model.calibrate(score), index=X.index)
    dates = loan_dates(raw)
    return ReplayData(raw, X, errors, issue, final_outcome(raw, dates), dates, raw_score, base_pd)


@dataclass
class ReplayResult:
    apps: pd.DataFrame
    monthly: pd.DataFrame
    change_log: list
    reviews: list
    champion: object
    funding: pd.DataFrame
    config: ReplayConfig = field(default_factory=ReplayConfig)


def _months(start, end):
    return list(pd.date_range(start, end, freq="MS"))


def _region(state: pd.Series) -> pd.Series:
    return state.map(CENSUS_REGION).fillna("Other")


def _min_air(approve, groups: pd.Series, min_n: int) -> tuple[float, list]:
    t = pd.DataFrame({"g": groups.to_numpy(), "a": np.asarray(approve, bool)}).dropna()
    g = t.groupby("g")["a"].agg(["size", "mean"])
    g = g[g["size"] >= min_n]
    if g.empty or g["mean"].max() == 0:
        return np.nan, []
    air = g["mean"] / g["mean"].max()
    return float(air.min()), sorted(air[air < THRESHOLDS["air"]["red"]].index.tolist())


def run_replay(engine, schema: dict, data: ReplayData, treasury: pd.Series, cfg: ReplayConfig | None = None,
               progress=print) -> ReplayResult:
    cfg = cfg or ReplayConfig()
    funding = funding_curve(treasury)
    cum = cumulative_charge_off_share(engine.f_by_band)
    raw, X = data.raw, data.X
    months = _months(cfg.start, cfg.end)
    valid = pd.Series(False, index=raw.index)
    valid[X.index] = True
    reference = raw.index[(data.issue.dt.year == 2014) & valid]
    ref_pd = data.base_pd[reference]
    inputs = top_inputs(engine._models["full"]["booster"], engine._transform(X.head(5), "full")[1],
                        engine._models["full"]["categorical"])
    ref_inputs = X.loc[reference, inputs]

    reference_engine = engine                       # Stage 3 policy at Lending Club's price, never recalibrated
    champion, champion_label = engine.pd_model, "Stage 1 (original calibration)"
    ceiling = engine.config.pd_max_risk_based
    challenger, challenger_since = None, None
    last_promotion = months[0] - pd.DateOffset(months=cfg.min_months_between_promotions)
    red_appetite_run, red_own_run, overlay = 0, 0, 1.0
    change_log, reviews, monthly, blocks = [], [], [], []

    for m in months:
        cof = float(funding.loc[m, "cost_of_funds"])
        rows = raw.index[(data.issue == m)]
        apps = raw.loc[rows]
        eng = engine.with_overrides(cost_of_funds=cof, pd_model=champion, pd_max_risk_based=ceiling, pd_overlay=overlay)
        res = decide_raw(eng, schema, apps.drop(columns=NOT_APPLICATION, errors="ignore"),
                         application_date=data.issue[rows].reset_index(drop=True))
        res.index = rows
        ok = res["decision"].ne("invalid").to_numpy()
        Xm = X.loc[rows[ok]]
        lc_rate = pd.to_numeric(apps["int_rate"].astype(str).str.rstrip("%"), errors="coerce").to_numpy()
        ref = eng.with_overrides(pd_model=reference_engine.pd_model, pd_overlay=1.0).decide_batch(   # same rate table
            Xm.reset_index(drop=True), "full", rate=lc_rate[ok], installment=apps["installment"].to_numpy()[ok],
            reasons=False)
        block = pd.DataFrame({
            "row": rows, "id": apps["id"].to_numpy(), "month": m, "valid": ok, "grade": apps["grade"].to_numpy(),
            "addr_state": apps["addr_state"].to_numpy(), "loan_amnt": apps["loan_amnt"].to_numpy(),
            "funded_amnt": apps["funded_amnt"].to_numpy(), "lc_rate": lc_rate, "cof": cof, "ceiling": ceiling,
            "champion": champion_label, "overlay": overlay,
        })
        for c in ["decision", "decline_type", "rate", "pd", "pd_model", "e_npv", "reason_1", "reason_2", "reason_3",
                  "reason_codes"]:
            block[c] = res[c].to_numpy() if c in res else np.nan
        for c, col in (("ref_decision", "decision"), ("ref_pd", "pd"), ("ref_e_npv", "e_npv")):
            v = np.full(len(rows), np.nan, dtype=object)
            v[ok] = ref[col].to_numpy()
            block[c] = v
        approve = block["decision"].eq("approve").to_numpy()
        block["won"] = take_up(block["rate"].astype(float), lc_rate, approve) > 0.5
        for s in cfg.take_up_scales:
            block[f"take_up_{s:g}"] = take_up(block["rate"].astype(float), lc_rate, approve, scale=s)
        if challenger is not None:
            ch_eng = eng.with_overrides(pd_model=challenger)
            sh = ch_eng.decide_batch(Xm.reset_index(drop=True), "full", reasons=False)
            v1, v2 = np.full(len(rows), np.nan, dtype=object), np.full(len(rows), np.nan)
            v1[ok], v2[ok] = sh["decision"].to_numpy(), sh["pd"].to_numpy(dtype=float)
            block["shadow_decision"], block["shadow_pd"] = v1, v2
        blocks.append(block)
        book = pd.concat(blocks, ignore_index=True)

        # --- monitoring as of m ---------------------------------------------------------------------
        st = state_as_of(raw, m, data.dates)
        co = st["state"].eq("charged_off")
        row = {"month": m, "cost_of_funds": cof, "ceiling": ceiling, "champion": champion_label, "overlay": overlay,
               "applications": len(rows), "validation_rejects": float((~ok).mean()),
               "service_errors": 0.0, "ms_per_application": 1000 * res.attrs["seconds"] / max(len(rows), 1),
               "approval_rate": float(approve.mean()), "win_rate": float(block["won"].mean()),
               "won_share_of_approved": float(block["won"][approve].mean()) if approve.any() else np.nan,
               "mean_engine_rate": float(block.loc[approve, "rate"].astype(float).mean()),
               "mean_lc_rate": float(np.nanmean(lc_rate)),
               "mean_lc_rate_won": float(np.nanmean(lc_rate[block["won"].to_numpy()])) if block["won"].any() else np.nan,
               "ref_approval_rate": float(block["ref_decision"].eq("approve").mean())}
        for t in ("no_price", "risk_limit", "unprofitable", "hard_rule"):
            row[f"decline_{t}"] = float(block["decline_type"].eq(t).mean())
        cur_pd = data.base_pd[rows[ok]]
        row["psi_pd"] = psi(ref_pd, cur_pd)
        psis = {f: (psi_categorical if not pd.api.types.is_numeric_dtype(ref_inputs[f]) else psi)(
            ref_inputs[f], Xm[f]) for f in inputs}
        row["psi_max_input"] = max(psis.values())
        row["psi_max_input_name"] = max(psis, key=psis.get)
        lo, hi = m - pd.DateOffset(months=cfg.market_ae_window[0]), m - pd.DateOffset(months=cfg.market_ae_window[1])
        mk = raw.index[(data.issue >= lo) & (data.issue <= hi) & valid]
        champ_pd_mk = champion.calibrate(data.raw_score[mk].to_numpy())
        ae_mk = actual_vs_expected(co[mk], expected_charged_off(champ_pd_mk, st.loc[mk, "mob"], cum))
        row.update({f"market_ae_{k}": v for k, v in ae_mk.items()})
        own = book[book["won"] & (book["month"] <= m - pd.DateOffset(months=cfg.own_book_min_age))]
        empty = {"n": 0, "ae": np.nan, "lo": np.nan, "hi": np.nan, "actual": 0.0, "expected": 0.0}
        ae_own, ae_own_model = empty, empty
        if len(own):
            y_own, mob_own = co[own["row"]].to_numpy(), st.loc[own["row"], "mob"]
            ae_own = actual_vs_expected(y_own, expected_charged_off(own["pd"].astype(float), mob_own, cum))
            # against the *current* champion, as the market view is: after a promotion the booked PDs come from
            # the old model, and dividing by a market A/E on the new one would count the drift twice
            pd_now = champion.calibrate(data.raw_score[own["row"]].to_numpy())
            ae_own_model = actual_vs_expected(y_own, expected_charged_off(pd_now, mob_own, cum))
        row.update({f"own_ae_{k}": v for k, v in ae_own.items()})
        row["own_ae_model"] = ae_own_model["ae"]
        won_m = block[block["won"]]
        row["new_bookings"] = len(won_m)
        row["new_bookings_expected_dr"] = float(won_m["pd"].astype(float).mean()) if len(won_m) else np.nan
        row["new_bookings_model_pd"] = float(won_m["pd_model"].astype(float).mean()) if len(won_m) else np.nan
        measurable = ae_own_model["n"] >= cfg.min_own_book and (ae_own_model["lo"] > 1 or ae_own_model["hi"] < 1)
        row["appetite_adjustment"] = float(ae_own_model["ae"]) if measurable else 1.0
        row["new_bookings_adjusted_dr"] = (row["new_bookings_model_pd"] * row["appetite_adjustment"] if measurable
                                           else row["new_bookings_expected_dr"])
        recent = book[book["month"] > m - pd.DateOffset(months=cfg.fairness_months)]
        recent = recent[recent["valid"]]
        a = recent["decision"].eq("approve")
        row["air_min_region"], regions_below = _min_air(a, _region(recent["addr_state"]), cfg.fairness_min_n)
        row["air_min_state"], row["air_states_below_08"] = _min_air(a, recent["addr_state"], cfg.fairness_min_n)
        sc = reason_side_check(res.loc[ok].reset_index(drop=True), Xm, eng.config.reason_reference)
        row["side_check_reasons"], row["side_check_agree"] = len(sc), float(sc["agrees"].mean()) if len(sc) else 1.0

        row["status_psi_pd"] = status_psi(row["psi_pd"])
        row["status_psi_inputs"] = status_psi(row["psi_max_input"])
        row["status_market_ae"] = status_ae(ae_mk)
        row["status_own_ae"] = status_ae(ae_own)
        row["status_appetite"] = status_appetite(row["new_bookings_adjusted_dr"]) if len(won_m) else GREEN
        row["status_fairness"] = status_air(min(row["air_min_region"], row["air_min_state"]))
        row["status_side_check"] = GREEN if row["side_check_agree"] >= 1.0 else RED
        row["status_operations"] = AMBER if row["validation_rejects"] > THRESHOLDS["validation_rejects"]["amber"] else GREEN
        actions = []

        # --- playbook -----------------------------------------------------------------------------
        red_own_run = red_own_run + 1 if row["status_own_ae"] == RED else 0
        scheduled = m.month in cfg.review_months
        if cfg.overlay and (red_own_run >= 2 or (scheduled and overlay != 1.0)) and ae_own_model["n"] >= cfg.min_own_book:
            target = float(np.clip(round(ae_own_model["ae"] / ae_mk["ae"], 2), 1.0, cfg.overlay_cap))
            if abs(target - overlay) >= 0.1:
                actions.append({"month": m, "type": "set_overlay", "from": overlay, "to": target,
                                "evidence": f"own book A/E {ae_own_model['ae']:.2f} on the model PD vs market A/E "
                                            f"{ae_mk['ae']:.2f}: loans won on price default more than the model "
                                            f"expects (adverse selection)"})
                overlay = target
            red_own_run = 0
        repriced = bool(actions)                 # a new overlay restarts the count: the price response gets time
        red_appetite_run = red_appetite_run + 1 if row["status_appetite"] == RED and not repriced else 0
        if red_appetite_run >= THRESHOLDS["risk_appetite"]["red_months"]:
            last2 = book[(book["month"] > m - pd.DateOffset(months=2)) & book["won"]]
            target = THRESHOLDS["risk_appetite"]["limit"] - THRESHOLDS["risk_appetite"]["amber_margin"]
            adj = row["appetite_adjustment"]
            new = next((c for c in cfg.ceiling_grid if c <= ceiling
                        and adj * last2.loc[last2["pd"].astype(float) <= c, "pd_model"].astype(float).mean() <= target),
                       cfg.ceiling_grid[-1])
            if new < ceiling:
                actions.append({"month": m, "type": "tighten_ceiling", "from": ceiling, "to": float(new),
                                "evidence": f"expected default rate of new bookings above the "
                                            f"{THRESHOLDS['risk_appetite']['limit']:.1%} appetite for "
                                            f"{red_appetite_run} months (latest {row['new_bookings_adjusted_dr']:.2%}: "
                                            f"model PD {row['new_bookings_model_pd']:.2%} x own-book A/E "
                                            f"{adj:.2f})"})
                ceiling = float(new)
            red_appetite_run = 0
        model_red = RED in (row["status_market_ae"], row["status_psi_pd"])
        if challenger is None and (model_red or scheduled):
            fl, fh = m - pd.DateOffset(months=cfg.fit_window[0]), m - pd.DateOffset(months=cfg.fit_window[1])
            fit = raw.index[(data.issue >= fl) & (data.issue <= fh) & valid]
            p_fit = champion.calibrate(data.raw_score[fit].to_numpy())
            challenger = make_challenger(champion, p_fit, co[fit].to_numpy(), st.loc[fit, "mob"].to_numpy(), cum,
                                         label=f"recalibrated {m:%b-%Y} on loans issued {fl:%b-%Y} to {fh:%b-%Y}")
            challenger_since, challenger_fit_end = m, fh
            actions.append({"month": m, "type": "challenger_fitted", "label": challenger.label,
                            "a": challenger.a, "b": challenger.b,
                            "evidence": "scheduled review" if scheduled else
                            f"red model monitor (market A/E {row['status_market_ae']}, PD PSI {row['status_psi_pd']})"})
        elif challenger is not None and scheduled and (m - challenger_since).days >= 28 * cfg.min_shadow_months:
            review = _review(m, engine, eng, champion, challenger, challenger_fit_end, challenger_since, data, st, co,
                             cum, book, cfg, valid)
            review["eligible"] = (m - last_promotion).days >= 28 * cfg.min_months_between_promotions
            review["promote"] = bool(review["eligible"] and review["passes"])
            reviews.append(review)
            if review["promote"]:
                actions.append({"month": m, "type": "promote_challenger", "from": champion_label, "to": challenger.label,
                                "a": challenger.a, "b": challenger.b, "evidence": review["summary"]})
                champion, champion_label, last_promotion = challenger, challenger.label, m
            else:
                actions.append({"month": m, "type": "challenger_rejected", "label": challenger.label,
                                "evidence": review["summary"]})
            challenger = None
        # fairness review on a red flag: raw, then after credit mix (the Stage 5 method) [S6-12]
        if row["status_fairness"] == RED:
            r_ = raw.loc[recent["row"]]
            appr = recent["decision"].eq("approve")
            flagged, unexplained, lows = [], [], []
            for groups, below in ((recent["addr_state"], row["air_states_below_08"]),
                                  (_region(recent["addr_state"]), regions_below)):
                if below:
                    mix = mix_adjusted_ratio(appr, r_["fico_range_low"], r_["dti"], r_["purpose"], groups,
                                             cfg.fairness_min_n)
                    flagged += list(below)
                    unexplained += [g for g in below if mix.get(g, 1.0) < 0.8]
                    lows += [mix.get(g, 1.0) for g in below]
            actions.append({"month": m, "type": "fairness_review", "groups": flagged, "unexplained": unexplained,
                            "evidence": f"approval ratio below 0.8 over the last {cfg.fairness_months} months for "
                                        f"{', '.join(flagged)}; after credit mix (FICO x DTI x purpose) lowest "
                                        f"{min(lows):.2f}: " + ("explained by applicants' credit profiles"
                                                                 if not unexplained else
                                                                 "NOT explained for " + ", ".join(unexplained)
                                                                 + " -> escalate to compliance")})

        # every red flag gets a logged response: an action, or the stated wait before one
        types = {x["type"] for x in actions}
        resp = {}
        if RED in (row["status_market_ae"], row["status_psi_pd"]):
            resp["model"] = ("challenger fitted" if "challenger_fitted" in types else
                             "challenger promoted" if "promote_challenger" in types else
                             "challenger reviewed" if "challenger_rejected" in types else
                             f"challenger in shadow since {challenger_since:%b-%Y}" if challenger is not None else "")
        if row["status_own_ae"] == RED:
            resp["own_book"] = ("overlay set" if "set_overlay" in types else
                                f"overlay x{overlay:.2f} in place" if overlay != 1.0 else
                                f"watching ({red_own_run} month(s); acts at 2 with {cfg.min_own_book:,}+ loans)" if red_own_run else
                                "no overlay (sensitivity): appetite check applies" if not cfg.overlay else "")
        if row["status_appetite"] == RED:
            resp["appetite"] = ("ceiling tightened" if "tighten_ceiling" in types else
                                "repriced by the overlay" if "set_overlay" in types else
                                f"watching ({red_appetite_run} of 2 months)" if red_appetite_run else
                                f"ceiling at its floor ({ceiling:.2f})" if ceiling <= cfg.ceiling_grid[-1] else "")
        if row["status_fairness"] == RED:
            resp["fairness"] = "fairness review logged" if "fairness_review" in types else ""
        if row["status_side_check"] == RED:
            resp["side_check"] = "release blocked"
        row["responses"] = "; ".join(f"{k}: {v}" for k, v in resp.items())
        row["unanswered_red_flags"] = sum(1 for v in resp.values() if not v)
        row["actions"] = "; ".join(a["type"] for a in actions)
        change_log += actions
        monthly.append(row)
        progress(f"{m:%Y-%m}  apps {len(rows):>6,}  cof {cof:.2%}  approve {row['approval_rate']:.1%}  "
                 f"won {row['win_rate']:.1%}  market A/E {row['market_ae_ae']:.3f}  "
                 f"own A/E {row['own_ae_ae'] if np.isfinite(row['own_ae_ae']) else float('nan'):.3f}  "
                 f"{row['actions']}")

    apps = pd.concat(blocks, ignore_index=True)
    return ReplayResult(apps, pd.DataFrame(monthly), change_log, reviews, champion, funding, cfg)


def _review(m, engine, eng, champion, challenger, fit_end, since, data, st, co, cum, book, cfg, valid) -> dict:
    """Promotion test for a challenger at review month m (criteria in `challenger`)."""
    hold = data.raw.index[(data.issue > fit_end) & (data.issue <= m - pd.DateOffset(months=cfg.fit_window[1])) & valid]
    raw_s = data.raw_score[hold].to_numpy()
    cmp_ = holdout_comparison(champion.calibrate(raw_s), challenger.calibrate(raw_s), co[hold].to_numpy(),
                              st.loc[hold, "mob"].to_numpy(), cum)
    shadow = book[(book["month"] >= since) & book["valid"] & book["shadow_decision"].notna()] \
        if "shadow_decision" in book else book.iloc[:0]
    air = {}
    for name, col in (("champion", "decision"), ("challenger", "shadow_decision")):
        a = shadow[col].eq("approve")
        air[name] = {"region": _min_air(a, _region(shadow["addr_state"]), cfg.fairness_min_n),
                     "state": _min_air(a, shadow["addr_state"], cfg.fairness_min_n)}
    newly_below = sorted(set(air["challenger"]["state"][1]) - set(air["champion"]["state"][1]))
    region_newly_below = air["challenger"]["region"][0] < 0.8 <= air["champion"]["region"][0]
    # A raw flag goes to the fairness review: is the gap explained by credit mix? (as in Stage 5; the model
    # has no state input). The challenger fails only if a newly flagged group is still below 0.8 after it.
    r = data.raw.loc[shadow["row"]]
    mix = mix_adjusted_ratio(shadow["shadow_decision"].eq("approve"), r["fico_range_low"], r["dti"], r["purpose"],
                             shadow["addr_state"], cfg.fairness_min_n)
    unexplained = sorted(s for s in newly_below if mix.get(s, 1.0) < 0.8)
    if region_newly_below:
        mix_r = mix_adjusted_ratio(shadow["shadow_decision"].eq("approve"), r["fico_range_low"], r["dti"],
                                   r["purpose"], _region(shadow["addr_state"]), cfg.fairness_min_n)
        unexplained += [g for g in mix_r.index if mix_r[g] < 0.8]
    fairness_ok = not unexplained
    last = book[(book["month"] == m) & book["valid"]]
    ch_eng = eng.with_overrides(pd_model=challenger)
    Xl = data.X.loc[last["row"]].reset_index(drop=True)
    dec = ch_eng.decide_batch(Xl, "full", reasons=True)
    sc = reason_side_check(dec, Xl, eng.config.reason_reference)
    side_ok = bool(len(sc) == 0 or sc["agrees"].all())
    cp_off = bool(cmp_["champion"]["lo"] > 1 or cmp_["champion"]["hi"] < 1)
    level_ok = cmp_["interval_includes_one"] if cfg.promotion_rule == "strict" else cp_off
    passes = bool(cmp_["closer_to_one"] and level_ok and cmp_["auc_ok"] and fairness_ok and side_ok)
    ch, cp = cmp_["challenger"], cmp_["champion"]
    summary = (f"holdout {len(hold):,} loans issued after {fit_end:%b-%Y}: A/E champion {cp['ae']:.3f} "
               f"[{cp['lo']:.3f}, {cp['hi']:.3f}], challenger {ch['ae']:.3f} [{ch['lo']:.3f}, {ch['hi']:.3f}]; "
               f"AUC {cp['auc']:.4f} vs {ch['auc']:.4f}; states newly below 0.8: {newly_below or 'none'}"
               + (f" (after credit mix: {'all explained' if not unexplained else 'not explained: ' + ', '.join(unexplained)}, "
                  f"lowest {min(mix.get(s, 1.0) for s in newly_below):.2f})" if newly_below else "") + "; "
               f"side check {sc['agrees'].mean() if len(sc) else 1:.2%}")
    return {"month": m, "challenger": challenger.label, "a": challenger.a, "b": challenger.b,
            "holdout_loans": int(len(hold)), "champion_ae": cp, "challenger_ae": ch,
            "closer_to_one": cmp_["closer_to_one"], "interval_includes_one": cmp_["interval_includes_one"],
            "champion_interval_excludes_one": cp_off, "rule": cfg.promotion_rule,
            "auc_ok": cmp_["auc_ok"], "fairness_ok": bool(fairness_ok), "states_newly_below_08": newly_below,
            "below_08_after_credit_mix": unexplained,
            "side_check_ok": side_ok, "passes": passes, "summary": summary}


# --- scorecard at the snapshot -----------------------------------------------------------------------
def _experience_factor(charged_off, expected, grade, in_book, min_n: int = 500) -> np.ndarray:
    """Actual / expected charge-offs to date per Lending Club grade within a book (pooled if a grade is small),
    for every loan; at least 1."""
    t = pd.DataFrame({"y": charged_off, "e": expected, "g": grade})[np.asarray(in_book, bool)]
    pooled = t["y"].sum() / max(t["e"].sum(), 1e-12)
    by = t.groupby("g").agg(n=("y", "size"), y=("y", "sum"), e=("e", "sum"))
    f = (by["y"] / by["e"]).where(by["n"] >= min_n, pooled)
    return np.maximum(pd.Series(grade).map(f).fillna(pooled).to_numpy(float), 1.0)


def book_values(result: ReplayResult, data: ReplayData, engine) -> pd.DataFrame:
    """Value of every application at the engine's price and at Lending Club's price, as of the snapshot.

    Realised cash flows to the snapshot plus the expected value of balances still open. The open balances
    are valued two ways: at the PD each loan was booked at ("booked PD"), and at that PD times the book's own
    actual / expected charge-offs to date by grade ("experience-adjusted", the headline): a lender valuing a
    book whose loans default 1.5x the model would not carry the remainder at the model PD.
    """
    a = result.apps
    rows = a["row"].to_numpy()
    out = data.outcome.loc[rows].reset_index(drop=True)
    lgd, fb = engine.lgd, engine.f_by_band
    eng_rate = a["rate"].astype(float).to_numpy()
    approve = a["decision"].eq("approve").to_numpy()
    pd_e = a["pd"].astype(float).fillna(0.15).to_numpy()
    pd_lc = a["ref_pd"].astype(float).fillna(pd.Series(pd_e)).to_numpy()
    st = state_as_of(data.raw.loc[rows].reset_index(drop=True), SNAPSHOT, data.dates.loc[rows].reset_index(drop=True))
    cum = cumulative_charge_off_share(fb)
    co = out["state"].eq("charged_off").to_numpy()
    exp_e = expected_charged_off(pd_e, st["mob"], cum)
    exp_lc = expected_charged_off(pd_lc, st["mob"], cum)
    f_e = _experience_factor(co, exp_e, a["grade"], a["won"])
    f_lc = _experience_factor(co, exp_lc, a["grade"], a["valid"])
    vals = {}
    for key, amount, rate, p, f in (("engine", a["loan_amnt"].to_numpy(), np.where(approve, eng_rate, a["lc_rate"]), pd_e, f_e),
                                    ("lc", a["funded_amnt"].to_numpy(), a["lc_rate"].to_numpy(), pd_lc, f_lc)):
        booked = path_npv(amount, rate, a["cof"].to_numpy(), out, p, lgd, fb, g_t=engine.g_t)
        adjusted = path_npv(amount, rate, a["cof"].to_numpy(), out, np.minimum(p * f, 0.99), lgd, fb, g_t=engine.g_t)
        vals.update({f"npv_{key}": adjusted["npv"].to_numpy(), f"npv_{key}_booked_pd": booked["npv"].to_numpy(),
                     f"npv_{key}_to_date": booked["npv_to_date"].to_numpy(), f"experience_factor_{key}": f})
    return pd.DataFrame({
        "state": out["state"].to_numpy(), "charged_off": co, "mob": st["mob"].to_numpy(), **vals,
        "exp_co_engine": exp_e,
        "exp_co_model": expected_charged_off(a["pd_model"].astype(float).fillna(0.15).to_numpy(), st["mob"], cum),
        "exp_co_lc": exp_lc,
    })


def scorecard(result: ReplayResult, values: pd.DataFrame) -> pd.DataFrame:
    """Books by vintage year: Lending Club's whole book, the Stage 3 policy at Lending Club's price, and the
    engine's competitive book (headline and smooth take-up)."""
    a = result.apps.join(values)
    a["year"] = a["month"].dt.year
    books = {
        "Lending Club book": (np.ones(len(a)), "lc"),
        "Stage 3 policy at Lending Club's price": (a["ref_decision"].eq("approve").to_numpy(float), "lc"),
        "Engine, competitive (headline: cheaper offer wins)": (a["won"].to_numpy(float), "engine"),
    }
    for s in result.config.take_up_scales:
        books[f"Engine, competitive (smooth take-up, scale {s:g} pts)"] = (a[f"take_up_{s:g}"].to_numpy(float), "engine")
    rows = []
    for name, (w, price) in books.items():
        for year, g in list(a.groupby("year")) + [("2016-18", a)]:
            ww = w[g.index]
            if ww.sum() == 0:
                continue
            amt = g["loan_amnt"] if price == "engine" else g["funded_amnt"]
            rate = (g["rate"].astype(float) if price == "engine" else g["lc_rate"]).fillna(0.0)
            exp = g[f"exp_co_{price}"]
            ae = actual_vs_expected(g["charged_off"] * ww, exp * ww)
            rows.append({"book": name, "vintage": year, "loans": ww.sum(), "funded_$m": (ww * amt).sum() / 1e6,
                         "mean_rate": np.average(rate, weights=ww),
                         "mean_pd": np.average(g["pd" if price == "engine" else "ref_pd"].astype(float).fillna(0), weights=ww),
                         "mean_pd_model": np.average(g["pd_model" if price == "engine" else "ref_pd"].astype(float).fillna(0),
                                                     weights=ww),
                         "charged_off_to_date": np.average(g["charged_off"], weights=ww),
                         "ae_at_snapshot": ae["ae"], "ae_lo": ae["lo"], "ae_hi": ae["hi"],
                         "npv_to_date_$m": (ww * g[f"npv_{price}_to_date"]).sum() / 1e6,
                         "npv_booked_pd_$m": (ww * g[f"npv_{price}_booked_pd"]).sum() / 1e6,
                         "npv_$m": (ww * g[f"npv_{price}"]).sum() / 1e6})
    return pd.DataFrame(rows)


def winners_curse(result: ReplayResult, values: pd.DataFrame) -> pd.DataFrame:
    """Engine-approved applications, won vs lost to Lending Club, by grade: does the model's PD hold up on the
    loans the engine wins? A/E at the snapshot at equal age (95% intervals), on the model PD (before any
    overlay) and on the decision PD."""
    a = result.apps.join(values)
    a = a[a["decision"].eq("approve")]
    a = a.assign(grade_all="all")

    def row(g, grade, won):
        m = actual_vs_expected(g["charged_off"], g["exp_co_model"])
        d = actual_vs_expected(g["charged_off"], g["exp_co_engine"])
        return {"grade": grade, "outcome": "won" if won else "lost to Lending Club", "loans": len(g),
                "engine_rate": g["rate"].astype(float).mean(), "lc_rate": g["lc_rate"].mean(),
                "model_pd": g["pd_model"].astype(float).mean(), "charged_off_to_date": g["charged_off"].mean(),
                "ae": m["ae"], "ae_lo": m["lo"], "ae_hi": m["hi"], "ae_decision_pd": d["ae"]}
    rows = [row(g, grade, won) for (grade, won), g in a.groupby(["grade", "won"])]
    rows += [row(g, "all", won) for won, g in a.groupby("won")]
    return pd.DataFrame(rows)
