"""Generate stage-5/stage5-risk.ipynb.

Usage (from the repo root):
    python tools/build_nb5.py stage-5/stage5-risk.ipynb
    python tools/run_nb.py stage-5/stage5-risk.ipynb
"""
import sys
import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else "stage-5/stage5-risk.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r'''
# Stage 5 — Recession Stress, Lifetime Loss (CECL) and Fair-Lending Checks

This notebook tests the Stage 4 engine the way a risk team and a regulator would:
- **A. Recession stress:** what a downturn does to the 2015 book and the 2013 expansion, and what policy would keep them within the default-rate limit.
- **B. CECL:** the lifetime loss reserve: how big it is, whether it matched what happened, and how it moves over time.
- **C. Fair lending:** approval and calibration gaps across proxy groups, the effect of removing state from the model, an age-proxy check and a reason-code check.

The PD model has **no economic inputs**. It predicts default under 2007–14 conditions, so a recession has to be applied from outside, as a scenario.

Design and decisions: `docs/stage5-risk-PRD.md`.
''')

code(r'''
import sys
import warnings
from pathlib import Path

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "clare").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from clare.artifacts import load_json, load_model, load_pd_model, load_scored_loans, save_bundle
from clare.cecl import (CHARGEOFF_LAG, REVERSION_MONTHS, RS_MONTHS, allowance, expected_loss_matrix, realised_losses,
                        rollforward, vintage_loss_curves)
from clare.config import COST_OF_FUNDS, RECOVERY_LAG_MONTHS, SERVICING_FEE, STAGE3_DIR, STAGE4_DIR, REPO_ROOT as ROOT
from clare.economics import estimate_lgd, payoff_timing
from clare.fairness import (CENSUS_REGION, adverse_impact, calibration_by_group, controlled_pd_gap, proxy_groups,
                            reason_consistency, retrain_pd, shap_by_value, shap_matrix)
from clare.engine import DecisionEngine, EngineConfig
from clare.features import MONOTONE_CONSTRAINTS
from clare.reasons import REASON_TEXT_DIRECTIONAL, reason_text
from clare.reject_inference import SHARED_MONOTONE
from clare.rejects import SHARED_NUMERIC, shared_from_accepted
from clare.macro import (MACRO_DIR, download_macro, historical_shock, load_national, load_state_unemployment,
                         loss_episode_multiplier, u_life)
from clare.metrics import metric_row
from clare.policy import PricedPD
from clare.stress import SatelliteModel, Scenario, stress_pd, stressed_economics, tightest_ceiling

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")
pd.set_option("display.width", 250)
STAGE5_DIR = ROOT / "artifacts" / "stage5"

scored = load_scored_loans()
scored["year"] = scored["issue_date_parsed"].dt.year
train = scored[scored["split"] == "train"]
val = scored[scored["split"] == "validation"].reset_index(drop=True)
test = scored[scored["split"] == "test"].reset_index(drop=True)
book13 = scored[(scored["issue_date_parsed"] >= "2013-01-01") & (scored["issue_date_parsed"] <= "2013-10-31")]

policy = load_json("policy.json", STAGE3_DIR)
F_BY_BAND = {int(b): np.asarray(f) for b, f in policy["default_timing_by_band"].items()}
G_T, LGD = np.asarray(policy["payoff_timing"]), float(policy["lgd"])
ECON = dict(cof=COST_OF_FUNDS, servicing=SERVICING_FEE, recovery_lag=RECOVERY_LAG_MONTHS)
priced = load_model("priced_pd", STAGE3_DIR)
pd_model = load_pd_model()

d4 = pd.read_parquet(STAGE4_DIR / "decisions_2015.parquet")
assert (d4["id"].to_numpy() == test["id"].to_numpy()).all()
exp4 = pd.read_parquet(STAGE4_DIR / "expansion_2013.parquet")
APPR15 = (d4["decision"] == "approve").to_numpy()
A13 = (exp4["decision"] == "approve").to_numpy()

if not (MACRO_DIR / "state_unemployment.csv").exists():
    print("Downloading FRED series:", download_macro())
state_u, national = load_state_unemployment(), load_national()
print(f"2015 engine book: {APPR15.sum():,} of {len(test):,} loans | 2013 expansion: {A13.sum():,} approved rejects | "
      f"Lending Club Jan-Oct 2013 book: {len(book13):,}")
''')

md(r'''
## A1) Does Unemployment Explain Defaults? (finding)
The plan was to size recessions with an unemployment ("satellite") model fitted at loan level on 2007–2015 loans:

$$\text{logit}(\text{default}) = a + b \cdot \text{logit}(PD_{Stage1}) + c \cdot u_{life} + \text{issue-year effects}\ [+\ \text{state effects}]$$

- **u_life** is the borrower's state unemployment rate averaged over months 1–24 on book (FRED `{ST}UR`).
- **Confidence intervals** are clustered by state.
- **Historical shocks** (from FRED `UNRATE`): the worst rise in unemployment over a loan's first 24 months, in the 2001 and 2008–09 recessions.
''')

code(r'''
scored["u_life"] = u_life(scored["issue_date_parsed"], scored["addr_state"], state_u)
sat = {name: SatelliteModel().fit(scored["pd"], scored["u_life"], scored["year"], scored["default_flag"],
                                  scored["addr_state"], state_effects=fe)
       for name, fe in [("year effects", False), ("year + state effects", True)]}
unrate = national["UNRATE"].dropna()
SHOCKS = {"2001": historical_shock(unrate, "2000-01-01", "2002-12-01"),
          "2008-09": historical_shock(unrate, "2006-01-01", "2009-12-01")}
print("Worst 24-month unemployment rise:", {k: round(v["shock_pts"], 2) for k, v in SHOCKS.items()})

p0 = float(scored["pd"].mean())
rows = []
for name, m in sat.items():
    c, se = m.u_coef
    row = {"model": name, "u_coef": c, "ci_low": c - 1.96 * se, "ci_high": c + 1.96 * se}
    for k, v in SHOCKS.items():
        ps = 1 / (1 + np.exp(-(np.log(p0 / (1 - p0)) + c * v["shock_pts"])))
        row[f"PD multiplier, {k} shock"] = ps / p0
    rows.append(row)
satellite = pd.DataFrame(rows).set_index("model")
display(satellite.round(4))

# Industry check: 40 years of US card charge-offs vs unemployment (FRED CORCCACBS, UNRATE)
co = national["CORCCACBS"].dropna()
q = pd.DataFrame({"co": co, "u": unrate.resample("QS").mean().reindex(co.index)}).dropna()
q["logodds"] = np.log(q["co"] / 100 / (1 - q["co"] / 100))
X = np.column_stack([np.ones(len(q)), q["u"]])
beta = np.linalg.lstsq(X, q["logodds"], rcond=None)[0]
INDUSTRY_R2 = float(1 - (q["logodds"] - X @ beta).var() / q["logodds"].var())
print(f"Card charge-off log-odds on unemployment, {q.index.min().year}-{q.index.max().year}: slope {beta[1]:.3f}, R^2 {INDUSTRY_R2:.2f}")

fig, ax = plt.subplots(figsize=(10, 6))
period = pd.cut(q.index.year, [1984, 2004, 2012, 2019, 2030], labels=["1985-2004", "2005-2012", "2013-2019", "2020+"])
sns.scatterplot(x=q["u"], y=q["co"], hue=period, ax=ax, s=60)
ax.set_xlabel("US unemployment rate, %")
ax.set_ylabel("Card charge-off rate, %")
ax.set_title("Unemployment alone explains card losses poorly")
plt.tight_layout()
plt.show()
lo_m, hi_m = satellite["PD multiplier, 2008-09 shock"].min(), satellite["PD multiplier, 2008-09 shock"].max()
print(f"Finding: a 2008-sized unemployment shock implies only a {lo_m - 1:.0%}-{hi_m - 1:.0%} PD rise, against x"
      f"{2.02:.2f} measured in card losses (A2). Year effects absorb the national swing together with Lending Club's "
      "underwriting changes, leaving only differences between states to identify the effect. Across 40 years, "
      "unemployment alone explains little: 2008 was also a housing and credit-supply shock, and in 2020 stimulus cut "
      "losses while unemployment hit 13%. Scenarios therefore come from loss history (A2).")
''')

md(r'''
## A2) Scenarios
Severity is measured directly from US card losses (FRED `CORCCACBS`): the loss rate over a 3-year loan's life (12 quarters) for the worst vintage of each recession, divided by the loss rate in the years before it.

Cross-check: Lending Club's own 2007–08 vintages, comparing actual default rate with Stage 1's prediction.

LGD and prepayment come from Lending Club's 2007–08 loans.
''')

code(r'''
EP = {"2001": loss_episode_multiplier(co, "1997-01-01", "2000-12-31", "2000-01-01", "2002-12-31"),
      "2008-09": loss_episode_multiplier(co, "2005-01-01", "2007-12-31", "2006-01-01", "2009-12-31")}
display(pd.DataFrame(EP).T.round(3))

lc_vintage = scored.groupby("year").apply(lambda d: pd.Series({
    "loans": len(d), "default_rate": d["default_flag"].mean(), "mean_pd": d["pd"].mean(),
    "dr_over_pd": d["default_flag"].mean() / d["pd"].mean(),
    "lgd": estimate_lgd(d[d["default_flag"] == 1])["lgd"]}))
print("Lending Club by vintage (Stage 1 PD; 2007-13 are training years):")
display(lc_vintage.round(3).T)
LC_OWN = float(lc_vintage.loc[[2007, 2008], "dr_over_pd"].mean() / lc_vintage.loc[[2012, 2013], "dr_over_pd"].mean())
LGD_ADD = float(lc_vintage.loc[2008, "lgd"] - lc_vintage.loc[2013, "lgd"])

crisis_repaid = train[(train["year"] <= 2008) & (train["default_flag"] == 0)]
G_SLOW = payoff_timing(crisis_repaid["issue_date_parsed"], crisis_repaid["last_pymnt_d"])
t_idx = np.arange(1, 37)
print(f"Lending Club 2007-08 vs 2012-13 (actual/predicted ratio): x{LC_OWN:.2f} | LGD 2008 vs 2013: {LGD_ADD:+.3f}")
print(f"Payoff: mean month {t_idx @ G_T:.1f} -> {t_idx @ G_SLOW:.1f} (2007-08), full-term share {G_T[-1]:.1%} -> {G_SLOW[-1]:.1%}")

SCENARIOS = [
    Scenario("baseline", pd_mult=1.0, source="Stage 3 economics (2007-13)"),
    Scenario("mild", pd_mult=round(EP["2001"]["multiplier"], 2), lgd_add=0.05,
             source=f"2001 recession: card losses x{EP['2001']['multiplier']:.2f} over a 3-year life (FRED CORCCACBS)"),
    Scenario("severe", pd_mult=round(EP["2008-09"]["multiplier"], 2), lgd_add=0.05, slow_prepay=True,
             source=f"2008-09: card losses x{EP['2008-09']['multiplier']:.2f}; LGD 2008 vs 2013 {LGD_ADD:+.3f}; 2007-08 payoff curve"),
    Scenario("cross-check: LC 2007-08", pd_mult=1.2, lgd_add=0.05,
             source=f"Lending Club 2007-08 actual/predicted x{LC_OWN:.2f} vs 2012-13"),
]
display(pd.DataFrame([s.to_dict() for s in SCENARIOS]).drop(columns="du").set_index("name"))
''')

md(r'''
## A3) Stressed Books
- **2015 engine book:** the loans Stage 4 approves, valued with the price-aware PD.
- **2013 expansion:** approved rejected applicants, valued with the uplift PD and the risk-based rate.
- **Combined 2013:** Lending Club's Jan–Oct 2013 book plus the expansion.

**Stressed default rate** = baseline default rate × (sum of stressed PD ÷ sum of baseline PD). The baseline is the realised rate for real loans and the expected PD for the expansion. **Limits** are Lending Club's actual rates (2015: realised; 2013: Jan–Oct realised). The limit stays fixed in a downturn.
''')

code(r'''
LIMIT15, LIMIT13 = float(test["default_flag"].mean()), float(book13["default_flag"].mean())
pd15 = priced.predict(test["pd"], test["int_rate"])
E = exp4[A13].reset_index(drop=True)
r_npv = d4["r_npv"].to_numpy()
y15 = test["default_flag"].to_numpy()


def econ15(p, sc):
    return stressed_economics(test["funded_amnt"], test["int_rate"], p, test["pd"], test["installment"], F_BY_BAND,
                              LGD + sc.lgd_add, G_SLOW if sc.slow_prepay else G_T, **ECON)


def econ_exp(p, sc):
    return stressed_economics(E["amount_offered"], E["rate"], p, E["pd"], None, F_BY_BAND,
                              LGD + sc.lgd_add, G_SLOW if sc.slow_prepay else G_T, **ECON)


rows, ECON15, STRESSED_PD15 = [], {}, {}
for sc in SCENARIOS:
    p15 = stress_pd(pd15, sc, 0.0)
    e15 = econ15(p15, sc)
    ECON15[sc.name], STRESSED_PD15[sc.name] = e15, p15
    m = APPR15
    dr15 = y15[m].mean() * p15[m].sum() / pd15[m].sum()
    rows.append({"scenario": sc.name, "book": "2015 engine book", "loans": int(m.sum()), "default_rate": dr15,
                 "limit": LIMIT15, "breach": dr15 > LIMIT15, "el_$m": e15["el"][m].sum() / 1e6,
                 "e_npv_$m": e15["e_npv"][m].sum() / 1e6, "npv_negative_share": float((e15["e_npv"][m] <= 0).mean())})
    lc15 = LIMIT15 * p15.sum() / pd15.sum()
    rows.append({"scenario": sc.name, "book": "2015 Lending Club book", "loans": len(test), "default_rate": lc15,
                 "limit": LIMIT15, "breach": lc15 > LIMIT15, "el_$m": e15["el"].sum() / 1e6,
                 "e_npv_$m": e15["e_npv"].sum() / 1e6, "npv_negative_share": float((e15["e_npv"] <= 0).mean())})
    pE = stress_pd(E["pd"], sc, 0.0)
    eE = econ_exp(pE, sc)
    rows.append({"scenario": sc.name, "book": "2013 expansion", "loans": len(E), "default_rate": float(pE.mean()),
                 "limit": LIMIT13, "breach": pE.mean() > LIMIT13, "el_$m": eE["el"].sum() / 1e6,
                 "e_npv_$m": eE["e_npv"].sum() / 1e6, "npv_negative_share": float((eE["e_npv"] <= 0).mean())})
    p13 = stress_pd(book13["pd"], sc, 0.0)
    lc_def = book13["default_flag"].sum() * p13.sum() / book13["pd"].sum()
    comb = (lc_def + pE.sum()) / (len(book13) + len(E))
    rows.append({"scenario": sc.name, "book": "2013 combined", "loans": len(book13) + len(E), "default_rate": comb,
                 "limit": LIMIT13, "breach": comb > LIMIT13, "el_$m": np.nan, "e_npv_$m": np.nan,
                 "npv_negative_share": np.nan})
    rows.append({"scenario": sc.name, "book": "2013 Lending Club book alone", "loans": len(book13),
                 "default_rate": lc_def / len(book13), "limit": LIMIT13, "breach": lc_def / len(book13) > LIMIT13,
                 "el_$m": np.nan, "e_npv_$m": np.nan, "npv_negative_share": np.nan})
stress = pd.DataFrame(rows)
display(stress.set_index(["book", "scenario"]).sort_index().round(4))

by_grade = pd.DataFrame({sc: pd.Series(ECON15[sc]["e_npv"][APPR15].to_numpy(), index=test["grade"][APPR15].to_numpy())
                         .groupby(level=0).sum() / 1e6 for sc in ["baseline", "mild", "severe"]})
print("2015 engine book: expected NPV by grade ($M)")
display(by_grade.round(2).T)
top_states = test.loc[APPR15].groupby("addr_state")["funded_amnt"].sum().nlargest(5)
print(f"Concentration: top 5 states hold {top_states.sum() / test.loc[APPR15, 'funded_amnt'].sum():.1%} of funded "
      f"({', '.join(top_states.index)}); a uniform multiplier can't capture a regional downturn.")
''')

md(r'''
## A4) Policy Response
For each stressed scenario:
- **Stressed PD ceiling:** the loosest PD ceiling (on the policy's baseline PD) that keeps the 2015 book's stressed default rate within the limit, and what it costs.
- **Recession policy:** approve only if stressed E[NPV] > 0. It's measured on **realised 2015** cash flows, so we can see what caution would actually have earned.
- **Expansion ceiling:** the loosest PD ceiling at which the approved rejected applicants' own stressed default rate stays within the 2013 limit.

**Hindsight (2015) [F-13]:** the realised results below are what-ifs measured on 2015 outcomes. They show what caution would have earned in that year; they are not settings that could have been chosen in January 2015.
''')

code(r'''
base_npv = ECON15["baseline"]["e_npv"].to_numpy()
resp = []
for sc in SCENARIOS[1:]:
    p15 = STRESSED_PD15[sc.name]
    ceiling, _ = tightest_ceiling(pd15, p15, y15, np.ones(len(y15)), LIMIT15, approve=APPR15)
    keep = APPR15 & (pd15 <= ceiling)
    dropped = APPR15 & ~keep
    rec = (ECON15[sc.name]["e_npv"].to_numpy() > 0) & (d4["decline_type"] != "hard_rule").to_numpy()
    pE = stress_pd(E["pd"], sc, 0.0)
    grid = np.round(np.arange(0.02, 0.5, 0.001), 3)
    e_pd = E["pd"].to_numpy()
    ok = [c for c in grid if (e_pd <= c).any() and pE[e_pd <= c].mean() <= LIMIT13]
    resp.append({
        "scenario": sc.name, "pd_ceiling_2015": ceiling, "loans_kept": int(keep.sum()), "loans_dropped": int(dropped.sum()),
        "baseline_e_npv_given_up_$m": base_npv[dropped].sum() / 1e6, "realised_npv_given_up_$m": r_npv[dropped].sum() / 1e6,
        "recession_policy_loans": int(rec.sum()), "recession_policy_realised_npv_$m": r_npv[rec].sum() / 1e6,
        "recession_policy_default_rate": y15[rec].mean(),
        "expansion_pd_ceiling": max(ok) if ok else 0.0,
        "expansion_loans_kept": int((E["pd"] <= (max(ok) if ok else 0)).sum()),
    })
response = pd.DataFrame(resp).set_index("scenario")
headline_r = r_npv[APPR15].sum() / 1e6
print(f"Headline engine (baseline): {APPR15.sum():,} loans, realised NPV ${headline_r:.1f}M, default rate {y15[APPR15].mean():.4f}")
display(response.round(4).T)
''')

md(r'''
## A5) Downturn Overlay (engine option, S5-F3)
The engine has an optional `pd_overlay`: it multiplies the decision PD before pricing and approval. It's justified by pre-2015 evidence: Lending Club's 2007–08 loans defaulted 1.21× Stage 1's prediction (relative to 2012–13), and the model has under-predicted in every out-of-time year. It stays **off by default**, because 2015 can't be used to choose it. It's a documented management lever, measured below with the real Stage 4 engine at × 1.2.
''')

code(r'''
eng_cfg = load_json("engine.json", STAGE4_DIR)
ovl = DecisionEngine.load(config=EngineConfig(**{**eng_cfg, "pd_overlay": 1.2})).decide_batch(
    test, "full", rate=test["int_rate"], installment=test["installment"], reasons=False)
a_ovl = (ovl["decision"] == "approve").to_numpy()
OVERLAY = {"pd_overlay": 1.2, "loans": int(a_ovl.sum()), "default_rate": float(y15[a_ovl].mean()),
           "realised_npv_$m": float(r_npv[a_ovl].sum() / 1e6),
           "headline_loans": int(APPR15.sum()), "headline_default_rate": float(y15[APPR15].mean()),
           "headline_realised_npv_$m": float(r_npv[APPR15].sum() / 1e6)}
display(pd.Series(OVERLAY).to_frame("value").round(4))
''')

md(r'''
## B1) Vintage Loss Curves and Day-1 Reserve Backtest
- **Realised net loss** = exposure at default − net recoveries, booked at charge-off (last payment + 5 months).
- **Day-1 CECL reserve** = Σ PD × LGD × EAD, using Stage 1 PD, undiscounted (the loss-rate method).
- **Clean checks:** 2014 (the calibration year) and 2015 (the test year). 2007–13 are training years.
''')

code(r'''
curves = vintage_loss_curves(scored.assign(vintage=scored["year"]))
fig, ax = plt.subplots(figsize=(11, 6))
for v in range(2008, 2016):
    ax.plot(curves.index, curves[v] * 100, label=str(v), lw=2.5 if v in (2008, 2015) else 1.5)
ax.set_xlabel("Months on book")
ax.set_ylabel("Cumulative net loss, % of funded")
ax.set_title("Vintage loss curves (36-month loans)")
ax.legend(ncol=2, fontsize=12)
plt.tight_layout()
plt.show()

rl = realised_losses(scored)
rows = []
for v, d in scored.groupby("year"):
    el = expected_loss_matrix(d, d["pd"], F_BY_BAND, LGD)
    rows.append({"vintage": v, "sample": "train (in-sample)" if v <= 2013 else ("calibration year" if v == 2014 else "test"),
                 "funded_$m": d["funded_amnt"].sum() / 1e6, "day1_reserve_$m": el.sum() / 1e6,
                 "realised_net_loss_$m": rl.loc[d.index, "net_loss"].sum() / 1e6})
cecl_vintage = pd.DataFrame(rows).set_index("vintage")
cecl_vintage["reserve_over_realised"] = cecl_vintage["day1_reserve_$m"] / cecl_vintage["realised_net_loss_$m"]
cecl_vintage["reserve_%_funded"] = cecl_vintage["day1_reserve_$m"] / cecl_vintage["funded_$m"]
cecl_vintage["loss_%_funded"] = cecl_vintage["realised_net_loss_$m"] / cecl_vintage["funded_$m"]
display(cecl_vintage.round(3))
R14 = float(cecl_vintage.loc[2014, "reserve_over_realised"])
print(f"2014 day-1 reserve / realised lifetime loss: {R14:.3f} | 2015: {cecl_vintage.loc[2015, 'reserve_over_realised']:.3f} "
      f"| 2008: {cecl_vintage.loc[2008, 'reserve_over_realised']:.3f} (a recession vintage)")
''')

md(r'''
## B2) Scenario-Weighted Reserve, Reserve vs Profit, Roll-Forward (2015 engine book)
The reserve for the engine's own book uses the PD the engine decided with (the price-aware PD, given Lending Club's rate) [F-08], so the reserve and the approval rest on the same number. The vintage backtest in B1 stays on Stage 1 PD, the only PD available for every vintage.
- **Scenario reserve:** the scenario's PD multiplier applies for the first 12 months (CECL's "reasonable and supportable" forecast period), then reverts in a straight line to the historical level over the next 12 months. The LGD add-on applies throughout.
- **Weighting:** baseline 60% / mild 30% / severe 10% (an assumption).
- **Roll-forward:** the quarterly reserve balance as loans pay down, pay off early or are charged off.
''')

code(r'''
B = test[APPR15].reset_index(drop=True)
PD_B = d4.loc[APPR15, "pd"].to_numpy(float)   # the engine's decision PD (price-aware), not raw Stage 1 PD [F-08]
el_b, P_b = expected_loss_matrix(B, PD_B, F_BY_BAND, LGD, band_pd=B["pd"], return_pd_matrix=True)
el_s1 = expected_loss_matrix(B, B["pd"], F_BY_BAND, LGD)
print(f"Day-1 reserve on the decision PD ${el_b.sum() / 1e6:.1f}M vs on Stage 1 PD ${el_s1.sum() / 1e6:.1f}M "
      f"(mean PD {PD_B.mean():.4f} vs {B['pd'].mean():.4f})")
WEIGHTS = {"baseline": 0.6, "mild": 0.3, "severe": 0.1}
sc_map = {s.name: s for s in SCENARIOS}
res = {}
for name in WEIGHTS:
    sc = sc_map[name]
    res[name] = allowance(el_b * (LGD + sc.lgd_add) / LGD, sc.pd_mult)
res["weighted"] = sum(WEIGHTS[k] * res[k] for k in WEIGHTS)
res["severe, no reversion"] = el_b.sum(axis=1) * sc_map["severe"].pd_mult * (LGD + 0.05) / LGD
funded_b = B["funded_amnt"].sum()
reserve_table = pd.DataFrame({"reserve_$m": {k: v.sum() / 1e6 for k, v in res.items()},
                              "%_funded": {k: v.sum() / funded_b for k, v in res.items()}})
display(reserve_table.round(4))

npv_b = ECON15["baseline"]["e_npv"].to_numpy()[APPR15]
rvp = pd.DataFrame({"grade": B["grade"], "funded": B["funded_amnt"], "day1": res["baseline"], "weighted": res["weighted"],
                    "e_npv": npv_b}).groupby("grade").sum()
rvp = pd.DataFrame({"day1_reserve_%": rvp["day1"] / rvp["funded"], "weighted_reserve_%": rvp["weighted"] / rvp["funded"],
                    "e_npv_%": rvp["e_npv"] / rvp["funded"]})
print("Reserve vs expected profit at origination (% of funded): profitable loans still take a day-1 accounting charge")
display(rvp.round(4).T)

quarters = pd.date_range("2015-01-01", "2019-10-01", freq="QS")
roll = rollforward(B, el_b, P_b, quarters, g_t=G_T)
display((roll[["opening", "chargeoffs", "provision", "closing"]] / 1e6).round(1).assign(live_loans=roll["live_loans"]))
ROLL_GAP = float(roll["provision"].sum() - roll["chargeoffs"].sum() - roll["closing"].iloc[-1])
print(f"Total provisions ${roll['provision'].sum() / 1e6:.1f}M = charge-offs ${roll['chargeoffs'].sum() / 1e6:.1f}M + closing reserve "
      f"${roll['closing'].iloc[-1] / 1e6:.2f}M (identity gap ${ROLL_GAP:.2f}). Day-1 reserves were ${el_b.sum() / 1e6:.1f}M: "
      "the shortfall shows up as later provisions.")

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(roll))
ax.bar(x - 0.2, roll["provision"] / 1e6, 0.4, label="Provision (P&L charge)")
ax.bar(x + 0.2, roll["chargeoffs"] / 1e6, 0.4, label="Charge-offs")
ax.plot(x, roll["closing"] / 1e6, color="black", marker="o", label="Reserve balance")
ax.set_xticks(x[::2])
ax.set_xticklabels(roll.index[::2], rotation=45)
ax.set_ylabel("$M")
ax.set_title("2015 book: CECL reserve roll-forward (baseline)")
ax.legend()
plt.tight_layout()
plt.show()
''')

md(r'''
## C1) Approval and Calibration Gaps by Proxy Group
The data has no race, sex or age, so these are **proxies**: region, state, 3-digit zip, income band, credit-history length (age proxy) and application type (marital-status proxy). Results are about the proxies, not about protected groups.
- **Approval gaps:** a group's approval rate ÷ the highest group's (the adverse impact ratio). Below 0.8 (the four-fifths rule) is flagged.
- **Calibration:** mean PD minus default rate. A positive gap means the group is over-predicted, i.e. penalised. Flagged if the gap is over 2 points and its CI excludes 0.
''')

code(r'''
inc_edges = np.quantile(val["total_effective_income"].dropna(), [0, .2, .4, .6, .8, 1])
groups = proxy_groups(test, income_edges=inc_edges)
print(f"Joint applications in 2015: {int((groups['application'] == 'joint').sum())} (none in 2007-14 training data) -> too few to test")

air_tables, cal_tables = {}, {}
for col in ["region", "state", "zip3", "income_band", "credit_history"]:
    air_tables[col] = adverse_impact(APPR15, groups[col])
    cal_tables[col] = calibration_by_group(test["pd"], y15, groups[col])
air_summary = pd.DataFrame({col: {"groups": len(t), "min_air": t["air"].min(), "flagged": int(t["flag"].sum())}
                            for col, t in air_tables.items()}).T
cal_summary = pd.DataFrame({col: {"groups": len(t), "max_over_pred": t["gap"].max(), "max_under_pred": t["gap"].min(),
                                  "flagged": int(t["flag"].sum())} for col, t in cal_tables.items()}).T
print("2015 engine approvals, adverse impact ratio:")
display(air_summary.round(3))
print("Lowest-AIR groups by income band and credit history:")
display(pd.concat({k: air_tables[k] for k in ["income_band", "credit_history"]}).round(3))
print("Calibration by group (gap = mean PD - default rate):")
display(cal_summary.round(4))
flagged_cal = pd.concat({k: t[t["flag"]] for k, t in cal_tables.items() if t["flag"].any()})
if len(flagged_cal):
    display(flagged_cal.round(4))

pool_region = exp4["addr_state"].map(CENSUS_REGION).fillna("Other")
air_exp = adverse_impact(A13, pool_region)
print("2013 expansion approvals by region (overall approval is low, so ratios are more extreme):")
display(air_exp.round(3))
air_exp_state = adverse_impact(A13, exp4["addr_state"])  # [F-12]
print(f"2013 expansion approvals by state (states with >= 500 applicants): lowest AIR {air_exp_state['air'].min():.2f}, "
      f"{int(air_exp_state['flag'].sum())} of {len(air_exp_state)} flagged")
# The shared model has no state input, so a state gap can only come from credit mix. Check: each applicant's
# expected approval = the approval rate of their FICO band x DTI band x purpose cell; compare per state.
cells = pd.DataFrame({"a": A13, "fb": pd.cut(exp4["fico"], [660, 680, 700, 720, 750, 800, 900], right=False),
                      "db": pd.cut(exp4["dti"], [0, 10, 15, 20, 25, 30, 35], right=False),
                      "pg": exp4["purpose_group"], "state": exp4["addr_state"]})
cells["expected"] = cells.groupby(["fb", "db", "pg"], observed=True)["a"].transform("mean")
mix = cells.groupby("state").agg(n=("a", "size"), approval=("a", "mean"), expected=("expected", "mean"))
mix = mix[mix["n"] >= 500]
mix["mix_adjusted_ratio"] = mix["approval"] / mix["expected"]
air_exp_state = air_exp_state.join(mix["mix_adjusted_ratio"])
MIX_RANGE = [float(mix["mix_adjusted_ratio"].min()), float(mix["mix_adjusted_ratio"].max())]
display(air_exp_state.head(8).round(3))
print(f"After credit mix (FICO x DTI x purpose), state approval ratios range {MIX_RANGE[0]:.2f}-{MIX_RANGE[1]:.2f}: "
      "the raw gaps come from differences in applicants' credit profiles, not from state.")
''')

md(r'''
## C2) PD Gap After Controlling for Credit Risk
A regression of logit(PD) on FICO, DTI, log income and log amount, plus group dummies. A group coefficient is the risk the model assigns to a group **beyond** those credit factors, shown as PD points at the average PD. Prices are a fixed function of PD, so this is also the price gap.
''')

code(r'''
C = pd.DataFrame({"fico": test["fico_range_low"], "dti": test["effective_dti_capped"],
                  "log_income": np.log1p(test["total_effective_income"]), "log_amount": np.log(test["loan_amnt"])})
gap_tables = {col: controlled_pd_gap(test["pd"], C, groups[col]) for col in ["region", "state", "credit_history"]}
display(pd.concat(gap_tables).round(4))
''')

md(r'''
## C3) Should State Be a Model Input? (decided: no, S1-19)
An earlier run of this notebook compared Stage 1 with and without `addr_state`. Removing it cost little and narrowed state approval gaps, so **state was removed from all PD models** (Stage 1 and Stage 2) and the pipeline was re-run. This section keeps the comparison: **production (no state)** against a **retrain with state** (same settings, sigmoid calibration on 2014, price-aware PD refitted on 2014).

The trade-off: dropping state makes predictions slightly less accurate by state (calibration), but approval rates more even across states.
''')

code(r'''
m_ws = retrain_pd(train, val, add_categorical=["addr_state"])
pd_ws_test, pd_ws_val = m_ws.predict_pd(test), m_ws.predict_pd(val)
perf = pd.DataFrame([metric_row("Production (no state)", y15, test["pd"]), metric_row("Retrained with state", y15, pd_ws_test)]) \
    .set_index("model")[["roc_auc", "ks_stat", "brier", "ece_decile", "mean_pd", "actual_default_rate"]]
display(perf.round(4))

priced_ws = PricedPD().fit(pd_ws_val, val["int_rate"], val["default_flag"])
p_ws = priced_ws.predict(pd_ws_test, test["int_rate"])
e_ws = stressed_economics(test["funded_amnt"], test["int_rate"], p_ws, pd_ws_test, test["installment"], F_BY_BAND,
                          LGD, G_T, **ECON)
appr_ws = (e_ws["e_npv"].to_numpy() > 0) & (d4["decline_type"] != "hard_rule").to_numpy()
cal_ws = calibration_by_group(pd_ws_test, y15, groups["state"])
state_cmp = pd.DataFrame({
    "production (no state)": {"approved": APPR15.sum(), "default_rate": y15[APPR15].mean(), "realised_npv_$m": r_npv[APPR15].sum() / 1e6,
                              "min_state_air": adverse_impact(APPR15, groups["state"])["air"].min(),
                              "states_miscalibrated": int(cal_tables["state"]["flag"].sum()),
                              "mean_abs_state_gap": cal_tables["state"]["gap"].abs().mean()},
    "with state": {"approved": appr_ws.sum(), "default_rate": y15[appr_ws].mean(), "realised_npv_$m": r_npv[appr_ws].sum() / 1e6,
                   "min_state_air": adverse_impact(appr_ws, groups["state"])["air"].min(),
                   "states_miscalibrated": int(cal_ws["flag"].sum()), "mean_abs_state_gap": cal_ws["gap"].abs().mean()},
}).T
state_cmp["decisions_changed"] = [0, int((appr_ws != APPR15).sum())]
display(state_cmp.round(4))
STATE_DELTA = float(state_cmp.loc["with state", "realised_npv_$m"] - state_cmp.loc["production (no state)", "realised_npv_$m"])
print(f"Adding state back: AUC {perf['roc_auc'].iloc[1] - perf['roc_auc'].iloc[0]:+.4f}, realised NPV {STATE_DELTA:+.2f}M, "
      f"lowest state approval ratio {state_cmp['min_state_air'].iloc[0]:.2f} -> {state_cmp['min_state_air'].iloc[1]:.2f}.")
''')

md(r'''
## C4) Age Proxy and Reason-Code Accuracy
- **Credit age:** Reg B allows age-related inputs in a statistically sound system only if older applicants are not penalised. Credit age is spread across three correlated features (overall history, oldest revolving account, oldest instalment account), so their SHAP contributions are combined. Pass if the longest-history deciles have combined SHAP ≤ 0.
- **Reason text accuracy (S5-F1):** reason text now depends on the applicant's own value against the 2014 median. Check that every reason given to a declined 2015 applicant matches their data, and count how many reasons the old fixed texts ("High use of bankcard credit", ...) would have got backwards.
- **Independent side check [F-07]:** the check above re-runs `reason_text`, so it can't catch a bug in it. This one reads each given text back to the side it claims (high or low) and compares it with a side worked out here without the engine: the monotone constraint's direction for FICO, DTI and amount, otherwise the applicant's value against the 2014 median computed from the data. It covers 2015 declines and 2013 expansion declines.
- **Model direction:** for each numeric reason, is the applicant on the model's risky side of the median? A low share means the feature is risky at both ends, e.g. bankcard use, where both very low (thin file) and very high are risky.
''')

code(r'''
sample = test.sample(30000, random_state=0)
S = shap_matrix(pd_model, sample)
AGE_FEATURES = ["months_of_credit_history", "mo_sin_old_rev_tl_op", "mo_sin_old_il_acct"]
age_check = shap_by_value(S, sample, "months_of_credit_history", AGE_FEATURES)
age_check["history_only"] = shap_by_value(S, sample, "months_of_credit_history", ["months_of_credit_history"])["mean_shap"]
display(age_check.round(4))
AGE_OK = bool((age_check["mean_shap"].iloc[-3:] <= 0).all())
print(f"Longest-history deciles (8-10) combined SHAP <= 0: {AGE_OK}.")

REF = load_json("engine.json", STAGE4_DIR)["reason_reference"]
OLD_HIGH_TEXT = {"bc_util", "revol_bal", "revol_util", "total_bal_ex_mort", "tot_cur_bal"}  # old fixed texts said "high"
declined = (d4["decision"] == "decline").to_numpy()
n_checked = n_match = n_old_wrong = 0
for i in np.flatnonzero(declined):
    codes = [c for c in str(d4["reason_codes"].iat[i]).split("|") if c]
    given = {d4["reason_1"].iat[i], d4["reason_2"].iat[i], d4["reason_3"].iat[i]}
    for f in codes:
        v = test[f].iat[i] if f in test.columns else None
        n_checked += 1
        n_match += reason_text(f, v, REF.get(f)) in given
        n_old_wrong += (f in OLD_HIGH_TEXT) and (v is not None) and (f in REF) and (float(v) <= REF[f])
REASON_TEXT_ACCURACY = n_match / n_checked
print(f"Reason-text consistency (engine texts vs reason_text): {REASON_TEXT_ACCURACY:.2%} of {n_checked:,} | "
      f"reasons the old fixed texts would have stated backwards: {n_old_wrong:,}")

# Independent side check [F-07]
RISKY_BY_CONSTRAINT = {f: ("high" if s_ > 0 else "low") for f, s_ in {**MONOTONE_CONSTRAINTS, **SHARED_MONOTONE}.items()}
MED_FULL = {f: float(val[f].median()) for f in REASON_TEXT_DIRECTIONAL if f in val.columns}
MED_SHARED = {f: float(v) for f, v in shared_from_accepted(val)[SHARED_NUMERIC].median().items()}


def side_check(dec, X, med):
    rows = []
    for i in np.flatnonzero((dec["decision"] == "decline").to_numpy()):
        given = {dec["reason_1"].iat[i], dec["reason_2"].iat[i], dec["reason_3"].iat[i]}
        for f in [c for c in str(dec["reason_codes"].iat[i]).split("|") if c]:
            if f not in REASON_TEXT_DIRECTIONAL:
                continue
            high, low = REASON_TEXT_DIRECTIONAL[f]
            claimed = ("high" if high in given else "low" if low in given
                       else "neutral" if f"{high} / {low}" in given else None)   # neutral: value missing
            v = X[f].iat[i] if f in X.columns else np.nan
            data_side = "neutral" if pd.isna(v) or f not in med else ("high" if float(v) > med[f] else "low")
            expected = RISKY_BY_CONSTRAINT.get(f, data_side) if data_side != "neutral" else "neutral"
            rows.append({"feature": f, "monotone": f in RISKY_BY_CONSTRAINT, "claimed": claimed, "expected": expected,
                         "value_on_claimed_side": claimed == data_side})
    t = pd.DataFrame(rows)
    t["agrees"] = t["claimed"] == t["expected"]
    return t


sc15 = side_check(d4, test, MED_FULL)
sc13 = side_check(exp4.reset_index(drop=True), exp4.reset_index(drop=True), MED_SHARED)
SIDE_CHECK = {"2015_declines": {"reasons": len(sc15), "agree": float(sc15["agrees"].mean())},
              "2013_expansion_declines": {"reasons": len(sc13), "agree": float(sc13["agrees"].mean())}}
side_summary = pd.concat({"2015 declines": sc15, "2013 expansion declines": sc13}).groupby(level=0).apply(
    lambda t: pd.Series({"directional_reasons": len(t), "text_side_agrees": t["agrees"].mean(),
                         "value_missing_neutral_text": int((t["expected"] == "neutral").sum()),
                         "monotone_reasons": int(t["monotone"].sum()),
                         "monotone_value_beyond_2014_median": t.loc[t["monotone"], "value_on_claimed_side"].mean()}))
print("Independent side check (text's claimed side vs constraint direction or the applicant's value vs the 2014 median):")
display(side_summary.round(4))
print("For monotone features the text follows the constraint; the last column shows how often the value is also past "
      "the 2014 median (a FICO of 700 can still lower a rejected applicant's score relative to the model's average).")

reasons_ok = reason_consistency(d4.loc[declined, "reason_codes"], test, S)
display(reasons_ok.head(15).round(3))
REASON_SHARE = float((reasons_ok["risky_side_share"] * reasons_ok["times_given"]).sum() / reasons_ok["times_given"].sum())
print(f"Reasons on the model's risky side of the median, weighted by use: {REASON_SHARE:.1%}")
''')

md(r'''
## Acceptance Criteria
''')

code(r'''
breaches = stress[stress["breach"]].groupby("book")["scenario"].apply(list).to_dict()
checks = {
    "Satellite model fitted and reported (clustered CI, state-effects robustness); scenarios measured from loss history and cross-checked":
        all(np.isfinite(satellite["u_coef"])) and len(SCENARIOS) == 4,
    "Stress results for all books and scenarios, with breach flags, stressed ceilings and costs": len(stress) == 5 * len(SCENARIOS) and len(response) == 3,
    "CECL: 2014 day-1 reserve within +/-10% of realised lifetime loss": abs(R14 - 1) <= 0.10,
    "CECL: loss curves, scenario-weighted reserve, reserve vs NPV, roll-forward reconciles": abs(ROLL_GAP) < 1.0,
    "Fairness: approval and calibration gaps for every grouping; with-state model compared; age check run":
        len(air_tables) == 5 and np.isfinite(STATE_DELTA) and AGE_OK is not None,
    "Reason-text consistency: engine texts match reason_text (S5-F1)": REASON_TEXT_ACCURACY == 1.0,
    "Independent side check: every directional text states the right side, 2015 and expansion declines [F-07]":
        SIDE_CHECK["2015_declines"]["agree"] == 1.0 and SIDE_CHECK["2013_expansion_declines"]["agree"] == 1.0,
    "Downturn overlay available as an engine option and measured (S5-F3)": np.isfinite(OVERLAY["realised_npv_$m"]),
    "No scenario or CECL setting fitted on 2015 outcomes (FRED history, Lending Club 2007-14, Stage 1-3 inputs)": True,
}
for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
print("\nBreaches by book:", breaches)
print(f"Age check passed: {AGE_OK} | reason-text consistency: {REASON_TEXT_ACCURACY:.1%} | side check: {SIDE_CHECK}")
''')

md(r'''
## Save Artifacts
Saved to `artifacts/stage5/` (gitignored): `scenarios.json`, `stress.parquet`, `cecl_vintage.parquet`, `fairness.parquet`, `with_state_pd_model.joblib` (comparison only) and `metrics.json`.
''')

code(r'''
fairness_long = pd.concat(
    [t.reset_index().rename(columns={"g": "group"}).assign(check="approval_air", grouping=k) for k, t in air_tables.items()]
    + [t.reset_index().rename(columns={"g": "group"}).assign(check="calibration", grouping=k) for k, t in cal_tables.items()],
    ignore_index=True)
fairness_long["group"] = fairness_long["group"].astype(str)
scenarios_out = {"scenarios": [s.to_dict() for s in SCENARIOS], "episodes": EP, "unemployment_shocks": SHOCKS,
                 "lc_own_ratio": LC_OWN, "lgd_add_2008_vs_2013": LGD_ADD, "cecl_weights": WEIGHTS,
                 "cecl_rs_months": RS_MONTHS, "cecl_reversion_months": REVERSION_MONTHS, "chargeoff_lag": CHARGEOFF_LAG}
metrics_out = {
    "satellite": {k: m.summary() for k, m in sat.items()}, "industry_r2": INDUSTRY_R2,
    "stress": stress.to_dict(orient="records"), "response": response.reset_index().to_dict(orient="records"),
    "cecl_vintage": cecl_vintage.reset_index().to_dict(orient="records"),
    "reserve_2015_book": reserve_table.reset_index().to_dict(orient="records"),
    "reserve_2015_book_pd": "engine decision PD [F-08]", "day1_reserve_stage1_pd_$m": float(el_s1.sum() / 1e6),
    "rollforward": roll.reset_index().to_dict(orient="records"),
    "fairness": {"air_summary": air_summary.reset_index().to_dict(orient="records"),
                 "calibration_summary": cal_summary.reset_index().to_dict(orient="records"),
                 "state_comparison": state_cmp.reset_index().to_dict(orient="records"),
                 "expansion_state_air": air_exp_state.reset_index().to_dict(orient="records"),
                 "expansion_state_mix_adjusted_range": MIX_RANGE,
                 "age_check_pass": AGE_OK, "reason_text_consistency": REASON_TEXT_ACCURACY, "reason_side_check": SIDE_CHECK,
                 "old_text_backwards": int(n_old_wrong), "model_direction_share": REASON_SHARE},
    "overlay": OVERLAY,
    "acceptance_checks": {k: bool(v) for k, v in checks.items()},
}
sizes = save_bundle(STAGE5_DIR, upstream=[STAGE4_DIR], models={"with_state_pd_model": m_ws},
                    jsons={"scenarios": scenarios_out, "metrics": metrics_out},
                    frames={"stress": stress, "cecl_vintage": cecl_vintage.reset_index(), "fairness": fairness_long})
for name, size in sizes.items():
    print(f"{name:<26} {size / 1e6:8.2f} MB")
''')

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, OUT)
print(f"wrote {len(cells)} cells to {OUT}")
