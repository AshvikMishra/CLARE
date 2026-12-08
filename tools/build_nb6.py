"""Generate stage-6/stage6-replay.ipynb.

Usage (from the repo root):
    python tools/build_nb6.py stage-6/stage6-replay.ipynb
    python tools/run_nb.py stage-6/stage6-replay.ipynb
"""
import sys

import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else "stage-6/stage6-replay.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r'''
# Stage 6 — Live Decision Service and Production Replay, 2016–2018

The Stage 4 engine is served through an API (`service/`), and this notebook runs it the way a lender would have from January 2016 to December 2018:
- **every** 36-month loan Lending Club issued in those years (about 990,000) is decided month by month through the service's code path (`clare.serving.decide_raw`), using only what was known that month;
- the engine **competes** with Lending Club: a borrower takes its offer only if it is cheaper than Lending Club's;
- the lender's **funding cost** follows the 3-year Treasury through the Fed's hiking cycle;
- the model is **monitored** monthly, and red flags trigger logged actions: tightening the PD ceiling, an adverse-selection pricing overlay, or a recalibrated challenger that has to pass a promotion test.

Outcomes come from the data snapshot (payments to March 2019): 2016 loans are mostly resolved, 2017 half, 2018 barely started, so later results are early reads.

Design and decisions: `docs/stage6-service-PRD.md`.
''')

code(r'''
import json
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "clare").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from IPython.display import display

from clare.artifacts import save_bundle
from clare.config import STAGE4_DIR, STAGE6_DIR
from clare.engine import DecisionEngine
from clare.market import download_treasury, funding_curve
from clare.monitoring import THRESHOLDS
from clare.performance import SNAPSHOT
from clare.replay import (ReplayConfig, book_values, load_raw, prepare_data, run_replay, scorecard, winners_curse)
from clare.schema import load_schema

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.figsize": (11, 4.2), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2", "font.size": 11,
                     "lines.linewidth": 2})
S1, S2, S3, AXIS, INK2 = "#257de0", "#f47230", "#00b894", "#c2c2c2", "#666666"

engine = DecisionEngine.load(device="cpu")          # checks provenance of the Stage 1-4 artifacts
schema = load_schema(STAGE4_DIR / "schema.json")
''')

md(r'''
## 1. Data

Lending Club's 36-month loans issued 2014–2018, with their raw application fields and their outcomes at the snapshot. 2014–15 loans are not replayed: they are the reference for drift (2014) and the "market data" a lender could see when the replay starts (Lending Club published its loan book).

Every row is validated with the service's validator. Rows that fail are counted as input errors, as a live service would reject them.
''')

code(r'''
t0 = time.time()
raw = load_raw(schema)
data = prepare_data(engine, schema, raw)
print(f"loaded and engineered {len(raw):,} loans in {time.time() - t0:.0f}s")
year = data.issue.dt.year
facts = pd.DataFrame({
    "loans": year.value_counts().sort_index(),
    "failed validation": pd.Series({y: sum(1 for i in data.errors if year[i] == y) for y in range(2014, 2019)}),
})
status = pd.crosstab(year, data.outcome["state"], normalize="index").round(3)
display(facts.join(status))
problems = pd.Series([p for ps in data.errors.values() for p in ps]).str.replace(r"=.*", "", regex=True).value_counts()
print("Validation problems:", problems.head().to_dict())
''')

md(r'''
## 2. Funding cost

Cost of funds = 3-year Treasury (monthly average) + a fixed spread, set so the 2014 average equals the 3% used in Stages 3–5. Each loan is match-funded at its origination month's rate. Rising funding costs raise the engine's risk-based rates (the price must still clear the 4.45% hurdle over funding), which Lending Club, a marketplace funded by investors, did not have to pass through in the same way.
''')

code(r'''
treasury = download_treasury()
funding = funding_curve(treasury)
f = funding.loc["2014":"2018"]
fig, ax = plt.subplots()
ax.plot(f.index, f["cost_of_funds"] * 100, color=S1, label="Cost of funds")
ax.plot(f.index, f["treasury_3y"] * 100, color=S3, label="3-year Treasury")
for s, c in (("cost_of_funds", S1), ("treasury_3y", S3)):
    ax.annotate({"cost_of_funds": "Cost of funds", "treasury_3y": "3-year Treasury"}[s], (f.index[-1], f[s].iat[-1] * 100),
                xytext=(6, 0), textcoords="offset points", va="center", color="#191919", fontsize=10)
ax.axvspan(pd.Timestamp("2016-01-01"), pd.Timestamp("2018-12-01"), color="#f2f2f2", zorder=0)
ax.set_ylabel("% a year"); ax.set_title("Funding cost (replay period shaded)", loc="left")
ax.legend(loc="upper left", frameon=False)
plt.tight_layout(); plt.show()
print(f"spread {funding['spread'].iat[0]:.2%}; cost of funds {f.loc['2016', 'cost_of_funds'].mean():.2%} (2016) -> "
      f"{f.loc['2018', 'cost_of_funds'].mean():.2%} (2018)")
''')

md(r'''
## 3. The replay

`run_replay` loops over the 36 months. Each month it decides the applications at three prices (the engine's own, Lending Club's for the Stage 3 policy, and the challenger's in shadow), applies competition, runs the monitoring checks and the playbook. Thresholds:
''')

code(r'''
print(json.dumps(THRESHOLDS, indent=1))
t0 = time.time()
result = run_replay(engine, schema, data, treasury)
print(f"replayed {len(result.apps):,} applications in {time.time() - t0:.0f}s")
values = book_values(result, data, engine)
m = result.monthly
''')

md(r'''
## 4. Monitoring

Two views of actual vs expected charge-offs at equal age:
- **market**: all Lending Club loans 12–18 months on book, scored by the current champion. It tracks the *model*.
- **own book**: the loans the engine won, at least 6 months on book, against the model PD they were booked at. It tracks the *portfolio*.
''')

code(r'''
def lines(ax, x, series, title, fmt=None, refs=()):
    for label, y, c in series:
        ax.plot(x, y, color=c, label=label)
        last = pd.Series(np.asarray(y, float), index=x).dropna()
        if len(last):
            ax.annotate(label, (last.index[-1], last.iat[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color="#191919")
    for r, ls in refs:
        ax.axhline(r, color=AXIS, lw=1, ls=ls)
    ax.set_title(title, loc="left", fontsize=12)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    if fmt:
        ax.yaxis.set_major_formatter(fmt)

pctf = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
x = m["month"]
fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
lines(axes[0, 0], x, [("Market (model)", m["market_ae_ae"], S1), ("Own book (portfolio)", m["own_ae_ae"], S2)],
      "Actual ÷ expected charge-offs at equal age", refs=[(1, "-"), (0.9, ":"), (1.1, ":"), (1.25, "--")])
axes[0, 0].fill_between(x, m["market_ae_lo"], m["market_ae_hi"], color=S1, alpha=0.15, lw=0)
lines(axes[0, 1], x, [("PD", m["psi_pd"], S1), ("Largest input", m["psi_max_input"], S2)],
      "Population stability vs 2014 (PSI)", refs=[(0.1, ":"), (0.25, "--")])
lines(axes[1, 0], x, [("Lending Club", m["mean_lc_rate"] / 100, S2), ("Engine (approved)", m["mean_engine_rate"] / 100, S1),
                      ("Cost of funds", m["cost_of_funds"], S3)], "Rates", fmt=pctf)
lines(axes[1, 1], x, [("Approved", m["approval_rate"], S1), ("Won", m["win_rate"], S2)],
      "Share of applications approved and won", fmt=pctf)
for ax in axes.flat:
    ax.legend(loc="upper left", frameon=False, fontsize=9)
plt.tight_layout(); plt.show()

status_cols = [c for c in m.columns if c.startswith("status_")]
counts = m[status_cols].apply(lambda s: s.value_counts()).fillna(0).astype(int).T
counts.index = counts.index.str.replace("status_", "")
display(counts)
display(m[["month", "cost_of_funds", "approval_rate", "win_rate", "market_ae_ae", "own_ae_ae", "own_ae_model",
           "new_bookings_expected_dr", "new_bookings_model_pd", "new_bookings_adjusted_dr", "overlay", "ceiling", "actions", "responses"]]
        .set_index("month").round(3))
''')

md(r'''
## 5. Playbook actions and model governance

Every action, with the evidence that triggered it. Challenger reviews follow the promotion test in `clare/challenger.py`: on loans issued after the challenger's fit window, the challenger must be closer to actual/expected = 1 **and** its 95% interval must include 1 (the rule approved in the PRD), with AUC, fairness and the reason side check no worse.
''')

code(r'''
log = pd.DataFrame(result.change_log)
display(log[["month", "type", "from", "to", "evidence"]] if "from" in log else log)
rev = pd.DataFrame([{**{k: r[k] for k in ("month", "challenger", "holdout_loans", "closer_to_one", "interval_includes_one",
                                          "champion_interval_excludes_one", "auc_ok", "fairness_ok", "side_check_ok",
                                          "eligible", "promote")},
                     "champion A/E": r["champion_ae"]["ae"], "challenger A/E": r["challenger_ae"]["ae"],
                     "challenger interval": f"[{r['challenger_ae']['lo']:.3f}, {r['challenger_ae']['hi']:.3f}]"}
                    for r in result.reviews])
display(rev.round(3))
''')

md(r'''
## 6. The winner's curse

The engine approves most applications but **wins** only those where its price is below Lending Club's. Lending Club made every one of these loans, so outcomes exist for won and lost loans alike. If the engine's PD were as good as Lending Club's information, won and lost loans would both run at actual/expected ≈ the market level.
''')

code(r'''
wc = winners_curse(result, values)
display(wc.round(3))
g = wc[wc["grade"] != "all"]
grades = sorted(g["grade"].unique())
fig, ax = plt.subplots(figsize=(11, 4.5))
w = 0.38
for j, (outcome, c, label) in enumerate((("won", S2, "Won by the engine"), ("lost to Lending Club", S1, "Lost to Lending Club"))):
    rows = g[g["outcome"] == outcome].set_index("grade").reindex(grades)
    xs = np.arange(len(grades)) + (j - 0.5) * w
    keep = rows["loans"].fillna(0) >= 500
    ax.bar(xs[keep], rows["ae"][keep], w * 0.92, color=c, label=label, edgecolor="white", linewidth=2)
    ax.errorbar(xs[keep], rows["ae"][keep], yerr=[(rows["ae"] - rows["ae_lo"])[keep], (rows["ae_hi"] - rows["ae"])[keep]],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
ax.axhline(1, color=AXIS, lw=1)
ax.set_xticks(range(len(grades)), grades); ax.set_xlabel("Lending Club grade (groups under 500 loans omitted)")
ax.set_ylabel("actual ÷ expected"); ax.set_title("Charge-offs against the model PD, at the snapshot", loc="left")
ax.legend(frameon=False); plt.tight_layout(); plt.show()
''')

md(r'''
## 7. Books at the snapshot

Value = realised cash flows along each loan's actual path to March 2019, plus the expected value of balances still open (Stage 3 economics on the remaining balance and term). Each loan is discounted at its origination month's cost of funds. A/E is at equal age against the PD each book decided with.

Open balances are valued two ways:
- **booked PD** (`npv_booked_pd_$m`): the PD each loan was priced at;
- **experience-adjusted** (`npv_$m`, the headline): that PD times the book's own actual ÷ expected charge-offs to date, by Lending Club grade. Every book here runs above its PD, and a lender would not carry the remainder of a book defaulting 1.5× the model at the model PD. This matters most for 2018, which is mostly still open.
''')

code(r'''
sc = scorecard(result, values)
display(sc.round(3))
headline = sc[sc["vintage"] == "2016-18"].set_index("book")
display(headline[["loans", "funded_$m", "mean_rate", "mean_pd", "charged_off_to_date", "ae_at_snapshot", "npv_booked_pd_$m",
                  "npv_$m"]].round(3))
''')

md(r'''
## 8. Sensitivities

The same replay with (a) the **relative** promotion rule (promote a challenger that is closer to 1 whenever the champion's interval excludes 1) and (b) **no adverse-selection overlay**. Smooth take-up is in the scorecard above.
''')

code(r'''
sens = {}
for name, cfg in (("relative promotion rule", ReplayConfig(promotion_rule="relative")),
                  ("no overlay", ReplayConfig(overlay=False))):
    t0 = time.time()
    r = run_replay(engine, schema, data, treasury, cfg, progress=lambda *_: None)
    v = book_values(r, data, engine)
    s = scorecard(r, v)
    comp = s[(s["vintage"] == "2016-18") & s["book"].str.startswith("Engine, competitive (headline")].iloc[0]
    sens[name] = {"promotions": [str(a["month"].date()) for a in r.change_log if a["type"] == "promote_challenger"],
                  "overlay_changes": [f"{a['month']:%Y-%m}: {a['to']}" for a in r.change_log if a["type"] == "set_overlay"],
                  "ceiling_changes": [f"{a['month']:%Y-%m}: {a['to']}" for a in r.change_log if a["type"] == "tighten_ceiling"],
                  "months_market_ae_red": int((r.monthly["status_market_ae"] == "red").sum()),
                  "competitive_loans": int(comp["loans"]), "competitive_ae": float(comp["ae_at_snapshot"]),
                  "competitive_npv_$m": float(comp["npv_$m"])}
    print(f"{name}: {time.time() - t0:.0f}s")
base_comp = headline.loc["Engine, competitive (headline: cheaper offer wins)"]
sens["headline (strict rule, overlay on)"] = {
    "promotions": [str(a["month"].date()) for a in result.change_log if a["type"] == "promote_challenger"],
    "overlay_changes": [f"{a['month']:%Y-%m}: {a['to']}" for a in result.change_log if a["type"] == "set_overlay"],
    "ceiling_changes": [f"{a['month']:%Y-%m}: {a['to']}" for a in result.change_log if a["type"] == "tighten_ceiling"],
    "months_market_ae_red": int((m["status_market_ae"] == "red").sum()),
    "competitive_loans": int(base_comp["loans"]), "competitive_ae": float(base_comp["ae_at_snapshot"]),
    "competitive_npv_$m": float(base_comp["npv_$m"])}
sens_df = pd.DataFrame(sens).T
display(sens_df)
''')

md(r'''
## 9. The service

The API calls the same `decide_raw` as the replay. Checks on the 300 raw July-2015 applications saved by Stage 4: the batch endpoint and 300 single requests return exactly the library's decisions, and latency is measured in-process (the load test in `tools/locustfile.py` measures it over HTTP).
''')

code(r'''
from fastapi.testclient import TestClient
from clare.serving import decide_raw
from service.app import app

raw_apps = pd.read_parquet(STAGE4_DIR / "raw_sample_2015.parquet").drop(columns=["id", "issue_d"])
records = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in raw_apps.to_dict("records")]
lib = decide_raw(engine, schema, raw_apps, application_date="2015-07-01")
import contextlib, io
with TestClient(app) as client, contextlib.redirect_stdout(io.StringIO()):     # the app logs one JSON line per request
    api = pd.DataFrame(client.post("/v1/decide/batch", json={"applications": records,
                                                             "application_date": "2015-07-01"}).json()["results"])
    lat, single = [], []
    for a in records:
        t = time.perf_counter()
        r = client.post("/v1/decide", json={"application": a, "application_date": "2015-07-01", "counteroffer": True})
        lat.append(1000 * (time.perf_counter() - t))
        single.append(r.json())
example = next(r for r in single if r["decision"] == "decline" and r["decline_type"] != "hard_rule")
API_MATCH = bool((api["decision"].to_numpy() == lib["decision"].to_numpy()).all()
                 and np.allclose(api["pd"].astype(float), lib["pd"].astype(float), rtol=1e-9)
                 and [r["decision"] for r in single] == lib["decision"].tolist()
                 and np.allclose([r["pd"] for r in single], lib["pd"].astype(float), rtol=1e-9))
LATENCY = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
           "p99_ms": float(np.percentile(lat, 99))}
print(f"API (batch and single) = library on {len(records)} applications: {API_MATCH}; single-decision latency (in-process HTTP): "
      + ", ".join(f"{k} {v:.1f}" for k, v in LATENCY.items()))
print(json.dumps({k: example[k] for k in ("decision", "decline_type", "rate", "pd", "reasons", "counteroffer")}, indent=1, default=str))
print(json.dumps(example["adverse_action_notice"]["principal_reasons"], indent=1))
''')

md(r'''
## 10. Acceptance checks and outputs
''')

code(r'''
apps = result.apps
covered = set(apps["row"]) == set(raw.index[(data.issue >= "2016-01-01") & (data.issue <= "2018-12-01")])
checks = {
    "Replay covers every 2016-18 36-month loan, month by month, through serving.decide_raw": bool(covered) and len(m) == 36,
    "API (batch and single requests) = library on 300 raw applications": API_MATCH,
    "Single-decision p95 latency (in-process HTTP) < 100 ms": LATENCY["p95_ms"] < 100,
    "Winner's curse reported by grade with 95% intervals": {"ae_lo", "ae_hi"} <= set(wc.columns) and len(wc) > 5,
    "Funding cost, repricing and risk-limit check reported monthly": {"cost_of_funds", "mean_engine_rate",
                                                                      "status_appetite"} <= set(m.columns),
    "Every playbook action logged with its evidence": all("evidence" in a for a in result.change_log),
    "Every red flag has a logged response (an action, or the stated 2-month wait)": bool((m["unanswered_red_flags"] == 0).all()),
    "Challenger promotions decided only by the stated test": all(r["promote"] == (r["passes"] and r["eligible"])
                                                                for r in result.reviews),
    "Reason side check 100% every month": bool((m["side_check_agree"] == 1.0).all()),
    "No fairness flag below 0.8 for any region in any month": bool((m["air_min_region"] >= 0.8).all()),
}
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
''')

code(r'''
def records(df):
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m")
    return json.loads(out.to_json(orient="records"))

comp = headline.loc["Engine, competitive (headline: cheaper offer wins)"]
ref = headline.loc["Stage 3 policy at Lending Club's price"]
lcb = headline.loc["Lending Club book"]
won_all = wc[(wc["grade"] == "all") & (wc["outcome"] == "won")].iloc[0]
lost_all = wc[(wc["grade"] == "all") & (wc["outcome"] != "won")].iloc[0]
promos = [a for a in result.change_log if a["type"] == "promote_challenger"]
money = lambda x: f"{'+' if x >= 0 else '−'}${abs(x):.1f}M"      # noqa: E731
summary = {
    "generated": pd.Timestamp.today().strftime("%Y-%m-%d"), "snapshot": str(SNAPSHOT.date()),
    "headline": [
        {"value": f"{won_all['ae']:.2f}× vs {lost_all['ae']:.2f}×", "label": "Charge-offs vs model PD: loans won vs lost to Lending Club",
         "note": "The winner's curse, measured on real outcomes"},
        {"value": money(ref['npv_$m'] - lcb['npv_$m']), "label": "Stage 3 policy at Lending Club's price vs Lending Club's book, 2016–18",
         "note": "Realised to the snapshot plus experience-adjusted value of open balances"},
        {"value": money(comp['npv_$m']), "label": "Engine competing on price, 2016–18 book",
         "note": f"{comp['loans']:,.0f} loans won"},
        {"value": f"{m['cost_of_funds'].iat[0]:.1%} → {m['cost_of_funds'].iat[-1]:.1%}", "label": "Cost of funds, Jan 2016 → Dec 2018",
         "note": "3-year Treasury + fixed spread"},
        {"value": promos[0]["month"].strftime("%b %Y") if promos else "none", "label": "Recalibrated challenger promoted",
         "note": f"{len(result.reviews)} reviews, {sum(r['promote'] for r in result.reviews)} promotion(s)"},
    ],
    "curse_note": (f"All grades: loans the engine won ran at {won_all['ae']:.2f}× the model's expected charge-offs, "
                   f"loans it lost at {lost_all['ae']:.2f}×. Won loans: engine {won_all['engine_rate']:.1f}% vs Lending Club "
                   f"{won_all['lc_rate']:.1f}%."),
    "monthly": records(m.drop(columns=["air_states_below_08"])),
    "change_log": [{**{k: (v.strftime("%Y-%m") if isinstance(v, pd.Timestamp) else v) for k, v in a.items()}} for a in result.change_log],
    "reviews": [{k: (v.strftime("%Y-%m") if isinstance(v, pd.Timestamp) else v) for k, v in r.items()} for r in result.reviews],
    "scorecard": records(sc.assign(vintage=sc["vintage"].astype(str))),
    "winners_curse": records(wc),
    "thresholds": THRESHOLDS,
    "latency": LATENCY,
}
metrics_out = {"replay_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(result.config).items()},
               "funding": {"spread": float(funding["spread"].iat[0]),
                           "cost_of_funds_2016": float(f.loc["2016", "cost_of_funds"].mean()),
                           "cost_of_funds_2018": float(f.loc["2018", "cost_of_funds"].mean())},
               "validation_failures": int(sum(1 for i in data.errors if year[i] >= 2016)),
               "sensitivities": json.loads(sens_df.to_json(orient="index")),
               "latency": LATENCY, "api_matches_library": API_MATCH,
               "acceptance_checks": {k: bool(v) for k, v in checks.items()}}
apps_out = apps.drop(columns=["reason_codes"]).join(values[["state", "charged_off", "npv_engine", "npv_lc",
                                                             "npv_engine_booked_pd", "npv_lc_booked_pd"]])
for c in ("decision", "decline_type", "reason_1", "reason_2", "reason_3", "ref_decision", "shadow_decision"):
    if c in apps_out:
        apps_out[c] = apps_out[c].astype("string")
for c in ("rate", "pd", "pd_model", "e_npv", "ref_pd", "ref_e_npv"):
    apps_out[c] = pd.to_numeric(apps_out[c], errors="coerce")
sizes = save_bundle(STAGE6_DIR, upstream=[STAGE4_DIR], models={"champion_final": result.champion},
                    jsons={"metrics": metrics_out, "stage6_summary": summary, "change_log": summary["change_log"],
                           "reviews": summary["reviews"]},
                    frames={"decisions": apps_out, "monitoring": m.drop(columns=["air_states_below_08"]),
                            "scorecard": sc.assign(vintage=sc["vintage"].astype(str)), "winners_curse": wc})
for name, size in sizes.items():
    print(f"{name:<26} {size / 1e6:8.2f} MB")
''')

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, OUT)
print(f"wrote {len(cells)} cells to {OUT}")
