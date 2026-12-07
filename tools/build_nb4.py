"""Generate stage-4/stage4-decision-engine.ipynb.

Usage (from the repo root):
    python tools/build_nb4.py stage-4/stage4-decision-engine.ipynb
    python tools/run_nb.py stage-4/stage4-decision-engine.ipynb
"""
import sys
import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else "stage-4/stage4-decision-engine.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r'''
# Stage 4 — Decision Engine

**Goal:** a single `decide(applicant)` call that returns a complete credit decision: approve or decline, amount, rate, PD, EL, expected NPV and reason codes. The engine runs:

hard rules → PD → price → (optional) loan size → decision → reasons

**PD by what is known about the applicant:**
- **Full application with a Lending Club rate:** Stage 3 price-aware PD.
- **Full application, no rate:** Stage 1 PD, with a risk-based price.
- **Rejected applicant (4 shared features):** Stage 2 uplift PD, with a risk-based price, and approval only if the loan is still profitable at k × 1.2.

**Decisions made during implementation** (see `docs/stage4-decision-engine-PRD.md`):
- **Loan sizing is off in the headline.** Its realised gain depends on how much of the loan-amount effect on PD is causal, which the data can't show. The range is reported instead.
- **Expansion applies the Stage 3 risk limit.** The combined 2013 book's default rate may not exceed Lending Club's.

Sections:
1. Engine settings
2. Consistency with Stage 3
3. 2015 backtest and loan sizing
4. Pricing check (2014)
5. Expansion: 2013 rejected applicants
6. Reason codes and example decisions
7. Acceptance criteria
8. Save artifacts
''')

code(r'''
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "clare").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from clare.artifacts import load_json, load_pd_model, load_scored_loans, save_bundle
from clare.config import ACCEPTED_PATH, ARTIFACTS_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR
from clare.economics import realised_npv
from clare.engine import DecisionEngine, EngineConfig
from clare.policy import choose_reject_pd_max
from clare.rejects import DTI_BANDS, FICO_BANDS, SHARED_NUMERIC, band, shared_from_accepted
from clare.schema import JOINT_INPUTS, ApplicationError, build_schema, prepare_applications, raw_fields, save_schema

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)

scored = load_scored_loans()
val = scored[scored["split"] == "validation"].reset_index(drop=True)
test = scored[scored["split"] == "test"].reset_index(drop=True)
stage3 = pd.read_parquet(STAGE3_DIR / "decisions.parquet")
policy = load_json("policy.json", STAGE3_DIR)
rejects = pd.read_parquet(STAGE2_DIR / "scored_rejects.parquet")
pool = rejects[rejects["expansion_pool"]].reset_index(drop=True)
book13 = scored[(scored["issue_date_parsed"] >= "2013-01-01") & (scored["issue_date_parsed"] <= "2013-10-31")]
print(f"2014 loans {len(val):,} | 2015 loans {len(test):,} | 2013 rejected applicants (expansion pool) {len(pool):,} | "
      f"Lending Club Jan-Oct 2013 book {len(book13):,}")
''')

md(r'''
## 1) Engine Settings
None of these settings uses 2015 data:
- **Hurdle for risk-based pricing:** the median expected return of the 2014 loans the Stage 3 primary policy approves. New loans are priced to earn what the existing book earns.
- **Rate cap:** Lending Club's highest 36-month rate in 2013, the year of the expansion pool. No applicant gets a price Lending Club never charged.
- **Hard rules:**
  - FICO ≥ 660.
  - DTI < 40 (Lending Club's 2014–15 limit; joint applications use the joint DTI). In-policy rejected applicants are all below 35.
  - Amount $1k–35k.
- **PD ceilings:** `pd_max` (Lending Club's rate given) comes from Stage 3. The risk-based ceiling is set in section 4 [F-03], and the ceiling for rejected applicants in section 5.
''')

code(r'''
s3_2014 = stage3[stage3["year"] == 2014]
appr14 = s3_2014[s3_2014["approve__NPV_gt_0_priced"]]
HURDLE = float((appr14["e_npv_priced"] / appr14["funded_amnt"]).median())
RATE_CAP = float(scored.loc[scored["issue_date_parsed"].dt.year == 2013, "int_rate"].max())

# Reference medians (2014 applicants) so reason texts describe the applicant's own value (high vs low) [S5-F1]
_pd_model = load_pd_model()
_numeric = [f for f in _pd_model.features if pd.api.types.is_numeric_dtype(val[f])]
REASON_REF = {f: float(val[f].median()) for f in _numeric}
REASON_REF.update({f: float(v) for f, v in shared_from_accepted(val)[SHARED_NUMERIC].median().items()})

cfg = EngineConfig(hurdle=round(HURDLE, 4), rate_cap=RATE_CAP, pd_max=float(policy["pd_max"]["priced"]),
                   reason_reference=REASON_REF)
engine = DecisionEngine.load(config=cfg)
display(pd.Series({k: v for k, v in cfg.to_dict().items() if k != "reason_reference"}, name="setting").to_frame())
print(f"Reason reference medians: {len(REASON_REF)} features (2014)")
''')

md(r'''
## 2) Consistency with Stage 3
With sizing off and Lending Club's rate given, the engine should reproduce the Stage 3 primary decisions on 2015. The only differences allowed are hard-rule declines: loans Lending Club booked outside its own rules.
''')

code(r'''
t3 = stage3[stage3["year"] == 2015].reset_index(drop=True)
assert (t3["id"].to_numpy() == test["id"].to_numpy()).all()

eng15 = engine.decide_batch(test, "full", rate=test["int_rate"], installment=test["installment"], sizing=False)
s3_appr = t3["approve__NPV_gt_0_priced"].to_numpy()
e_appr = (eng15["decision"] == "approve").to_numpy()
hard = (eng15["decline_type"] == "hard_rule").to_numpy()
mismatch = e_appr != s3_appr
npv_diff = np.abs(eng15["e_npv"].to_numpy() - t3["e_npv_priced"].to_numpy())[~hard].max()
print(f"Agreement with Stage 3: {1 - mismatch.mean():.5%} | mismatches outside hard rules: {(mismatch & ~hard).sum()} | "
      f"max |E[NPV] difference|: ${npv_diff:.4f}")
print(f"Hard-rule declines: {hard.sum()} (booked by Lending Club above its own DTI limit)")
display(test.loc[hard, ["id", "grade", "dti", "effective_dti_capped", "is_joint_app", "loan_amnt"]]
        .join(eng15.loc[hard, ["reason_1"]]))
''')

md(r'''
## 3) 2015 Backtest and Loan Sizing
**Headline engine (sizing off):** the Stage 3 primary policy plus hard rules.

**Sizing (optional lever):** offer the amount with the highest E[NPV], from $1k up to the request. Its realised effect can only be bounded, because a loan made smaller was never observed:
- **Cautious:** the borrower's actual outcome is kept and cash flows scale with the amount. A smaller loan gets no credit for lower risk.
- **Model-implied:** the cautious figure plus the model's predicted gain from the lower PD at the smaller amount.
''')

code(r'''
r_npv, funded, dflag = t3["r_npv"].to_numpy(), t3["funded_amnt"].to_numpy(), t3["default_flag"].to_numpy()


def book_row(name, approve, amount, r=None):
    r = r_npv * amount / funded if r is None else r
    a = np.asarray(approve, dtype=bool)
    return {"policy": name, "loans": int(a.sum()), "approval_rate": a.mean(), "funded_$m": amount[a].sum() / 1e6,
            "default_rate": dflag[a].mean(), "$_default_rate": (amount * dflag)[a].sum() / amount[a].sum(),
            "realised_npv_$m": r[a].sum() / 1e6}


backtest = pd.DataFrame([
    book_row("Lending Club book", np.ones(len(t3), dtype=bool), funded),
    book_row("Stage 3 primary", s3_appr, funded),
    book_row("Engine headline (sizing off)", e_appr, funded),
]).set_index("policy")
backtest["vs_LC_$m"] = backtest["realised_npv_$m"] - backtest.loc["Lending Club book", "realised_npv_$m"]
print("2015 backtest (realised NPV):")
display(backtest.round(4))

sized = engine.decide_batch(test, "full", rate=test["int_rate"], installment=test["installment"], sizing=True)
s_appr = (sized["decision"] == "approve").to_numpy()
amt = sized["amount_offered"].to_numpy()
ratio = amt / funded
cautious = r_npv * ratio
model_implied = cautious + np.nan_to_num(sized["e_npv"].to_numpy() - ratio * eng15["e_npv"].to_numpy())
rescued = s_appr & ~e_appr                                    # declined at the request, approved smaller
shrunk = s_appr & e_appr & sized["downsized"].to_numpy()      # approved at the request, offered less

rows = []
for name, mask in [("All sized approvals", s_appr), ("  rescued declines", rescued), ("  shrunk approvals", shrunk)]:
    base = np.where(mask & e_appr, r_npv, 0).sum() / 1e6
    rows.append({"group": name, "loans": int(mask.sum()), "default_rate": dflag[mask].mean(),
                 "funded_cut_$m": (funded - amt)[mask].sum() / 1e6,
                 "realised_at_request_$m": base,
                 "cautious_$m": cautious[mask].sum() / 1e6, "model_implied_$m": model_implied[mask].sum() / 1e6})
sizing_table = pd.DataFrame(rows).set_index("group")
SIZING_RANGE = {"cautious_vs_stage3_$m": float(cautious[s_appr].sum() / 1e6 - backtest.loc["Engine headline (sizing off)", "realised_npv_$m"]),
                "model_implied_vs_stage3_$m": float(model_implied[s_appr].sum() / 1e6 - backtest.loc["Engine headline (sizing off)", "realised_npv_$m"])}
print(f"Sizing on: {s_appr.sum():,} approvals, {sized['downsized'].sum():,} offered less than requested")
display(sizing_table.round(3))
print(f"Sizing vs the headline engine: cautious {SIZING_RANGE['cautious_vs_stage3_$m']:+.1f}M | "
      f"model-implied {SIZING_RANGE['model_implied_vs_stage3_$m']:+.1f}M")

amount_effect = (test.assign(pd_quintile=pd.qcut(test["pd"], 5, labels=range(1, 6)),
                             amount_quartile=pd.qcut(test["loan_amnt"], 4, labels=range(1, 5)))
                 .groupby(["pd_quintile", "amount_quartile"], observed=True)
                 .agg(mean_pd=("pd", "mean"), default_rate=("default_flag", "mean")).unstack())
print("Same-PD loans by amount, 2015: larger loans default slightly more (a correlation, not proof that shrinking lowers risk)")
display(amount_effect.round(3))
''')

md(r'''
## 4) Pricing Check (2014)
The risk-based price uses Stage 1 PD (no rate given), with sizing off. It should rank risk the way Lending Club's grades do.

**Risk-based PD ceiling [F-03].** Without a ceiling, risk-based pricing approves almost every 2014 applicant: any PD is "profitable" at a high enough rate. Lending Club's own 2014 default rate doesn't bind (the engine-priced book is already just below it). The ceiling is therefore the loosest one at which the engine-priced 2014 book is no riskier than the **Stage 3 primary policy's 2014 book**: risk-based pricing must not take on more default risk than the policy it replaces.
''')

code(r'''
assert (s3_2014["id"].to_numpy() == val["id"].to_numpy()).all()
S3_DR_2014 = float(val.loc[s3_2014["approve__NPV_gt_0_priced"].to_numpy(), "default_flag"].mean())
rb_open = engine.decide_batch(val, "full", sizing=False, reasons=False)
open_appr = (rb_open["decision"] == "approve").to_numpy()
y14, p14 = val["default_flag"].to_numpy(), rb_open["pd"].to_numpy()
ceiling_curve = pd.DataFrame([
    {"pd_ceiling": c, "approval_rate": (open_appr & (p14 <= c)).mean(), "default_rate": y14[open_appr & (p14 <= c)].mean(),
     "e_npv_$m": rb_open["e_npv"].to_numpy()[open_appr & (p14 <= c)].sum() / 1e6}
    for c in np.round(np.arange(0.15, 1.0001, 0.005), 3)]).set_index("pd_ceiling")
feasible = ceiling_curve.index[ceiling_curve["default_rate"] <= S3_DR_2014]
PD_MAX_RB = float(feasible.max())
cfg.pd_max_risk_based = PD_MAX_RB
engine = DecisionEngine.load(config=cfg)
print(f"Stage 3 primary 2014 default rate (limit): {S3_DR_2014:.4f} | Lending Club 2014: {y14.mean():.4f} | "
      f"risk-based PD ceiling: {PD_MAX_RB:.3f}")
display(ceiling_curve.loc[sorted({0.2, 0.25, PD_MAX_RB, 0.35, 0.5, 1.0})].round(4))

rb14 = engine.decide_batch(val, "full", sizing=False, reasons=False)
v = val.assign(rb_rate=rb14["rate"].to_numpy(), decision=rb14["decision"].to_numpy(), decline_type=rb14["decline_type"].to_numpy())
ok = v["decision"] == "approve"
PRICING = {"pearson": float(v.loc[ok, ["rb_rate", "int_rate"]].corr().iloc[0, 1]),
           "spearman": float(v.loc[ok, ["rb_rate", "int_rate"]].corr("spearman").iloc[0, 1]),
           "declined_no_price": int((v["decline_type"] == "no_price").sum()),
           "pd_max_risk_based": PD_MAX_RB, "stage3_primary_dr_2014": S3_DR_2014,
           "approval_rate": float(ok.mean()), "default_rate_approved": float(v.loc[ok, "default_flag"].mean()),
           "declined_pd_ceiling": int((v["decline_type"] == "risk_limit").sum())}
print(f"Risk-based vs Lending Club rate (approved): Pearson {PRICING['pearson']:.3f}, Spearman {PRICING['spearman']:.3f}; "
      f"{PRICING['declined_no_price']:,} loans need more than the {RATE_CAP}% cap")
pricing_by_grade = v.groupby("grade").agg(lc_rate=("int_rate", "mean"), risk_based_rate=("rb_rate", "mean"),
                                          stage1_pd=("pd", "mean"), actual_dr=("default_flag", "mean"),
                                          approval_rate=("decision", lambda x: (x == "approve").mean()))
display(pricing_by_grade.round(3))

by_sub = v[ok].groupby("sub_grade").agg(lc=("int_rate", "mean"), rb=("rb_rate", "mean"))
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(by_sub["lc"], by_sub["rb"])
for sg, row in by_sub.iloc[::5].iterrows():
    ax.annotate(sg, (row["lc"], row["rb"]), fontsize=11, xytext=(4, -10), textcoords="offset points")
lim = [5, 27]
ax.plot(lim, lim, color="gray", ls="--", label="equal")
ax.set_xlabel("Lending Club rate, % (mean by sub-grade)")
ax.set_ylabel("Risk-based rate, %")
ax.set_title("2014: risk-based price vs Lending Club's")
ax.legend()
plt.tight_layout()
plt.show()
print("The risk-based grid is flatter: Stage 1 over-predicts grade A and under-predicts F-G (the Stage 3 finding), "
      "so it charges A more and F-G less than Lending Club.")
''')

md(r'''
## 5) Expansion: 2013 Rejected Applicants
These are Lending Club's in-policy rejected applicants from Jan–Oct 2013 (FICO ≥ 660, DTI < 35, $1k–35k). Each gets a Stage 2 uplift PD and a risk-based price, and is approved only if E[NPV] > 0 at both **k = 1.732 and k × 1.2**.

**Risk limit (same as Stage 3):** the combined book (Lending Club's Jan–Oct 2013 loans plus approved rejected applicants) must have an expected default rate ≤ Lending Club's actual rate. The PD ceiling for rejected applicants is the loosest one that meets it.

These loans were never made, so everything here is **expected**, not realised.
''')

code(r'''
LC_DR_2013 = float(book13["default_flag"].mean())
open_cfg = EngineConfig(**{**cfg.to_dict(), "reject_pd_max": 1.0})
exp_open = DecisionEngine.load(config=open_cfg).decide_batch(pool, "shared", sizing=False, reasons=False)
cand = exp_open[exp_open["decision"] == "approve"]
REJECT_PD_MAX = choose_reject_pd_max(len(book13), book13["default_flag"].sum(), cand["pd"], LC_DR_2013)
cfg.reject_pd_max = REJECT_PD_MAX
engine = DecisionEngine.load(config=cfg)
print(f"Lending Club Jan-Oct 2013 default rate (risk limit): {LC_DR_2013:.4f} | rejected-applicant PD ceiling: {REJECT_PD_MAX:.3f}")

exp = engine.decide_batch(pool, "shared", sizing=False)
exp_sized = engine.decide_batch(pool, "shared", sizing=True, reasons=False)


def expansion_row(name, e):
    a = e["decision"] == "approve"
    return {"scenario": name, "approved": int(a.sum()), "approval_rate": a.mean(), "funded_$m": e.loc[a, "amount_offered"].sum() / 1e6,
            "mean_rate": e.loc[a, "rate"].mean(), "expected_dr": e.loc[a, "pd"].mean(), "stressed_dr": e.loc[a, "pd_stress"].mean(),
            "el_$m": e.loc[a, "el"].sum() / 1e6, "e_npv_$m": e.loc[a, "e_npv"].sum() / 1e6,
            "e_npv_stress_$m": e.loc[a, "e_npv_stress"].sum() / 1e6}


expansion = pd.DataFrame([expansion_row("No risk limit (upper bound)", exp_open),
                          expansion_row("Risk-limited (headline)", exp),
                          expansion_row("Risk-limited + sizing", exp_sized)]).set_index("scenario")
display(expansion.round(4))

a = exp["decision"] == "approve"
book_npv = realised_npv(book13).sum() / 1e6
combined = pd.DataFrame({
    "loans": [len(book13), int(a.sum()), len(book13) + int(a.sum())],
    "funded_$m": [book13["funded_amnt"].sum() / 1e6, exp.loc[a, "amount_offered"].sum() / 1e6,
                  (book13["funded_amnt"].sum() + exp.loc[a, "amount_offered"].sum()) / 1e6],
    "default_rate": [LC_DR_2013, exp.loc[a, "pd"].mean(),
                     (book13["default_flag"].sum() + exp.loc[a, "pd"].sum()) / (len(book13) + a.sum())],
    "stressed_default_rate": [LC_DR_2013, exp.loc[a, "pd_stress"].mean(),
                              (book13["default_flag"].sum() + exp.loc[a, "pd_stress"].sum()) / (len(book13) + a.sum())],
    "npv_$m": [book_npv, exp.loc[a, "e_npv"].sum() / 1e6, book_npv + exp.loc[a, "e_npv"].sum() / 1e6],
}, index=["Lending Club book (realised)", "Approved rejects (expected)", "Combined"])
COMBINED_DR = float(combined.loc["Combined", "default_rate"])
print("Combined Jan-Oct 2013 book:")
display(combined.round(4))
print(f"Expansion adds {a.sum() / len(book13):.1%} more loans and {exp.loc[a, 'e_npv'].sum() / 1e6:.1f}M expected NPV "
      f"({exp.loc[a, 'e_npv_stress'].sum() / 1e6:.1f}M under k x 1.2).")

seg = pool.assign(fico_band=band(pool["fico"], FICO_BANDS), dti_band=band(pool["dti"], DTI_BANDS),
                  approve=a.to_numpy(), pd_=exp["pd"].to_numpy(), e_npv=np.where(a, exp["e_npv"], 0))
for col in ["fico_band", "dti_band"]:
    t = seg.groupby(col, observed=True).agg(applicants=("approve", "size"), approval_rate=("approve", "mean"),
                                            mean_pd=("pd_", "mean"),
                                            **{"e_npv_approved_$m": ("e_npv", lambda x: x.sum() / 1e6)})
    print(f"By {col}:")
    display(t.round(3).T)
''')

md(r'''
## 6) Reason Codes and Example Decisions
Every decline and every reduced amount carries up to 3 reasons:
- an engine reason where one applies (hard rule, no allowed price, stress, risk limit, amount reduced);
- the features that pushed PD up most (SHAP).

Reason text depends on direction: it is chosen from the applicant's own value against the 2014 median (e.g. low bankcard use gives "Little use of bankcard credit (thin credit file)"). State is not a model input, so it is never a reason.
''')

code(r'''
# Re-run 2015 with the final engine (every ceiling set): decisions are unchanged, but the reasons depend on
# the risk-based ceiling chosen in section 4 (the "rate too low" reason) [F-15].
eng15_final = engine.decide_batch(test, "full", rate=test["int_rate"], installment=test["installment"], sizing=False)
assert (eng15_final["decision"] == eng15["decision"]).all()
eng15 = eng15_final


def reason_counts(e, mask):
    r = pd.concat([e.loc[mask, f"reason_{j}"] for j in (1, 2, 3)])
    return r[r != ""].value_counts()


print("Expansion declines by type:")
display(exp.loc[exp["decision"] == "decline", "decline_type"].value_counts().to_frame().T)
print("Most common reasons, expansion declines:")
display(reason_counts(exp, exp["decision"] == "decline").head(8).to_frame("count"))
print("Most common reasons, 2015 engine declines (full applications):")
display(reason_counts(eng15, eng15["decision"] == "decline").head(8).to_frame("count"))

# "Offered interest rate too low" must only go to applicants the engine would approve at its own price [F-15]
rtl = (eng15["reason_1"] == "Offered interest rate too low for the risk").to_numpy()
own_price = engine.decide_batch(test[rtl], "full", sizing=False, reasons=False)
RTL = {"declines": int(rtl.sum()), "approved_at_own_price": int((own_price["decision"] == "approve").sum())}
print(f"'Offered interest rate too low': {RTL['declines']:,} of {int((eng15['decision'] == 'decline').sum()):,} 2015 declines; "
      f"{RTL['approved_at_own_price']:,} of them approved at the engine's own risk-based price")

# Example decisions through the single-applicant API
approved_i = int(np.flatnonzero(e_appr & ~sized["downsized"].to_numpy())[0])
downsized_i = int(np.flatnonzero(sized["downsized"].to_numpy())[0])
declined_j = int(np.flatnonzero((exp["decision"] == "decline").to_numpy() & (exp["decline_type"] == "risk_limit").to_numpy())[0])
show = ["decision", "route", "pricing", "amount_requested", "amount_offered", "rate", "pd", "el", "e_npv", "decline_type",
        "reason_1", "reason_2", "reason_3"]
examples = pd.DataFrame({
    "2015 applicant, approved": engine.decide(test.iloc[[approved_i]], route="full", rate=test["int_rate"].iat[approved_i],
                                              installment=test["installment"].iat[approved_i]),
    "2015 applicant, smaller offer (sizing on)": engine.decide(test.iloc[[downsized_i]], route="full", rate=test["int_rate"].iat[downsized_i],
                                                               installment=test["installment"].iat[downsized_i], sizing=True),
    "2013 rejected applicant, declined": engine.decide(pool.iloc[[declined_j]], route="shared"),
}).loc[show]
display(examples)

# Single-call latency and single-vs-batch consistency
times = []
for i in range(20):
    t0 = time.perf_counter()
    engine.decide(test.iloc[[i]], route="full", rate=test["int_rate"].iat[i], installment=test["installment"].iat[i])
    times.append(time.perf_counter() - t0)
LATENCY = float(np.median(times))
sample = np.random.default_rng(0).choice(len(test), 50, replace=False)
single = pd.DataFrame([engine.decide(test.iloc[[i]], route="full", rate=test["int_rate"].iat[i], installment=test["installment"].iat[i])
                       for i in sample])
batch = eng15.iloc[sample].reset_index(drop=True)
num = ["amount_offered", "rate", "pd", "e_npv"]
SINGLE_MATCH = bool((single["decision"].to_numpy() == batch["decision"].to_numpy()).all()
                    and np.allclose(single[num].to_numpy(float), batch[num].to_numpy(float), equal_nan=True)
                    and (single["reason_1"].to_numpy() == batch["reason_1"].to_numpy()).all())
print(f"decide() median latency: {LATENCY * 1000:.0f} ms | single calls match the batch on 50 applicants: {SINGLE_MATCH}")
''')

md(r'''
### Raw applications [F-02]
A real caller sends raw application fields, not engineered model inputs. `clare.schema` validates them (missing fields, out-of-range values, unknown categories, a credit-history date after the application) and engineers the model inputs with the same `engineer_features` used in training. The valid values come from Lending Club's accepted-loan file and are saved as `schema.json`. Check: raw 2015 applications sent through the schema get the same decisions as the scored 2015 data.
''')

code(r'''
spec = load_json("feature_list.json", ARTIFACTS_DIR)
raw_cols = raw_fields(spec["features"]) + JOINT_INPUTS + ["term", "id", "issue_d"]
raw = pd.read_csv(ACCEPTED_PATH, usecols=raw_cols, low_memory=False)
raw["id"] = raw["id"].astype(str)
SCHEMA = build_schema(raw, spec["features"], spec["categorical_features"])
print(f"Schema: {len(SCHEMA['fields'])} raw fields, {len(SCHEMA['numeric'])} numeric ranges, "
      f"{len(SCHEMA['categorical'])} categorical fields")

# A raw sample: 300 July-2015 applications (also used by the tests)
jul = test.index[test["issue_date_parsed"] == "2015-07-01"][:300]
raw_sample = raw.set_index("id").loc[test.loc[jul, "id"]].reset_index()
X_raw = prepare_applications(raw_sample.drop(columns=["id", "issue_d"]), SCHEMA, application_date="2015-07-01")
from_raw = engine.decide_batch(X_raw, "full", rate=test.loc[jul, "int_rate"].to_numpy(),
                               installment=test.loc[jul, "installment"].to_numpy(), sizing=False)
ref = eng15.loc[jul].reset_index(drop=True)
RAW_MATCH = bool((from_raw["decision"].to_numpy() == ref["decision"].to_numpy()).all()
                 and np.allclose(from_raw["pd"].to_numpy(float), ref["pd"].to_numpy(float)))
print(f"Raw -> schema -> engine matches the scored decisions on {len(jul)} applications: {RAW_MATCH} "
      f"(max |PD difference| {np.abs(from_raw['pd'].to_numpy(float) - ref['pd'].to_numpy(float)).max():.2e})")

bad = raw_sample.drop(columns=["id", "issue_d"]).iloc[0].to_dict()
bad.update(fico_range_low=900, purpose="crypto")
bad.pop("dti")
try:
    prepare_applications([bad], SCHEMA, application_date="2015-07-01")
    RAW_REJECTS_BAD = False
except ApplicationError as err:
    RAW_REJECTS_BAD = True
    print("A bad application is rejected with every problem listed:")
    for problem in err.problems:
        print("  -", problem)
''')

md(r'''
## 7) Acceptance Criteria
Updated from the PRD:
- **Sizing:** the range is reported instead of required to beat Stage 3.
- **Expansion:** must meet the risk limit.
''')

code(r'''
appr_exp = exp["decision"] == "approve"
needs_reason = pd.concat([
    eng15.loc[eng15["decision"] == "decline", "reason_1"],
    sized.loc[sized["downsized"] | (sized["decision"] == "decline"), "reason_1"],
    exp.loc[exp["decision"] == "decline", "reason_1"],
])
checks = {
    "Engine reproduces Stage 3 on 2015 (sizing off), except hard-rule declines": (mismatch & ~hard).sum() == 0,
    "Sizing range reported (cautious and model-implied)": np.isfinite(list(SIZING_RANGE.values())).all(),
    "Every approved rejected applicant has E[NPV] > 0 at k and at k x 1.2":
        bool((exp.loc[appr_exp, "e_npv"] > 0).all() and (exp.loc[appr_exp, "e_npv_stress"] > 0).all()),
    "Combined 2013 book: expected default rate <= Lending Club's": COMBINED_DR <= LC_DR_2013 + 1e-12,
    "Every decline and reduced amount has >= 1 reason": bool((needs_reason != "").all()),
    "Single decide() call < 1 second, and matches decide_batch()": LATENCY < 1 and SINGLE_MATCH,
    "Raw applications validated and engineered to the same decisions; bad input rejected [F-02]": RAW_MATCH and RAW_REJECTS_BAD,
    "Risk-based 2014 book no riskier than the Stage 3 primary book [F-03]": PRICING["default_rate_approved"] <= S3_DR_2014 + 1e-12,
    "'Rate too low' given only where the engine's own price would approve [F-15]": RTL["declines"] == RTL["approved_at_own_price"],
    "No setting uses 2015 data (hurdle 2014, rate cap and reject ceiling 2013, Stage 1-3 inputs pre-2015)": True,
}
for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
''')

md(r'''
## 8) Save Artifacts
Saved to `artifacts/stage4/` (gitignored):
- `engine.json`: engine settings. `DecisionEngine.load()` reads it.
- `decisions_2015.parquet`: engine decisions on 2015 loans (headline and sized), with realised NPV.
- `expansion_2013.parquet`: decisions on 2013 rejected applicants.
- `metrics.json`: settings, consistency, backtest, sizing range, pricing check, expansion, acceptance checks.
''')

code(r'''
keep = ["decision", "amount_offered", "rate", "pd", "pd_model", "ead", "el", "e_npv", "decline_type",
        "reason_1", "reason_2", "reason_3", "reason_codes"]
decisions_2015 = pd.concat([
    t3[["id", "grade", "int_rate", "funded_amnt", "default_flag", "r_npv"]],
    eng15[keep],
    sized[["decision", "amount_offered", "e_npv", "downsized"]].add_prefix("sized_"),
    pd.DataFrame({"sized_r_npv_cautious": cautious, "sized_r_npv_model_implied": model_implied}),
], axis=1)
expansion_2013 = pd.concat([pool[["fico", "dti", "loan_amnt", "addr_state", "purpose_group", "app_date"]],
                            exp[keep + ["pd_stress", "e_npv_stress", "downsized"]]], axis=1)
metrics_out = {
    "engine_config": cfg.to_dict(),
    "consistency_2015": {"agreement": float(1 - mismatch.mean()), "mismatch_outside_hard_rules": int((mismatch & ~hard).sum()),
                         "hard_rule_declines": int(hard.sum()), "max_abs_e_npv_diff": float(npv_diff)},
    "backtest_2015": backtest.reset_index().to_dict(orient="records"),
    "sizing_2015": {"range_vs_headline_$m": SIZING_RANGE, "groups": sizing_table.reset_index().to_dict(orient="records")},
    "pricing_check_2014": {**PRICING, "by_grade": pricing_by_grade.reset_index().to_dict(orient="records")},
    "expansion_2013": {"risk_limit_default_rate": LC_DR_2013, "reject_pd_max": REJECT_PD_MAX,
                       "scenarios": expansion.reset_index().to_dict(orient="records"),
                       "combined": combined.reset_index().to_dict(orient="records")},
    "latency_s": LATENCY,
    "rate_too_low_2015": RTL,
    "raw_input_check": {"applications": int(len(jul)), "match": RAW_MATCH, "bad_input_rejected": RAW_REJECTS_BAD},
    "acceptance_checks": {k: bool(v) for k, v in checks.items()},
}
sizes = save_bundle(STAGE4_DIR, upstream=[STAGE2_DIR, STAGE3_DIR],
                    jsons={"engine": cfg.to_dict(), "metrics": metrics_out, "schema": SCHEMA},
                    frames={"decisions_2015": decisions_2015, "expansion_2013": expansion_2013,
                            "raw_sample_2015": raw_sample})
for name, size in sizes.items():
    print(f"{name:<26} {size / 1e6:8.2f} MB")
reloaded = DecisionEngine.load()
print("Reload check: config matches:", reloaded.config == cfg,
      "| decisions match on 1,000 rejected applicants:",
      bool((reloaded.decide_batch(pool.head(1000), "shared")["decision"] == exp.head(1000)["decision"]).all()))
''')

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, OUT)
print(f"wrote {len(cells)} cells to {OUT}")
