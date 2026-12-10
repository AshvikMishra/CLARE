"""Benchmarks behind the README headline, computed from the saved artifacts (no retraining).

    python tools/benchmarks.py              # prints the figures and writes artifacts/benchmarks.json
    python tools/benchmarks.py --figures    # also redraws docs/figures/*.png for the README

What it checks:
- Stage 1 against Lending Club's own price: the 2015 AUC of the interest rate used as a risk score.
- How much of the Brier score is skill: Brier of predicting the base rate for every loan.
- Calibration by PD decile and by Lending Club grade (the model compresses the grade tails).
- Stage 3 against naive rules a junior analyst could write, each chosen on 2014 like the policy:
  decline sub-grades with negative 2014 realised NPV, or cap the interest rate at its best 2014 level.
- Bootstrap 95% intervals (loan-level resampling; they do not cover year-to-year macro risk).

tests/test_benchmarks.py asserts the claims the README makes from these numbers.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from clare.config import ARTIFACTS_DIR, STAGE3_DIR, STAGE6_DIR  # noqa: E402

FIG_DIR = REPO_ROOT / "docs" / "figures"
N_BOOT = 500
SEED = 0


def _rate(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s.astype("string").str.rstrip("%"), errors="coerce").to_numpy(dtype=float)


def load_test() -> pd.DataFrame:
    cols = ["split", "id", "pd", "default_flag", "int_rate", "grade", "sub_grade"]
    s = pd.read_parquet(ARTIFACTS_DIR / "scored_loans.parquet", columns=cols)
    return s[s["split"] == "test"].reset_index(drop=True)


def stage1_benchmarks(test: pd.DataFrame) -> dict:
    y, p = test["default_flag"].to_numpy(), test["pd"].to_numpy()
    base = np.full(len(y), y.mean())
    brier, brier_base = brier_score_loss(y, p), brier_score_loss(y, base)
    return {
        "auc_model": float(roc_auc_score(y, p)),
        "auc_lc_interest_rate": float(roc_auc_score(y, _rate(test["int_rate"]))),
        "brier_model": float(brier),
        "brier_base_rate": float(brier_base),
        "brier_skill": float(1 - brier / brier_base),
    }


def decile_table(test: pd.DataFrame) -> pd.DataFrame:
    d = test.assign(decile=10 - pd.qcut(test["pd"].rank(method="first"), 10, labels=False))
    g = d.groupby("decile").agg(loans=("pd", "size"), predicted=("pd", "mean"), actual=("default_flag", "mean"))
    g["gap_pts"] = 100 * (g["actual"] - g["predicted"])
    return g.reset_index()


def grade_table(test: pd.DataFrame) -> pd.DataFrame:
    g = test.groupby("grade").agg(loans=("pd", "size"), predicted=("pd", "mean"), actual=("default_flag", "mean"))
    return g.reset_index()


def load_policy_2014_2015():
    d = pd.read_parquet(STAGE3_DIR / "decisions.parquet")
    sub = pd.read_parquet(ARTIFACTS_DIR / "scored_loans.parquet", columns=["id", "sub_grade"])
    d = d.merge(sub, on="id", how="left")
    return d[d["year"] == 2014].reset_index(drop=True), d[d["year"] == 2015].reset_index(drop=True)


def naive_rules(d14: pd.DataFrame, d15: pd.DataFrame) -> dict:
    """Approval masks on 2015 for the policy and two naive rules, all chosen on 2014 data."""
    by_sub = d14.groupby("sub_grade")["r_npv"].mean()
    bad_subgrades = sorted(by_sub[by_sub < 0].index)
    grid = np.arange(8.0, 30.0, 0.25)
    cap = max(grid, key=lambda t: d14.loc[d14["int_rate"] <= t, "r_npv"].sum())
    return {
        "Lending Club book": np.ones(len(d15), dtype=bool),
        "CLARE Stage 3 policy": d15["approve__NPV_gt_0_priced"].to_numpy(),
        f"Naive: decline sub-grades negative in 2014 ({', '.join(bad_subgrades)})": ~d15["sub_grade"].isin(bad_subgrades).to_numpy(),
        f"Naive: rate cap {cap:.2f}% (best on 2014)": (d15["int_rate"] <= cap).to_numpy(),
    }


def policy_benchmarks(d14: pd.DataFrame, d15: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    rules = naive_rules(d14, d15)
    npv = d15["r_npv"].to_numpy()
    lc = npv.sum()
    rows = [{"policy": k, "approval_rate": float(m.mean()), "default_rate": float(d15.loc[m, "default_flag"].mean()),
             "realised_npv_$m": float(npv[m].sum() / 1e6), "vs_lc_$m": float((npv[m].sum() - lc) / 1e6)}
            for k, m in rules.items()]
    out = {"policies": rows}
    if n_boot:
        clare = rules["CLARE Stage 3 policy"]
        best_naive = max((k for k in rules if k.startswith("Naive")), key=lambda k: npv[rules[k]].sum())
        naive = rules[best_naive]
        rng = np.random.default_rng(SEED)
        gain, edge = [], []
        for _ in range(n_boot):
            i = rng.integers(0, len(npv), len(npv))
            v, c, n = npv[i], clare[i], naive[i]
            gain.append((v[c].sum() - v.sum()) / 1e6)
            edge.append((v[c].sum() - v[n].sum()) / 1e6)
        out["clare_vs_lc_ci95_$m"] = [float(x) for x in np.percentile(gain, [2.5, 97.5])]
        out["clare_vs_best_naive_ci95_$m"] = [float(x) for x in np.percentile(edge, [2.5, 97.5])]
        out["best_naive"] = best_naive
    return out


def auc_ci(test: pd.DataFrame, n_boot: int = 200) -> list:
    y, p = test["default_flag"].to_numpy(), test["pd"].to_numpy()
    rng = np.random.default_rng(SEED)
    aucs = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return [float(x) for x in np.percentile(aucs, [2.5, 97.5])]


# --- figures ------------------------------------------------------------------------------------
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (validated: CVD dE 26.6)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def figure_calibration(deciles: pd.DataFrame, grades: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=150, gridspec_kw={"width_ratios": [10, 7]})
    panels = [(axes[0], deciles["decile"].astype(str), deciles, "By the model's risk decile (1 = riskiest 10%)"),
              (axes[1], grades["grade"], grades, "By Lending Club grade (not a model input)")]
    for ax, x, t, title in panels:
        pos = np.arange(len(t))
        for j in pos:
            ax.plot([j, j], [100 * t["predicted"].iloc[j], 100 * t["actual"].iloc[j]], color=AXIS, linewidth=2, zorder=1)
        ax.scatter(pos, 100 * t["actual"], s=60, color=ORANGE, marker="D", edgecolor="white", linewidth=1.2,
                   zorder=3, label="Actual default rate")
        ax.scatter(pos, 100 * t["predicted"], s=30, color=BLUE, marker="o", edgecolor="white", linewidth=1.2,
                   zorder=4, label="Predicted PD")       # drawn on top and smaller, so it shows where the two meet
        ax.set_xticks(pos, x)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylim(0, 50)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        _style(ax)
    j = len(grades) - 1                                         # label the G pair directly, to its right
    axes[1].set_xlim(-0.5, j + 1.6)
    for col, word in (("actual", "actual"), ("predicted", "predicted")):
        axes[1].annotate(f"{100 * grades[col].iloc[j]:.0f}% {word}", (j, 100 * grades[col].iloc[j]),
                         xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Stage 1 calibration on the 2015 test year (283,026 loans)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Calibrated on 2014 only. Deciles hold about 28,300 loans each; grade G has 245.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def figure_winners_curse(path: Path, min_loans: int = 100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    w = pd.read_parquet(STAGE6_DIR / "winners_curse.parquet")
    w = w[(w["grade"] != "all") & (w["loans"] >= min_loans)]
    grades = sorted(w["grade"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=150)
    for k, (outcome, color, marker, dx, label) in enumerate([
            ("lost to Lending Club", BLUE, "o", -0.12, "Lost: Lending Club's price was lower"),
            ("won", ORANGE, "D", 0.12, "Won: engine's price was lower")]):
        t = w[w["outcome"] == outcome].set_index("grade").reindex(grades)
        pos = np.arange(len(grades)) + dx
        ok = t["loans"].notna().to_numpy()
        ax.errorbar(pos[ok], t["ae"][ok], yerr=[(t["ae"] - t["ae_lo"])[ok], (t["ae_hi"] - t["ae"])[ok]], fmt="none",
                    ecolor=color, elinewidth=1.5, capsize=0, zorder=2)
        ax.scatter(pos[ok], t["ae"][ok], s=48, color=color, marker=marker, edgecolor="white", linewidth=1.2,
                   zorder=3, label=label)
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(len(grades) - 0.55, 1.02, "charged off as predicted", fontsize=8, color=INK2, ha="right", va="bottom")
    ax.set_xticks(np.arange(len(grades)), grades)
    ax.set_xlabel("Lending Club grade", fontsize=9, color=INK2)
    ax.set_ylabel("Charge-offs ÷ model PD (to Mar 2019)", fontsize=9, color=INK2)
    ax.set_ylim(0, 2.6)
    _style(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    ax.set_title("2016–18 replay: actual vs expected charge-offs, loans won and lost on price",
                 loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, f"Bars: 95% intervals. Cells under {min_loans} loans omitted (lost E: 15, lost G: 2).",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main(figures: bool = False) -> dict:
    test = load_test()
    d14, d15 = load_policy_2014_2015()
    deciles, grades = decile_table(test), grade_table(test)
    out = {**stage1_benchmarks(test), "auc_model_ci95": auc_ci(test),
           "deciles": deciles.to_dict(orient="records"), "grades": grades.to_dict(orient="records"),
           **policy_benchmarks(d14, d15)}
    (ARTIFACTS_DIR / "benchmarks.json").write_text(json.dumps(out, indent=2))
    pd.set_option("display.width", 160)
    print(f"AUC model {out['auc_model']:.4f} (95% CI {out['auc_model_ci95'][0]:.3f}-{out['auc_model_ci95'][1]:.3f}) | "
          f"Lending Club interest rate as a score {out['auc_lc_interest_rate']:.4f}")
    print(f"Brier {out['brier_model']:.4f} vs base rate {out['brier_base_rate']:.4f}: skill {out['brier_skill']:.1%}")
    print(deciles.round(4).to_string(index=False))
    print(grades.round(4).to_string(index=False))
    print(pd.DataFrame(out["policies"]).round(3).to_string(index=False))
    print(f"CLARE vs Lending Club, 95% CI ($M): {np.round(out['clare_vs_lc_ci95_$m'], 2)}; "
          f"vs best naive rule: {np.round(out['clare_vs_best_naive_ci95_$m'], 2)}")
    if figures:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        figure_calibration(deciles, grades, FIG_DIR / "calibration_2015.png")
        figure_winners_curse(FIG_DIR / "winners_curse_2016_18.png")
        print(f"figures written to {FIG_DIR}")
    return out


if __name__ == "__main__":
    main(figures="--figures" in sys.argv)
