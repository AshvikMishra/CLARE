"""Write the serving bundle to service/model/ (committed; the hosted service needs nothing else) [S6-03].

    python tools/export_serving.py

Copies only the model and settings files the engine loads (about 2.6 MB), with the provenance files
that let the engine check they belong together, plus demo examples and the Stage 6 replay summary.
Re-run after re-running any notebook; the service refuses to start on a mismatched set.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from clare.config import ARTIFACTS_DIR, STAGE4_DIR, STAGE6_DIR  # noqa: E402

BUNDLE = ROOT / "service" / "model"
FILES = {
    ".": ["pd_model.joblib", "feature_list.json"],
    "stage2": ["*.joblib", "*.json"],
    "stage3": ["*.joblib", "*.json"],
    "stage4": ["engine.json", "schema.json", "provenance.json"],
}
SKIP = {"metrics.json"}


def copy_models() -> int:
    total = 0
    for sub, patterns in FILES.items():
        src, dst = ARTIFACTS_DIR / sub, BUNDLE / sub
        dst.mkdir(parents=True, exist_ok=True)
        for pat in patterns:
            for p in sorted(src.glob(pat)):
                if p.name in SKIP:
                    continue
                shutil.copy2(p, dst / p.name)
                total += p.stat().st_size
    return total


def examples() -> list[dict]:
    """Labelled sample applications (raw July 2015 Lending Club loans) covering the main outcomes."""
    from clare.engine import DecisionEngine
    from clare.schema import load_schema
    from clare.serving import decide_raw
    engine = DecisionEngine.load(device="cpu")
    schema = load_schema(STAGE4_DIR / "schema.json")
    raw = pd.read_parquet(STAGE4_DIR / "raw_sample_2015.parquet")
    apps = raw.drop(columns=["id", "issue_d"])
    date = "2015-07-01"
    res = decide_raw(engine, schema, apps, application_date=date)
    res["pd"] = res["pd"].astype(float)
    picks = []
    ok = res[res["decision"] == "approve"].sort_values("pd")
    picks.append(("Strong applicant: approved at a low rate", ok.index[len(ok) // 10]))
    picks.append(("Typical applicant: approved", ok.index[len(ok) // 2]))
    picks.append(("Riskier applicant: approved at a higher rate", ok.index[int(len(ok) * 0.95)]))
    dec = res[res["decision"] == "decline"]
    if len(dec):
        picks.append(("Declined: risk above the portfolio limit", dec.index[0]))
    out = []
    for label, i in picks:
        a = {k: (None if pd.isna(v) else v) for k, v in apps.loc[i].to_dict().items()}
        out.append({"label": label, "route": "full", "application_date": date, "application": a})
    low = dict(out[1]["application"], fico_range_low=640.0, fico_range_high=644.0)
    out.append({"label": "Declined by a hard rule: FICO below 660", "route": "full", "application_date": date,
                "application": low})
    out.append({"label": "Rejected-applicant route (4 fields only)", "route": "shared", "application_date": date,
                "application": {"fico": 705, "dti": 18.5, "loan_amnt": 12000, "purpose_group": "debt_consolidation"}})
    return out


def main():
    if BUNDLE.exists():
        for p in BUNDLE.rglob("*"):
            if p.is_file() and p.suffix in (".joblib", ".json"):
                p.unlink()
    size = copy_models()
    (BUNDLE / "examples.json").write_text(json.dumps(examples(), indent=1, default=float))
    summary = STAGE6_DIR / "stage6_summary.json"
    if summary.exists():
        shutil.copy2(summary, BUNDLE / "stage6_summary.json")
    print(f"serving bundle: {size / 1e6:.2f} MB of model files -> {BUNDLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
