"""Save and load Stage 1 outputs for downstream stages (S1-04)."""
import json

import joblib
import pandas as pd

from .config import ARTIFACTS_DIR

MODEL_FILE = "pd_model.joblib"
FEATURES_FILE = "feature_list.json"
SPLIT_FILE = "split.json"
METRICS_FILE = "metrics.json"
SCORED_FILE = "scored_loans.parquet"


def _write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def save_stage1_artifacts(pd_model, feature_spec: dict, split_spec: dict, metrics: dict,
                          scored: pd.DataFrame, out_dir=ARTIFACTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pd_model, out_dir / MODEL_FILE)
    _write_json(feature_spec, out_dir / FEATURES_FILE)
    _write_json(split_spec, out_dir / SPLIT_FILE)
    _write_json(metrics, out_dir / METRICS_FILE)
    scored.to_parquet(out_dir / SCORED_FILE, index=False)
    return {p.name: p.stat().st_size for p in out_dir.iterdir() if p.is_file()}


def load_pd_model(out_dir=ARTIFACTS_DIR):
    """Load the calibrated PD model. Use `model.predict_pd(df)` on a frame with the Stage 1 features."""
    return joblib.load(out_dir / MODEL_FILE)


def load_scored_loans(out_dir=ARTIFACTS_DIR) -> pd.DataFrame:
    return pd.read_parquet(out_dir / SCORED_FILE)


def load_json(name, out_dir=ARTIFACTS_DIR) -> dict:
    return json.loads((out_dir / name).read_text())
