"""Save and load Stage 1 outputs for downstream stages (S1-04).

Provenance [F-04]: every stage folder written with `save_bundle` gets a `provenance.json` holding the
version of the Stage 1 model it was built from (a hash of the model file and feature list).
`check_provenance` raises if a stage's outputs were built from a different Stage 1 model.

Upstream versions [F-19]: a stage that reads other stages' outputs (Stage 4 reads Stages 2 and 3) also
records their versions (`stage_version`: a hash of their model and settings files). Re-running Stage 2
or 3 without re-running Stage 4 is then caught too.
"""
import hashlib
import json

import joblib
import pandas as pd

from .config import ARTIFACTS_DIR

MODEL_FILE = "pd_model.joblib"
FEATURES_FILE = "feature_list.json"
SPLIT_FILE = "split.json"
METRICS_FILE = "metrics.json"
SCORED_FILE = "scored_loans.parquet"
PROVENANCE_FILE = "provenance.json"


class StaleArtifactError(RuntimeError):
    """A stage's outputs were built from different upstream outputs than the ones on disk."""


VERSION_EXCLUDE = {METRICS_FILE, PROVENANCE_FILE}


def stage1_version(out_dir=ARTIFACTS_DIR) -> str:
    """Short hash identifying the Stage 1 model: the model file plus the feature list."""
    h = hashlib.sha256()
    for name in (MODEL_FILE, FEATURES_FILE):
        h.update((out_dir / name).read_bytes())
    return h.hexdigest()[:12]


def stage_version(stage_dir) -> str:
    """Short hash of a stage folder's models and settings (*.joblib, *.json except metrics and provenance)."""
    h = hashlib.sha256()
    files = sorted(p for p in stage_dir.iterdir()
                   if p.suffix in (".joblib", ".json") and p.name not in VERSION_EXCLUDE)
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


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


def save_bundle(out_dir, models: dict | None = None, jsons: dict | None = None, frames: dict | None = None,
                upstream=()):
    """Save models (joblib), dicts (json) and DataFrames (parquet) under out_dir; return file sizes.

    upstream: other stage folders this stage was built from; their versions are recorded [F-19].
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in (models or {}).items():
        joblib.dump(obj, out_dir / f"{name}.joblib")
    for name, obj in (jsons or {}).items():
        _write_json(obj, out_dir / f"{name}.json")
    for name, df in (frames or {}).items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    _write_json({"stage1_version": stage1_version(),
                 "upstream": {d.name: stage_version(d) for d in upstream}}, out_dir / PROVENANCE_FILE)
    return {p.name: p.stat().st_size for p in sorted(out_dir.iterdir()) if p.is_file()}


def load_model(name, out_dir):
    return joblib.load(out_dir / f"{name}.joblib")


def load_pd_model(out_dir=ARTIFACTS_DIR):
    """Load the calibrated PD model. Use `model.predict_pd(df)` on a frame with the Stage 1 features."""
    return joblib.load(out_dir / MODEL_FILE)


def load_scored_loans(out_dir=ARTIFACTS_DIR) -> pd.DataFrame:
    return pd.read_parquet(out_dir / SCORED_FILE)


def load_json(name, out_dir=ARTIFACTS_DIR) -> dict:
    return json.loads((out_dir / name).read_text())


def check_provenance(*stage_dirs, stage1_dir=ARTIFACTS_DIR) -> str:
    """Raise StaleArtifactError unless every stage folder was built from the current Stage 1 model."""
    current = stage1_version(stage1_dir)
    for d in stage_dirs:
        path = d / PROVENANCE_FILE
        if not path.exists():
            raise StaleArtifactError(f"{d.name}: no {PROVENANCE_FILE}; re-run that stage's notebook")
        prov = json.loads(path.read_text())
        built = prov.get("stage1_version")
        if built != current:
            raise StaleArtifactError(f"{d.name} was built from Stage 1 model {built}, but the current model is "
                                     f"{current}; re-run the notebooks from {d.name} onwards")
        for name, version in prov.get("upstream", {}).items():
            now = stage_version(d.parent / name)
            if now != version:
                raise StaleArtifactError(f"{d.name} was built from {name} version {version}, but {name} is now "
                                         f"{now}; re-run the {d.name} notebook")
    return current
