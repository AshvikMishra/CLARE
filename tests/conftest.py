"""Shared fixtures [F-05]. The tests read the saved artifacts, so run the Stage 1-4 notebooks first.

Run from the repo root:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from clare.config import ARTIFACTS_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR  # noqa: E402

NEEDED = [ARTIFACTS_DIR / "pd_model.joblib", ARTIFACTS_DIR / "scored_loans.parquet",
          STAGE2_DIR / "ri_model.joblib", STAGE3_DIR / "priced_pd.joblib", STAGE4_DIR / "engine.json"]
missing = [str(p.relative_to(REPO_ROOT)) for p in NEEDED if not p.exists()]
ARTIFACT_FREE = {"test_economics.py", "test_replay.py", "test_metrics.py"}   # closed-form checks: run on a fresh clone too

SAMPLE = 2000


def pytest_collection_modifyitems(config, items):
    """Without the notebook outputs, skip the tests that read them (a module-level skip here would
    abort collection) and still run the artifact-free ones."""
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"artifacts missing ({', '.join(missing)}); run the Stage 1-5 notebooks first")
    for item in items:
        if item.path.name not in ARTIFACT_FREE:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def engine():
    from clare.engine import DecisionEngine
    return DecisionEngine.load(device="cpu", check=True)


@pytest.fixture(scope="session")
def scored():
    from clare.artifacts import load_scored_loans
    return load_scored_loans()


@pytest.fixture(scope="session")
def test_sample(scored):
    """2,000 random 2015 loans, with their Stage 3 decisions."""
    test = scored[scored["split"] == "test"].reset_index(drop=True)
    s3 = pd.read_parquet(STAGE3_DIR / "decisions.parquet")
    s3 = s3[s3["year"] == 2015].reset_index(drop=True)
    assert (s3["id"].to_numpy() == test["id"].to_numpy()).all()
    idx = test.sample(SAMPLE, random_state=0).index
    return test.loc[idx].reset_index(drop=True), s3.loc[idx].reset_index(drop=True)


@pytest.fixture(scope="session")
def pool_sample():
    rejects = pd.read_parquet(STAGE2_DIR / "scored_rejects.parquet")
    pool = rejects[rejects["expansion_pool"]]
    return pool.sample(SAMPLE, random_state=0).reset_index(drop=True)
