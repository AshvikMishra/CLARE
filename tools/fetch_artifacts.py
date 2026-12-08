"""Download the trained models and outputs of Stages 1-6 instead of re-running the notebooks.

    python tools/fetch_artifacts.py            # writes artifacts/ at the repo root

The zip is a GitHub Release asset. Its SHA-256 is pinned below, so a changed or partial download is refused.
The provenance checks (`check_provenance`, run by `DecisionEngine.load`) then confirm the stages fit together.
Re-running any notebook replaces these files with your own; that is expected.
"""
import hashlib
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/AshvikMishra/CLARE/releases/download/artifacts-v2/clare-artifacts.zip"
SHA256 = "2378c68fe59e325af6330995a5c8c82ca6e16a03d746aa66add8a041a08c0022"
REPO_ROOT = Path(__file__).resolve().parents[1]


def main(force: bool = False) -> None:
    target = REPO_ROOT / "artifacts"
    if (target / "stage4" / "engine.json").exists() and not force:
        print("artifacts/ already present; pass --force to overwrite")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clare-artifacts.zip"
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHA256:
            sys.exit(f"checksum mismatch: got {digest}, expected {SHA256}")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if any(not n.startswith("artifacts/") or ".." in n for n in names):
                sys.exit("unexpected paths in the zip")
            z.extractall(REPO_ROOT)
    print(f"extracted {len(names)} files to {target}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
