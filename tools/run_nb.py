"""Execute a notebook in place (outputs saved even if a cell fails).

Usage (from the repo root): python tools/run_nb.py stage-4/stage4-decision-engine.ipynb
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
t = time.time()
client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(Path(path).parent)}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
    print(f"done in {time.time() - t:.0f}s")
