"""Check the estimator code, the frozen model, the splits and the snapshot against the hashes saved with the freeze.

Usage: python -I scripts/verify_freeze.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/frozen/final"
meta = json.loads((FROZEN / "freeze.json").read_bytes())
saved = dict(meta["sha256"], **{"data/frozen/final/correction_hybrid.json": meta["model_sha256"]})
absent = [name for name in saved if not (ROOT / name).exists()]
bad = [name for name, digest in saved.items()
       if name not in absent and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
print(f"{len(saved) - len(bad) - len(absent)} of {len(saved)} files match the freeze")
for name in bad:
    print("DIFFERS", name)
for name in absent:
    print("MISSING", name)
if any(name.startswith("data/raw/") for name in absent):
    print("Fetch the InferenceX snapshot first: python -I scripts/fetch_inferencex.py data/raw/2026-10-28")
# Reported cache capacities change the rooflines of these runs, and are read from these folders when present.
missing = [logs for logs in ("data/raw/server_logs_dsr1", "data/raw/server_logs_test") if not any((ROOT / logs).glob("*.txt"))]
for logs in missing:
    print("MISSING", logs)
sys.exit(1 if bad or missing else 0)
