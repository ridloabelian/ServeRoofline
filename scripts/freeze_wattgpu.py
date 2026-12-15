"""Fit WattGPU as released on all InferenceX runs and freeze it.

Saves the fitted pipeline, its hash, the hashes of the code and inputs it depends on, and package versions under
data/frozen/wattgpu. Checks that the frozen model reproduces the saved predictions on batch 1 exactly.
An existing freeze is never overwritten.

Usage: python -I scripts/freeze_wattgpu.py <ServeRoofline-Bench folder>
"""
import datetime
import hashlib
import json
import pickle
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/frozen/wattgpu"
if OUT.exists():
    sys.exit(f"{OUT} exists, a freeze is never overwritten")
sys.argv = ["eval_wattgpu.py", sys.argv[1], str(ROOT / "data/results/evaluation/wattgpu_unused")]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wattgpu as w  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


fit = w.model().fit(w.frame(False), w.Y)
_, bench = w.bench(False)
saved = pd.read_csv(ROOT / "data/results/evaluation/wattgpu/bench_as_released.csv")
# The saved CSV holds float32 predictions written as text, so allow a relative difference of 1e-6.
assert np.allclose(fit.predict(bench) * 1e3, saved.predicted.to_numpy(), rtol=1e-6, atol=0), "frozen model does not reproduce the first test"
OUT.mkdir(parents=True)
blob = pickle.dumps(fit)
(OUT / "model.pkl").write_bytes(blob)
files = ["scripts/eval_wattgpu.py", "scripts/freeze_wattgpu.py", "src/serveroofline/wattgpu_specs.py",
         "src/serveroofline/specs.py", "src/serveroofline/calibrate.py", "data/splits/2026-10-28.json"]
files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data/raw/2026-10-28").glob("benchmarks_*.json"))
meta = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "version": "as released", "runs": len(w.Y), "settings": w.SETTINGS, "numeric": w.NUMERIC,
        "categorical": w.CATEGORICAL, "model_sha256": hashlib.sha256(blob).hexdigest(),
        "files": {f: sha(ROOT / f) for f in files},
        "packages": {p: version(p) for p in ("xgboost", "scikit-learn", "numpy", "pandas")}}
(OUT / "freeze.json").write_text(json.dumps(meta, indent=1) + "\n")
print(f"froze {meta['runs']} runs, model {meta['model_sha256'][:12]}")
