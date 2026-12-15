"""Robustness of the evaluation results, from saved predictions, with no fitting.

Reports median error by precision, model, GPU and engine at each level, and paired differences with
intervals that resample the held-out unit (models or GPUs) instead of curves, since those are the
true sample size. An existing output is never overwritten.

Usage: python -I scripts/eval_robust.py
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/evaluation"
OUT = RES / "eval_robust.txt"
if OUT.exists():
    sys.exit(f"{OUT.name} exists, results files are never overwritten")
raw = {}
for f in glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json")):
    for r in json.loads(Path(f).read_bytes()):
        raw[r["id"]] = r
rows = defaultdict(list)
for r in csv.DictReader(open(RES / "eval_predictions.csv")):
    rows[r["level"]].append(r)
METHODS = ("roofline", "correction hybrid", "direct hybrid", "boosting")
lines = []
UNIT = {"near GPU": "hardware", "GPU family": "hardware", "newer generation": "hardware", "model": "model", "architecture": "model", "both": "model"}
for level, rs in rows.items():
    y = np.array([float(r["measured"]) for r in rs])
    err = {m: np.abs(np.array([float(r[m]) for r in rs]) / y - 1) for m in METHODS}
    lines.append(f"\n{level}: {len(rs)} runs")
    for key in ("precision", "model", "hardware", "framework"):
        g = np.array([raw[r["id"]][key] for r in rs])
        for u in sorted(set(g.tolist())):
            s = g == u
            lines.append(f"  {key:10} {u:12} n={s.sum():4}  " + "  ".join(f"{m[:10]} {np.median(err[m][s]):6.1%}" for m in METHODS))
    # Resample whole held-out units.
    unit = np.array([raw[r["id"]][UNIT[level]] for r in rs])
    us = sorted(set(unit.tolist()))
    idx = [np.flatnonzero(unit == u) for u in us]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([idx[i] for i in b]) for b in rng.integers(0, len(us), size=(2000, len(us)))]
    for m in ("direct hybrid", "boosting", "roofline"):
        d = [np.median(err["correction hybrid"][i]) - np.median(err[m][i]) for i in boots]
        lines.append(f"  correction hybrid minus {m}, resampling {len(us)} {UNIT[level]} units: "
                     f"{np.median(err['correction hybrid']) - np.median(err[m]):+.1%}, 95% interval {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%}")
text = "\n".join(lines) + "\n"
OUT.write_text(text)
print(text)
