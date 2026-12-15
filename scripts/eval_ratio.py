"""Do errors cancel when comparing two GPUs on the same workload?

For pairs of scored runs that differ only in GPU, compares predicted and measured speed
ratios at each hold-out level, and reports how often the faster GPU is called correctly,
overall and when the measured difference exceeds 20%, against a spec-sheet rule. Uses saved
predictions, with no fitting.

Usage: python -I scripts/eval_ratio.py <predictions csv>
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline.specs import HARDWARE  # noqa: E402
from serveroofline import rules  # noqa: E402

raw = {}
for f in glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json")):
    for r in json.loads(Path(f).read_bytes()):
        raw[r["id"]] = r
rows = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    rows[r["level"]].append(r)
METHODS = ("uncalibrated", "boosting", "direct hybrid", "correction hybrid", "roofline")
for level, rs in rows.items():
    groups = defaultdict(list)
    for r in rs:
        q = raw[r["id"]]
        groups[(q["model"], q["framework"], q["precision"], q["isl"], q["osl"], q["conc"], q["decode_tp"],
                q["decode_ep"], bool(q["decode_dp_attention"]))].append(r)
    pairs = [p for g in groups.values() for p in combinations(g, 2) if raw[p[0]["id"]]["hardware"] != raw[p[1]["id"]]["hardware"]]
    if not pairs:
        print(f"\n{level}: no pairs")
        continue
    y = np.array([float(a["measured"]) / float(b["measured"]) for a, b in pairs])
    big = np.abs(np.log(y)) > np.log(1.2)
    print(f"\n{level}: {len(pairs)} pairs, {int(big.sum())} with a measured difference above 20%")
    print(f"  {'method':18} {'absolute':>9} {'ratio':>7} {'ratio p90':>10} {'right':>6} {'right, >20%':>12}")
    y1 = np.array([float(r["measured"]) for r in rs])
    for m in METHODS:
        abs_e = np.median(np.abs(np.array([float(r[m]) for r in rs]) / y1 - 1))
        p = np.array([float(a[m]) / float(b[m]) for a, b in pairs])
        e = np.abs(p / y - 1)
        ok = np.sign(np.log(p)) == np.sign(np.log(y))
        print(f"  {m:18} {abs_e:9.1%} {np.median(e):7.1%} {np.percentile(e, 90):10.1%} {ok.mean():6.0%} {ok[big].mean():12.0%}")

    def spec(r):
        h = HARDWARE[raw[r["id"]]["hardware"]]
        return (h.mem_bw, rules.feature_peak(h))

    # Spec-sheet rule, higher memory bandwidth then peak speed. Ties count as wrong.
    rule = np.array([0 if spec(a) == spec(b) else (-1 if spec(a) > spec(b) else 1) for a, b in pairs])
    ok = rule == np.sign(np.log(y))
    print(f"  {'spec sheet':18} {'':9} {'':7} {'':10} {ok.mean():6.0%} {ok[big].mean():12.0%}")
