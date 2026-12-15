"""Intervals for the correction hybrid's lead over the spec rule, or over the calibrated roofline, by vendor pairing and level.

Pairs share runs, so a percentile bootstrap resamples whole groups of runs with the same model, engine, precision,
lengths and GPU layout. Uses saved predictions with no fitting. Writes data/results/evaluation/eval_ratio_vendor_ci.csv, or
eval_ratio_vendor_roofline_ci.csv with --roofline.

Usage: python scripts/eval_ratio_vendor_ci.py [--roofline]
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

ROOFLINE = "--roofline" in sys.argv[1:]
OUT = ROOT / f"data/results/evaluation/eval_ratio_vendor{'_roofline' if ROOFLINE else ''}_ci.csv"
if OUT.exists():
    sys.exit(f"{OUT} exists")
raw = {}
for path in glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json")):
    raw.update({str(r["id"]): r for r in json.loads(Path(path).read_bytes())})
GROUP = ("model", "framework", "precision", "isl", "osl", "decode_tp", "decode_ep", "decode_dp_attention")
spec = lambda g: (HARDWARE[g].mem_bw, rules.feature_peak(HARDWARE[g]))  # noqa: E731
rows = defaultdict(list)
with open(ROOT / "data/results/evaluation/eval_predictions.csv") as handle:
    for r in csv.DictReader(handle):
        rows[r["level"]].append(r)
rng = np.random.default_rng(0)
out = []
for level, group in rows.items():
    curves = defaultdict(lambda: defaultdict(list))
    for r in group:
        q = raw[r["id"]]
        curves[tuple(bool(q[k]) if k == "decode_dp_attention" else q[k] for k in GROUP)][q["conc"]].append(r)
    tally = {"same": [], "cross": []}
    for by_conc in curves.values():
        t = {"same": [0, 0, 0], "cross": [0, 0, 0]}
        for runs in by_conc.values():
            for a, b in combinations(runs, 2):
                ga, gb = raw[a["id"]]["hardware"], raw[b["id"]]["hardware"]
                ya, yb = float(a["measured"]), float(b["measured"])
                if ga == gb or max(ya, yb) / min(ya, yb) <= 1.2:
                    continue
                kind = "same" if HARDWARE[ga].vendor == HARDWARE[gb].vendor else "cross"
                faster = ya < yb
                t[kind][0] += 1
                t[kind][1] += (float(a["correction hybrid"]) < float(b["correction hybrid"])) == faster
                if ROOFLINE:
                    t[kind][2] += (float(a["roofline"]) < float(b["roofline"])) == faster
                else:
                    t[kind][2] += spec(ga) != spec(gb) and (spec(ga) > spec(gb)) == faster
        for kind in t:
            if t[kind][0]:
                tally[kind].append(t[kind])
    for kind, values in tally.items():
        v = np.array(values, dtype=float)
        lead = lambda m: 100 * (m[:, 1].sum() - m[:, 2].sum()) / m[:, 0].sum()  # noqa: E731
        boot = [lead(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]
        out.append(dict(level=level, kind=kind, groups=len(v), lead=lead(v), low=np.percentile(boot, 2.5), high=np.percentile(boot, 97.5)))
with open(OUT, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
for row in out:
    print(row["level"], row["kind"], row["groups"], round(row["lead"], 1), round(row["low"], 1), round(row["high"], 1))
