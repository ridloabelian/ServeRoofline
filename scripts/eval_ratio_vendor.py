"""Split the GPU comparison by same-vendor and cross-vendor pairs, using saved predictions with no fitting.

Pairs differ only in GPU and have a measured gap above 20%, as in eval_ratio.py. The spec rule prefers higher
memory bandwidth, then peak speed, and pairs it cannot separate count as wrong. Writes
data/results/evaluation/eval_ratio_vendor.csv, and never overwrites it.

Usage: python scripts/eval_ratio_vendor.py
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline.specs import HARDWARE  # noqa: E402
from serveroofline import rules  # noqa: E402

OUT = ROOT / "data/results/evaluation/eval_ratio_vendor.csv"
if OUT.exists():
    sys.exit(f"{OUT} exists")
raw = {}
for path in glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json")):
    raw.update({str(r["id"]): r for r in json.loads(Path(path).read_bytes())})
KEYS = ("model", "framework", "precision", "isl", "osl", "conc", "decode_tp", "decode_ep", "decode_dp_attention")
rows = defaultdict(list)
with open(ROOT / "data/results/evaluation/eval_predictions.csv") as handle:
    for r in csv.DictReader(handle):
        rows[r["level"]].append(r)
spec = lambda g: (HARDWARE[g].mem_bw, rules.feature_peak(HARDWARE[g]))  # noqa: E731
out = []
for level, group in rows.items():
    pairs = defaultdict(list)
    for r in group:
        q = raw[r["id"]]
        pairs[tuple(bool(q[k]) if k == "decode_dp_attention" else q[k] for k in KEYS)].append(r)
    tally = defaultdict(lambda: [0, 0, 0, 0])
    for runs in pairs.values():
        for a, b in combinations(runs, 2):
            ga, gb = raw[a["id"]]["hardware"], raw[b["id"]]["hardware"]
            ya, yb = float(a["measured"]), float(b["measured"])
            if ga == gb or max(ya, yb) / min(ya, yb) <= 1.2:
                continue
            kind = "same" if HARDWARE[ga].vendor == HARDWARE[gb].vendor else "cross"
            faster_a = ya < yb
            t = tally[kind]
            t[0] += 1
            t[1] += (float(a["correction hybrid"]) < float(b["correction hybrid"])) == faster_a
            t[2] += (float(a["roofline"]) < float(b["roofline"])) == faster_a
            t[3] += spec(ga) != spec(gb) and (spec(ga) > spec(gb)) == faster_a
    for kind, t in tally.items():
        out.append(dict(level=level, kind=kind, pairs=t[0], hybrid=100 * t[1] / t[0], roofline=100 * t[2] / t[0], rule=100 * t[3] / t[0]))
with open(OUT, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
for row in out:
    print(row["level"], row["kind"], row["pairs"], round(row["hybrid"]), round(row["roofline"]), round(row["rule"]))
