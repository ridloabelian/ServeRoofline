"""Do the frozen methods name the faster deployment on our runs? A descriptive check.

Pairs two measured main runs of batches 1 to 3 that share model, lengths and concurrency but differ in GPU type or
GPU count, drops pairs within the repeat noise, and reports how often each frozen method, and a spec-sheet rule,
names the faster deployment. Saved predictions only, with no fitting.

Usage: python -I scripts/decision_pairs.py <ServeRoofline-Bench folder> <ServeRoofline-Predictions folder> <new output folder>
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import batch1_specs, batch3_specs, batch2_specs, rules, specs  # noqa: E402

BENCH, PREDS, OUT = (Path(p) for p in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
HW = {"A100 80GB": batch1_specs.A100, "RTX A6000": batch1_specs.RTX_A6000, "RTX PRO 6000": batch1_specs.RTX_PRO_6000,
      "L40S": batch2_specs.L40S, "H100 SXM": specs.H100, "RTX 4090": batch3_specs.RTX_4090, "L4": batch3_specs.L4,
      "RTX 5090": batch3_specs.RTX_5090}
TIE, BIG = 0.05, 0.20
METHODS = {"hybrid": "Correction hybrid", "roofline": "Calibrated roofline", "limit": "Roofline TPOT"}

runs = pd.concat([pd.read_parquet(f) for f in sorted((BENCH / "runs").glob("*.parquet"))])
runs = runs[(runs.run_type == "measured") & runs.batch.isin(["1", "2", "3"])]
pred = pd.read_parquet(PREDS / "bench.parquet")
d = runs.merge(pred[["server_id", "run", *METHODS]], on=["server_id", "run"], validate="one_to_one")
assert len(d) == len(runs) and d[list(METHODS)].notna().all().all(), "every run needs every prediction"
assert set(d.gpu) <= set(HW), set(d.gpu) - set(HW)

rows = []
for key, g in d.groupby(["model", "shape", "concurrency"]):
    for a, b in combinations(g.itertuples(index=False), 2):
        if (a.gpu, a.gpus) == (b.gpu, b.gpus):
            continue
        gap = max(a.median_tpot_ms, b.median_tpot_ms) / min(a.median_tpot_ms, b.median_tpot_ms) - 1
        if gap <= TIE:
            continue
        faster_a = a.median_tpot_ms < b.median_tpot_ms
        row = dict(group="|".join(map(str, key)), a=f"{a.gpu} x{a.gpus}", b=f"{b.gpu} x{b.gpus}", gap=gap,
                   same_count=a.gpus == b.gpus, batches=f"{a.batch}{b.batch}")
        for m in METHODS:
            row[m] = (getattr(a, m) < getattr(b, m)) == faster_a
        sa = (HW[a.gpu].mem_bw * a.gpus, rules.feature_peak(HW[a.gpu]) * a.gpus)
        sb = (HW[b.gpu].mem_bw * b.gpus, rules.feature_peak(HW[b.gpu]) * b.gpus)
        row["rule"] = sa != sb and (sa > sb) == faster_a
        rows.append(row)
p = pd.DataFrame(rows)

cols = [*METHODS, "rule"]
names = {**METHODS, "rule": "Spec-sheet rule"}
lines = ["Pairs of measured main runs, batches 1 to 3, same model, lengths and concurrency, different deployment.",
         f"Dropped as ties: measured TPOT within {TIE:.0%}. Share naming the faster deployment, with a 95% interval",
         "resampling groups of model, lengths and concurrency.", ""]
rng = np.random.default_rng(0)
for label, sel in (("Same GPU count", p.same_count), ("Different GPU count", ~p.same_count)):
    for band, bs in ((f"{TIE:.0%} to {BIG:.0%} apart", (p.gap > TIE) & (p.gap <= BIG)), (f"more than {BIG:.0%} apart", p.gap > BIG)):
        f = p[sel & bs]
        lines.append(f"{label}, {band}: {len(f)} pairs in {f.group.nunique()} groups")
        if not len(f):
            continue
        groups = [f.index[f.group == g] for g in f.group.unique()]
        for c in cols:
            boot = []
            for idx in rng.integers(0, len(groups), size=(2000, len(groups))):
                i = np.concatenate([groups[k] for k in idx])
                boot.append(f.loc[i, c].mean())
            lines.append(f"  {names[c]:20} {f[c].mean():5.0%}  ({np.percentile(boot, 2.5):.0%} to {np.percentile(boot, 97.5):.0%})")
        lines.append("")

OUT.mkdir(parents=True)
p.to_csv(OUT / "pairs.csv", index=False)
(OUT / "decision_pairs.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
