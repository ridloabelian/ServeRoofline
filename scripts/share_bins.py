"""Counts of runs by their share of the roofline bound, for the InferenceX training runs and our main runs of
batches 1 to 3, as in the paper's Figure 1. Only counts per 5% band are written, so the file holds no measured value;
shares of 140% or more fall in the last band.

The share of the bound is the roofline TPOT over the measured TPOT. The InferenceX side needs the measured values,
restored by scripts/restore_measured.py.

Usage: python -I scripts/share_bins.py <new output file>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results/evaluation"
OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; give a new file")

predictions = pd.read_csv(RES / "eval_predictions.csv")
ix = predictions[predictions.level == "near GPU"]
ix_share = 100 * ix.uncalibrated / ix.measured
b1 = pd.concat([pd.read_csv(ROOT / f"data/results/bench/{f}") for f in ("scores.csv", "scores_rtx6000pro.csv")])
b2 = pd.read_csv(RES / "second_test/scores.csv").query("kind == 'main'")
b3 = pd.read_csv(RES / "batch3/scores.csv").query("kind == 'main'")
ours = pd.concat([b1, b2, b3])
ours_share = 100 * ours.limit / ours.measured
assert (len(ix), len(ours)) == (3286, 545)

edges = np.arange(0, 145, 5)
rows = []
for source, share in (("InferenceX", ix_share), ("ServeRoofline-Bench", ours_share)):
    counts = np.histogram(share.clip(upper=edges[-1] - 1e-9), bins=edges)[0]
    rows += [dict(source=source, share_from=lo, share_to=hi, runs=int(n)) for lo, hi, n in zip(edges[:-1], edges[1:], counts)]
    assert counts.sum() == len(share)
table = pd.DataFrame(rows)
above = table[table.share_from >= 70].groupby("source").runs.sum() / table.groupby("source").runs.sum()
assert (round(100 * above["InferenceX"]), round(100 * above["ServeRoofline-Bench"])) == (2, 59)
table.to_csv(OUT, index=False)
print(table.groupby("source").runs.sum().to_dict(), (100 * above).round(1).to_dict())
