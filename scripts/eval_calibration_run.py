"""Which measured run calibrates best, and does a run carry over to another GPU count?

Uses the saved predictions of batches 2 to 5, with no fitting. Part 1 tries every measured setting as the one
calibration run of each GPU, GPU count and model (and engine, in batch 5), rescales the method by its error on that
run, and scores the group's other runs. Part 2 takes batch 4's runs on two and four H100 and rescales each method
by the 1k/1k run at concurrency 8 on one H100, against the same setting at the run's own GPU count; both are scored
on the runs that calibrate neither.

Usage: python -I scripts/eval_calibration_run.py <new output folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV, OUT = ROOT / "data/results/evaluation", Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
BATCHES = [("2", "second_test"), ("3", "batch3"), ("4", "batch4"), ("5", "batch5")]
SETTINGS = ["1k1k_1", "1k1k_8", "1k1k_64", "8k1k_2", "8k1k_16", "8k1k_64", "1k8k_8"]
METHODS = {"limit": "roofline TPOT", "hybrid": "correction hybrid, InferenceX",
           "re_hybrid": "correction hybrid, InferenceX and batches 1 and 2"}


def main_runs(folder):
    d = pd.read_csv(EV / folder / "calibration.csv", float_precision="round_trip")
    d = d[d.kind == "main"]
    if folder == "batch5":
        d = d[d.source == "batch5"]
    else:
        d = d.assign(engine="vllm")
    return d.assign(setting=d["shape"] + "_" + d.conc.astype(str))


def error(pred, measured):
    return (pred / measured - 1).abs()


def each_setting():
    rows = []
    for batch, folder in BATCHES:
        d = main_runs(folder)
        for m in METHODS:
            # Batch 2 is in the training data of the hybrid trained with batches 1 and 2; batch 5 repeats it on vLLM.
            use = d[d.engine != "vllm"] if (m, batch) == ("re_hybrid", "5") else d
            if m not in use or (m, batch) == ("re_hybrid", "2"):
                continue
            for s in SETTINGS:
                errs = []
                for _, g in use.groupby(["gpu", "tp", "model", "engine"]):
                    c = g[g.setting == s]
                    if len(c) == 1:
                        rest = g[g.setting != s]
                        errs += list(error(rest[m] * c.measured.iloc[0] / c[m].iloc[0], rest.measured))
                if errs:
                    rows.append(dict(batch=batch, method=m, calibration_run=s, scored=len(errs),
                                     median=100 * np.median(errs), p90=100 * np.percentile(errs, 90)))
    return pd.DataFrame(rows)


def other_gpu_count():
    d = main_runs("batch4")
    d = d[d.gpu == "h100"]
    rows = []
    for model, g in d.groupby("model"):
        one = g[(g.tp == 1) & (g.setting == "1k1k_8")]
        scored = g[(g.tp > 1) & g.calibration_run.isna()]
        if len(one) != 1 or scored.empty:
            continue
        for m in METHODS:
            rows.append(pd.DataFrame(dict(
                model=model, tp=scored.tp, setting=scored.setting, method=m, measured=scored.measured,
                none=scored[m], own_count=scored[f"{m}_one"], one_gpu=scored[m] * one.measured.iloc[0] / one[m].iloc[0])))
    return pd.concat(rows, ignore_index=True)


def main():
    a, b = each_setting(), other_gpu_count()
    lines = []
    for m, label in METHODS.items():
        x = a[a.method == m]
        med = x.pivot(index="calibration_run", columns="batch", values="median").reindex(SETTINGS)
        p90 = x.pivot(index="calibration_run", columns="batch", values="p90").reindex(SETTINGS)
        lines += [f"{label}: median TPOT error in percent (90th percentile) with each setting as the calibration run, by batch",
                  (med.round(1).astype(str) + " (" + p90.round(0).astype("Int64").astype(str) + ")").to_string(), ""]
    n = b[b.method == "limit"]
    lines.append(f"Batch 4, two and four H100: {len(n)} scored runs of {n.model.nunique()} models. Median TPOT error in percent "
                 "(90th percentile)")
    for m, label in METHODS.items():
        x = b[b.method == m]
        cells = []
        for col, name in (("none", "no run"), ("own_count", "run at the same GPU count"), ("one_gpu", "run on one GPU")):
            e = 100 * error(x[col], x.measured)
            cells.append(f"{name} {e.median():.1f} ({e.quantile(0.9):.0f})")
        lines.append(f"  {label}: " + ", ".join(cells))
    OUT.mkdir(parents=True)
    a.to_csv(OUT / "each_setting.csv", index=False)
    b.to_csv(OUT / "other_gpu_count.csv", index=False)
    (OUT / "calibration_run.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
