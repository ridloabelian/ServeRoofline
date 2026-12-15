"""Output throughput per GPU derived from each method's predicted TPOT, scored against measured throughput.

Predicted throughput per GPU is min(concurrency, running batch) / predicted TPOT / GPUs, where the running batch is
the one the roofline computes from KV-cache memory. TTFT is left out. Nothing is refitted: the TPOT predictions are
the saved ones, zero-shot and with one measured run on the target GPU. The floor applies the same formula to the
measured TPOT, so it is the error a perfect TPOT estimate would still have.

Cross-validation scores the InferenceX runs at the six levels (zero-shot) and at the three levels with an unseen GPU
(one run). The blind tests are those of the paper's main results table, with the same runs. Each test is reported on
all its runs, on its runs other than 8k/1k at concurrency 64, and on those 8k/1k runs alone.

Usage: python -I scripts/eval_throughput.py <ServeRoofline-Bench folder> <ServeRoofline-Predictions folder>
           <ServeRoofline-InferenceX-Audit folder> <new output folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, PRED, AUDIT, OUT = (Path(a) for a in sys.argv[1:5])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
EV = ROOT / "data/results/evaluation"

NEW_FAMILIES = {"Granite 4.2 8B", "OLMo 3 7B", "MiniCPM5 2B", "Nemotron 3 Nano 4B"}
ONE_CV = {"roofline TPOT": "uncalibrated", "calibrated roofline": "roofline", "correction hybrid": "correction hybrid"}
LEVELS = ["near GPU", "GPU family", "newer generation", "model", "architecture", "both"]


def err(pred, meas):
    return 100 * np.abs(np.asarray(pred, float) / np.asarray(meas, float) - 1)


def stats(e):
    e = np.asarray(e, float)
    e = e[~np.isnan(e)]
    return (len(e), float(np.median(e)), float(np.percentile(e, 90))) if len(e) else (0, np.nan, np.nan)


def parts(frame):
    """All runs, runs other than 8k/1k at concurrency 64, and those 8k/1k runs."""
    hot = (frame["shape"] == "8k1k") & (frame["conc"] == 64)
    return {"all": frame, "without 8k/1k at 64": frame[~hot], "8k/1k at 64": frame[hot]}


rows = []


def score(test, frame, columns, tpot_unit, floor=True):
    """Throughput error of each column, and the formula's floor from the measured TPOT, on each part of the frame."""
    for part, f in parts(frame).items():
        if not len(f):
            continue
        batch = np.minimum(f["conc"], f["running_batch"])
        thr = lambda tpot: batch / (tpot * tpot_unit) / f["gpus"]  # noqa: E731
        n, med, p90 = stats(err(thr(f["measured_tpot"]), f["measured_thr"]))
        if floor:
            rows.append(dict(test=test, part=part, method="floor (measured TPOT)", setting="", runs=n, median=med, p90=p90,
                         tpot_median=0.0))
        for method, (setting, col) in columns.items():
            if col not in f or f[col].isna().all():
                continue
            g = f[f[col].notna()]
            gb = np.minimum(g["conc"], g["running_batch"])
            n, med, p90 = stats(err(gb / (g[col] * tpot_unit) / g["gpus"], g["measured_thr"]))
            rows.append(dict(test=test, part=part, method=method, setting=setting, runs=n, median=med, p90=p90,
                             tpot_median=stats(err(g[col], g["measured_tpot"]))[1]))


# Cross-validation on InferenceX.
raw = {}
for p in (ROOT / "data/raw/2026-10-28").glob("benchmarks_*.json"):
    raw.update({str(r["id"]): r for r in json.loads(p.read_bytes())})
audit = pd.read_csv(AUDIT / "runs.csv", dtype={"id": str}).set_index("id")
ix = pd.DataFrame({i: dict(conc=raw[i]["conc"], gpus=raw[i]["decode_tp"], shape=f"{raw[i]['isl'] // 1000}k{raw[i]['osl'] // 1000}k",
                           measured_tpot=raw[i]["metrics"]["median_tpot"], measured_thr=raw[i]["metrics"]["output_tput_per_gpu"],
                           running_batch=audit.loc[i, "running_batch"]) for i in audit.index}).T
ix = ix.astype({c: float for c in ("conc", "gpus", "measured_tpot", "measured_thr", "running_batch")})
cv = pd.read_csv(EV / "eval_predictions.csv", dtype={"id": str})
assert np.allclose(cv.measured, ix.loc[cv.id, "measured_tpot"])
watt = pd.read_csv(EV / "wattgpu/cv_as_released.csv")
assert (watt.level.to_numpy() == cv.level.to_numpy()).all() and np.allclose(watt.measured, cv.measured)
cv["wattgpu"] = watt.predicted.to_numpy()
cv = cv.join(ix.drop(columns="measured_tpot"), on="id").assign(measured_tpot=cv.measured)
cv_cols = {m: ("zero-shot", c) for m, c in (("roofline TPOT", "uncalibrated"), ("median efficiency", "median efficiency"),
                                              ("gradient boosting", "boosting"), ("direct hybrid", "direct hybrid"),
                                              ("correction hybrid", "correction hybrid"), ("calibrated roofline", "roofline"),
                                              ("WattGPU", "wattgpu"))}
for level in LEVELS:
    score(f"cross-validation, {level}", cv[cv.level == level], cv_cols, 1)
one = pd.read_csv(EV / "one_run/one_run_predictions.csv", dtype={"id": str})
one = one.pivot_table(index=["level", "id"], columns="method", values="one").reset_index()
one = one.join(ix, on="id")
for level in one.level.unique():
    score(f"cross-validation, {level}", one[one.level == level],
          {f"{name}, one run": ("one run", col) for name, col in ONE_CV.items()}, 1, floor=False)

# Blind tests on ServeRoofline-Bench.
pred = pd.read_parquet(PRED / "bench.parquet")
bench = pd.concat([pd.read_parquet(BENCH / f"runs/{s}.parquet") for s in ("train", "test")])
b = pred.merge(bench, on=["server_id", "run"], how="left", validate="1:1")
b = b.rename(columns={"concurrency": "conc"}).assign(
    measured_tpot=b.median_tpot_ms, measured_thr=b.output_throughput / b.gpus, batch=b.batch.astype(str))
scored = b.calibration_run.isna()
tests = {
    "Batch 1": b[(b.batch == "1") & (b["shape"] != "1k8k")],
    "Batch 2": b[b.batch == "2"],
    "Batch 3": b[(b.batch == "3") & scored],
    "Batch 4, new model families": b[(b.batch == "4") & b.model.isin(NEW_FAMILIES) & (b.gpu != "MI350X") & scored],
    "Batch 4, two and four H100 SXM": b[(b.batch == "4") & (b.gpu == "H100 SXM") & (b.gpus > 1) & scored],
    "Batch 4, MI350X, default kernels": b[(b.batch == "4") & (b.gpu == "MI350X") & (b.kernels == "default") & scored],
    "Batch 4, MI350X, AITER kernels": b[(b.batch == "4") & (b.gpu == "MI350X") & (b.kernels == "AITER") & scored],
    "Batch 5, SGLang": b[(b.batch == "5") & (b.engine == "sglang") & ~b.prefix_caching.astype(bool) & scored],
    "Batch 5, vLLM": b[(b.batch == "5") & (b.engine == "vllm") & scored],
}
blind_zero = {"roofline TPOT": "limit", "calibrated roofline": "roofline", "correction hybrid (IX)": "hybrid",
              "correction hybrid (IX+B)": "re_hybrid", "WattGPU": "wattgpu"}
blind_one = {"roofline TPOT": "limit_one", "calibrated roofline": "roofline_one", "correction hybrid (IX)": "hybrid_one",
             "correction hybrid (IX+B)": "re_hybrid_one", "calibrated roofline (IX+B)": "re_roofline_one"}
for name, f in tests.items():
    cols = {m: ("zero-shot", c) for m, c in blind_zero.items()}
    if name != "Batch 1":
        cols.update({f"{m}, one run": ("one run", c) for m, c in blind_one.items()})
    if name in ("Batch 1", "Batch 2", "Batch 5, vLLM"):
        cols = {m: v for m, v in cols.items() if "IX+B" not in m}
    score(name, f.copy(), cols, 1e-3)

res = pd.DataFrame(rows)
assert not res.duplicated(["test", "part", "method"]).any()
# The runs and TPOT errors must be those of the paper's main results table.
main = {"Batch 1": (224, 41.8, 37.0), "Batch 2": (258, 40.8, 25.6), "Batch 3": (45, 63.0, 17.6),
        "Batch 4, new model families": (35, 55.5, 25.3), "Batch 4, two and four H100 SXM": (20, 20.6, 40.8),
        "Batch 4, MI350X, default kernels": (20, 23.9, 75.4), "Batch 4, MI350X, AITER kernels": (20, 44.7, 55.9),
        "Batch 5, SGLang": (20, 46.3, 29.3), "Batch 5, vLLM": (15, 47.5, 27.1)}
for test, (n, ix_med, lim_med) in main.items():
    r = res[(res.test == test) & (res.part == "all")].set_index("method")
    assert r.loc["correction hybrid (IX)", "runs"] == n, (test, r.loc["correction hybrid (IX)", "runs"])
    assert round(r.loc["correction hybrid (IX)", "tpot_median"], 1) == ix_med, (test, r.loc["correction hybrid (IX)", "tpot_median"])
    assert round(r.loc["roofline TPOT", "tpot_median"], 1) == lim_med, (test, r.loc["roofline TPOT", "tpot_median"])
near = res[(res.test == "cross-validation, near GPU") & (res.part == "all")].set_index("method")
assert round(near.loc["roofline TPOT", "tpot_median"], 1) == 68.5 and round(near.loc["correction hybrid", "tpot_median"], 1) == 11.7

OUT.mkdir(parents=True)
res.to_csv(OUT / "throughput.csv", index=False, float_format="%.4f")
with open(OUT / "throughput.txt", "w") as fh:
    fh.write("Median throughput error in percent (90th percentile), with the median TPOT error on the same runs\n")
    for (test, part), g in res.groupby(["test", "part"], sort=False):
        fh.write(f"\n{test}, {part}\n")
        for r in g.itertuples():
            fh.write(f"  {r.method:<40} runs {r.runs:>5}  throughput {r.median:6.1f} ({r.p90:6.1f})  TPOT {r.tpot_median:6.1f}\n")
print((OUT / "throughput.txt").read_text())
