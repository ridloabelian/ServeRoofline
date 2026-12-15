"""Bandwidth scaling, the rule a practitioner would use, at the six hold-out levels and on batch 1.

The TPOT of a run is predicted from a measured reference run with the same model, precision, engine, GPU count, concurrency and lengths
on another GPU, scaled by the ratio of memory bandwidths:

    TPOT on the target = TPOT on the reference x bandwidth of the reference / bandwidth of the target.

In cross-validation the references are the fold's training runs. On batch 1 they are InferenceX runs.
Where several references match, the prediction is the median of their scaled TPOTs. A run without a reference is
not covered, and every method is scored on the covered runs only.

Usage: python -I scripts/eval_bandwidth.py <ServeRoofline-Bench folder> <scores folder of batch 1> <new output folder>
The scores folder is data/results/bench, written by score_bench.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, SCORES, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["eval_wattgpu.py", BENCH, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import eval_wattgpu as w  # noqa: E402
from serveroofline import batch1_specs as cs  # noqa: E402
from serveroofline.specs import HARDWARE  # noqa: E402

OURS = ["correction hybrid", "roofline", "uncalibrated"]
NAMES = {"bandwidth": "bandwidth scaling", "correction hybrid": "correction hybrid", "roofline": "calibrated roofline",
         "uncalibrated": "roofline TPOT"}
BENCH_BW = {"A100 80GB": cs.A100.mem_bw, "RTX A6000": cs.RTX_A6000.mem_bw, "RTX PRO 6000": cs.RTX_PRO_6000.mem_bw}
BENCH_KEY = {"a100": "A100 80GB", "rtxa6000": "RTX A6000", "rtx6000pro": "RTX PRO 6000"}


def setting(row, r):
    return (row["model"], row["precision"], r.framework, r.tp, row["conc"], row["isl"], row["osl"])


KEYS = [setting(row, r) for row, r, _ in w.DATA]
GPU_BW = np.array([HARDWARE[row["hardware"]].mem_bw for row, _, _ in w.DATA])
IDS = np.array([str(row["id"]) for row, _, _ in w.DATA])


def scaled(target_gpu, target_bw, key, pool):
    """Median scaled TPOT over references in `pool` with the same setting on another GPU, or NaN."""
    refs = [i for i in pool if KEYS[i] == key and w.GPU[i] != target_gpu]
    return float(np.median([w.Y[i] * GPU_BW[i] / target_bw for i in refs])) if refs else float("nan")


def summary(err):
    err = np.asarray(err, dtype=float)
    err = err[np.isfinite(err)]
    return f"{w.summary(err)}  n={len(err)}" if len(err) else "no prediction"


def main():
    OUT.mkdir(parents=True)
    ours = pd.read_csv(ROOT / "data/results/evaluation/eval_predictions.csv", dtype={"id": str})
    rows = []
    for name, values in w.LEVELS:
        for u in values:
            tr, te = np.flatnonzero(w.train_mask(name, u)), np.flatnonzero(w.test_mask(name, u))
            by_key = {}
            for i in tr:
                by_key.setdefault(KEYS[i], []).append(i)
            for i in te:
                p = scaled(w.GPU[i], GPU_BW[i], KEYS[i], by_key.get(KEYS[i], []))
                if np.isfinite(p):
                    rows.append(dict(level=name, fold=str(u), id=IDS[i], model=w.MODEL[i], gpu=w.GPU[i],
                                     measured=w.Y[i], bandwidth=p))
    cv = pd.DataFrame(rows).merge(ours.drop(columns="measured"), on=["level", "fold", "id"], how="left", validate="1:1")
    assert cv[OURS].notna().all().all(), "a covered run has no prediction from our methods"
    cv.to_csv(OUT / "cv_bandwidth.csv", index=False)
    lines = ["Bandwidth scaling, on the runs it covers. Median TPOT error, with 90th and 99th percentiles.", "",
             "Cross-validation"]
    for name, _ in w.LEVELS:
        g = cv[cv.level == name]
        lines.append(f"  {name} (covered {len(g)})")
        for m in ["bandwidth"] + OURS:
            lines.append(f"    {NAMES[m]:22} {summary(np.abs(g[m] / g.measured - 1))}")

    runs, _ = w.bench(False)
    scores = pd.concat([pd.read_csv(SCORES / f) for f in ("scores.csv", "scores_rtx6000pro.csv")])
    key_of = {"Llama 3.3 70B": "llama70b"}
    test = []
    allref = list(range(len(w.DATA)))
    for _, b in runs.iterrows():
        if b.model not in key_of:
            continue
        isl = 1024 if b["shape"] == "1k1k" else 8192
        p = scaled(b.gpu, BENCH_BW[b.gpu], (key_of[b.model], "fp8", "vllm", b.gpus, b.concurrency, isl, 1024), allref)
        gpu = {v: k for k, v in BENCH_KEY.items()}[b.gpu]
        s = scores[(scores.model == b.model) & (scores.gpu == gpu) & (scores.tp == b.gpus) & (scores["shape"] == b["shape"])
                   & (scores.conc == b.concurrency)]
        assert len(s) == 1 and abs(s.iloc[0].measured / b.median_tpot_ms - 1) < 1e-9
        s = s.iloc[0]
        test.append(dict(model=b.model, gpu=b.gpu, gpus=b.gpus, shape=b["shape"], concurrency=b.concurrency,
                         measured=b.median_tpot_ms, bandwidth=p * 1e3,
                         **{"correction hybrid": s.hybrid, "roofline": s.roofline, "uncalibrated": s.limit}))
    test = pd.DataFrame(test)
    test.to_csv(OUT / "bench_bandwidth.csv", index=False)
    cov = test[test.bandwidth.notna()]
    lines += ["", f"First independent test: Bench runs of models measured on InferenceX {len(test)}, covered {len(cov)}"]
    for older, g in cov.groupby(cov.gpu.isin(["A100 80GB", "RTX A6000"]), sort=False):
        lines.append(f"  {'A100, RTX A6000' if older else 'RTX PRO 6000'}")
        for m in ["bandwidth"] + OURS:
            lines.append(f"    {NAMES[m]:22} {summary(np.abs(g[m] / g.measured - 1))}  too slow {(g[m] > g.measured).mean():4.0%}")
    (OUT / "bandwidth.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
