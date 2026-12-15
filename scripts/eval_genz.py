"""GenZ as a published analytical baseline, at the six hold-out levels and on batch 1.

GenZ (Bambhaniya et al., arXiv 2406.01698; package genz-llm 0.0.16) predicts the time of one decode step from the model's operators and
the GPU's specifications. It runs with its defaults, system efficiency 1 and its own collective model, and is
scored only on the models it ships: Llama 3.3 70B as Llama-3.1-70B and DeepSeek-R1 as DeepSeek-V3-Base, both of
the same architecture. Every other model is counted as not covered.
GenZ checks memory against one GPU for the experts of a mixture-of-experts model unless expert parallelism is set,
and the InferenceX runs of DeepSeek-R1 use tensor parallelism, so GenZ places none of them. Runs GenZ cannot place,
there or because the cache does not fit, are counted as not placed and left out of every method's score.

Each GPU is a GenZ system built from our hardware table, so GenZ and our roofline see the same specifications.
`Flops` is the GPU's BF16 peak; GenZ halves compute time at FP8 against it. The decode context is the mean context of our roofline, the prompt plus (output - 1) / 2 tokens.

A calibrated version is a check: one factor per training fold, the median ratio of measured TPOT to GenZ's
prediction over the fold's covered training runs, applied to its test runs. Our methods are scored on exactly the
runs GenZ covers. `--freeze` saves the factor fitted on all covered InferenceX runs, and the GPU systems.

Usage: python -I scripts/eval_genz.py <ServeRoofline-Bench folder> <scores folder of batch 1> <new output folder> [--freeze]
The scores folder is data/results/bench, written by score_bench.py.
"""
import datetime
import hashlib
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, SCORES, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
FREEZE = "--freeze" in sys.argv[4:]
FROZEN = ROOT / "data/frozen/genz"
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
if FREEZE and FROZEN.exists():
    sys.exit(f"{FROZEN} exists, a freeze is never overwritten")
sys.argv = ["eval_wattgpu.py", BENCH, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import eval_wattgpu as w  # noqa: E402
from GenZ import decode_moddeling  # noqa: E402
from serveroofline import batch1_specs as cs  # noqa: E402
from serveroofline import rules  # noqa: E402
from serveroofline.specs import HARDWARE  # noqa: E402

GENZ_MODEL = {"llama70b": "meta-llama/Llama-3.1-70B", "dsr1": "deepseek-ai/DeepSeek-V3-Base",
              "Llama 3.3 70B": "meta-llama/Llama-3.1-70B"}
BENCH_GPUS = {"A100 80GB": ("a100", cs.with_link(cs.A100, 600e9)), "RTX A6000": ("rtxa6000", cs.with_link(cs.RTX_A6000, 63e9)),
              "RTX PRO 6000": ("rtx6000pro", cs.RTX_PRO_6000)}
OURS = ["correction hybrid", "roofline", "uncalibrated"]
NAMES = {"correction hybrid": "correction hybrid", "roofline": "calibrated roofline", "uncalibrated": "roofline TPOT"}


def system(hw):
    return {"Flops": rules.feature_peak(hw) / 1e12, "Memory_size": hw.mem_bytes / 1e9, "Memory_BW": hw.mem_bw / 1e9,
            "ICN": hw.link_bw / 1e9, "real_values": True}


def genz(model, hw, precision, concurrency, prompt, output, tp):
    """GenZ decode step in seconds, or NaN when GenZ cannot place the model."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = decode_moddeling(model=model, batch_size=int(concurrency), input_tokens=int(prompt),
                                   output_tokens=int(round((output - 1) / 2)), Bb=1, system_name=system(hw),
                                   bits=precision, tensor_parallel=int(tp))
        return out["Latency"] / 1e3
    except ValueError:
        return float("nan")


def summary(err):
    """Median and tails over the runs a method predicts, with their count; a calibrated fold without covered
    training runs has no prediction."""
    err = np.asarray(err, dtype=float)
    err = err[np.isfinite(err)]
    return f"{w.summary(err)}  n={len(err)}" if len(err) else "no prediction"


def main():
    OUT.mkdir(parents=True)
    covered = np.array([d[0]["model"] in GENZ_MODEL for d in w.DATA])
    pred = np.full(len(w.DATA), np.nan)
    for i in np.flatnonzero(covered):
        row, r, _ = w.DATA[i]
        pred[i] = genz(GENZ_MODEL[row["model"]], HARDWARE[row["hardware"]], row["precision"], row["conc"],
                       row["isl"], row["osl"], r.tp)
    ids = np.array([str(d[0]["id"]) for d in w.DATA])
    placed = covered & np.isfinite(pred)
    ours = pd.read_csv(ROOT / "data/results/evaluation/eval_predictions.csv", dtype={"id": str})
    rows = []
    for name, values in w.LEVELS:
        for u in values:
            tr, te = w.train_mask(name, u) & placed, w.test_mask(name, u) & placed
            if not te.any():
                continue
            factor = np.median(w.Y[tr] / pred[tr]) if tr.any() else np.nan
            rows += [dict(level=name, fold=str(u), id=ids[i], model=w.DATA[i][0]["model"], measured=w.Y[i],
                          genz=pred[i], genz_calibrated=pred[i] * factor) for i in np.flatnonzero(te)]
    cv = pd.DataFrame(rows).merge(ours.drop(columns="measured"), on=["level", "fold", "id"], how="left", validate="1:1")
    assert cv[OURS].notna().all().all(), "a covered run has no prediction from our methods"
    cv.to_csv(OUT / "cv_genz.csv", index=False)

    lines = ["GenZ baseline, on the runs it covers. Median TPOT error, with 90th and 99th percentiles.", "",
             f"InferenceX runs {len(w.DATA)}, covered models {int(covered.sum())}, placed by GenZ {int(placed.sum())}", "",
             "Cross-validation"]
    methods = ["genz", "genz_calibrated"] + OURS
    for name, _ in w.LEVELS:
        g = cv[cv.level == name]
        lines.append(f"  {name} (n={len(g)})")
        for m in methods:
            lines.append(f"    {NAMES.get(m, m):22} {summary(np.abs(g[m] / g.measured - 1))}")

    runs, _ = w.bench(False)
    scores = pd.concat([pd.read_csv(SCORES / f) for f in ("scores.csv", "scores_rtx6000pro.csv")])
    scores = scores[scores.model == "Llama 3.3 70B"]
    test = []
    for _, b in runs[runs.model.isin(GENZ_MODEL)].iterrows():
        gpu, hw = BENCH_GPUS[b.gpu]
        isl = 1024 if b["shape"] == "1k1k" else 8192
        s = scores[(scores.gpu == gpu) & (scores.tp == b.gpus) & (scores["shape"] == b["shape"]) & (scores.conc == b.concurrency)]
        assert len(s) == 1, (b.gpu, b.gpus, b["shape"], b.concurrency, len(s))
        s = s.iloc[0]
        assert abs(s.measured / b.median_tpot_ms - 1) < 1e-9, "scores and Bench disagree on a measured TPOT"
        test.append(dict(model=b.model, gpu=b.gpu, gpus=b.gpus, shape=b["shape"], concurrency=b.concurrency,
                         measured=b.median_tpot_ms, genz=genz(GENZ_MODEL[b.model], hw, "fp8", b.concurrency, isl, 1024, b.gpus) * 1e3,
                         **{"correction hybrid": s.hybrid, "roofline": s.roofline, "uncalibrated": s.limit}))
    test = pd.DataFrame(test)
    final = np.median(w.Y[placed] / pred[placed])
    test["genz_calibrated"] = test.genz * final
    test.to_csv(OUT / "bench_genz.csv", index=False)
    lines += ["", f"First independent test, Llama 3.3 70B only (n={len(test)}, placed {int(test.genz.notna().sum())})"]
    placed_test = test[test.genz.notna()]
    for older, g in placed_test.groupby(placed_test.gpu.isin(["A100 80GB", "RTX A6000"]), sort=False):
        lines.append(f"  {'A100, RTX A6000' if older else 'RTX PRO 6000'} (n={len(g)})")
        for m in methods:
            err = np.abs(g[m] / g.measured - 1)
            lines.append(f"    {NAMES.get(m, m):22} {summary(err)}  too slow {(g[m] > g.measured).mean():4.0%}")
    (OUT / "genz.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if FREEZE:
        FROZEN.mkdir(parents=True)
        gpus = {k: system(h) for k, h in HARDWARE.items()} | {v[0]: system(v[1]) for v in BENCH_GPUS.values()}
        files = ["scripts/eval_genz.py", "scripts/eval_wattgpu.py", "src/serveroofline/specs.py",
                 "src/serveroofline/batch1_specs.py", "src/serveroofline/calibrate.py", "data/splits/2026-10-28.json"]
        meta = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "package": f"genz-llm {version('genz-llm')}", "settings": {"system_eff": 1, "collective_strategy": "GenZ", "Bb": 1},
                "models": GENZ_MODEL, "calibration_factor": float(final), "calibration_runs": int(placed.sum()),
                "systems": gpus, "files": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                "packages": {p: version(p) for p in ("genz-llm", "numpy", "pandas")}}
        (FROZEN / "freeze.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"froze GenZ, calibration factor {final:.4f} from {int(placed.sum())} runs")


if __name__ == "__main__":
    main()
