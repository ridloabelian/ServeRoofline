"""Calibration on one or two measured runs on the target GPU, over the saved cross-validation predictions.

At the three levels with an unseen GPU, each method's out-of-fold predictions for a GPU, GPU count and model are rescaled by measured / predicted on one
run (the 1k/1k run at the concurrency nearest 8) or, with two runs, by that ratio interpolated in log space towards
the 8k/1k run at the concurrency nearest 64, along the log of concurrency x mean decode context. The methods are not
refitted. Both versions are scored on the same runs, leaving out every calibration run.

Usage: python -I scripts/eval_one_run.py <ServeRoofline-Bench folder> <new output folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, OUT = sys.argv[1], Path(sys.argv[2])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["eval_wattgpu.py", BENCH, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wattgpu as w  # noqa: E402

METHODS = ["correction hybrid", "roofline", "uncalibrated"]
NAMES = {"correction hybrid": "correction hybrid", "roofline": "calibrated roofline", "uncalibrated": "roofline TPOT"}
LEVELS = ["near GPU", "GPU family", "newer generation"]
ENGINE = {"vllm": 0, "sglang": 1, "trt": 2, "atom": 3}
PRECISION = {"bf16": 0, "fp8": 1, "fp4": 2}


def runs_table():
    rows = []
    for row, r, _ in w.DATA:
        rows.append(dict(id=str(row["id"]), gpu=row["hardware"], model=row["model"], isl=row["isl"], osl=row["osl"],
                         conc=row["conc"], tp=r.tp, engine=r.framework, precision=row["precision"],
                         load=np.log(row["conc"] * r.context)))
    return pd.DataFrame(rows)


def pick(g, isl, osl, target, higher):
    """The calibration run of one GPU, GPU count and model: the shape (isl, osl), concurrency nearest `target`, then the rule's
    order on GPU count, engine, precision and run id. None if the shape is absent."""
    s = g[(g.isl == isl) & (g.osl == osl)]
    if s.empty:
        return None
    gap = (np.log(s.conc) - np.log(target)).abs()
    s = s.assign(gap=gap.round(9), tie=-s.conc if higher else s.conc, e=s.engine.map(ENGINE),
                 p=s.precision.map(PRECISION), n=s.id.astype(int))
    return s.sort_values(["gap", "tie", "tp", "e", "p", "n"]).index[0]


def calibration_runs(g):
    first = pick(g, 1024, 1024, 8, False)
    if first is None:
        shortest = g.sort_values(["isl", "osl"]).iloc[0]
        first = pick(g, shortest.isl, shortest.osl, 8, False)
    second = pick(g, 8192, 1024, 64, True)
    if second is None:
        second = pick(g, 1024, 8192, 64, True)
    return first, second


def summary(err):
    return f"{np.median(err):6.1%} ({np.percentile(err, 90):4.0%}, {np.percentile(err, 99):4.0%})"


def main():
    OUT.mkdir(parents=True)
    meta = runs_table().set_index("id")
    pred = pd.read_csv(ROOT / "data/results/evaluation/eval_predictions.csv", dtype={"fold": str, "id": str})
    pred = pred[pred.level.isin(LEVELS)].join(meta, on="id")
    assert pred.gpu.notna().all()
    lines = ["Calibration on measured runs on the target GPU. Median TPOT error (90th, 99th percentile), on runs that are",
             "not calibration runs.", ""]
    out = []
    for level in LEVELS:
        p = pred[pred.level == level].reset_index(drop=True)
        cal = {m: {"one": p[m].to_numpy().copy(), "two": p[m].to_numpy().copy()} for m in METHODS}
        keep = np.ones(len(p), bool)
        pairs = 0
        for (fold, gpu, _, model), idx in p.groupby(["fold", "gpu", "tp", "model"]).indices.items():
            g = p.loc[idx]
            first, second = calibration_runs(g)
            keep[first] = False
            if second is not None:
                keep[second] = False
                pairs += 1
            for m in METHODS:
                r1 = np.log(p.at[first, "measured"] / p.at[first, m])
                cal[m]["one"][idx] *= np.exp(r1)
                if second is None or p.at[second, "load"] == p.at[first, "load"]:
                    cal[m]["two"][idx] *= np.exp(r1)
                    continue
                r2 = np.log(p.at[second, "measured"] / p.at[second, m])
                x1, x2 = p.at[first, "load"], p.at[second, "load"]
                t = np.clip((p.loc[idx, "load"].to_numpy() - x1) / (x2 - x1), 0, 1)
                cal[m]["two"][idx] *= np.exp(r1 + t * (r2 - r1))
        y = p.measured.to_numpy()[keep]
        lines.append(f"{level}: scored {int(keep.sum())} of {len(p)}, GPU-model groups "
                     f"{p.groupby(['fold', 'gpu', 'tp', 'model']).ngroups}, with a second run {pairs}")
        for m in METHODS:
            e0 = np.abs(p[m].to_numpy()[keep] / y - 1)
            e1 = np.abs(cal[m]["one"][keep] / y - 1)
            e2 = np.abs(cal[m]["two"][keep] / y - 1)
            lines.append(f"  {NAMES[m]:20} none {summary(e0)}  one run {summary(e1)}  two runs {summary(e2)}")
            out.append(pd.DataFrame(dict(level=level, id=p.id[keep], fold=p.fold[keep], measured=y, method=m,
                                         none=p[m].to_numpy()[keep], one=cal[m]["one"][keep], two=cal[m]["two"][keep])))
        lines.append("")
    pd.concat(out).to_csv(OUT / "one_run_predictions.csv", index=False)
    (OUT / "one_run.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
