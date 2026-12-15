"""What calibrating on another engine costs: one-run calibration on InferenceX, own engine against another engine.

Post-hoc check over the saved cross-validation predictions, at the three levels with an unseen GPU, with no new fit.
For each held-out fold, GPU, GPU count and model served by two or more engines, each engine's calibration run is
chosen as in eval_one_run.py (1k/1k at the concurrency nearest 8, then precision and run id), restricted to that
engine. Every run that is no engine's calibration run is then scored twice, rescaled by the calibration run of its own
engine and by that of another engine, so both errors cover the same runs.

Usage: python -I scripts/eval_cross_engine.py <ServeRoofline-Bench folder> <new output folder>
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, OUT = sys.argv[1], Path(sys.argv[2])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["eval_one_run.py", BENCH, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_one_run as one  # noqa: E402

METHODS, NAMES, LEVELS = one.METHODS, one.NAMES, one.LEVELS


def main():
    OUT.mkdir(parents=True)
    meta = one.runs_table().set_index("id")
    pred = pd.read_csv(ROOT / "data/results/evaluation/eval_predictions.csv", dtype={"fold": str, "id": str})
    pred = pred[pred.level.isin(LEVELS)].join(meta, on="id")
    assert pred.gpu.notna().all()
    rows = []
    for level in LEVELS:
        p = pred[pred.level == level].reset_index(drop=True)
        for (fold, gpu, _, model), idx in p.groupby(["fold", "gpu", "tp", "model"]).indices.items():
            g = p.loc[idx]
            cal = {}
            for eng, ge in g.groupby("engine"):
                first, _ = one.calibration_runs(ge)
                cal[eng] = first
            if len(cal) < 2:
                continue
            scored = g.drop(index=list(cal.values()))
            for i, r in scored.iterrows():
                for src, c in cal.items():
                    for m in METHODS:
                        ratio = p.at[c, "measured"] / p.at[c, m]
                        rows.append(dict(level=level, fold=fold, gpu=gpu, model=model, id=r.id, engine=r.engine, source=src,
                                         same=src == r.engine, method=m, measured=r.measured, none=r[m], one=r[m] * ratio,
                                         cal_tp=p.at[c, "tp"], tp=r.tp, cal_precision=p.at[c, "precision"], precision=r.precision))
    d = pd.DataFrame(rows)
    d["err"] = (d.one / d.measured - 1).abs()
    d.to_csv(OUT / "cross_engine_predictions.csv", index=False)
    lines = ["One-run calibration from the run's own engine against another engine, on the same runs. Median TPOT error",
             "(90th percentile). Groups are held-out fold, GPU, GPU count and model served by two or more engines.", ""]
    for level in LEVELS:
        x = d[d.level == level]
        lines.append(f"{level}: {x.id.nunique()} scored runs in {x.groupby(['fold', 'gpu', 'tp', 'model']).ngroups} groups, "
                     f"engines {sorted(x.engine.unique())}")
        for m in METHODS:
            y = x[x.method == m]
            own, other = y[y.same], y[~y.same]
            # Paired: each run's own-engine error against the mean of its other-engine errors.
            pair = other.groupby("id").err.mean() - own.set_index("id").err
            lines.append(f"  {NAMES[m]:20} own {own.err.median():6.1%} ({own.err.quantile(.9):4.0%})  "
                         f"other {other.err.median():6.1%} ({other.err.quantile(.9):4.0%})  "
                         f"paired difference median {pair.median():+6.1%}, other worse on {(pair > 0).mean():4.0%} of runs")
        lines.append("")
    lines.append("All three levels, runs with the same GPU count and precision as the other engine's calibration run:")
    x = d[(d.tp == d.cal_tp) & (d.precision == d.cal_precision)]
    for m in METHODS:
        z = x[x.method == m]
        ids = set(z[z.same].id) & set(z[~z.same].id)
        z = z[z.id.isin(ids)]
        own, other = z[z.same].groupby(["level", "id"]).err.median(), z[~z.same].groupby(["level", "id"]).err.mean()
        lines.append(f"  {NAMES[m]:20} n={len(own):5}  own {own.median():6.1%}  other {other.median():6.1%}  "
                     f"paired difference median {(other - own).median():+6.1%}")
    lines.append("")
    lines.append("By engine pair, all three levels, roofline TPOT (uncalibrated) rescaled:")
    y = d[d.method == "uncalibrated"]
    for (src, eng), g in y.groupby(["source", "engine"]):
        lines.append(f"  calibrated on {src:7} scored on {eng:7} n={len(g):5}  median {g.err.median():6.1%}")
    lines.append("")
    lines.append("Largest pair, vLLM calibration scored on SGLang, by GPU and model:")
    z = y[(y.source == "vllm") & (y.engine == "sglang")].drop_duplicates("id")
    for (gpu, model), g in z.groupby(["gpu", "model"]):
        lines.append(f"  {gpu:7} {model:12} n={len(g):3}  median {g.err.median():6.1%}")
    (OUT / "cross_engine.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
