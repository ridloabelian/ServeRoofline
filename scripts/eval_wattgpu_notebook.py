"""WattGPU as its released notebook fits it, at the six hold-out levels and on batch 1.

The released notebook (github.com/maufadel/wattgpu, commit 4e01035, cell 9) fits the latency model on the logarithm
of latency with 100 trees, where its paper states 200 trees. This version follows the notebook. Features, folds and
runs are those of eval_wattgpu.py, version "as released"; only the target transform and the number of trees differ.
`--freeze` saves the model fitted on all InferenceX runs.

Usage: python -I scripts/eval_wattgpu_notebook.py <ServeRoofline-Bench folder> <new output folder> [--freeze]
"""
import datetime
import hashlib
import json
import pickle
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH, OUT = sys.argv[1], Path(sys.argv[2])
FREEZE = "--freeze" in sys.argv[3:]
FROZEN = ROOT / "data/frozen/wattgpu_notebook"
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
if FREEZE and FROZEN.exists():
    sys.exit(f"{FROZEN} exists, a freeze is never overwritten")
sys.argv = ["eval_wattgpu.py", BENCH, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wattgpu as w  # noqa: E402

w.SETTINGS = dict(max_depth=5, n_estimators=100, reg_lambda=100)


def fit(X, y):
    return w.model().fit(X, np.log(y))


def predict(m, X):
    return np.exp(m.predict(X))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True)
    X = w.frame(False)
    rows = []
    for name, values in w.LEVELS:
        for u in values:
            tr, te = np.flatnonzero(w.train_mask(name, u)), np.flatnonzero(w.test_mask(name, u))
            if not len(te) or not len(tr):
                continue
            assert not set(tr) & set(te)
            p = predict(fit(X.iloc[tr], w.Y[tr]), X.iloc[te])
            rows += [dict(level=name, fold=str(u), index=int(i), measured=w.Y[i], predicted=float(q)) for i, q in zip(te, p)]
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "cv_notebook.csv", index=False)
    lines = ["WattGPU, notebook version (log target, 100 trees). Median TPOT error, with 90th and 99th percentiles.", "",
             "Cross-validation"]
    for name, _ in w.LEVELS:
        g = cv[cv.level == name]
        lines.append(f"  {name:18} n={len(g):5}  {w.summary(np.abs(g.predicted / g.measured - 1))}")
    final = fit(X, w.Y)
    runs, B = w.bench(False)
    test = pd.DataFrame(dict(model=runs.model, gpu=runs.gpu, gpus=runs.gpus, shape=runs["shape"],
                             concurrency=runs.concurrency, measured=runs.median_tpot_ms,
                             predicted=predict(final, B) * 1e3))
    test.to_csv(OUT / "bench_notebook.csv", index=False)
    test["older"] = test.gpu.isin(["A100 80GB", "RTX A6000"])
    lines.append("Independent test")
    for (older, name), g in test.groupby(["older", "model"], sort=False):
        err = np.abs(g.predicted / g.measured - 1)
        where = "A100, RTX A6000" if older else "RTX PRO 6000"
        lines.append(f"  {where:16} {name:14} n={len(g):3}  {w.summary(err)}  too slow {(g.predicted > g.measured).mean():4.0%}")
    (OUT / "wattgpu_notebook.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if FREEZE:
        FROZEN.mkdir(parents=True)
        blob = pickle.dumps(final)
        (FROZEN / "model.pkl").write_bytes(blob)
        files = ["scripts/eval_wattgpu.py", "scripts/eval_wattgpu_notebook.py", "src/serveroofline/wattgpu_specs.py",
                 "src/serveroofline/specs.py", "src/serveroofline/calibrate.py", "data/splits/2026-10-28.json"]
        files += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data/raw/2026-10-28").glob("benchmarks_*.json"))
        meta = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "version": "notebook", "target": "log of median TPOT in seconds; predictions are exp of the output",
                "runs": len(w.Y), "settings": w.SETTINGS, "numeric": w.NUMERIC, "categorical": w.CATEGORICAL,
                "model_sha256": hashlib.sha256(blob).hexdigest(), "files": {f: sha(ROOT / f) for f in files},
                "packages": {p: version(p) for p in ("xgboost", "scikit-learn", "numpy", "pandas")}}
        (FROZEN / "freeze.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"froze {meta['runs']} runs, model {meta['model_sha256'][:12]}")


if __name__ == "__main__":
    main()
