"""Median time to first token (TTFT) and end-to-end latency (E2EL) at the six hold-out levels.

The TTFT floor is one prompt of the run's mean length prefilled alone at peak speed: the larger of the prefill's
compute and memory times, plus its communication time. The correction hybrid for TTFT is XGBoost with the settings
of the TPOT hybrid, fitted on the log ratio of measured TTFT to the floor. Its features are those of the TPOT hybrid,
with the log of the floor where the TPOT hybrid has the log of the roofline TPOT, plus the base-2 log of concurrency
over running batch. Its estimate is capped below at the floor. The other methods are the hybrid without the
concurrency feature, a direct hybrid on log TTFT, gradient boosting with settings chosen in inner folds, the floor
over the median efficiency of each engine, and WattGPU fitted on TTFT in its two versions.

E2EL is derived for each method as its TTFT plus (mean output tokens less one) times its own TPOT prediction, read
from the cross-validation predictions of eval_run.py and eval_wattgpu.py. Mean output tokens are 0.9 of the nominal
length. A run is queued when its concurrency exceeds its running batch.

The folds and training runs are those of eval_run.py. Outputs go to a new folder; an existing one is never
overwritten.

Usage: python -I scripts/eval_ttft.py <ServeRoofline-Bench folder> <evaluation folder of the TPOT pass>
           <new output folder> [--folds <level>=<fold> ...]
With --folds only the named folds are fitted and their predictions written, without the E2EL part.
"""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH, TPOT, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ONLY = [a.split("=", 1) for a in sys.argv[5:]] if sys.argv[4:5] == ["--folds"] else None
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["eval_wattgpu.py", BENCH, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wattgpu as w  # noqa: E402
from serveroofline import calibrate as cal, frozen  # noqa: E402
from serveroofline.specs import HARDWARE  # noqa: E402

FW = frozen.FRAMEWORKS
LENGTH_SCALE = cal.LENGTH_SCALE
DATA = w.DATA
RUNS = [d[1] for d in DATA]
N = len(DATA)
TTFT = np.array([d[0]["metrics"]["median_ttft"] for d in DATA], dtype=float)
E2EL = np.array([d[0]["metrics"]["median_e2el"] for d in DATA], dtype=float)
assert np.isfinite(TTFT).all() and (TTFT > 0).all() and np.isfinite(E2EL).all() and (E2EL > TTFT).all()
FLOOR = np.array([max(r.pc, r.pm) + r.pn for r in RUNS])
CONC = np.array([d[0]["conc"] for d in DATA], dtype=float)
BATCH = np.array([r.batch for r in RUNS], dtype=float)
QUEUED = CONC > BATCH
OSL = np.array([d[0]["osl"] for d in DATA], dtype=float)
XB = np.array([frozen.base_features(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r)
               for row, r, s in DATA], dtype=float)
X26 = np.column_stack([XB, np.log(FLOOR), np.log([r.tm for r in RUNS]), np.log([r.tc for r in RUNS]),
                       np.log([r.pm for r in RUNS]), np.log([r.pc for r in RUNS])])
X27 = np.column_stack([X26, np.log2(CONC / BATCH)])
assert X26.shape[1] == 26 and np.isfinite(X27).all()
WX = w.frame(False)
BOOST = [dict(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=ms, l2_regularization=l2, max_iter=it)
         for lr in (0.05, 0.1) for lv in (7, 15, 31) for ms in (5, 20) for l2 in (0.0, 1.0) for it in (100, 300)]
INNER = {"near GPU": w.GPU, "GPU family": w.FAM, "newer generation": w.GPU, "model": w.MODEL, "architecture": w.DES,
         "both": w.DES}
METHODS = ("floor", "correction hybrid", "correction hybrid, 26 features", "direct hybrid", "boosting",
           "median efficiency", "wattgpu", "wattgpu notebook")
# The TPOT prediction each method's E2EL takes, as named in the TPOT pass.
TPOT_OF = {"floor": "uncalibrated", "correction hybrid": "correction hybrid",
           "correction hybrid, 26 features": "correction hybrid", "direct hybrid": "direct hybrid",
           "boosting": "boosting", "median efficiency": "median efficiency", "wattgpu": "wattgpu",
           "wattgpu notebook": "wattgpu notebook"}


def xgb(x, y):
    return XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(x, y)


def boost(p, tr, te):
    return np.exp(HistGradientBoostingRegressor(random_state=0, **p).fit(XB[tr], np.log(TTFT[tr])).predict(XB[te]))


def inner_score(p, tr, unit):
    pred = np.zeros(len(tr))
    for u in sorted(set(unit[tr].tolist())):
        s = unit[tr] == u
        pred[s] = boost(p, tr[~s], tr[s])
    err = np.abs(pred / TTFT[tr] - 1)
    # A fit that predicts any non-finite TTFT scores an infinite error, so a failed fit is never chosen.
    return float(np.median(err)) if np.isfinite(err).all() else np.inf


def one_fold(name, u, tr, te):
    ratio = np.log(TTFT[tr] / FLOOR[tr])
    eff = FLOOR[tr] / TTFT[tr]
    fw = np.array([RUNS[i].framework for i in tr])
    per = {f: np.median(eff[fw == f]) if (fw == f).any() else np.median(eff) for f in FW}
    scores = [inner_score(p, tr, INNER[name]) for p in BOOST]
    assert np.isfinite(min(scores)), f"{name}: every candidate setting failed"
    best = BOOST[int(np.argmin(scores))]
    w.SETTINGS = dict(max_depth=5, n_estimators=200, reg_lambda=100)
    released = w.model().fit(WX.iloc[tr], TTFT[tr]).predict(WX.iloc[te])
    w.SETTINGS = dict(max_depth=5, n_estimators=100, reg_lambda=100)
    notebook = np.exp(w.model().fit(WX.iloc[tr], np.log(TTFT[tr])).predict(WX.iloc[te]))
    pred = {"floor": FLOOR[te],
            "correction hybrid": np.maximum(FLOOR[te], FLOOR[te] * np.exp(xgb(X27[tr], ratio).predict(X27[te]))),
            "correction hybrid, 26 features": np.maximum(FLOOR[te], FLOOR[te] * np.exp(xgb(X26[tr], ratio).predict(X26[te]))),
            "direct hybrid": np.exp(xgb(X26[tr], np.log(TTFT[tr])).predict(X26[te])),
            "boosting": boost(best, tr, te),
            "median efficiency": FLOOR[te] / np.array([per[RUNS[i].framework] for i in te]),
            "wattgpu": released, "wattgpu notebook": notebook}
    print(f"done {name} {u}", flush=True)
    return name, u, te, pred


jobs = []
for name, values in w.LEVELS:
    for u in values:
        tr, te = np.flatnonzero(w.train_mask(name, u)), np.flatnonzero(w.test_mask(name, u))
        if len(tr) and len(te) and (ONLY is None or [name, str(u)] in ONLY):
            jobs.append((name, u, tr, te))
print(f"{N} runs, {len(jobs)} folds, {int(QUEUED.sum())} queued runs", flush=True)
results = Parallel(n_jobs=min(len(jobs), int(os.environ.get("SERVEROOFLINE_JOBS", "8"))), backend="loky")(
    delayed(one_fold)(*j) for j in jobs)
rows = []
for name, u, te, pred in results:
    for k, i in enumerate(te):
        rows.append(dict(level=name, fold=str(u), index=int(i), id=DATA[i][0]["id"], measured_ttft=TTFT[i],
                         measured_e2el=E2EL[i], floor=FLOOR[i], batch=int(BATCH[i]), queued=bool(QUEUED[i]),
                         **{f"ttft {m}": float(pred[m][k]) for m in METHODS}))
t = pd.DataFrame(rows)
OUT.mkdir(parents=True)
if ONLY is not None:
    t.to_csv(OUT / "ttft_folds.csv", index=False)
    sys.exit(0)

# E2EL from each method's own TPOT prediction.
tp = pd.read_csv(TPOT / "eval_predictions.csv", float_precision="round_trip")
ids = np.array([str(d[0]["id"]) for d in DATA])
key = dict(zip(zip(tp.level, tp.fold.astype(str), tp.id.astype(str)), range(len(tp))))
pick = np.array([key[k] for k in zip(t.level, t.fold, t.id.astype(str))])
tpot = {m: tp[m].to_numpy()[pick] for m in ("uncalibrated", "correction hybrid", "direct hybrid", "boosting",
                                              "median efficiency")}
assert np.allclose(tp.measured.to_numpy()[pick], [RUNS[i].measured for i in t["index"]], rtol=1e-12)
for name, file in (("wattgpu", "wattgpu/cv_as_released.csv"), ("wattgpu notebook", "wattgpu_notebook/cv_notebook.csv")):
    wp = pd.read_csv(TPOT / file, float_precision="round_trip")
    wkey = dict(zip(zip(wp.level, wp.fold.astype(str), wp["index"]), wp.predicted))
    tpot[name] = np.array([wkey[k] for k in zip(t.level, t.fold, t["index"])])
tokens = LENGTH_SCALE * OSL[t["index"].to_numpy()] - 1
for m in METHODS:
    t[f"e2el {m}"] = t[f"ttft {m}"] + tokens * tpot[TPOT_OF[m]]
t.to_csv(OUT / "ttft_predictions.csv", index=False)


def ape(pred, measured):
    return 100 * float(np.median(np.abs(pred / measured - 1)))


lines = ["Median time to first token and end-to-end latency, median absolute percentage error.", ""]
for name, _ in w.LEVELS:
    g = t[t.level == name]
    below = int((g.measured_ttft < g.floor).sum())
    lines.append(f"{name}: {len(g)} scored runs, {g.fold.nunique()} folds; queued {int(g.queued.sum())}; "
                 f"measured TTFT below the floor {below}")
    lines.append(f"  {'method':32} {'TTFT':>8} {'not queued':>11} {'queued':>8} {'E2EL':>8}")
    q = g[g.queued]
    for m in METHODS:
        queued = f"{ape(q[f'ttft {m}'], q.measured_ttft):8.1f}" if len(q) >= 10 else f"{'n<10':>8}"
        lines.append(f"  {m:32} {ape(g[f'ttft {m}'], g.measured_ttft):8.1f} "
                     f"{ape(g[~g.queued][f'ttft {m}'], g[~g.queued].measured_ttft):11.1f} {queued} "
                     f"{ape(g[f'e2el {m}'], g.measured_e2el):8.1f}")
    lines.append("")
(OUT / "ttft_results.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
