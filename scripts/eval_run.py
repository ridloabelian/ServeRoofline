"""Nested cross-validation, with what "unseen" means fixed before fitting.

Pools every usable run of the nine models, then for each level of "unseen" scores six
methods on outer folds, choosing settings on inner folds of the training runs only.
Runs whose recipes use eager mode or disable CUDA graphs are excluded from training
and scoring; a refit with them is also reported. Out-of-fold predictions are saved.
An existing output is never overwritten.

Usage: python -I scripts/eval_run.py [--dry]
"""
import csv
import json
import os
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, dsv4_recipes, frozen  # noqa: E402
from serveroofline.models import MOE_MODELS, ROUND3_MODELS  # noqa: E402
from serveroofline.round3_recipes import ROUND3_TEST, relabel  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

DRY = "--dry" in sys.argv
RES = ROOT / "data/results"
OUTDIR = Path(os.environ.get("EVAL_OUT", RES / "evaluation"))
OUTDIR.mkdir(parents=True, exist_ok=True)
OUT_TXT, OUT_CSV = OUTDIR / "eval_results.txt", OUTDIR / "eval_predictions.csv"
if not DRY and (OUT_TXT.exists() or OUT_CSV.exists()):
    sys.exit("Evaluation outputs exist, results files are never overwritten")
T = "median_tpot"
FW = ("trt", "vllm", "sglang", "atom")
FAMILY = {"h100": "hopper", "h200": "hopper", "b200": "blackwell", "b300": "blackwell",
          "mi300x": "mi300", "mi325x": "mi300", "mi355x": "mi355x"}
OLDER = {"h100", "h200", "mi300x", "mi325x"}
DESIGN = {"llama70b": "dense", "dsr1": "mla", "kimik2.5": "mla", "glm5": "sparse", "glm5.1": "sparse",
          "minimaxm2.5": "gqa", "gptoss120b": "sliding", "minimaxm3": "index", "qwen3.5": "linear",
          "dsv4": "compressed"}
BAD = {r for r, c in dsv4_recipes.COMMIT.items() if c in ("8505ad068", "18f85edb0")}
SPLITS = {"train", "validation", "test_hardware", "test_model", "test_both"}
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]


def raw(name):
    return json.loads((ROOT / "data/raw/2026-10-28" / name).read_bytes())


def load():
    data = [(r, run, LLAMA_3_3_70B) for _, r, run in cal.llama70b_runs(
        raw("benchmarks_llama_3_3_70b_instruct_fp8.json"), sp, SPLITS, metric=T, recipe=True, fp4=True)]

    def add(m, wanted):
        rows = relabel([r for r in raw(m["file"]) if r["benchmark_type"] == "single_turn"])
        return [(r, run, m["spec"]) for _, r, run in cal.moe_runs(
            rows, sp, wanted, m["spec"], m["settings"], m["fp4"], metric=T)]
    for table in (MOE_MODELS, ROUND3_MODELS):
        for m in table.values():
            data += add(m, {"train", "validation"})
    for key in ("dsr1", "minimaxm2.5", "gptoss", "minimaxm3", "qwen3.5", "dsv4"):
        data += add(ROUND3_TEST[key], {"test_hardware"})
    for key in ("glm5", "kimik2.5"):
        data += add(ROUND3_TEST[key], {"test_model", "test_both"})
    return data


DATA = load()
RUNS = [d[1] for d in DATA]
Y = np.array([r.measured for r in RUNS])
GPU = np.array([d[0]["hardware"] for d in DATA])
MODEL = np.array([d[0]["model"] for d in DATA])
FAM = np.array([FAMILY[g] for g in GPU])
DES = np.array([DESIGN[m] for m in MODEL])
NEW = np.array(["newer" if g not in OLDER else "older" for g in GPU])
FLAG = np.array([d[0]["model"] == "dsv4" and d[0]["run_url"].split("/runs/")[1].split("/")[0] in BAD for d in DATA])
V0 = cal.v0_tpot(RUNS)


def features():
    x = []
    for row, r, s in DATA:
        x.append(frozen.base_features(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r))
    return np.array(x, dtype=float)


XG = features()
XH = np.column_stack([XG, np.log(V0), np.log([r.tm for r in RUNS]), np.log([r.tc for r in RUNS]),
                      np.log([r.pm for r in RUNS]), np.log([r.pc for r in RUNS])])
PHYS = list(product(("V1", "V2", "V3", "V4"), (None, "layers", "moe_layers"), (0.1, 1.0, 10.0)))
BOOST = [dict(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=ms, l2_regularization=l2, max_iter=it)
         for lr in (0.05, 0.1) for lv in (7, 15, 31) for ms in (5, 20) for l2 in (0.0, 1.0) for it in (100, 300)]
if DRY:
    PHYS, BOOST = PHYS[:2], BOOST[:2]
BASES = {v.name: v for v in cal.VARIANTS}
BASES["V4"] = cal.Variant("V4", True, True, True, layout=True)


def variant(c):
    b = BASES[c[0]]
    return cal.Variant(c[0], b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout,
                       shared_penalty=c[2], overhead_per=c[1])


def fit_physics(c, tr, te):
    v = variant(c)
    return v.predict(v.fit([RUNS[i] for i in tr]), [RUNS[i] for i in te])


def fit_boost(p, tr, te):
    m = HistGradientBoostingRegressor(random_state=0, **p).fit(XG[tr], np.log(Y[tr]))
    return np.exp(m.predict(XG[te]))


def fixed(tr, te):
    d = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(XH[tr], np.log(Y[tr]))
    c = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(XH[tr], np.log(Y[tr] / V0[tr]))
    eff = V0[tr] / Y[tr]
    fw = np.array([RUNS[i].framework for i in tr])
    per = {f: np.median(eff[fw == f]) if (fw == f).any() else np.median(eff) for f in FW}
    return {"uncalibrated": V0[te], "median efficiency": V0[te] / np.array([per[RUNS[i].framework] for i in te]),
            "direct hybrid": np.exp(d.predict(XH[te])), "correction hybrid": V0[te] * np.exp(c.predict(XH[te]))}


def inner_score(fit, cand, tr, unit):
    """Median error on `tr`, holding out each value of `unit` in turn. A fit that predicts any non-finite TPOT scores
    an infinite error, so a failed fit is never chosen."""
    p = np.zeros(len(tr))
    for u in sorted(set(unit[tr].tolist())):
        s = unit[tr] == u
        p[s] = fit(cand, tr[~s], tr[s])
    err = np.abs(p / Y[tr] - 1)
    return float(np.median(err)) if np.isfinite(err).all() else np.inf


def one_fold(name, u, tr, te, inner):
    ph = [inner_score(fit_physics, c, tr, inner) for c in PHYS]
    bo = [inner_score(fit_boost, c, tr, inner) for c in BOOST]
    assert np.isfinite(min(ph)) and np.isfinite(min(bo)), f"{name}: every candidate setting failed"
    cp, cb = PHYS[int(np.argmin(ph))], BOOST[int(np.argmin(bo))]
    pred = fixed(tr, te)
    pred["boosting"] = fit_boost(cb, tr, te)
    pred["roofline"] = fit_physics(cp, tr, te)
    stab = defaultdict(list)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        k = rng.permutation(len(tr))[int(0.01 * len(tr)):]
        t2 = tr[k]
        q = fixed(t2, te)
        q["boosting"] = fit_boost(cb, t2, te)
        q["roofline"] = fit_physics(cp, t2, te)
        for m, v in q.items():
            stab[m].append(v)
    flagged_in = np.flatnonzero(FLAG & unit_mask(name, u))
    all_tr = np.concatenate([tr, flagged_in])
    w = fixed(all_tr, te)
    w["boosting"] = fit_boost(cb, all_tr, te)
    w["roofline"] = fit_physics(cp, all_tr, te)
    print(f"done {name} {u}: roofline {cp}", flush=True)
    return name, u, te, pred, dict(stab), w, cp, cb


def unit_mask(name, u):
    return train_mask(name, u)


def train_mask(name, u):
    if name == "near GPU":
        return GPU != u
    if name == "GPU family":
        return FAM != u
    if name == "newer generation":
        return NEW == "older"
    if name == "model":
        return MODEL != u
    if name == "architecture":
        return DES != u
    return (FAM != u[0]) & (DES != u[1])


def test_mask(name, u):
    if name == "newer generation":
        return NEW == "newer"
    if name == "both":
        return (FAM == u[0]) & (DES == u[1])
    return ~train_mask(name, u)


LEVELS = [("near GPU", sorted(set(GPU.tolist())), GPU), ("GPU family", sorted(set(FAM.tolist())), FAM),
          ("newer generation", ["newer"], GPU), ("model", sorted(set(MODEL.tolist())), MODEL),
          ("architecture", sorted(set(DES.tolist())), DES),
          ("both", sorted({(f, d) for f, d in zip(FAM.tolist(), DES.tolist())}), DES)]
if DRY:
    LEVELS = [("newer generation", ["newer"], GPU)]
print(f"{len(DATA)} runs, {int(FLAG.sum())} flagged, per model {dict(zip(*np.unique(MODEL, return_counts=True)))}", flush=True)
jobs = []
for name, values, inner in LEVELS:
    for u in values:
        tr = np.flatnonzero(train_mask(name, u) & ~FLAG)
        te = np.flatnonzero(test_mask(name, u) & ~FLAG)
        if len(te) and len(tr):
            assert not set(tr) & set(te)
            jobs.append((name, u, tr, te, inner))
print(f"{len(jobs)} outer folds", flush=True)
results = Parallel(n_jobs=int(os.environ.get("SERVEROOFLINE_JOBS", "8")), backend="loky")(delayed(one_fold)(*j) for j in jobs)

METHODS = ("uncalibrated", "median efficiency", "boosting", "direct hybrid", "correction hybrid", "roofline")
lines = ["Evaluation results."]
rows = []
keys = [(d[0]["model"], d[0]["hardware"], d[0]["framework"], d[0]["precision"], d[0]["isl"], d[0]["osl"]) for d in DATA]
order = {k: i for i, k in enumerate(sorted(set(keys), key=str))}
curve = np.array([order[k] for k in keys])
for name, *_ in LEVELS:
    res = [r for r in results if r[0] == name]
    te = np.concatenate([r[2] for r in res])
    pred = {m: np.concatenate([r[3][m] for r in res]) for m in METHODS}
    withf = {m: np.concatenate([r[5][m] for r in res]) for m in METHODS}
    y = Y[te]
    err = {m: np.abs(p / y - 1) for m, p in pred.items()}
    lines.append(f"\n{name}: {len(te)} scored runs, {len(res)} folds")
    lines.append(f"  {'method':18} {'median':>7} {'p90':>7} {'worst fold':>10} {'tau':>6} {'stability':>9} {'with flagged':>12}")
    cs = sorted(set(curve[te].tolist()))
    groups = [np.flatnonzero(curve[te] == c) for c in cs]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([groups[i] for i in b]) for b in rng.integers(0, len(cs), size=(2000, len(cs)))]
    for m in METHODS:
        worst, off = 0.0, 0
        for r in res:
            n = len(r[2])
            worst = max(worst, float(np.median(err[m][off:off + n])))
            off += n
        if m in res[0][4]:
            st = [abs(np.median(np.abs(np.concatenate([r[4][m][s] for r in res]) / y - 1)) - np.median(err[m])) for s in range(3)]
            st = max(st)
        else:
            st = 0.0
        bucket = defaultdict(lambda: defaultdict(list))
        other = "hardware" if name in ("model", "architecture") else "model"
        key = "model" if other == "hardware" else "hardware"
        for j, i in enumerate(te):
            q = DATA[i][0]
            bucket[(q[other], q["framework"], q["precision"], q["isl"], q["osl"], q["conc"])][q[key]].append(j)
        taus = []
        for g in bucket.values():
            if len(g) >= 2:
                t = kendalltau([np.median(y[v]) for v in g.values()], [np.median(pred[m][v]) for v in g.values()]).statistic
                if not np.isnan(t):
                    taus.append(t)
        lines.append(f"  {m:18} {np.median(err[m]):7.1%} {np.percentile(err[m], 90):7.1%} {worst:10.1%} "
                     f"{np.mean(taus) if taus else float('nan'):6.2f} {st:9.1%} {np.median(np.abs(withf[m] / y - 1)):12.1%}")
    for m in ("boosting", "direct hybrid", "correction hybrid"):
        d = [np.median(err["roofline"][i]) - np.median(err[m][i]) for i in boots]
        lines.append(f"  roofline minus {m}: {np.median(err['roofline']) - np.median(err[m]):+.1%}, "
                     f"95% interval {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%}")
    for r in res:
        for k, i in enumerate(r[2]):
            rows.append([name, str(r[1]), int(i), DATA[i][0]["id"], float(Y[i]), *(float(r[3][m][k]) for m in METHODS)])
    lines.append("  roofline settings: " + "; ".join(f"{r[1]} {r[6]}" for r in res))
text = "\n".join(lines) + "\n"
print(text)
if not DRY:
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "fold", "index", "id", "measured", *METHODS])
        w.writerows(rows)
    OUT_TXT.write_text(text)
