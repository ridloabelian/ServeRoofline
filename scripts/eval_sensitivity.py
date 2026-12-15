"""Which conclusions flip when training data changes?

Refits the correction hybrid and the frozen roofline settings at the model and near-GPU levels (a) without
each model, (b) without each precision, and (c) five times on a random 90% of training curves. XGBoost here
has no sampling, so seeds alone change nothing, and (c) replaces a seed test. Scored runs stay the same
across refits, apart from those removed. An existing output is never overwritten.

Usage: python -I scripts/eval_sensitivity.py
"""
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, dsv4_recipes, frozen  # noqa: E402
from serveroofline.models import MOE_MODELS, ROUND3_MODELS  # noqa: E402
from serveroofline.round3_recipes import ROUND3_TEST, relabel  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

OUT = ROOT / "data/results/evaluation/eval_sensitivity.txt"
if OUT.exists():
    sys.exit(f"{OUT.name} exists, results files are never overwritten")
T, FW = "median_tpot", ("trt", "vllm", "sglang", "atom")
BAD = {r for r, c in dsv4_recipes.COMMIT.items() if c in ("8505ad068", "18f85edb0")}
SPL = {"train", "validation", "test_hardware", "test_model", "test_both"}
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]
freeze = json.loads((ROOT / "data/frozen/final/freeze.json").read_bytes())["roofline"]


def raw(n):
    return json.loads((ROOT / "data/raw/2026-10-28" / n).read_bytes())


D = [(r, run, LLAMA_3_3_70B) for _, r, run in cal.llama70b_runs(raw("benchmarks_llama_3_3_70b_instruct_fp8.json"), sp, SPL, metric=T, recipe=True, fp4=True)]


def add(m, w):
    rows = relabel([r for r in raw(m["file"]) if r["benchmark_type"] == "single_turn"])
    return [(r, run, m["spec"]) for _, r, run in cal.moe_runs(rows, sp, w, m["spec"], m["settings"], m["fp4"], metric=T)]


for tb in (MOE_MODELS, ROUND3_MODELS):
    for m in tb.values():
        D += add(m, {"train", "validation"})
for k in ("dsr1", "minimaxm2.5", "gptoss", "minimaxm3", "qwen3.5", "dsv4"):
    D += add(ROUND3_TEST[k], {"test_hardware"})
for k in ("glm5", "kimik2.5"):
    D += add(ROUND3_TEST[k], {"test_model", "test_both"})
D = [d for d in D if not (d[0]["model"] == "dsv4" and d[0]["run_url"].split("/runs/")[1].split("/")[0] in BAD)]
R = [d[1] for d in D]
Y, V0 = np.array([r.measured for r in R]), cal.v0_tpot(R)
GPU, MODEL = np.array([d[0]["hardware"] for d in D]), np.array([d[0]["model"] for d in D])
PREC = np.array([d[0]["precision"] for d in D])
_k = [str((d[0]["model"], d[0]["hardware"], d[0]["framework"], d[0]["precision"], d[0]["isl"], d[0]["osl"])) for d in D]
_o = {k: i for i, k in enumerate(sorted(set(_k)))}
CURVE = np.array([_o[k] for k in _k])
X = []
for (row, r, s), v in zip(D, V0):
    X.append(frozen.features(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r, v))
X = np.array(X, dtype=float)
b = {v.name: v for v in cal.VARIANTS}[freeze["variant"]]


def oof(unit, keep):
    pc, pr = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
    for u in sorted(set(unit[keep].tolist())):
        tr, te = np.flatnonzero((unit != u) & keep), np.flatnonzero((unit == u) & keep)
        if not len(tr):
            continue
        f = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X[tr], np.log(Y[tr] / V0[tr]))
        pc[te] = V0[te] * np.exp(f.predict(X[te]))
        v = cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout, shared_penalty=freeze["penalty"], overhead_per=freeze["overhead_per"])
        pr[te] = v.predict(v.fit([R[i] for i in tr]), [R[i] for i in te])
    return pc, pr


def run(label, keep):
    out = [label, int(keep.sum())]
    for unit in (MODEL, GPU):
        pc, pr = oof(unit, keep)
        ok = ~np.isnan(pc)
        out += [float(np.median(np.abs(pc[ok] / Y[ok] - 1))), float(np.median(np.abs(pr[ok] / Y[ok] - 1)))]
    return out


jobs = [("all runs", np.ones(len(Y), bool))]
jobs += [(f"without {m}", MODEL != m) for m in sorted(set(MODEL.tolist()))]
jobs += [(f"without {p}", PREC != p) for p in sorted(set(PREC.tolist()))]
rng = np.random.default_rng(0)
curves = np.array(sorted(set(CURVE.tolist())))
for i in range(5):
    jobs.append((f"random 90% of curves {i}", np.isin(CURVE, rng.choice(curves, int(0.9 * len(curves)), replace=False))))
res = Parallel(n_jobs=8, backend="loky")(delayed(run)(*j) for j in jobs)
lines = [f"{'training change':28} {'runs':>5} {'model: corr':>12} {'roof':>6} {'GPU: corr':>10} {'roof':>6}  winner by model, by GPU"]
for r in res:
    w = lambda c, f: "corr" if c < f else "roof"  # noqa: E731
    lines.append(f"{r[0]:28} {r[1]:5} {r[2]:12.1%} {r[3]:6.1%} {r[4]:10.1%} {r[5]:6.1%}  {w(r[2], r[3])}, {w(r[4], r[5])}")
text = "\n".join(lines) + "\n"
OUT.write_text(text)
print(text)
