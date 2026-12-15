"""Post-hoc additions: a hierarchical model and group-conformal intervals.

Reported apart from the six fixed methods of the evaluation. The
folds and data are the evaluation's. Interval half-widths on the log scale pool leave-one-group-
out training residuals with the CDF pooling of Dunn, Wasserman and Ramdas (2023); using
leave-one-group-out instead of their fixed split is our adaptation, without their
asymptotic theorem. An existing output is never overwritten.

Usage: python -I scripts/eval_posthoc.py [--dry]
"""
import ast
import csv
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
from serveroofline.hierarchical import Hierarchical, group_quantile  # noqa: E402
from serveroofline.models import MOE_MODELS, ROUND3_MODELS  # noqa: E402
from serveroofline.round3_recipes import ROUND3_TEST, relabel  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

DRY = "--dry" in sys.argv
RES = ROOT / "data/results/evaluation"
OUT, OUT_CSV = RES / "eval_posthoc.txt", RES / "eval_posthoc_predictions.csv"
if not DRY and (OUT.exists() or OUT_CSV.exists()):
    sys.exit("outputs exist, results files are never overwritten")
T, FW = "median_tpot", ("trt", "vllm", "sglang", "atom")
FAMILY = {"h100": "hopper", "h200": "hopper", "b200": "blackwell", "b300": "blackwell",
          "mi300x": "mi300", "mi325x": "mi300", "mi355x": "mi355x"}
OLDER = {"h100", "h200", "mi300x", "mi325x"}
DESIGN = {"llama70b": "dense", "dsr1": "mla", "kimik2.5": "mla", "glm5": "sparse", "glm5.1": "sparse",
          "minimaxm2.5": "gqa", "gptoss120b": "sliding", "minimaxm3": "index", "qwen3.5": "linear", "dsv4": "compressed"}
BAD = {r for r, c in dsv4_recipes.COMMIT.items() if c in ("8505ad068", "18f85edb0")}
SPL = {"train", "validation", "test_hardware", "test_model", "test_both"}
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]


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
R = [d[1] for d in D]
Y, V0 = np.array([r.measured for r in R]), cal.v0_tpot(R)
GPU = np.array([d[0]["hardware"] for d in D])
MODEL = np.array([d[0]["model"] for d in D])
FAM = np.array([FAMILY[g] for g in GPU])
DES = np.array([DESIGN[m] for m in MODEL])
NEW = np.array(["older" if g in OLDER else "newer" for g in GPU])
FLAG = np.array([d[0]["model"] == "dsv4" and d[0]["run_url"].split("/runs/")[1].split("/")[0] in BAD for d in D])
XG = []
for row, r, s in D:
    XG.append(frozen.base_features(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r))
XG = np.array(XG, dtype=float)
XH = np.column_stack([XG, np.log(V0), np.log([r.tm for r in R]), np.log([r.tc for r in R]), np.log([r.pm for r in R]), np.log([r.pc for r in R])])
LB = np.log2([r.batch for r in R])
FX = [np.ones(len(R)), LB, np.log2([r.context for r in R]), np.log2([r.tp for r in R]),
      np.array([r.ep > 1 for r in R], float), np.array([r.dp_attention for r in R], float),
      np.log(V0), np.log1p([r.k * max(r.pc, r.pm) / max(r.tc, r.tm) for r in R])]
FX = [f if i == 0 or f.std() == 0 else (f - f.mean()) / f.std() for i, f in enumerate(FX)]
GROUPS = {"gpu": GPU, "family": FAM, "model": MODEL, "design": DES, "framework": np.array([r.framework for r in R]),
          "precision": np.array([d[0]["precision"] for d in D]),
          "framework x family": np.array([f"{r.framework}_{f}" for r, f in zip(R, FAM)])}
cols, gidx, pos = list(FX), [], len(FX)
for name, g in GROUPS.items():
    levels = sorted(set(g.tolist()))
    for lv in levels:
        cols.append((g == lv).astype(float))
    gidx.append(np.arange(pos, pos + len(levels)))
    pos += len(levels)
levels = sorted(set(DES.tolist()))
scaled = FX[1]
for lv in levels:
    cols.append((DES == lv) * scaled)
gidx.append(np.arange(pos, pos + len(levels)))
PHI = np.column_stack(cols)
TARGET = np.log(Y / V0)
BASE = {v.name: v for v in cal.VARIANTS}
BASE["V4"] = cal.Variant("V4", True, True, True, layout=True)


def hier(tr, te):
    m = Hierarchical(len(FX), gidx).fit(PHI[tr], TARGET[tr])
    mu, sd = m.predict(PHI[te])
    return V0[te] * np.exp(np.maximum(mu, 0.0)), sd


def corr(tr, te):
    f = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(XH[tr], TARGET[tr])
    return V0[te] * np.exp(f.predict(XH[te]))


def roof(c, tr, te):
    b = BASE[c[0]]
    v = cal.Variant(c[0], b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout, shared_penalty=c[2], overhead_per=c[1])
    return v.predict(v.fit([R[i] for i in tr]), [R[i] for i in te])


def train_mask(name, u):
    return {"near GPU": lambda: GPU != u, "GPU family": lambda: FAM != u, "newer generation": lambda: NEW == "older",
            "model": lambda: MODEL != u, "architecture": lambda: DES != u, "both": lambda: (FAM != u[0]) & (DES != u[1])}[name]()


def test_mask(name, u):
    if name == "newer generation":
        return NEW == "newer"
    if name == "both":
        return (FAM == u[0]) & (DES == u[1])
    return ~train_mask(name, u)


INNER = {"near GPU": GPU, "GPU family": FAM, "newer generation": GPU, "model": MODEL, "architecture": DES, "both": DES}
settings = {}
cur = None
for line in (RES / "eval_results.txt").read_text().splitlines():
    if line and not line.startswith(" ") and ":" in line and "scored runs" in line:
        cur = line.split(":")[0]
    if "roofline settings:" in line:
        for part in line.split("roofline settings:")[1].split("; "):
            part = part.strip()
            i = part.index(" (") if not part.startswith("(") else part.index(") (") + 1
            settings[(cur, part[:i].strip())] = ast.literal_eval(part[i:].strip())


def one(name, u):
    key = (name, str(u))
    c = settings[key]
    tr, te = np.flatnonzero(train_mask(name, u) & ~FLAG), np.flatnonzero(test_mask(name, u) & ~FLAG)
    inner = INNER[name]
    res = {"hierarchical": np.zeros(len(tr)), "correction": np.zeros(len(tr)), "roofline": np.zeros(len(tr))}
    for g in sorted(set(inner[tr].tolist())):
        s = inner[tr] == g
        res["hierarchical"][s] = hier(tr[~s], tr[s])[0]
        res["correction"][s] = corr(tr[~s], tr[s])
        res["roofline"][s] = roof(c, tr[~s], tr[s])
    q = {m: group_quantile(np.abs(np.log(p / Y[tr])), inner[tr], 0.9) for m, p in res.items()}
    hp, sd = hier(tr, te)
    pred = {"hierarchical": hp, "correction": corr(tr, te), "roofline": roof(c, tr, te)}
    print(f"done {name} {u}", flush=True)
    return name, str(u), te, pred, sd, q


jobs = [("near GPU", u) for u in sorted(set(GPU.tolist()))] + [("GPU family", u) for u in sorted(set(FAM.tolist()))]
jobs += [("newer generation", "newer")] + [("model", u) for u in sorted(set(MODEL.tolist()))]
jobs += [("architecture", u) for u in sorted(set(DES.tolist()))]
jobs += [("both", u) for u in sorted(set(zip(FAM.tolist(), DES.tolist())))]
if DRY:
    jobs = [("newer generation", "newer"), ("architecture", "dense")]
results = Parallel(n_jobs=int(os.environ.get("SERVEROOFLINE_JOBS", "8")), backend="loky")(delayed(one)(*j) for j in jobs)

prev = {}
with open(RES / "eval_predictions.csv") as f:
    for r in csv.DictReader(f):
        prev[(r["level"], r["fold"], int(r["index"]))] = r
for name, fold, te, pred, _, _ in results:
    for k, i in enumerate(te):
        old = prev[(name, fold, int(i))]
        assert old["id"] == D[i][0]["id"], "run order differs from the evaluation"
        for m, col in (("correction", "correction hybrid"), ("roofline", "roofline")):
            assert abs(float(old[col]) / pred[m][k] - 1) < 1e-6, f"{name} {fold} {m} does not reproduce the evaluation"

lines = ["Post-hoc additions, reported apart from the evaluation. Exploratory; target coverage is 90%.",
         "Correction hybrid and roofline predictions reproduce the evaluation for every scored run."]
rows = []
keys = [(d[0]["model"], d[0]["hardware"], d[0]["framework"], d[0]["precision"], d[0]["isl"], d[0]["osl"]) for d in D]
order = {k: i for i, k in enumerate(sorted(set(keys), key=str))}
curve = np.array([order[k] for k in keys])
for name in dict.fromkeys(j[0] for j in jobs):
    res = [r for r in results if r[0] == name]
    te = np.concatenate([r[2] for r in res])
    y = Y[te]
    lines.append(f"\n{name}: {len(te)} runs, {len(res)} folds")
    lines.append(f"  {'method':14} {'median':>7} {'p90':>7} {'worst fold':>10} {'coverage':>9} {'worst fold cov':>14} {'median factor':>13}")
    err = {}
    for m in ("hierarchical", "correction", "roofline"):
        p = np.concatenate([r[3][m] for r in res])
        e = err[m] = np.abs(p / y - 1)
        q = np.concatenate([np.full(len(r[2]), r[5][m]) for r in res])
        hit = np.abs(np.log(p / y)) <= q
        off, worst, wc = 0, 0.0, 1.0
        for r in res:
            n = len(r[2])
            worst = max(worst, float(np.median(e[off:off + n])))
            wc = min(wc, float(hit[off:off + n].mean()))
            off += n
        lines.append(f"  {m:14} {np.median(e):7.1%} {np.percentile(e, 90):7.1%} {worst:10.1%} {hit.mean():9.1%} {wc:14.1%} {np.median(np.exp(q)):13.2f}")
    hp = np.concatenate([r[3]["hierarchical"] for r in res])
    sd = np.concatenate([r[4] for r in res])
    hit = np.abs(np.log(hp / y)) <= 1.645 * sd
    lines.append(f"  hierarchical's own Gaussian interval: coverage {hit.mean():.1%}, median factor {np.median(np.exp(1.645 * sd)):.2f}")
    cs = sorted(set(curve[te].tolist()))
    gs = [np.flatnonzero(curve[te] == c) for c in cs]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([gs[i] for i in b]) for b in rng.integers(0, len(cs), size=(2000, len(cs)))]
    for o in ("roofline", "correction"):
        d = [np.median(err["hierarchical"][i]) - np.median(err[o][i]) for i in boots]
        lines.append(f"  hierarchical minus {o}: {np.median(err['hierarchical']) - np.median(err[o]):+.1%}, 95% interval {np.percentile(d, 2.5):+.1%} to {np.percentile(d, 97.5):+.1%}")
    for r in res:
        for k, i in enumerate(r[2]):
            rows.append([name, r[1], int(i), D[i][0]["id"], float(Y[i]), float(r[3]["hierarchical"][k]), float(r[4][k]),
                         r[5]["hierarchical"], r[5]["correction"], r[5]["roofline"]])
text = "\n".join(lines) + "\n"
print(text)
if not DRY:
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "fold", "index", "id", "measured", "hierarchical", "hierarchical_sd", "q_hierarchical", "q_correction", "q_roofline"])
        w.writerows(rows)
    OUT.write_text(text)
