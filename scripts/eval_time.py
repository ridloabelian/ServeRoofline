"""Time-based milestone: train on runs before a date, score the runs that follow.

Uses all usable runs without the flagged ones. Settings are fixed: the selected
calibrated roofline and boosting settings, and WattGPU settings for the hybrids, so
results carry mild selection optimism. Scored runs are also split by whether their model
and GPU appear before the cut date. An existing output is never overwritten.

Usage: python -I scripts/eval_time.py [output file]
"""
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, dsv4_recipes, frozen  # noqa: E402
from serveroofline.models import MOE_MODELS, ROUND3_MODELS  # noqa: E402
from serveroofline.round3_recipes import ROUND3_TEST, relabel  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/results/evaluation/eval_time.txt"
if OUT.exists():
    sys.exit(f"{OUT.name} exists, results files are never overwritten")
T, FW = "median_tpot", ("trt", "vllm", "sglang", "atom")
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]
sel = json.loads((ROOT / "data/results/calibrated_roofline_selection.json").read_bytes())
BAD = {r for r, c in dsv4_recipes.COMMIT.items() if c in ("8505ad068", "18f85edb0")}
SPL = {"train", "validation", "test_hardware", "test_model", "test_both"}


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
DATE = np.array([str(d[0]["date"])[:10] for d in D])
MOD, GPU = np.array([d[0]["model"] for d in D]), np.array([d[0]["hardware"] for d in D])
XG = []
for row, r, s in D:
    XG.append(frozen.base_features(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r))
XG = np.array(XG, dtype=float)
XH = np.column_stack([XG, np.log(V0), np.log([r.tm for r in R]), np.log([r.tc for r in R]), np.log([r.pm for r in R]), np.log([r.pc for r in R])])
BASE = {v.name: v for v in cal.VARIANTS}


def variant(c):
    b = BASE[c["variant"]]
    return cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout, shared_penalty=c["penalty"],
                       overhead_per=None if c["overhead_per"] == "constant" else c["overhead_per"])


lines = [f"{len(D)} runs, dates {sorted(DATE)[0]} to {sorted(DATE)[-1]}; train before each cut, score until the next"]
cuts = ["2026-03-01", "2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"]
for a, b in zip(cuts, cuts[1:]):
    tr, te = np.flatnonzero(DATE < a), np.flatnonzero((DATE >= a) & (DATE < b))
    if len(te) == 0:
        continue
    known_m, known_g = set(MOD[tr].tolist()), set(GPU[tr].tolist())
    k = np.array([MOD[i] in known_m and GPU[i] in known_g for i in te])
    v = variant(sel["model_test"])
    pr = {"roofline": v.predict(v.fit([R[i] for i in tr]), [R[i] for i in te])}
    d = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(XH[tr], np.log(Y[tr]))
    c = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(XH[tr], np.log(Y[tr] / V0[tr]))
    g = HistGradientBoostingRegressor(random_state=0, **sel["gradient_boosting"]["model"]["params"]).fit(XG[tr], np.log(Y[tr]))
    pr.update({"correction": V0[te] * np.exp(c.predict(XH[te])), "direct": np.exp(d.predict(XH[te])), "boosting": np.exp(g.predict(XG[te]))})
    lines.append(f"\ncut {a}: train {len(tr)} ({len(known_m)} models, {len(known_g)} GPUs), score {len(te)} ({int(k.sum())} with known model and GPU, {int((~k).sum())} new)")
    for n, p in pr.items():
        e = np.abs(p / Y[te] - 1)
        lines.append(f"  {n:11} all {np.median(e):6.1%} p90 {np.percentile(e, 90):7.1%}  known {np.median(e[k]) if k.any() else float('nan'):6.1%}  new {np.median(e[~k]) if (~k).any() else float('nan'):6.1%}")
text = "\n".join(lines) + "\n"
OUT.write_text(text)
print(text)
