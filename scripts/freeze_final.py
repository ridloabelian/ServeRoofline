"""Fit and freeze the estimators on all usable InferenceX runs.

The correction hybrid uses the fixed WattGPU settings. The calibrated roofline's settings are chosen
over the evaluation grid by the mean of its median errors with whole GPUs and whole models held out.
Models, conformal half-widths per level, and hashes of the code and data are saved under
data/frozen/final. An existing freeze is never overwritten.

Usage: python -I scripts/freeze_final.py
"""
import csv
import datetime
import hashlib
import json
import os
import sys
from itertools import product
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

OUT = ROOT / "data/frozen/final"
if OUT.exists():
    sys.exit(f"{OUT} exists, a freeze is never overwritten")
T, FW = "median_tpot", ("trt", "vllm", "sglang", "atom")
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
D = [d for d in D if not (d[0]["model"] == "dsv4" and d[0]["run_url"].split("/runs/")[1].split("/")[0] in BAD)]
assert len(D) == 3286, len(D)
R = [d[1] for d in D]
Y, V0 = np.array([r.measured for r in R]), cal.v0_tpot(R)
GPU, MODEL = np.array([d[0]["hardware"] for d in D]), np.array([d[0]["model"] for d in D])
FEATURES = ["log2_batch", "log2_isl", "log2_osl", "tp", *[f"fw_{f}" for f in FW], "amd", "fp4", "int4", "ep_gt_1", "dp_attention",
            "mem_bw", "peak_flops", "mem_bytes", "link_bw", "log_total_params", "log_active_params", "layers", "log_kv",
            "log_v0", "log_tm", "log_tc", "log_pm", "log_pc"]
X = []
for (row, r, s), v in zip(D, V0):
    X.append(frozen.features(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r, v))
X = np.array(X, dtype=float)
assert X.shape[1] == len(FEATURES)
BASE = {v.name: v for v in cal.VARIANTS}
BASE["V4"] = cal.Variant("V4", True, True, True, layout=True)


def variant(c):
    b = BASE[c[0]]
    return cal.Variant(c[0], b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout, shared_penalty=c[2], overhead_per=c[1])


def score(c):
    out = {}
    for name, unit in (("gpu", GPU), ("model", MODEL)):
        p = np.zeros(len(Y))
        for u in sorted(set(unit.tolist())):
            tr, te = np.flatnonzero(unit != u), np.flatnonzero(unit == u)
            v = variant(c)
            p[te] = v.predict(v.fit([R[i] for i in tr]), [R[i] for i in te])
        # A fit that predicts any non-finite TPOT scores an infinite error, so a failed fit is never chosen.
        err = np.abs(p / Y - 1)
        out[name] = float(np.median(err)) if np.isfinite(err).all() else np.inf
    return c, out


GRID = list(product(("V1", "V2", "V3", "V4"), (None, "layers", "moe_layers"), (0.1, 1.0, 10.0)))
res = Parallel(n_jobs=8, backend="loky")(delayed(score)(c) for c in GRID)
best, best_s = min(res, key=lambda x: (x[1]["gpu"] + x[1]["model"]) / 2)
assert np.isfinite(best_s["gpu"] + best_s["model"]), "every roofline setting failed"
print("roofline settings", best, best_s)
v = variant(best)
theta = v.fit(R)
xgb = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X, np.log(Y / V0))
OUT.mkdir(parents=True)
xgb.save_model(OUT / "correction_hybrid.json")
loaded = XGBRegressor()
loaded.load_model(OUT / "correction_hybrid.json")
assert np.allclose(loaded.predict(X), xgb.predict(X))
q = {}
with open(ROOT / "data/results/evaluation/eval_posthoc_predictions.csv") as f:
    for r in csv.DictReader(f):
        q.setdefault(r["level"], []).append(float(r["q_correction"]))
FILES = ["scripts/freeze_final.py", "src/serveroofline/calibrate.py", "src/serveroofline/moe.py", "src/serveroofline/roofline.py",
         "src/serveroofline/rules.py", "src/serveroofline/checkpoints.py", "src/serveroofline/data/run_checkpoints.csv",
         "src/serveroofline/specs.py", "src/serveroofline/models.py", "src/serveroofline/round3_recipes.py",
         "src/serveroofline/test_recipes.py", "src/serveroofline/dsr1_recipes.py", "src/serveroofline/dsv4_recipes.py",
         "src/serveroofline/glm_recipes.py", "src/serveroofline/gptoss_recipes.py", "src/serveroofline/hierarchical.py",
         "src/serveroofline/minimax_recipes.py", "src/serveroofline/minimax_m3_recipes.py",
         "src/serveroofline/qwen_recipes.py", "data/splits/2026-10-28.json"]
FILES += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "data/raw/2026-10-28").glob("benchmarks_*.json"))]
pred = V0 * np.exp(xgb.predict(X))
meta = {"frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "runs": len(D), "features": FEATURES, "correction_settings": cal.HYBRID_SETTINGS,
        "roofline": {"variant": best[0], "overhead_per": best[1], "penalty": best[2], "theta": theta.tolist(), "cv": best_s, "scale": [x.tolist() for x in v.scale]},
        "conformal_half_width_log": {k: float(np.median(x)) for k, x in q.items()},
        "training_error_not_an_accuracy_claim": float(np.median(np.abs(pred / Y - 1))),
        "ids": sorted(d[0]["id"] for d in D),
        "model_sha256": hashlib.sha256((OUT / "correction_hybrid.json").read_bytes()).hexdigest(),
        "sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}}
(OUT / "freeze.json").write_text(json.dumps(meta, indent=1))
print("wrote", OUT, "training median error, not an accuracy claim", round(meta["training_error_not_an_accuracy_claim"], 4))
print("half widths", meta["conformal_half_width_log"])
