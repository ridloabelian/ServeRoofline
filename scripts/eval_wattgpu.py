"""WattGPU as a published baseline, at the six hold-out levels and on batch 1.

The model is the latency model of WattGPU (arXiv 2607.02391, Section 4.2; code github.com/maufadel/wattgpu at
commit 4e01035): XGBoost with max_depth 5, n_estimators 200 and reg_lambda 100, fitted on raw
latency, with mean imputation and scaling for numbers and an ordinal encoder for categories.

Its features are kept, with the smallest changes our runs need. Concurrency and the two lengths
replace the load scenario; GPU count, precision and engine are added; our attention design
replaces the model type. Fields a model lacks, such as key-value heads under multi-head latent
attention, are left missing and imputed, as WattGPU does. Two versions differ only in the roofline features. "As released"
reads FP16 weights of all parameters; "adapted" reads the active parameters at the run's
precision and uses the matching peak.

The cross-validation folds and training runs are those of eval_run.py and freeze_final.py.
Outputs go to a new folder; an existing one is never overwritten.

Usage: python -I scripts/eval_wattgpu.py <ServeRoofline-Bench folder> <new output folder>
"""
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OrdinalEncoder, StandardScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from serveroofline import calibrate as cal, batch1_specs as cs, dsv4_recipes  # noqa: E402
from serveroofline import wattgpu_specs as ws  # noqa: E402
from serveroofline.models import MOE_MODELS, ROUND3_MODELS  # noqa: E402
from serveroofline.round3_recipes import ROUND3_TEST, relabel  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

BENCH, OUT = Path(sys.argv[1]), Path(sys.argv[2])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
SETTINGS = dict(max_depth=5, n_estimators=200, reg_lambda=100)
T = "median_tpot"
FAMILY = {"h100": "hopper", "h200": "hopper", "b200": "blackwell", "b300": "blackwell",
          "mi300x": "mi300", "mi325x": "mi300", "mi355x": "mi355x"}
OLDER = {"h100", "h200", "mi300x", "mi325x"}
DESIGN = {"llama70b": "dense", "dsr1": "mla", "kimik2.5": "mla", "glm5": "sparse", "glm5.1": "sparse",
          "minimaxm2.5": "gqa", "gptoss120b": "sliding", "minimaxm3": "index", "qwen3.5": "linear",
          "dsv4": "compressed", "llama33": "dense", "gemma4_26b": "sliding", "qwen35_9b": "linear"}
BAD = {r for r, c in dsv4_recipes.COMMIT.items() if c in ("8505ad068", "18f85edb0")}
SPLITS = {"train", "validation", "test_hardware", "test_model", "test_both"}
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]
BYTES = {"bf16": 2.0, "fp8": 1.0, "fp4": 0.5, "int4": 0.5}
NUMERIC = ["concurrency", "isl", "osl", "gpu_count", "total_b_params", "hidden_size", "num_attention_heads",
           "num_key_value_heads", "num_layers", "memory_bandwidth_gb_s", "memory_size_gb", "tflops_16b",
           "release_year", "bandwidth_latency", "compute_latency_s"]
CATEGORICAL = ["precision", "engine", "model_type", "memory_type"]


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
    return [d for d in data if not (d[0]["model"] == "dsv4" and d[0]["run_url"].split("/runs/")[1].split("/")[0] in BAD)]


def features(conc, isl, osl, gpus, precision, engine, design, spec, gpu, hw, adapted):
    total = spec.total_params / 1e9
    bf16 = hw.peak_flops_bf16 or ws.BF16_PEAK[gpu]
    if adapted:
        active = getattr(spec, "active_params", spec.total_params)
        peak = bf16 if precision == "bf16" else hw.peak_flops_fp8
        bandwidth, compute = active * BYTES[precision] / hw.mem_bw, 2 * active / peak
    else:
        bandwidth, compute = total * 2 / (hw.mem_bw / 1e9), 2 * total * 1e9 / bf16
    return dict(concurrency=conc, isl=isl, osl=osl, gpu_count=gpus, total_b_params=total, hidden_size=getattr(spec, "d_model", np.nan),
                num_attention_heads=getattr(spec, "n_heads", np.nan),
                num_key_value_heads=getattr(spec, "n_kv_heads", np.nan), num_layers=spec.layers,
                memory_bandwidth_gb_s=hw.mem_bw / 1e9, memory_size_gb=hw.mem_bytes / 1e9, tflops_16b=bf16 / 1e12,
                release_year=ws.RELEASE_YEAR[gpu], bandwidth_latency=bandwidth, compute_latency_s=compute,
                precision=precision, engine=engine, model_type=design, memory_type=ws.MEMORY_TYPE[gpu])


def model():
    numbers = Pipeline([("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())])
    cats = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])
    pre = ColumnTransformer([("num", numbers, NUMERIC), ("cat", cats, CATEGORICAL)])
    return Pipeline([("preprocessor", pre), ("regressor", XGBRegressor(random_state=0, n_jobs=1, **SETTINGS))])


DATA = load()
assert len(DATA) == 3286, len(DATA)
Y = np.array([d[1].measured for d in DATA])
GPU = np.array([d[0]["hardware"] for d in DATA])
MODEL = np.array([d[0]["model"] for d in DATA])
FAM, DES = np.array([FAMILY[g] for g in GPU]), np.array([DESIGN[m] for m in MODEL])
NEW = np.array(["newer" if g not in OLDER else "older" for g in GPU])


def frame(adapted):
    return pd.DataFrame([features(row["conc"], row["isl"], row["osl"], r.tp, row["precision"], r.framework,
                                  DESIGN[row["model"]], s, row["hardware"], HARDWARE[row["hardware"]], adapted)
                         for row, r, s in DATA])


def train_mask(name, u):
    return {"near GPU": lambda: GPU != u, "GPU family": lambda: FAM != u, "newer generation": lambda: NEW == "older",
            "model": lambda: MODEL != u, "architecture": lambda: DES != u,
            "both": lambda: (FAM != u[0]) & (DES != u[1])}[name]()


def test_mask(name, u):
    if name == "newer generation":
        return NEW == "newer"
    if name == "both":
        return (FAM == u[0]) & (DES == u[1])
    return ~train_mask(name, u)


LEVELS = [("near GPU", sorted(set(GPU.tolist()))), ("GPU family", sorted(set(FAM.tolist()))),
          ("newer generation", ["newer"]), ("model", sorted(set(MODEL.tolist()))),
          ("architecture", sorted(set(DES.tolist()))),
          ("both", sorted({(f, d) for f, d in zip(FAM.tolist(), DES.tolist())}))]


def cross_validate(X):
    rows = []
    for name, values in LEVELS:
        for u in values:
            tr, te = np.flatnonzero(train_mask(name, u)), np.flatnonzero(test_mask(name, u))
            if not len(te) or not len(tr):
                continue
            assert not set(tr) & set(te)
            p = model().fit(X.iloc[tr], Y[tr]).predict(X.iloc[te])
            rows += [dict(level=name, fold=str(u), index=int(i), measured=Y[i], predicted=float(q)) for i, q in zip(te, p)]
    return pd.DataFrame(rows)


GPUS = {"A100 80GB": ("a100", cs.A100), "RTX A6000": ("rtxa6000", cs.RTX_A6000),
        "RTX PRO 6000": ("rtx6000pro", cs.RTX_PRO_6000)}
SPECS = {"Qwen3.5-9B": ("qwen35_9b", cs.QWEN3_5_9B), "Gemma 4 26B": ("gemma4_26b", cs.GEMMA4_26B),
         "Llama 3.3 70B": ("llama33", LLAMA_3_3_70B)}


def bench(adapted):
    runs = pd.read_parquet(BENCH / "runs.parquet")
    runs = runs[runs.run_type == "measured"].reset_index(drop=True)
    assert len(runs) == 224 and (runs.failed == 0).all()
    rows = []
    for _, b in runs.iterrows():
        gpu, hw = GPUS[b.gpu]
        key, spec = SPECS[b.model]
        isl = 1024 if b["shape"] == "1k1k" else 8192
        precision = "fp8" if key == "llama33" else "bf16"
        rows.append(features(b.concurrency, isl, 1024, b.gpus, precision, "vllm", DESIGN[key], spec, gpu, hw, adapted))
    return runs, pd.DataFrame(rows)


def summary(err):
    return f"{np.median(err):6.1%} ({np.percentile(err, 90):5.0%}, {np.percentile(err, 99):5.0%})"


def main():
    OUT.mkdir(parents=True)
    lines = ["WattGPU baseline. Median TPOT error, with 90th and 99th percentiles.", ""]
    for version, adapted in (("as released", False), ("adapted", True)):
        X = frame(adapted)
        cv = cross_validate(X)
        cv.to_csv(OUT / f"cv_{version.replace(' ', '_')}.csv", index=False)
        lines.append(f"Cross-validation, {version}")
        for name, _ in LEVELS:
            g = cv[cv.level == name]
            lines.append(f"  {name:18} n={len(g):5}  {summary(np.abs(g.predicted / g.measured - 1))}")
        fit = model().fit(X, Y)
        runs, B = bench(adapted)
        pred = fit.predict(B)
        test = pd.DataFrame(dict(model=runs.model, gpu=runs.gpu, gpus=runs.gpus, shape=runs["shape"],
                                 concurrency=runs.concurrency, measured=runs.median_tpot_ms,
                                 predicted=pred * 1e3))
        test.to_csv(OUT / f"bench_{version.replace(' ', '_')}.csv", index=False)
        test["older"] = test.gpu.isin(["A100 80GB", "RTX A6000"])
        lines.append(f"Independent test, {version}")
        for (older, name), g in test.groupby(["older", "model"], sort=False):
            err = np.abs(g.predicted / g.measured - 1)
            where = "A100, RTX A6000" if older else "RTX PRO 6000"
            lines.append(f"  {where:16} {name:14} n={len(g):3}  {summary(err)}  too slow {(g.predicted > g.measured).mean():4.0%}")
        lines.append("")
    (OUT / "wattgpu.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
