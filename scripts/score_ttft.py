"""Median time to first token (TTFT) and end-to-end latency (E2EL) on the runs of ServeRoofline-Bench.

Methods, as in eval_ttft.py: the TTFT floor, the correction hybrid for TTFT with and without its concurrency
feature, a direct hybrid, the floor over each engine's median efficiency, and WattGPU fitted on TTFT in its two
versions. Each is fitted on the InferenceX runs. The correction hybrid is also fitted with batches 1 and 2 added,
and that fit scores the later batches. Baselines from prior work that need no fit: GenZ's prefill model at its
defaults, for the models it ships, and peak scaling, the TTFT measured for the same setting on another GPU times the
ratio of compute peaks.

With one run on the target, each estimate is rescaled by its error on the 1k/1k run at concurrency 8 of the same
GPU, GPU count, model and engine, and that run is left out of the scores. E2EL is derived as TTFT plus (mean output
tokens less one) times TPOT, for the floor with the roofline TPOT and for each correction hybrid with the TPOT
hybrid of the same training data, read from data/frozen. Results are given for 1k and 8k prompts apart, and for
queued runs, whose concurrency exceeds the running batch, pooled.

Outputs go to a new folder; an existing one is never overwritten.

Usage: python -I scripts/score_ttft.py <ServeRoofline-Bench v5 folder> <ServeRoofline-Bench folder of batch 1>
           <new output folder>
GenZ's prefill model is scored when the GenZ package is importable.
"""
import os
import sys
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH5, BENCH1, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["eval_wattgpu.py", BENCH1, str(OUT / "unused")]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wattgpu as w  # noqa: E402
from serveroofline import api, batch2_specs as rs, batch3_specs as cf, calibrate as cal, frozen, rules  # noqa: E402
from serveroofline import wattgpu_specs as ws  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from GenZ import prefill_moddeling
except ImportError:
    prefill_moddeling = None

LENGTH_SCALE = cal.LENGTH_SCALE
SHAPES = {"1k1k": (1024, 1024), "8k1k": (8192, 1024), "1k8k": (1024, 8192)}
GPU_KEY = {"H100 SXM": "h100", "A100 80GB": "a100", "L40S": "l40s", "RTX A6000": "rtxa6000",
           "RTX PRO 6000": "rtx6000pro", "MI350X": "mi350x", "L4": "l4", "RTX 4090": "rtx4090",
           "RTX 5090": "rtx5090", "A40": "a40", "RTX PRO 4500": "rtxpro4500ws"}
ws.MEMORY_TYPE.update({**cf.MEMORY_TYPE, "a40": "GDDR6", "rtxpro4500ws": "GDDR7", "mi350x": "HBM3e"})
ws.RELEASE_YEAR.update({**cf.RELEASE_YEAR, "a40": 2020, "rtxpro4500ws": 2025, "mi350x": 2025})
# The attention-design label WattGPU reads, and the spec it reads where that differs from the estimators' spec.
DESIGN = {"Qwen/Qwen3.5-9B": "linear", "google/gemma-4-26B-A4B-it": "sliding", "Qwen/Qwen3.6-35B-A3B": "linear",
          "allenai/Olmo-3-7B-Instruct": "sliding", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16": "linear"}
WATT_SPEC = {"Qwen/Qwen3-4B": rs.QWEN3_4B, "Qwen/Qwen3-8B": rs.QWEN3_8B, "Qwen/Qwen3-14B": rs.QWEN3_14B,
             "Qwen/Qwen3-32B": rs.QWEN3_32B, "Qwen/Qwen3-32B-FP8": rs.QWEN3_32B,
             "meta-llama/Llama-3.1-8B-Instruct": rs.LLAMA_3_1_8B}
GENZ_MODEL = {"nvidia/Llama-3.3-70B-Instruct-FP8": "meta-llama/Llama-3.1-70B",
              "meta-llama/Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B"}
FW = frozen.FRAMEWORKS


def xgb(x, y):
    return XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(x, y)


def rows27(spec, hw, precision, isl, osl, run, conc):
    floor = max(run.pc, run.pm) + run.pn
    return frozen.features(spec, hw, precision, isl, osl, run, floor) + [np.log2(conc / run.batch)], floor


# InferenceX training runs.
IX = w.DATA
ix_ttft = np.array([d[0]["metrics"]["median_ttft"] for d in IX], dtype=float)
ix = [rows27(s, HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r, row["conc"]) for row, r, s in IX]
ix_x, ix_floor = np.array([a for a, _ in ix], dtype=float), np.array([b for _, b in ix])
ix_w = w.frame(False)

# Our runs.
runs = pd.concat([pd.read_parquet(BENCH5 / "runs" / f"{s}.parquet") for s in ("train", "test")], ignore_index=True)
req = pd.concat([pd.read_parquet(BENCH5 / "requests" / f"{s}.parquet",
                                 columns=["server_id", "run", "ttft_s", "e2el_s", "output_tokens", "tpot_ms"])
                 for s in ("train", "test")], ignore_index=True)
identity = (req.e2el_s - req.ttft_s - (req.output_tokens - 1) * req.tpot_ms / 1e3).abs() / req.e2el_s
assert identity.max() < 1e-9, identity.max()
e2el = req.groupby(["server_id", "run"]).e2el_s.median()
runs = runs[(runs.run_type == "measured") & ~runs.prefix_caching & (runs.kernels == "default") & (runs.failed == 0)]
runs = runs.reset_index(drop=True)
out, x27, wx = [], [], []
for b in runs.itertuples():
    m, key = api.KNOWN[b.model_repo], GPU_KEY[b.gpu]
    hw, (isl, osl) = api.GPUS[key], SHAPES[b.shape]
    run = api._run(m, key, hw, m.precision, b.engine, isl, osl, int(b.concurrency), int(b.gpus))
    spec = LLAMA_3_3_70B if m.llama70b else m.spec
    feats, floor = rows27(spec, hw, m.precision, isl, osl, run, b.concurrency)
    limit = float(cal.v0_tpot([run])[0])
    x27.append(feats)
    wx.append(w.features(b.concurrency, isl, osl, b.gpus, m.precision, b.engine, DESIGN.get(b.model_repo, "dense"),
                         WATT_SPEC.get(b.model_repo, spec), key, hw, False))
    genz = float("nan")
    if prefill_moddeling is not None and b.model_repo in GENZ_MODEL:
        system = {"Flops": rules.feature_peak(hw) / 1e12,
                  "Memory_size": hw.mem_bytes / 1e9, "Memory_BW": hw.mem_bw / 1e9, "ICN": hw.link_bw / 1e9,
                  "real_values": True}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                genz = prefill_moddeling(model=GENZ_MODEL[b.model_repo], batch_size=1,
                                         input_tokens=isl, system_name=system,
                                         bits=m.precision, tensor_parallel=int(b.gpus))["Latency"] / 1e3
        except ValueError:
            pass
    out.append(dict(batch=b.batch, model=b.model, repo=b.model_repo, gpu=key, gpus=int(b.gpus), engine=b.engine,
                    shape=b.shape, conc=int(b.concurrency), prompt="8k" if isl == 8192 else "1k",
                    measured_ttft=b.median_ttft_ms / 1e3, measured_e2el=float(e2el[(b.server_id, b.run)]),
                    measured_tpot=b.median_tpot_ms / 1e3, floor=floor, running_batch=run.batch,
                    queued=b.concurrency > run.batch, limit=limit, tokens=LENGTH_SCALE * osl - 1,
                    peak=rules.feature_peak(hw), genz=genz,
                    tpot_features=frozen.features(spec, hw, m.precision, isl, osl, run, limit)))
t = pd.DataFrame(out)
x27, wx = np.array(x27, dtype=float), pd.DataFrame(wx)
x26 = x27[:, :26]
assert np.isfinite(x27).all() and np.isfinite(ix_x).all()
later = ~t.batch.isin(["1", "2"]).to_numpy()
first = ~later

# Fits on InferenceX, and with batches 1 and 2.
ratio = np.log(ix_ttft / ix_floor)
floor = t.floor.to_numpy()
t["ttft floor"] = floor
t["ttft correction hybrid"] = np.maximum(floor, floor * np.exp(xgb(ix_x, ratio).predict(x27)))
t["ttft correction hybrid, 26 features"] = np.maximum(floor, floor * np.exp(xgb(ix_x[:, :26], ratio).predict(x26)))
t["ttft direct hybrid"] = np.exp(xgb(ix_x[:, :26], np.log(ix_ttft)).predict(x26))
eff = ix_floor / ix_ttft
fw = np.array([d[1].framework for d in IX])
per = {f: np.median(eff[fw == f]) if (fw == f).any() else np.median(eff) for f in FW}
t["ttft median efficiency"] = floor / t.engine.map(per).to_numpy()
w.SETTINGS = dict(max_depth=5, n_estimators=200, reg_lambda=100)
t["ttft wattgpu"] = w.model().fit(ix_w, ix_ttft).predict(wx)
w.SETTINGS = dict(max_depth=5, n_estimators=100, reg_lambda=100)
t["ttft wattgpu notebook"] = np.exp(w.model().fit(ix_w, np.log(ix_ttft)).predict(wx))
both_x = np.vstack([ix_x, x27[first]])
both_y = np.concatenate([ratio, np.log(t.measured_ttft.to_numpy()[first] / floor[first])])
re = np.maximum(floor, floor * np.exp(xgb(both_x, both_y).predict(x27)))
t["ttft correction hybrid, with batches 1 and 2"] = np.where(later, re, np.nan)
t["ttft genz prefill"] = t.genz

# Peak scaling from runs measured earlier: InferenceX for every batch, and batches 1 and 2 for the later ones.
ref = pd.DataFrame(dict(model=[d[0]["model"] for d in IX], precision=[d[0]["precision"] for d in IX],
                        engine=[d[1].framework for d in IX], gpus=[d[1].tp for d in IX],
                        conc=[d[0]["conc"] for d in IX], isl=[int(d[0]["isl"]) for d in IX],
                        osl=[int(d[0]["osl"]) for d in IX], gpu=[d[0]["hardware"] for d in IX], ttft=ix_ttft,
                        peak=[rules.feature_peak(HARDWARE[d[0]["hardware"]]) for d in IX], own=False))
ref["model"] = ref.model.map({"llama70b": "nvidia/Llama-3.3-70B-Instruct-FP8"}).fillna(ref.model)
ours = pd.DataFrame(dict(model=t.repo, precision=[api.KNOWN[r].precision for r in t.repo], engine=t.engine,
                         gpus=t.gpus, conc=t.conc, isl=[SHAPES[s][0] for s in t["shape"]],
                         osl=[SHAPES[s][1] for s in t["shape"]], gpu=t.gpu, ttft=t.measured_ttft, peak=t.peak, own=True))
pool = pd.concat([ref, ours[first]], ignore_index=True)
scaled = []
for i, x in ours.iterrows():
    c = pool[(pool.model == x.model) & (pool.precision == x.precision) & (pool.engine == x.engine)
             & (pool.gpus == x.gpus) & (pool.conc == x.conc) & (pool.isl == x.isl) & (pool.osl == x.osl)
             & (pool.gpu != x.gpu) & (later[i] | ~pool.own)]
    scaled.append(float(np.median(c.ttft * c.peak / x.peak)) if len(c) else np.nan)
t["ttft peak scaling"] = scaled

# TPOT for the derived E2EL, from the frozen estimators of the same pass.
tx = np.array(t.tpot_features.tolist(), dtype=float)
final, _ = frozen.load()
retrained = XGBRegressor()
retrained.load_model(ROOT / "data/frozen/retrained/correction_hybrid.json")
limit = t.limit.to_numpy()
tpot = {"floor": limit, "correction hybrid": np.maximum(limit, limit * np.exp(final.predict(tx))),
        "correction hybrid, with batches 1 and 2": np.where(later, np.maximum(limit, limit * np.exp(retrained.predict(tx))), np.nan)}
tpot["correction hybrid, 26 features"] = tpot["correction hybrid"]
METHODS = [c[5:] for c in t.columns if c.startswith("ttft ")]

# One run on the target.
for m, v in tpot.items():
    t[f"tpot {m}"] = v
t["group"] = list(zip(t.batch, t.gpu, t.gpus, t.repo, t.engine))
cal_run = (t["shape"] == "1k1k") & (t.conc == 8)
anchor = t[cal_run].drop_duplicates("group").set_index("group")
check = t.group.isin(set(anchor.index)) & ~cal_run
for m in METHODS:
    scaled_ttft = t[f"ttft {m}"] * t.group.map(anchor.measured_ttft / anchor[f"ttft {m}"])
    t[f"ttft one run {m}"] = scaled_ttft.where(check)
    if m in tpot:
        t[f"e2el {m}"] = t[f"ttft {m}"] + t.tokens * t[f"tpot {m}"]
        scaled_tpot = t[f"tpot {m}"] * t.group.map(anchor.measured_tpot / anchor[f"tpot {m}"])
        t[f"e2el one run {m}"] = (scaled_ttft + t.tokens * scaled_tpot).where(check)
OUT.mkdir(parents=True)
t.drop(columns=["tpot_features", "group", "genz"]).to_csv(OUT / "ttft_scores.csv", index=False)


def cell(pred, measured):
    ok = np.isfinite(pred.to_numpy(dtype=float))
    e = 100 * np.abs(pred[ok] / measured[ok] - 1)
    if not len(e):
        return f"{'':>16}"
    return f"{e.median():7.1f} (n={len(e):3})" if len(e) >= 10 else f"{e.min():5.1f}-{e.max():5.1f} (n={len(e)})"


lines = ["Median time to first token and end-to-end latency on ServeRoofline-Bench, median absolute percentage error.",
         "A cell with fewer than 10 runs gives its range.", ""]
for batch in ("1", "2", "3", "4", "5", "reference"):
    for prompt in ("1k", "8k"):
        g = t[(t.batch == batch) & (t.prompt == prompt)]
        if g.empty:
            continue
        lines.append(f"Batch {batch}, {prompt} prompts: {len(g)} runs; queued {int(g.queued.sum())}; measured TTFT "
                     f"below the floor {int((g.measured_ttft < g.floor).sum())}")
        lines.append(f"  {'method':44} {'TTFT':>16} {'TTFT, one run':>16} {'E2EL':>16} {'E2EL, one run':>16}")
        for m in METHODS:
            row = f"  {m:44} {cell(g[f'ttft {m}'], g.measured_ttft)} {cell(g[f'ttft one run {m}'], g.measured_ttft)}"
            if m in tpot:
                row += f" {cell(g[f'e2el {m}'], g.measured_e2el)} {cell(g[f'e2el one run {m}'], g.measured_e2el)}"
            lines.append(row)
        lines.append("")
q = t[t.queued]
lines.append(f"Queued runs of every batch, pooled: {len(q)}")
for m in METHODS:
    lines.append(f"  {m:44} {cell(q[f'ttft {m}'], q.measured_ttft)}")
(OUT / "ttft_scores.txt").write_text("\n".join(lines) + "\n")
print(f"wrote {OUT}: {len(t)} runs, {len(METHODS)} methods")
