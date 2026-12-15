"""Test of the frozen estimator on the WattGPU subset of Watt Counts.

Uses rows at 0.017 requests per second, taken as one request at a time, single GPU, BF16 weights and
cache. Dense models are mapped from public configs, and those whose parameters disagree with the
published count by over 15% are dropped. Peak FP8 speed is 1,979 TFLOPS for the H200, from our hardware table, and
twice the listed tensor FP16 figure otherwise. The H100 NVL is a new GPU, since the training data has the H100 SXM. `dry` builds predictions and prints
coverage, without reading latency columns. `test` scores, and never overwrites its output. `bias`
regenerates the same predictions, stops unless they reproduce the saved errors exactly, and writes the signed
error and the share of the bound to new files.

Usage: python -I scripts/wattcounts_test.py {dry,test,bias}
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, frozen, roofline as rf  # noqa: E402
from serveroofline.specs import HardwareSpec, ModelSpec  # noqa: E402

MODE = sys.argv[1]
W = ROOT / "data/raw/wattcounts"
OUT = ROOT / "data/results/wattcounts/wattcounts.txt"
if MODE == "test" and OUT.exists():
    sys.exit(f"{OUT.name} exists, this test runs once")
FW = ("trt", "vllm", "sglang", "atom")
freeze = json.loads((ROOT / "data/frozen/final/freeze.json").read_bytes())
assert freeze["features"][6] == "fw_sglang"
SEEN_GPU = {"NVIDIA H200"}
cols = ["model", "gpu_type", "lambda_qps", "request_generation_tokens", "request_prompt_tokens"]
if MODE in ("test", "bias"):
    cols += ["time_to_first_token_seconds_events", "e2e_request_latency_seconds_events"]
d = pd.read_csv(W / "watt_counts_subset.csv", usecols=cols, low_memory=False)
d = d[d.lambda_qps == 0.017].reset_index(drop=True)
gpus = pd.read_csv(W / "gpu_features.csv", sep=";").set_index("gpu_type")
models = pd.read_csv(W / "model_features.csv", sep=None, engine="python").set_index("model_name")


def nums(x):
    return np.array(re.findall(r"[\d.]+(?:e-?\d+)?", str(x)), dtype=float)


def hw_spec(name):
    g = gpus.loc[name]
    peak = 1979e12 if name in SEEN_GPU else 2 * float(g.tensor_tflops) * 1e12
    return HardwareSpec(name, float(g.memory_size_gb) * 1e9, float(g.memory_bandwidth_gb_s) * 1e9, peak, peak / 2, 1e12, "nvidia")


def model_spec(name):
    m = models.loc[name]
    if any(pd.notna(m.get(c)) for c in ("num_experts_per_tok", "num_local_experts", "n_routed_experts", "num_experts", "ssm_state_size")):
        return None, "mixture of experts or hybrid"
    if pd.isna(m.num_layers) or pd.isna(m.num_attention_heads) or pd.isna(m.intermediate_size):
        return None, "config fields missing"
    heads = int(m.num_attention_heads)
    kv = int(m.num_key_value_heads) if pd.notna(m.num_key_value_heads) else heads
    head = int(m.head_dim) if pd.notna(m.get("head_dim")) else int(m.hidden_size) // heads
    s = ModelSpec(name, int(m.num_layers), int(m.hidden_size), heads, kv, head, int(m.intermediate_size), int(m.vocab_size))
    if abs(s.total_params / 1e9 / float(m.total_b_params) - 1) > 0.15:
        return None, "parameter count differs by over 15%"
    return s, None


P = rf.Precision(block_weight=2.0, lm_head_weight=2.0, kv=2.0, block_dtype="bf16")
runs, kept, why = [], [], Counter()
X = []
for i, r in d.iterrows():
    s, reason = model_spec(r.model)
    if s is None:
        why[reason] += 1
        continue
    gen, pro = nums(r.request_generation_tokens), nums(r.request_prompt_tokens)
    if not len(gen) or not len(pro):
        why["no token counts"] += 1
        continue
    hw = hw_spec(r.gpu_type)
    isl, osl = max(1, int(np.median(pro))), max(2, int(np.median(gen)))
    ctx = rf.mean_decode_context(isl, osl)
    if rf.max_batch_by_kv(s, hw, P, ctx, mem_fraction=0.9, tp=1) < 1:
        why["does not fit by estimate"] += 1
        continue
    a, b = rf.decode_step(s, hw, P, 1, ctx, tp=1), rf.prefill(s, hw, P, isl, tp=1)
    run = cal.RunTimes("vllm", "nvidia", 1, ctx, 1, a.t_compute, a.t_memory, a.t_comm, b.t_compute, b.t_memory, b.t_comm, 1 / osl, 1.0, layers=s.layers)
    v0 = cal.v0_tpot([run])[0]
    X.append(frozen.features(s, hw, "bf16", isl, osl, run, v0))
    runs.append(run)
    kept.append(i)
X = np.array(X, dtype=float)
assert X.shape[1] == len(freeze["features"])
d = d.loc[kept].reset_index(drop=True)
V0 = cal.v0_tpot(runs)
xgb = XGBRegressor()
xgb.load_model(ROOT / "data/frozen/final/correction_hybrid.json")
corr = V0 * np.exp(xgb.predict(X))
c = freeze["roofline"]
b = {v.name: v for v in cal.VARIANTS}[c["variant"]]
v = cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout, shared_penalty=c["penalty"], overhead_per=c["overhead_per"])
v.scale = tuple(np.array(x) for x in c["scale"])
roof = v.predict(np.array(c["theta"]), runs)
lines = [f"{len(d)} rows scored, {d.model.nunique()} models, {d.gpu_type.nunique()} GPUs; dropped {dict(why)}"]
lines.append(f"predictions in ms, median: limit {np.median(V0) * 1e3:.2f}, correction {np.median(corr) * 1e3:.2f}, roofline {np.median(roof) * 1e3:.2f}")
lines.append(f"correction below limit in {int((corr < V0).sum())} rows; finite {bool(np.isfinite(corr).all() and np.isfinite(roof).all())}")
if MODE == "dry":
    print("\n".join(lines))
    print(d.groupby("gpu_type").size().to_dict())
    sys.exit()
tp = []
for r in d.itertuples():
    ttft, e2e, gen = nums(r.time_to_first_token_seconds_events), nums(r.e2e_request_latency_seconds_events), nums(r.request_generation_tokens)
    n = min(len(ttft), len(e2e), len(gen))
    ok = gen[:n] > 1
    tp.append(np.median((e2e[:n][ok] - ttft[:n][ok]) / (gen[:n][ok] - 1)))
y = np.array(tp)
okr = np.isfinite(y) & (y > 0)
y, corr, roof, V0 = y[okr], corr[okr], roof[okr], V0[okr]
d = d[okr].reset_index(drop=True)


def rep(label, s):
    e = [np.abs(p[s] / y[s] - 1) for p in (V0, roof, corr, np.maximum(corr, V0))]
    return (f"{label:26} n={int(s.sum()):4}  " + "  ".join(f"{n} {np.median(x):7.1%} p90 {np.percentile(x, 90):8.1%}" for n, x in zip(("limit", "roofline", "correction", "capped"), e)))


lines.append(f"measured below limit (limit broken) in {int((V0 > y).sum())} rows")
lines.append(rep("all", np.ones(len(y), bool)))
lines.append(rep("GPU seen in training", d.gpu_type.isin(SEEN_GPU).values))
lines.append(rep("GPU new", ~d.gpu_type.isin(SEEN_GPU).values))
for g in sorted(d.gpu_type.unique()):
    lines.append(rep(g, (d.gpu_type == g).values))
text = "\n".join(lines) + "\n"
if MODE == "bias":
    saved = OUT.read_text()
    assert text == saved, "regenerated predictions do not reproduce the saved test"
    BIAS = ROOT / "data/results/wattcounts/wattcounts_bias.txt"
    if BIAS.exists():
        sys.exit(f"{BIAS.name} exists")
    out = ["Signed error on the Watt Counts subset, computed after the test from the same frozen predictions.",
           "bias is the median of predicted over measured minus one; positive means too slow. share is roofline TPOT over measured."]
    for label, m in (("all", np.ones(len(y), bool)), ("GPU seen in training", d.gpu_type.isin(SEEN_GPU).values),
                     ("GPU new", ~d.gpu_type.isin(SEEN_GPU).values)):
        parts = [f"{n} bias {np.median(p[m] / y[m] - 1):+.1%} too slow {np.mean(p[m] > y[m]):.0%}"
                 for n, p in (("limit", V0), ("roofline", roof), ("correction", corr))]
        out.append(f"{label:22} n={int(m.sum()):4}  share {np.median(V0[m] / y[m]):.2f}  " + "  ".join(parts))
    out.append(f"correction over limit, median {np.median(corr / V0):.2f}")
    BIAS.write_text("\n".join(out) + "\n")
    pd.DataFrame(dict(model=d.model, gpu=d.gpu_type, measured=y, limit=V0, roofline=roof, correction=corr)).to_csv(
        ROOT / "data/results/wattcounts/wattcounts_bias_predictions.csv", index=False)
    print("\n".join(out))
    sys.exit()
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(text)
print(text)
