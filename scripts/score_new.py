"""Score the frozen estimators on batch 1's 1k/8k runs and on batch 2.

Both frozen estimators score every run: the correction
hybrid and calibrated roofline in data/frozen/final, and WattGPU as released in data/frozen/wattgpu. Nothing is
refitted. Repeat and driver-check runs are scored apart from the main runs.

New dense models (the Qwen3 series and Llama 3.1 8B, all BF16) take the path batch 1 used for Qwen3.5-9B: a
grouped-query spec with dense feed-forward layers and no experts, served with the same vLLM settings.

Usage: python -I scripts/score_new.py <new output folder> <run root> [<run root> ...]
Each run root holds run folders such as 1k8k_qwen35_9b_rtxa6000_tp1_333385 or qwen3_8b_l40s_tp1_20261106T001041.
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, batch1_specs as cs, frozen, batch2_specs as rs  # noqa: E402
from serveroofline.api import GPUS as TOOL_GPUS, SERVED  # noqa: E402
from serveroofline.config_specs import TiedGQAMoESpec  # noqa: E402
from serveroofline.specs import GQAMoESpec, HARDWARE, LLAMA_3_3_70B  # noqa: E402

OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
ROOTS = [Path(p) for p in sys.argv[2:]]

# GPUs as the tool reads them.
GPUS = {k: TOOL_GPUS[k] for k in ("a100", "rtxa6000", "rtx6000pro", "l40s", "h100")}
HARDWARE.update(GPUS)


def dense(m, tied=False):
    """A dense model in the form the first test used for Qwen3.5-9B's dense feed-forward layers."""
    cls = TiedGQAMoESpec if tied else GQAMoESpec
    return cls(name=m.name, layers=m.layers, d_model=m.d_model, n_heads=m.n_heads, n_kv_heads=m.n_kv_heads,
               head_dim=m.head_dim, vocab=m.vocab, d_ff_expert=1, n_routed=1, k_active=0, dense_layers=m.layers,
               d_ff_dense=m.d_ff)


NEW = {"qwen3_4b": (rs.QWEN3_4B, True), "qwen3_8b": (rs.QWEN3_8B, False), "qwen3_14b": (rs.QWEN3_14B, False),
       "qwen3_32b": (rs.QWEN3_32B, False), "llama31_8b": (rs.LLAMA_3_1_8B, False)}
# Spec for the frozen estimator, spec for WattGPU, attention-design label, parameters in billions.
MODELS = {"qwen35_9b": (cs.QWEN3_5_9B, cs.QWEN3_5_9B, "linear"), "gemma4_26b": (cs.GEMMA4_26B, cs.GEMMA4_26B, "sliding"),
          "llama33": (LLAMA_3_3_70B, LLAMA_3_3_70B, "dense")}
for key, (m, tied) in NEW.items():
    MODELS[key] = (dense(m, tied), m, "dense")
    assert abs(MODELS[key][0].total_params / m.total_params - 1) < 1e-3, key
SHAPES = {"1k1k": (1024, 1024), "8k1k": (8192, 1024), "1k8k": (1024, 8192)}
NAME = re.compile(r"^(?:(?P<kind>1k8k|repeat|driver)_)?(?P<model>[a-z0-9.]+(?:_[a-z0-9.]+)*?)_"
                  r"(?P<gpu>a100|rtxa6000|rtx6000pro|l40s|h100)_tp(?P<tp>\d)(?:_(?P<node>g\d+))?_(?P<id>[0-9T]+)$")


def precision(model):
    return "fp8" if model == "llama33" else "bf16"


def runtimes(model, gpu, shape, conc, tp, tpot):
    isl, osl = SHAPES[shape]
    r = {"id": "x", "hardware": gpu, "framework": "vllm", "model": model, "isl": isl, "osl": osl, "conc": conc,
         "decode_tp": tp, "prefill_tp": tp, "decode_ep": 1, "decode_dp_attention": False, "spec_method": "none",
         "disagg": False, "is_multinode": False, "precision": precision(model), "metrics": {"median_tpot": tpot}}
    if model == "llama33":
        return r, cal.llama70b_runs([r], {"x": "t"}, {"t"}, metric="median_tpot", recipe=True, fp4=True)[0][2]
    return r, cal.moe_runs([r], {"x": "t"}, {"t"}, MODELS[model][0], lambda _: SERVED, {}, metric="median_tpot")[0][2]


def collect():
    rows = []
    for root in ROOTS:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            m = NAME.match(d.name)
            if not m:
                continue
            kind = {"repeat": "repeat", "driver": "driver"}.get(m["kind"] or "", "main")
            if d.name.startswith("pilot"):
                continue
            for f in sorted(d.glob("*conc*.json")):
                s = re.search(r"(1k1k|8k1k|1k8k)_conc(\d+)", f.name)
                if not s or f.name.startswith("pilot"):
                    continue
                res = json.loads(f.read_bytes())
                rows.append(dict(run=d.name, kind=kind, model=m["model"], gpu=m["gpu"], tp=int(m["tp"]),
                                 node=m["node"] or "", shape=s[1], conc=int(s[2]), file=f.name,
                                 requests=res["completed"], failed=res.get("failed", 0),
                                 measured=res["median_tpot_ms"]))
    return pd.DataFrame(rows)


def score(df):
    model, meta = frozen.load()
    fit = meta["roofline"]
    b = next(v for v in cal.VARIANTS if v.name == fit["variant"])
    roofline = cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, frozen.FRAMEWORKS, layout=b.layout,
                           shared_penalty=fit["penalty"], overhead_per=fit["overhead_per"])
    roofline.scale = tuple(np.array(x) for x in fit["scale"])
    theta = np.array(fit["theta"])
    watt = pickle.loads((ROOT / "data/frozen/wattgpu/model.pkl").read_bytes())
    sys.argv = ["eval_wattgpu.py", "-", str(ROOT / "data/results/evaluation/wattgpu_unused")]
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_wattgpu as w
    hyb, roof, lim, batch, wf = [], [], [], [], []
    for x in df.itertuples():
        r, run = runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)
        limit = float(cal.v0_tpot([run])[0])
        feats = frozen.features(MODELS[x.model][0], GPUS[x.gpu], r["precision"], r["isl"], r["osl"], run, limit)
        hyb.append(frozen.corrected(model, feats, limit) * 1e3)
        roof.append(float(roofline.predict(theta, [run])[0]) * 1e3)
        lim.append(limit * 1e3)
        batch.append(run.batch)
        wf.append(w.features(x.conc, r["isl"], r["osl"], x.tp, r["precision"], "vllm", MODELS[x.model][2],
                             MODELS[x.model][1], x.gpu, GPUS[x.gpu], False))
    df = df.assign(hybrid=hyb, roofline=roof, limit=lim, batch=batch)
    return df.assign(wattgpu=watt.predict(pd.DataFrame(wf)) * 1e3)


METHODS = ("hybrid", "roofline", "wattgpu")


def summary(g):
    out = {"runs": len(g)}
    for m in METHODS:
        e = (g[m] / g.measured - 1)
        out[f"{m}_median"] = 100 * e.abs().median()
        out[f"{m}_bias"] = 100 * ((g[m] / g.measured).median() - 1)
        out[f"{m}_too_slow"] = 100 * (g[m] > g.measured).mean()
    out["share"] = (g["limit"] / g.measured).median()
    return pd.Series(out)


def comparisons(df):
    main = df[df.kind == "main"]
    lines = ["Fixed comparisons.", ""]
    lines += ["By model, GPU and shape", main.groupby(["model", "gpu", "shape"]).apply(summary).round(1).to_string(), ""]
    per_gpu = main.groupby("gpu").apply(summary)
    lines += ["Efficiency shift: per GPU, median share of roofline TPOT reached against share estimated too slow",
              per_gpu[["share", "hybrid_too_slow"]].round(2).to_string()]
    if len(per_gpu) > 2:
        rho = spearmanr(per_gpu.share, per_gpu.hybrid_too_slow).statistic
        lines.append(f"  Spearman rho across GPUs: {rho:.2f}")
    lines.append("")
    size = {"qwen3_4b": 4.02, "qwen3_8b": 8.19, "qwen3_14b": 14.77, "qwen3_32b": 32.76}
    lines.append("Size: Spearman rho between Qwen3 size and median signed error of the correction hybrid, per GPU")
    for gpu, g in main[main.model.isin(size)].groupby("gpu"):
        bias = g.groupby("model").apply(lambda h: (h.hybrid / h.measured).median() - 1)
        if len(bias) >= 3:
            rho = spearmanr([size[m] for m in bias.index], bias.values).statistic
            lines.append(f"  {gpu}: rho {rho:.2f} over {len(bias)} models")
    lines.append("")
    lines.append("Workload: median error at 1k/8k against 1k/1k, per model and GPU (hybrid, roofline, WattGPU)")
    for (model, gpu), g in main.groupby(["model", "gpu"]):
        cells = []
        for shape in ("1k1k", "1k8k"):
            h = g[g["shape"] == shape]
            if len(h):
                cells.append(f"{shape} " + " / ".join(f"{100 * (h[m] / h.measured - 1).abs().median():.1f}" for m in METHODS))
        lines.append(f"  {model} {gpu}: " + "; ".join(cells))
    lines.append("")
    lines.append("New GPU against new model: share of runs the correction hybrid estimates too slow")
    for model, g in main.groupby("model"):
        lines.append("  " + model + ": " + ", ".join(
            f"{gpu} {100 * (h.hybrid > h.measured).mean():.0f}%" for gpu, h in g.groupby("gpu")))
    lines.append("")
    lines.append("WattGPU across GPUs: for each setting measured on two or more GPUs, prediction ratio and GPU order")
    ratios, taus = [], []
    for _, g in main.groupby(["model", "tp", "shape", "conc"]):
        if g.gpu.nunique() < 2:
            continue
        ratios.append(g.wattgpu.max() / g.wattgpu.min())
        t = kendalltau(g.measured, g.wattgpu).statistic
        if not np.isnan(t):
            taus.append(t)
    if ratios:
        lines.append(f"  settings {len(ratios)}, median max/min WattGPU prediction across GPUs {np.median(ratios):.2f}, "
                     f"median Kendall tau with measured order {np.median(taus):.2f}")
    for kind in ("repeat", "driver"):
        k = df[df.kind == kind]
        if len(k):
            lines += ["", f"{kind.title()} runs", k.groupby(["run"]).apply(summary).round(1).to_string()]
    return lines


def main():
    df = collect()
    assert len(df), "no runs found"
    assert (df.failed == 0).all(), df[df.failed > 0]
    df = score(df)
    OUT.mkdir(parents=True)
    df.to_csv(OUT / "scores.csv", index=False)
    (OUT / "comparisons.txt").write_text("\n".join(comparisons(df)) + "\n")
    print(f"scored {len(df)} benchmarks from {df.run.nunique()} runs")


if __name__ == "__main__":
    main()
