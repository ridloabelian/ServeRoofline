"""How much WattGPU's predictions on batch 1 depend on the GPU.

Refits WattGPU as released on all InferenceX runs, as eval_wattgpu.py does, then predicts every Bench run
with each test GPU swapped in, everything else fixed. Writes swap.csv next to the baseline's results;
an existing file is never overwritten.

Usage: python -I scripts/eval_wattgpu_swap.py <ServeRoofline-Bench folder>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/results/evaluation/wattgpu/swap.csv"
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["eval_wattgpu.py", sys.argv[1], str(ROOT / "data/results/evaluation/wattgpu_unused")]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wattgpu as w  # noqa: E402

fit = w.model().fit(w.frame(False), w.Y)
runs, _ = w.bench(False)
out = runs[["model", "gpu", "gpus", "shape", "concurrency", "median_tpot_ms"]].rename(columns={"median_tpot_ms": "measured"})
for name, (gpu, hw) in w.GPUS.items():
    rows = []
    for _, b in runs.iterrows():
        key, spec = w.SPECS[b.model]
        isl = 1024 if b["shape"] == "1k1k" else 8192
        precision = "fp8" if key == "llama33" else "bf16"
        rows.append(w.features(b.concurrency, isl, 1024, b.gpus, precision, "vllm", w.DESIGN[key], spec, gpu, hw, False))
    out[f"as_{gpu}"] = fit.predict(w.pd.DataFrame(rows)) * 1e3
out.to_csv(OUT, index=False)
print(f"wrote {OUT}")
