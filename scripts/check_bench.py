"""Stall and capacity checks on ServeRoofline-Bench.

Stalls compare first-token time after each run's first wave, since the first wave queues together. Capacity
compares the physics with the KV cache size vLLM reported at start-up. An existing output is never overwritten.

Usage: python scripts/check_bench.py <ServeRoofline-Bench folder> <output file>
"""
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, batch1_specs as cs, moe, roofline as rf  # noqa: E402
from serveroofline.specs import LLAMA_3_3_70B  # noqa: E402

BENCH, OUT = Path(sys.argv[1]), Path(sys.argv[2])
if OUT.exists():
    sys.exit(f"{OUT} exists")
KEYS = {"Qwen3.5-9B": "qwen35_9b", "Gemma 4 26B": "gemma4_26b", "Llama 3.3 70B": "llama33"}
GPU_KEYS = {"A100 80GB": "a100", "RTX A6000": "rtxa6000", "RTX PRO 6000": "rtx6000pro"}
GPUS = {"a100": cs.A100, "rtxa6000": cs.RTX_A6000, "rtx6000pro": cs.RTX_PRO_6000}
lines, flagged, count = ["Stalls: first-token p90 / median after the first wave, runs at 3 or above", ""], 0, 0
caps = ["", "Capacity at 8k/1k: requests the model fits in memory (physics); the KV cache tokens vLLM printed at start-up",
        "over the mean context (log), which for a model with sliding-window layers counts one pool only and so is not its",
        "request capacity; and the median requests decoding at once in the run at concurrency 64 (measured)", ""]
runs = pd.read_parquet(BENCH / "runs.parquet")
runs = runs[runs.run_type == "measured"].copy()
runs["key"], runs["gpu_key"] = runs.model.map(KEYS), runs.gpu.map(GPU_KEYS)
runs["setup"] = runs.key + "_" + runs.gpu_key + "_tp" + runs.gpus.astype(str)
requests = pd.read_parquet(BENCH / "requests.parquet", columns=["server_id", "run", "request", "ttft_s", "start_time_s", "e2el_s"])
for setup, group in runs.groupby("setup"):
    first = group.iloc[0]
    for r in group.sort_values("run").itertuples():
        mine = requests[(requests.server_id == r.server_id) & (requests.run == r.run)]
        rest = mine.sort_values("request").ttft_s.tolist()[r.concurrency:]
        if len(rest) < 2:
            sys.exit(f"{setup} {r.run}: too few requests after the first wave")
        ratio = sorted(rest)[int(0.9 * len(rest))] / st.median(rest)
        count += 1
        if ratio >= 3:
            flagged += 1
            lines.append(f"  {setup:32} {r.run:14} {ratio:.1f}")
    ctx = rf.mean_decode_context(7373, 922)
    hw = cs.with_link(GPUS[first.gpu_key], 600e9)
    if first.key == "llama33":
        physics = rf.max_batch_by_kv(LLAMA_3_3_70B, hw, rf.Precision(), ctx, mem_fraction=0.9, tp=first.gpus,
                                     reserve=cal.VLLM_RESERVE, embedding=True)
    else:
        spec = cs.QWEN3_5_9B if first.key == "qwen35_9b" else cs.GEMMA4_26B
        physics = moe.max_batch_by_kv(spec, hw, moe.BF16, ctx, gpus=first.gpus, mem_fraction=0.9,
                                      reserve=cal.VLLM_RESERVE)
    top = group[(group["shape"] == "8k1k") & (group.concurrency == 64)]
    decoding = float("nan")
    if len(top):
        r = top.iloc[0]
        mine = requests[(requests.server_id == r.server_id) & (requests.run == r.run)]
        s, e = (mine.start_time_s + mine.ttft_s).to_numpy(), (mine.start_time_s + mine.e2el_s).to_numpy()
        times = np.linspace(np.percentile(s, 20), np.percentile(e, 80), 200)
        decoding = float(np.median([((s <= x) & (e > x)).sum() for x in times]))
    caps.append(f"  {setup:32} physics {physics:8.0f}  log {first.kv_cache_tokens / ctx:8.0f}  measured {decoding:5.0f}")
lines.insert(1, f"{flagged} of {count} runs flagged")
OUT.write_text("\n".join(lines + caps) + "\n")
print(OUT.read_text())
