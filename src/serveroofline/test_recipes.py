"""Serving settings of the test runs, read from their recipes.

Each run's settings come from the recipe at its commit (data/audit/2026-10-28_*_test_recipes.txt), with the
scripts in data/raw/inferencex_recipes. Where a server log survives, its cache capacity replaces the formula, as for
training runs (data/raw/server_logs_test). All these commits draw lengths from 0.8 to 1.0 times nominal.
"""
import re
import statistics
from pathlib import Path

from . import moe
from .dsr1_recipes import RANGE_RATIO, Settings
from .specs import DEEPSEEK_R1, GLM_5, GPT_OSS_120B, KIMI_K2_5, MINIMAX_M2_5

LOGS = Path(__file__).resolve().parents[2] / "data" / "raw" / "server_logs_test"
SCALE = (1 + RANGE_RATIO) / 2
VLLM_MAX_SEQS = 1024


def _run(row):
    return row["run_url"].split("/runs/")[1].split("/")[0]


def _log_tokens(row):
    """Median cache capacity over a run's excerpts with the same parallel layout."""
    tag = (f"_tp{row['decode_tp']}-", f"-ep{row['decode_ep']}-",
           f"-dpa{str(bool(row['decode_dp_attention'])).lower()}_")
    found = []
    for f in LOGS.glob(f"run{_run(row)}_artifact*.txt"):
        text = f.read_text()
        if not all(t in text.splitlines()[1] for t in tag):
            continue
        hits = re.findall(r"max_total_num_tokens=(\d+)|GPU KV cache size: ([\d,]+) tokens", text)
        found += [float((a or b).replace(",", "")) for a, b in hits]
    return statistics.median(found) if found else None


def _vllm(frac, kv, cap, row):
    return Settings(frac, False, kv, False, cap, SCALE, _log_tokens(row))


def _sglang(frac, kv, cap, row):
    # Reserves the full length, because the client sets ignore_eos.
    return Settings(frac, False, kv, True, cap, SCALE, _log_tokens(row))


def _atom(row):
    return Settings(0.9, False, 1.0, False, 512, SCALE, _log_tokens(row))


def dsr1(row):
    hw, prec, tp = row["hardware"], row["precision"], row["decode_tp"]
    if hw == "mi325x":
        return _sglang(0.8, 1.0, None, row)
    if prec == "fp4":
        return _sglang(0.85, 1.0, 256, row)
    frac, cap = (0.82, 128) if tp == 8 else (0.95, 32)
    return _sglang(frac, 1.0, cap, row)


def minimax(row):
    hw, fw = row["hardware"], row["framework"]
    if fw == "trt":
        return Settings(0.9, True, 1.0, True, None, SCALE, _log_tokens(row))
    if hw == "b300":
        return _vllm(0.9, 1.0, VLLM_MAX_SEQS, row)
    return _vllm(0.95, 2.0, VLLM_MAX_SEQS, row)  # MI325X, no cache dtype, so BF16


def gptoss(row):
    return _vllm(0.95, 2.0, VLLM_MAX_SEQS, row)  # MI325X, no cache dtype, so BF16


def glm5(row):
    hw, fw, prec, run = row["hardware"], row["framework"], row["precision"], _run(row)
    if fw == "atom":
        return _atom(row)
    if hw == "mi325x":
        return _sglang(0.8, 1.0, None, row)
    if prec == "fp4":
        return _sglang(0.9, 1.0, None, row)
    # h200 and the first MI355X recipe set no cache dtype, so BF16.
    bf16 = hw == "h200" or run == "22792161490"
    return _sglang(0.85, 2.0 if bf16 else 1.0, None, row)


def kimi(row):
    hw, fw, run = row["hardware"], row["framework"], _run(row)
    dpa = bool(row["decode_dp_attention"])
    if fw == "atom":
        return _atom(row)
    if hw == "mi355x":
        if run == "29953041481":
            return _vllm(0.85, 1.0, 512, row)
        return _vllm(0.9, 2.0, VLLM_MAX_SEQS, row)  # MXFP4, no cache dtype, so BF16
    # NVFP4: its hf_quant_config sets an FP8 cache, and recipes that name one agree.
    if run == "31147925932" and dpa:
        return _vllm(0.8, 1.0, None, row)
    if run == "31148296509" and dpa:
        return _vllm(0.85, 1.0, None, row)
    return _vllm(0.9, 1.0, None, row)


TEST_MODELS = {
    "dsr1": dict(file="benchmarks_deepseek_r1_0528.json", spec=DEEPSEEK_R1, settings=dsr1,
                 fp4={"nvidia": moe.NVFP4, "amd": moe.MXFP4}),
    "minimaxm2.5": dict(file="benchmarks_minimax_m2_5.json", spec=MINIMAX_M2_5, settings=minimax,
                        fp4={"nvidia": moe.GQA_NVFP4, "amd": moe.GQA_MXFP4}),
    "gptoss": dict(file="benchmarks_gpt_oss_120b.json", spec=GPT_OSS_120B, settings=gptoss,
                   fp4={"nvidia": moe.GPTOSS_MXFP4, "amd": moe.GPTOSS_MXFP4}),
    "glm5": dict(file="benchmarks_glm_5.json", spec=GLM_5, settings=glm5,
                 fp4={"nvidia": moe.GLM_NVFP4, "amd": moe.GLM_MXFP4}),
    "kimik2.5": dict(file="benchmarks_kimi_k2_5.json", spec=KIMI_K2_5, settings=kimi,
                     fp4={"nvidia": moe.GQA_NVFP4, "amd": moe.GQA_MXFP4}),
}
