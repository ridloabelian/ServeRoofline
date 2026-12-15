"""Serving settings of the third round of InferenceX models' test runs, and the Kimi-K2.5 entry.

Each run's settings come from the recipe at its commit (data/audit/2026-10-28_*_test_recipes.txt). Two Qwen3.5 runs
have no recipe at their commit, so their settings come from their server logs (data/raw/server_logs_test). All draw
lengths from 0.8 to 1.0 times nominal.
"""
from . import moe
from .dsr1_recipes import RANGE_RATIO, Settings
from .models import ROUND3_MODELS
from .test_recipes import TEST_MODELS, _log_tokens, _run, kimi as _kimi

SCALE = (1 + RANGE_RATIO) / 2
VLLM_MAX_SEQS = 1024
BF16_RUNS = set()  # no run is currently relabelled


def minimaxm3(row):
    run = _run(row)
    frac, kv = {"27510667862": (0.92, 2.0),  # MI325X, no fraction or cache dtype set
                "27797429264": (0.9, 1.0), "30208026609": (0.9, 1.0),
                "28671299958": (0.95, 1.0), "30841588542": (0.95, 1.0)}[run]
    return Settings(frac, False, kv, False, VLLM_MAX_SEQS, SCALE, None)


# (memory fraction, cache bytes, running cap, state bytes) of each Qwen3.5 run.
QWEN = {
    "22562609881": (0.8, 2.0, None, 4.0), "22569388301": (0.8, 2.0, None, 4.0),
    "25980025185": (0.75, 2.0, None, 4.0), "25984518223": (0.75, 2.0, None, 4.0),
    "39261842343": (0.75, 2.0, None, 4.0), "26015573402": (0.82, 2.0, 128, 4.0),
    "26252167464": (0.8, 1.0, None, 2.0), "38572671250": (0.8, 1.0, None, 2.0),
    "28719981652": (0.8, 1.0, 128, 2.0), "30506346629": (0.8, 1.0, 128, 2.0),
}


def qwen(row):
    frac, kv, cap, state = QWEN[_run(row)]
    return Settings(frac, False, kv, True, cap, SCALE, _log_tokens(row), state)


# SGLang on B300 picks its settings by concurrency (ab0b67243).
V4_SGLANG = {1: (0.9, None), 32: (0.9, None), 512: (0.94, None), 2048: (0.87, 2560),
             4096: (0.835, 4352), 8192: (0.8, 8192)}


def dsv4(row):
    run, dpa = _run(row), bool(row["decode_dp_attention"])
    if run == "27370207913":
        return Settings(0.7 if dpa else 0.9, True, 1.0, True, None, SCALE, None)
    if run == "28078823761":
        frac, cap = V4_SGLANG[row["conc"]]
        return Settings(frac, False, 1.0, True, cap, SCALE, None)
    frac = {"29177379558": 0.92, "29385618855": 0.9}[run]
    return Settings(frac, False, 1.0, False, VLLM_MAX_SEQS, SCALE, None)


def kimi(row):
    """Kimi-K2.5 runs. INT4 recipes set a 0.95 fraction and no cache dtype, so BF16; AMD ones cap at 256."""
    if row["precision"] == "int4":
        cap = 256 if row["hardware"].startswith("mi") else None
        return Settings(0.95, False, 2.0, False, cap, SCALE, _log_tokens(row))
    return _kimi(row)


def relabel(rows):
    """Rows with the mislabelled BF16 runs given their true precision."""
    return [{**r, "precision": "bf16"} if r["run_url"] and _run(r) in BF16_RUNS else r for r in rows]


ROUND3_TEST = {
    **TEST_MODELS,
    "kimik2.5": {**TEST_MODELS["kimik2.5"], "settings": kimi,
                 "fp4": {"nvidia": moe.KIMI_NVFP4, "amd": moe.GQA_MXFP4, "int4": moe.KIMI_INT4}},
    "minimaxm3": {**ROUND3_MODELS["minimaxm3"], "settings": minimaxm3},
    "qwen3.5": {**ROUND3_MODELS["qwen3.5"], "settings": qwen},
    "dsv4": {**ROUND3_MODELS["dsv4"], "settings": dsv4},
}
