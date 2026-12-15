"""Serving settings of each DeepSeek-R1 run, read from its recipe and logs.

Every train and validation run of DeepSeek-R1 was traced to the commit its
GitHub Actions run used (data/audit/2026-10-28_dsr1_recipes.txt). The rules
below copy the single-node scripts at those commits, saved in
data/raw/inferencex_recipes/dsr1, and the engine sources in
data/raw/engine_sources. For the six runs whose server logs survive, the
cache capacity the engine itself reported (data/raw/server_logs_dsr1)
replaces the formula.
"""
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "data" / "raw" / "server_logs_dsr1"

# Commit of each Actions run, from data/audit/2026-10-28_dsr1_recipes.txt.
COMMIT = {
    "20216754736": "029199755", "21012127808": "2be3de60f", "21484110885": "ec7bafaae",
    "21640806486": "6eecc0e66", "22411648488": "8944a358c", "22469096331": "f267602ff",
    "22725876766": "9d39c92ee", "23552373331": "12ba0ae07", "25980019087": "2caa27420",
    "26008678094": "c5edd53d6", "26016868638": "1551f9941", "26016874169": "fff537389",
    "26016880548": "8339f64dd", "26130617239": "fa3adc6b0", "26130617530": "e7003ff85",
    "26306422380": "6a4fe2a12", "26486957776": "7a8a5ab13", "27213443242": "02e3ef8c7",
    "28554749907": "bcc72e9bc", "34557177019": "25f8f98fa", "38928303374": "4c080ec17",
    "39166423424": "b27ceca91", "39260981870": "d17e64670", "39527054825": "44aaab1d0",
    "39530755141": "36e0cebb2", "39562635990": "c8fa96f46",
}
# Runs whose benchmark client drew lengths from (1 - r) L to (1 + r) L, the
# kimbochen/bench_serving rule before January 2026; all others drew from r L
# to L (data/audit/2026-10-28_dsr1_length_sampling.txt). r = 0.8 throughout.
SYMMETRIC_LENGTHS = {"20216754736"}
RANGE_RATIO = 0.8


@dataclass(frozen=True)
class Settings:
    mem_fraction: float
    of_free: bool          # TensorRT-LLM: fraction of memory left after the weights
    kv_bytes: float        # bytes per cached element
    full_length: bool      # admission reserves the request's whole length
    max_running: int | None
    length_scale: float    # mean drawn length / nominal length
    log_tokens: float | None  # cache capacity in tokens reported by the engine
    state_bytes: float = 4.0  # linear-attention state, SGLang's float32 default
    reserve: float | None = None  # memory per GPU kept beside weights and cache; None takes the engine's default


def _log_tokens(run: str, tp: int) -> float | None:
    """Median cache capacity, in tokens per GPU group, over a run's log excerpts at this TP."""
    found = []
    for f in LOGS.glob(f"run{run}_artifact*.txt"):
        text = f.read_text()
        if f"_tp{tp}-" not in text.splitlines()[1]:
            continue
        sg = re.findall(r"max_total_num_tokens=(\d+)", text)
        at = re.findall(r"num_kvcache_blocks=(\d+)", text)
        bs = re.findall(r"block_size'?:? ?=?(\d+)", text)
        if sg:
            found.append(float(sg[0]))
        elif at and bs:
            found.append(min(float(x) for x in at) * float(bs[0]))
    return statistics.median(found) if found else None


def settings(row: dict) -> Settings:
    run = row["run_url"].split("/runs/")[1].split("/")[0]
    commit, hw, fw, prec = COMMIT[run], row["hardware"], row["framework"], row["precision"]
    tp, isl, osl, conc = row["decode_tp"], int(row["isl"]), int(row["osl"]), row["conc"]
    scale = 1.0 if run in SYMMETRIC_LENGTHS else (1 + RANGE_RATIO) / 2
    if fw == "trt":
        # kv_cache_config: dtype fp8 and free_gpu_memory_fraction in every TRT recipe.
        frac = 0.75 if hw == "h200" else 0.8
        if commit == "ec7bafaae" and (isl, osl) == (1024, 8192) and conc >= 256:
            frac = 0.7
        if hw == "b200" and prec == "fp8" and (isl, osl) == (8192, 1024) and tp == 4:
            frac = 0.75
        return Settings(frac, True, 1.0, True, None, scale, _log_tokens(run, tp))
    if fw == "sglang":
        # SGLang reserves the full output length when the client sets
        # ignore_eos, which the benchmark always does (schedule_policy.py).
        if hw == "h200":
            # No --kv-cache-dtype, so the cache is BF16, as the run 39260981870 log shows.
            cap = 512 if (isl, osl) == (1024, 1024) else 256
            return Settings(0.82, False, 2.0, True, cap, scale, _log_tokens(run, tp))
        if hw == "b200" and prec == "fp8":
            frac, cap = (0.82, 128) if tp == 8 else (0.95, 32)
            return Settings(frac, False, 1.0, True, cap, scale, _log_tokens(run, tp))
        if hw == "b200":
            return Settings(0.85, False, 1.0, True, 256, scale, _log_tokens(run, tp))
        # MI300X and MI355X: --mem-fraction-static 0.8 and --kv-cache-dtype fp8_e4m3.
        return Settings(0.8, False, 1.0, True, None, scale, _log_tokens(run, tp))
    if fw == "atom":
        # ATOM defaults (gpu_memory_utilization 0.9, max_num_seqs 512), as its
        # logs show; it allocates cache blocks as tokens arrive and preempts.
        return Settings(0.9, False, 1.0, False, 512, scale, _log_tokens(run, tp))
    raise ValueError(f"no recipe rule for {fw}")
