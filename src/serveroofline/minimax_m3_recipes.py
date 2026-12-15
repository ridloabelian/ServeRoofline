"""Serving settings of each MiniMax-M3 run, read from its recipe.

All runs were traced to their commits (data/audit/2026-10-28_minimaxm3_recipes.txt),
with scripts in data/raw/inferencex_recipes/minimaxm3. All draw lengths from 0.8 to
1.0 times nominal (data/audit/2026-10-28_minimaxm3_length_sampling.txt). No server log
is used. Recipes without a memory fraction take vLLM's default, 0.92 from v0.22.
"""
from .dsr1_recipes import RANGE_RATIO, Settings

COMMIT = {
    "27513434236": "e3e3f0716", "27805371252": "8621edff9", "28604484366": "317de36ba",
    "28646817197": "6506d10f4", "28818573150": "d22dc4746", "28849512251": "61b7b712c",
    "29479669373": "735b3b5fd", "30208026609": "2ded36494", "30841588412": "ab38a78dd",
    "30865586311": "32d8ec23c",
}
SCALE = (1 + RANGE_RATIO) / 2
VLLM_MAX_SEQS = 1024


def settings(row: dict) -> Settings:
    commit = COMMIT[row["run_url"].split("/runs/")[1].split("/")[0]]
    hw, fw = row["hardware"], row["framework"]
    if fw == "atom":
        return Settings(0.8, False, 1.0, False, 256, SCALE, None)
    bf16 = hw in ("h100", "h200", "mi300x")  # recipes set no cache dtype
    if commit == "e3e3f0716":
        frac = 0.94 if hw == "h100" and row["decode_dp_attention"] else 0.9
    elif hw == "b200":
        frac = 0.95 if row["precision"] == "fp4" else 0.9
    else:
        frac = 0.92  # MI300X and MI355X recipes set no fraction
    return Settings(frac, False, 2.0 if bf16 else 1.0, False, VLLM_MAX_SEQS, SCALE, None)
