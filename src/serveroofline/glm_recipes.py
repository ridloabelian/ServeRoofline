"""Serving settings of each GLM-5.1 run, read from its recipe.

Both train and validation runs were traced to their commits
(data/audit/2026-10-28_glm5.1_recipes.txt), with the scripts saved in
data/raw/inferencex_recipes/glm5.1. No server log of these runs survives.
Both drew lengths from 0.8 to 1.0 times nominal
(data/audit/2026-10-28_glm5_length_sampling.txt).
"""
from .dsr1_recipes import RANGE_RATIO, Settings

COMMIT = {"24868421037": "69b420124", "28571158239": "fbe72caba"}
LENGTH_SCALE = (1 + RANGE_RATIO) / 2


def settings(row: dict) -> Settings:
    run = row["run_url"].split("/runs/")[1].split("/")[0]
    COMMIT[run]  # every run must be traced
    fw = row["framework"]
    if fw == "atom":
        # MEM_FRAC_STATIC=0.9 passed as gpu-memory-utilization, cache fp8,
        # ATOM's 512 sequences, allocation as tokens arrive.
        return Settings(0.9, False, 1.0, False, 512, LENGTH_SCALE, None)
    if fw == "sglang":
        # --mem-fraction-static 0.85, --kv-cache-dtype fp8_e4m3, no running
        # cap; full-length reservation because the client sets ignore_eos.
        return Settings(0.85, False, 1.0, True, None, LENGTH_SCALE, None)
    raise ValueError(f"no recipe rule for {fw}")
