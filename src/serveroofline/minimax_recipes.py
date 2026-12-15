"""Serving settings of each MiniMax-M2.5 run, read from its recipe.

Every train and validation run was traced to the commit its GitHub Actions run
used (data/audit/2026-10-28_minimaxm2.5_recipes.txt). The rules below copy the
single-node scripts at those commits, saved in
data/raw/inferencex_recipes/minimaxm2.5, and the engine sources in
data/raw/engine_sources. No server log of these runs survives.
"""
from .dsr1_recipes import RANGE_RATIO, Settings

# Commit of each Actions run, from data/audit/2026-10-28_minimaxm2.5_recipes.txt.
COMMIT = {
    "23675296196": "0f78cf4eb", "25187920100": "eaea1d1d3", "25283387900": "c790ce5ba",
    "25984514925": "ea67f3bf0", "26696233215": "c930e88fa", "26696254552": "e32607b8c",
    "26846427905": "aa6321431", "26980953103": "5fa9848fc", "26986223642": "e5edb8cb9",
    "27455221794": "1bf0693e4",
}
# Every run drew lengths from r L to L
# (data/audit/2026-10-28_minimaxm2.5_length_sampling.txt).
LENGTH_SCALE = (1 + RANGE_RATIO) / 2
# vLLM's default running cap on GPUs with at least 70 GiB (arg_utils.py, v0.18.0).
VLLM_MAX_SEQS = 1024


def settings(row: dict) -> Settings:
    run = row["run_url"].split("/runs/")[1].split("/")[0]
    commit, hw, fw = COMMIT[run], row["hardware"], row["framework"]
    if fw == "trt":
        # free_gpu_memory_fraction 0.9, cache dtype fp8, full-length reservation.
        return Settings(0.9, True, 1.0, True, None, LENGTH_SCALE, None)
    if fw == "atom":
        # gpu-memory-utilization 0.9 (set in c790ce5ba, the ATOM default in
        # eaea1d1d3), cache fp8, at most 512 sequences, allocation as tokens arrive.
        return Settings(0.9, False, 1.0, False, 512, LENGTH_SCALE, None)
    if fw == "vllm":
        # Recipes without --kv-cache-dtype keep vLLM's default, the model's BF16.
        bf16 = commit in ("0f78cf4eb", "ea67f3bf0") or (commit == "5fa9848fc" and hw == "h100")
        frac = 0.9 if (commit, hw) in (("0f78cf4eb", "h100"), ("c930e88fa", "b200"),
                                       ("5fa9848fc", "b200"), ("5fa9848fc", "h100")) else 0.95
        cap = {("0f78cf4eb", "h100"): 256, ("e5edb8cb9", "h200"): 512}.get((commit, hw), VLLM_MAX_SEQS)
        return Settings(frac, False, 2.0 if bf16 else 1.0, False, cap, LENGTH_SCALE, None)
    raise ValueError(f"no recipe rule for {fw}")
