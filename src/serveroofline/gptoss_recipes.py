"""Serving settings of each gpt-oss-120b run, read from its recipe.

Every train and validation run was traced to the commit its GitHub Actions run
used (data/audit/2026-10-28_gptoss_recipes.txt), with the scripts saved in
data/raw/inferencex_recipes/gptoss. No server log of these runs survives.

Sliding-window layers attend to the last 128 tokens only, which is the
model's definition. That they also keep only those tokens in memory is
verified for vLLM, which frees the blocks that fall out of the window
(single_type_kv_cache_manager.py, v0.18.0, in data/raw/engine_sources), and
assumed for TensorRT-LLM and ATOM. The assumption affects only how many
requests fit, and no run's batch changes with or without it
(data/audit/2026-10-28_gptoss_window_sensitivity.txt).
"""
from .dsr1_recipes import RANGE_RATIO, Settings

# Commit of each Actions run, from data/audit/2026-10-28_gptoss_recipes.txt.
COMMIT = {
    "20216754736": "029199755", "21012127808": "2be3de60f", "21732268348": "d7dbd045b",
    "22411520603": "d2c2acb19", "22865945355": "87250a0e2", "23636886937": "cec542a9a",
    "24699285782": "5261b0a2d", "25956497716": "be81eacf4", "26016885799": "2baba8e27",
    "26016892349": "9ed26889a", "26696226421": "1786ed468", "26696231118": "f6de379ef",
    "26998598877": "770268c51",
}
# The oldest run drew lengths from (1 - r) L to (1 + r) L, the others from r L
# to L (data/audit/2026-10-28_gptoss_length_sampling.txt).
SYMMETRIC_LENGTHS = {"20216754736"}
VLLM_MAX_SEQS = 1024  # vLLM default on GPUs with at least 70 GiB (arg_utils.py, v0.18.0)


def settings(row: dict) -> Settings:
    run = row["run_url"].split("/runs/")[1].split("/")[0]
    hw, fw, conc = row["hardware"], row["framework"], row["conc"]
    scale = 1.0 if run in SYMMETRIC_LENGTHS else (1 + RANGE_RATIO) / 2
    if fw == "trt":
        # free_gpu_memory_fraction 0.85; the H200 recipes leave the cache dtype
        # at auto, the model's BF16, the B200 recipes set fp8.
        return Settings(0.85, True, 2.0 if hw == "h200" else 1.0, True, None, scale, None)
    if fw == "atom":
        # ATOM defaults: gpu_memory_utilization 0.9, 512 sequences; cache fp8.
        return Settings(0.9, False, 1.0, False, 512, scale, None)
    if fw == "vllm":
        if hw == "b200":
            return Settings(0.9, False, 1.0, False, 512, scale, None)
        if hw in ("h100", "h200"):
            # --max-num-seqs set to the concurrency, no cache dtype, so BF16.
            return Settings(0.9, False, 2.0, False, conc, scale, None)
        # MI300X and MI355X: 0.95, no cache dtype, vLLM's default running cap.
        return Settings(0.95, False, 2.0, False, VLLM_MAX_SEQS, scale, None)
    raise ValueError(f"no recipe rule for {fw}")
