"""Serving settings of each DeepSeek-V4-Pro run, read from its recipe.

Runs traced in data/audit/2026-10-28_dsv4_recipes.txt, scripts in
data/raw/inferencex_recipes/dsv4. All draw lengths from 0.8 to 1.0 times nominal
(data/audit/2026-10-28_dsv4_length_sampling.txt). Recipes for SGLang on H200 and
MI355X FP8, and ATOM, set no cache dtype; their cache is assumed to be FP8. The
238dc77d5 recipe sets no memory fraction and takes vLLM's 0.92 default.
"""
from .dsr1_recipes import RANGE_RATIO, Settings

SCALE = (1 + RANGE_RATIO) / 2
COMMIT = {
    "24943464864": "8505ad068", "25037366122": "18f85edb0", "27434759052": "45126b036",
    "28403258484": "9d0586105", "28593351944": "f20db0fdc", "28693549865": "2586d9be7",
    "28838628949": "32feb7d82", "29177379558": "238dc77d5", "29316772188": "1ce6f5be2",
    "29374094226": "2340fd4b1", "30082074886": "b656b7b99", "33554397154": "f31882621",
    "34287188950": "b7967d4ec",
}
# (memory fraction, running cap) of vLLM recipes, by commit.
VLLM = {
    "18f85edb0": (0.9, 32), "f20db0fdc": (0.8, 1024), "238dc77d5": (0.92, 1024),
    "1ce6f5be2": (0.95, 512), "2340fd4b1": (0.9, 1024), "f31882621": (0.95, 1024),
    "b7967d4ec": (0.8, 1024),
}


def settings(row: dict) -> Settings:
    commit = COMMIT[row["run_url"].split("/runs/")[1].split("/")[0]]
    fw, dpa = row["framework"], bool(row["decode_dp_attention"])
    if fw == "trt":
        return Settings(0.7 if dpa else 0.9, True, 1.0, True, None, SCALE, None)
    if fw == "atom":
        return Settings(0.9, False, 1.0, False, 512, SCALE, None)
    if fw == "vllm":
        frac, cap = VLLM[commit]
        return Settings(frac, False, 1.0, False, cap, SCALE, None)
    if commit == "9d0586105":
        frac, cap = (0.835, 4352) if dpa else (0.9, 512)
        return Settings(frac, False, 1.0, True, cap, SCALE, None)
    if commit == "1ce6f5be2":
        return Settings(0.88, False, 1.0, True, None, SCALE, None)
    if commit == "32feb7d82":
        return Settings(0.9, False, 1.0, True, None, SCALE, None)
    # 8505ad068: no fraction set, SGLang's default of 0.8 is assumed.
    return Settings(0.8, False, 1.0, True, 256, SCALE, None)
