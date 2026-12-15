"""Serving settings of each Qwen3.5 run, read from its recipe or surviving log.

Runs traced in data/audit/2026-10-28_qwen3.5_recipes.txt, scripts in
data/raw/inferencex_recipes/qwen3.5. Five runs have no single-node script at their
commit, so their settings come from server logs. All draw lengths from 0.8 to 1.0
times nominal (data/audit/2026-10-28_qwen3.5_length_sampling.txt). The state dtype of
ATOM and TensorRT-LLM is assumed to be float32, not checked. Log settings of those five runs are
saved in data/raw/server_logs_qwen.
"""
from .dsr1_recipes import RANGE_RATIO, Settings

SCALE = (1 + RANGE_RATIO) / 2
# (memory fraction, cache bytes, running cap) for SGLang, by commit.
SGLANG = {
    "8559d7847": (0.8, 2.0, None), "bc3e73fd0": (0.8, 2.0, None), "9dc87a68c": (0.82, 2.0, 128),
    "a61ee1d87": (0.8, 2.0, None), "243c8da23": (0.8, 2.0, None), "f65d6b4b1": (0.8, 1.0, 128),
    "6a5dad463": (0.82, 1.0, 128), "020e70d34": (0.75, 2.0, None), "2f60886ee": (0.75, 2.0, None),
    "d432bc560": (0.8, 2.0, None), "9c857ae69": (0.82, 2.0, 128), "3b00bcd0f": (0.8, 1.0, None),
    "e13168e51": (0.8, 1.0, None), "2eaf828b8": (0.8, 1.0, 256), "e016f0c14": (0.8, 1.0, 128),
    "8616af618": (0.8, 2.0, None), "87a228c08": (0.8, 2.0, None), "4594ba595": (0.8, 1.0, 256),
    "4db9e4a2b": (0.86, 1.0, None), "5b52e4a44": (0.8, 2.0, None), "b9489aead": (0.8, 1.0, 256),
    "be27f890a": (0.8, 1.0, None),
}
COMMIT = {
    "22086577882": "8559d7847", "22208540106": "bc3e73fd0", "22212686855": "9dc87a68c",
    "22563547257": "a61ee1d87", "22589203044": "243c8da23", "22684285627": "f65d6b4b1",
    "23467712427": "6a5dad463", "25984517560": "020e70d34", "26008642156": "2f60886ee",
    "26046398694": "d432bc560", "28719974515": "9c857ae69", "28719979274": "3b00bcd0f",
    "28719983892": "e13168e51", "28719988201": "2eaf828b8", "28719990565": "e016f0c14",
    "28720003759": "8616af618", "29333759620": "87a228c08", "34776525730": "4594ba595",
    "35317697106": "4db9e4a2b", "36086631310": "5b52e4a44", "36507377618": "b9489aead",
    "37713284788": "be27f890a", "25196213717": "4545028f5", "26140465966": "baf88f5d0",
    "38143456084": "ac737411f", "39448470381": "b2be379a6", "27582708402": "f9426a550",
}
# Commits whose recipe passes --mamba-ssm-dtype bfloat16; the rest keep float32.
STATE_BF16 = {"2eaf828b8", "3b00bcd0f", "4594ba595", "4db9e4a2b", "6a5dad463", "e016f0c14",
              "e13168e51", "f65d6b4b1", "be27f890a"}


def settings(row: dict) -> Settings:
    commit = COMMIT[row["run_url"].split("/runs/")[1].split("/")[0]]
    fw = row["framework"]
    if fw == "atom":
        return Settings(0.9, False, 1.0, False, 512, SCALE, None)
    if fw == "trt":
        return Settings(0.9, True, 1.0, True, None, SCALE, None)
    frac, kv, cap = SGLANG[commit]
    return Settings(frac, False, kv, True, cap, SCALE, None, 2.0 if commit in STATE_BF16 else 4.0)
