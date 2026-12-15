"""The checkpoint each InferenceX run loaded, and the precision of each group of weights in it.

Each run's checkpoint is the model named for its configuration in InferenceX's nvidia-master.yaml or amd-master.yaml
at the run's date (data/run_checkpoints.csv). Precisions are read from each checkpoint's safetensors headers.

The table also gives how the run's engine held the checkpoint's vision weights: not loaded, split across the GPUs that
share attention, or whole on each GPU. vLLM loads them unless the recipe sets --language-model-only, and holds them
whole with --mm-encoder-tp-mode data; SGLang loads and splits them; TensorRT-LLM does not load them; ATOM loads
Qwen3.5's whole from its multimodal support of 2026-05-27 and does not load Kimi-K2.5's or MiniMax-M3's.
"""
import csv
from functools import cache
from importlib.resources import files

from . import moe

PRECISION = {
    "deepseek-ai/DeepSeek-R1-0528": moe.FP8,
    "nvidia/DeepSeek-R1-0528-FP4-V2": moe.NVFP4,
    "amd/DeepSeek-R1-0528-MXFP4-Preview": moe.MXFP4,
    "MiniMaxAI/MiniMax-M2.5": moe.FP8,
    "nvidia/MiniMax-M2.5-NVFP4": moe.GQA_NVFP4,
    "amd/MiniMax-M2.5-MXFP4": moe.GQA_MXFP4,
    "openai/gpt-oss-120b": moe.GPTOSS_MXFP4,
    "amd/gpt-oss-120b-w-mxfp4-a-fp8": moe.GPTOSS_MXFP4,
    "zai-org/GLM-5-FP8": moe.FP8,
    "nvidia/GLM-5-NVFP4": moe.GLM_NVFP4,
    "amd/GLM-5.1-MXFP4": moe.GLM_MXFP4,
    "MiniMaxAI/MiniMax-M3-MXFP8": moe.M3_MXFP8,
    "nvidia/MiniMax-M3-NVFP4": moe.M3_NVFP4,
    "amd/MiniMax-M3-MXFP4": moe.M3_MXFP4,
    "Qwen/Qwen3.5-397B-A17B": moe.BF16,
    "Qwen/Qwen3.5-397B-A17B-FP8": moe.FP8,
    "nvidia/Qwen3.5-397B-A17B-NVFP4": moe.QWEN_NVFP4,
    "nvidia/Qwen3.5-397B-A17B-NVFP4-V2": moe.QWEN_NVFP4_V2,
    "amd/Qwen3.5-397B-A17B-MXFP4": moe.QWEN_MXFP4,
    "amd/Qwen3.5-397B-A17B-MXFP4-AttnFP8-V2": moe.QWEN_MXFP4_ATTN_FP8,
    "deepseek-ai/DeepSeek-V4-Pro": moe.V4_MXFP4,
    "moonshotai/Kimi-K2.5": moe.KIMI_INT4,
    "nvidia/Kimi-K2.5-NVFP4": moe.KIMI_NVFP4,
    "amd/Kimi-K2.5-MXFP4": moe.GQA_MXFP4,
}


# Parameters of the BF16 vision weights in each model's checkpoints (safetensors headers).
VISION_PARAMS = {"kimik2.5": 471_143_920, "qwen3.5": 456_010_480, "minimaxm3": 865_567_232}


@cache
def _table() -> dict[str, dict]:
    with (files(__package__) / "data/run_checkpoints.csv").open() as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def run_checkpoints() -> dict[str, str]:
    """Checkpoint of each InferenceX run, by run id."""
    return {i: r["checkpoint"] for i, r in _table().items()}


def vision(row: dict) -> tuple[int, str] | None:
    """(parameters, layout) of the vision weights the run in `row` held, or None for a run not in the table."""
    r = _table().get(str(row.get("id")))
    if r is None:
        return None
    return (VISION_PARAMS.get(r["model"], 0), r["vision"])


def precision(row: dict) -> "moe.MoEPrecision | None":
    """Precision of the checkpoint the run in `row` loaded, or None for a run not in the table."""
    r = _table().get(str(row.get("id")))
    return PRECISION[r["checkpoint"]] if r and r["checkpoint"] in PRECISION else None
