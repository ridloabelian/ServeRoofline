"""Mixture-of-experts models in the study: benchmark file, spec, recipe settings, FP4 formats."""
from . import dsr1_recipes, dsv4_recipes, glm_recipes, gptoss_recipes, minimax_m3_recipes, minimax_recipes, moe, qwen_recipes
from .specs import DEEPSEEK_R1, DEEPSEEK_V4_PRO, GLM_5, GPT_OSS_120B, MINIMAX_M2_5, MINIMAX_M3, QWEN3_5

MOE_MODELS = {
    "dsr1": dict(file="benchmarks_deepseek_r1_0528.json", spec=DEEPSEEK_R1,
                 settings=dsr1_recipes.settings, fp4={"nvidia": moe.NVFP4, "amd": moe.MXFP4}),
    "minimaxm2.5": dict(file="benchmarks_minimax_m2_5.json", spec=MINIMAX_M2_5,
                        settings=minimax_recipes.settings,
                        fp4={"nvidia": moe.GQA_NVFP4, "amd": moe.GQA_MXFP4}),
    "gptoss": dict(file="benchmarks_gpt_oss_120b.json", spec=GPT_OSS_120B,
                   settings=gptoss_recipes.settings,
                   fp4={"nvidia": moe.GPTOSS_MXFP4, "amd": moe.GPTOSS_MXFP4}),
    "glm5.1": dict(file="benchmarks_glm_5.json", spec=GLM_5, settings=glm_recipes.settings,
                   fp4={"amd": moe.GLM_MXFP4}),
}

# Models of the third round of InferenceX runs.
ROUND3_MODELS = {
    "minimaxm3": dict(file="benchmarks_minimax_m3.json", spec=MINIMAX_M3,
                      settings=minimax_m3_recipes.settings,
                      fp4={"nvidia": moe.M3_NVFP4, "amd": moe.M3_MXFP4, "fp8": moe.M3_MXFP8}),
    "qwen3.5": dict(file="benchmarks_qwen_3_5_397b_a17b.json", spec=QWEN3_5,
                    settings=qwen_recipes.settings,
                    fp4={"nvidia": moe.QWEN_NVFP4, "amd": moe.QWEN_MXFP4}),
    "dsv4": dict(file="benchmarks_deepseek_v4_pro.json", spec=DEEPSEEK_V4_PRO,
                 settings=dsv4_recipes.settings,
                 fp4={"nvidia": moe.V4_NVFP4, "amd": moe.V4_MXFP4, "fp8": moe.V4_FP8}),
}
