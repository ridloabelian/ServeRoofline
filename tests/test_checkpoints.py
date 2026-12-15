"""Weight bytes the tool models for each InferenceX checkpoint, against the checkpoint's safetensors headers.

tests/data/checkpoint_bytes.csv holds, for each checkpoint, the bytes of each group of weights in its safetensors
files, scales included: attention (projections and norms), dense feed-forward layers, shared experts, routed experts,
head and embedding. Multi-token prediction layers, vision weights and routers are not modelled and not listed.
"""
import csv
from collections import defaultdict
from pathlib import Path

import pytest

from serveroofline import calibrate, checkpoints, moe
from serveroofline import specs as S

HEADERS = defaultdict(dict)
with open(Path(__file__).parent / "data/checkpoint_bytes.csv") as f:
    for r in csv.DictReader(f):
        HEADERS[r["checkpoint"]][r["group"]] = float(r["bytes"])

SPEC = {
    "DeepSeek-R1-0528": S.DEEPSEEK_R1, "MiniMax-M2.5": S.MINIMAX_M2_5, "gpt-oss-120b": S.GPT_OSS_120B,
    "GLM-5": S.GLM_5, "GLM-5.1": S.GLM_5, "MiniMax-M3": S.MINIMAX_M3, "Qwen3.5-397B": S.QWEN3_5,
    "DeepSeek-V4-Pro": S.DEEPSEEK_V4_PRO, "Kimi-K2.5": S.KIMI_K2_5,
}
# Groups whose modelled bytes knowingly differ from the files, with the ratio the test expects.
EXPECTED = {
    # The checkpoint stores attention in FP32, and the engines load it in the model's BF16.
    ("nvidia/MiniMax-M2.5-NVFP4", "attention"): 0.5,
    # Its compressor and indexer projections are BF16 in the files and counted as FP8.
    ("deepseek-ai/DeepSeek-V4-Pro", "attention"): 0.965,
}


def spec_of(repo):
    name = repo.split("/")[1]
    return next(s for k, s in sorted(SPEC.items(), key=lambda kv: -len(kv[0])) if k in name)


def modelled(spec, p):
    table = spec.vocab * spec.d_model
    return {"attention": spec.layers * (spec.attn_proj_params * p.attn_proj + spec.o_proj_params * p.o_proj),
            "dense_mlp": spec.dense_layers * spec.dense_ffn_params * (p.dense_ffn or p.ffn),
            "routed_experts": spec.moe_layers * spec.n_routed * spec.expert_params * p.ffn,
            "shared_experts": spec.moe_layers * spec.n_shared * spec.expert_params * (p.shared or p.ffn),
            "head": table * p.lm_head, "embed": table * 2.0}


def test_every_run_maps_to_a_listed_checkpoint():
    used = set(checkpoints.run_checkpoints().values())
    llama = {r for r in used if "Llama-3.3-70B" in r}
    assert used - llama == set(checkpoints.PRECISION)
    assert set(HEADERS) == used


@pytest.mark.parametrize("repo", sorted(checkpoints.PRECISION))
def test_moe_bytes_match_the_headers(repo):
    got, want = modelled(spec_of(repo), checkpoints.PRECISION[repo]), HEADERS[repo]
    for group in got:
        h = want.get(group, 0.0)
        if h == 0.0:
            assert got[group] == 0.0, group
            continue
        assert got[group] / h == pytest.approx(EXPECTED.get((repo, group), 1.0), abs=0.01), group


@pytest.mark.parametrize("repo,block", [
    ("nvidia/Llama-3.3-70B-Instruct-FP8", 1.0), ("amd/Llama-3.3-70B-Instruct-FP8-KV", 1.0),
    ("nvidia/Llama-3.3-70B-Instruct-FP4", calibrate.LLAMA_FP4_BYTES["nvidia"]),
    ("amd/Llama-3.3-70B-Instruct-MXFP4-Preview", calibrate.LLAMA_FP4_BYTES["amd"])])
def test_llama_block_bytes_match_the_headers(repo, block):
    m, h = S.LLAMA_3_3_70B, HEADERS[repo]
    assert m.layers * m.block_matmul_params * block / (h["attention"] + h["dense_mlp"]) == pytest.approx(1, abs=0.01)
    assert m.lm_head_params * 2 == pytest.approx(h["head"], rel=0.01)


def test_variants_of_one_model_take_their_own_checkpoint():
    runs = checkpoints.run_checkpoints()
    by_checkpoint = defaultdict(int)
    for repo in runs.values():
        by_checkpoint[repo] += 1
    # Two releases of the Qwen3.5 FP4 checkpoints, with different attention and shared-expert precisions.
    assert by_checkpoint["nvidia/Qwen3.5-397B-A17B-NVFP4-V2"] > 0 and by_checkpoint["nvidia/Qwen3.5-397B-A17B-NVFP4"] > 0
    assert checkpoints.PRECISION["nvidia/Qwen3.5-397B-A17B-NVFP4-V2"].attn_dtype == "fp8"
    assert checkpoints.PRECISION["nvidia/Qwen3.5-397B-A17B-NVFP4"].shared_dtype == "bf16"
    row = {"id": next(i for i, r in runs.items() if r == "amd/Qwen3.5-397B-A17B-MXFP4-AttnFP8-V2")}
    assert checkpoints.precision(row) is moe.QWEN_MXFP4_ATTN_FP8
    assert checkpoints.precision({"id": "not a run"}) is None


def test_vision_weights_follow_each_runs_engine():
    table = checkpoints._table()
    layouts = {(r["model"], r["framework"], r["vision"]) for r in table.values()}
    # MiniMax-M3's vLLM recipes all set --language-model-only; TensorRT-LLM never loads Qwen3.5's tower.
    assert ("minimaxm3", "vllm", "none") in layouts and ("minimaxm3", "vllm", "split") not in layouts
    assert ("qwen3.5", "trt", "split") not in layouts and ("qwen3.5", "sglang", "split") in layouts
    assert {r["vision"] for r in table.values() if r["model"] not in checkpoints.VISION_PARAMS} == {"none"}
    spec, p = S.KIMI_K2_5, moe.KIMI_INT4
    base = moe.weight_bytes_per_gpu(spec, p, 8, vision=(471_143_920, "none"))
    assert moe.weight_bytes_per_gpu(spec, p, 8, vision=(471_143_920, "split")) - base == pytest.approx(471_143_920 * 2 / 8)
    assert moe.weight_bytes_per_gpu(spec, p, 8, vision=(471_143_920, "whole")) - base == pytest.approx(471_143_920 * 2)
    # With data-parallel attention, the attention group is one GPU, so a split tower is whole.
    dpa = moe.weight_bytes_per_gpu(spec, p, 8, dp_attention=True, vision=(471_143_920, "none"))
    assert (moe.weight_bytes_per_gpu(spec, p, 8, dp_attention=True, vision=(471_143_920, "split")) - dpa
            == pytest.approx(471_143_920 * 2))


def test_vision_parameters_match_the_headers():
    # The vision group of each checkpoint's headers, in BF16 elements.
    want = {"kimik2.5": 942_287_840 / 2, "qwen3.5": 912_020_960 / 2}
    for model, params in want.items():
        assert checkpoints.VISION_PARAMS[model] == params
