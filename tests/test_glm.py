import pytest

from serveroofline import moe
from serveroofline.specs import DEEPSEEK_R1, GLM_5 as G, MI355X


def test_parameter_counts_match_the_report_and_checkpoint():
    # GLM-5 report (arXiv 2602.15763, Section 2.1): 744B total, 40B active.
    assert G.total_params == pytest.approx(744e9, rel=1e-3)
    assert G.active_params == pytest.approx(40e9, rel=0.03)
    # Checkpoint: 753,864,139,008 values = the model, its routers, and one
    # multi-token-prediction layer that shares the embedding and head.
    routers = G.moe_layers * G.n_routed * G.d_model + G.n_routed * G.d_model
    mtp = (G.attn_proj_params + G.o_proj_params + (G.n_routed + G.n_shared) * G.expert_params
           + 2 * G.d_model * G.d_model)
    assert G.total_params + routers + mtp == pytest.approx(753_864_139_008, rel=1e-5)


def test_indexer_cache_is_132_bytes_per_token_and_layer():
    assert G.index_bytes_per_token == 78 * 132


def test_sparse_attention_reads_top_2048_latents_and_every_indexer_key():
    ctx = 10_000
    assert G.read_bytes(ctx, 1.0) == 78 * 2048 * 576 + ctx * 78 * 132
    # Dense MLA reads every latent.
    assert DEEPSEEK_R1.read_bytes(ctx, 1.0) == 61 * ctx * 576


def test_decode_core_flops_by_hand():
    a = moe.decode_step(G, MI355X, moe.GLM_MXFP4, 1, 10_000)
    b = moe.decode_step(G, MI355X, moe.GLM_MXFP4, 1, 0)
    core = 2 * 78 * 64 * 2048 * (2 * 512 + 64) + 2 * 78 * 32 * 128 * 10_000
    assert a.flops - b.flops == pytest.approx(core)


def test_short_prompts_attend_densely():
    # Below 2,048 tokens DSA keeps every pair.
    s = 1000
    a = moe.prefill(G, MI355X, moe.GLM_MXFP4, s).flops
    dense = 78 * 64 * s ** 2 * (192 + 64 + 256) + 78 * 32 * 128 * s ** 2
    # The head computes the last position of the prompt only.
    lin = 2 * s * (78 * (G.attn_proj_params + G.o_proj_params) + 3 * G.dense_ffn_params
                   + 75 * (8 + 1) * G.expert_params) + 2 * G.vocab * G.d_model
    assert a == pytest.approx(dense + lin)
