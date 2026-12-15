import pytest

from serveroofline import moe
from serveroofline.specs import B200, DEEPSEEK_R1 as D, H200, MoESpec


def test_parameter_counts_match_the_deepseek_v3_report():
    # "671B total parameters, of which 37B are activated for each token"
    assert D.total_params == pytest.approx(671e9, rel=0.005)
    assert D.active_params == pytest.approx(37e9, rel=0.03)


def test_latent_cache_is_576_numbers_per_token_and_layer():
    assert D.kv_elems_per_token == D.layers * (512 + 64)


def test_experts_touched_limits():
    assert moe.experts_touched(D, 1) == pytest.approx(D.k_active + D.n_shared)
    assert moe.experts_touched(D, 10_000) == pytest.approx(D.n_routed + D.n_shared)
    assert moe.experts_touched(D, 16) < moe.experts_touched(D, 64)


def test_toy_expert_bytes_by_hand():
    toy = MoESpec("toy", layers=2, d_model=4, n_heads=1, vocab=10, dense_layers=1,
                  d_ff_dense=8, d_ff_expert=2, n_routed=4, n_shared=0, k_active=2,
                  q_lora=2, kv_lora=2, qk_nope=1, qk_rope=1, v_head=1)
    # Two tokens, each picks 2 of 4 experts: expected distinct = 4 (1 - (1/2)^2) = 3
    assert moe.experts_touched(toy, 2) == pytest.approx(3.0)


def test_tensor_parallel_attention_duplicates_the_latent_cache():
    tp = moe.decode_step(D, H200, moe.FP8, 64, 2048, gpus=8, dp_attention=False)
    dp = moe.decode_step(D, H200, moe.FP8, 64, 2048, gpus=8, dp_attention=True)
    kv_total = 64 * 2048 * D.kv_elems_per_token * moe.FP8.kv
    # The latent cache counts in full on each GPU with tensor parallelism and in
    # one eighth with data-parallel attention, so the bytes differ by 7/8 of it,
    # less the attention weights that data-parallel attention replicates.
    attn_w = D.layers * (D.attn_proj_params + D.o_proj_params) * moe.FP8.attn_proj
    assert tp.bytes - dp.bytes == pytest.approx(kv_total * 7 / 8 - attn_w * 7 / 8)


def test_decode_is_memory_bound_and_fp4_reads_fewer_bytes():
    e8 = moe.decode_step(D, B200, moe.FP8, 64, 2048, gpus=8)
    e4 = moe.decode_step(D, B200, moe.NVFP4, 64, 2048, gpus=8)
    assert e8.bound == "memory" and e4.bytes < e8.bytes


def test_weights_must_fit_before_any_cache():
    assert moe.max_batch_by_kv(D, H200, moe.FP8, 2048, gpus=1) == 0
    assert moe.max_batch_by_kv(D, H200, moe.FP8, 2048, gpus=8) > 0
