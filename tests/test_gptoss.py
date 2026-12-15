import pytest

from serveroofline import moe
from serveroofline.specs import GPT_OSS_120B as G, H100


def test_parameter_counts_match_the_model_card():
    # Table 1 of the model card: 116.83B total, 5.13B active. Biases, routers
    # and attention sinks are left out of the count, so it may fall slightly short.
    assert G.total_params == pytest.approx(116.83e9, rel=1e-3)
    assert G.active_params == pytest.approx(5.13e9, rel=1e-2)


def test_sliding_layers_cache_at_most_the_window():
    e = 2 * 8 * 64
    assert G.cached_elems(100) == 36 * 100 * e
    assert G.cached_elems(10_000) == (18 * 10_000 + 18 * 128) * e


def test_decode_attention_counts_the_window():
    a = moe.decode_step(G, H100, moe.GPTOSS_MXFP4, 1, 10_000)
    b = moe.decode_step(G, H100, moe.GPTOSS_MXFP4, 1, 0)
    assert a.flops - b.flops == pytest.approx(4 * (18 * 10_000 + 18 * 128) * 64 * 64)


def test_prefill_sliding_pairs_by_hand():
    # 1,000 tokens, window 128: a sliding layer sees 1000 x 128 - 128^2 / 2 pairs.
    a = moe.prefill(G, H100, moe.GPTOSS_MXFP4, 1000)
    pairs = 18 * 1000 ** 2 / 2 + 18 * (1000 * 128 - 128 ** 2 / 2)
    # The head computes the last position of the prompt only.
    lin = 2 * 1000 * (36 * (G.attn_proj_params + G.o_proj_params) + 36 * 4 * G.expert_params) + 2 * G.vocab * G.d_model
    assert a.flops == pytest.approx(4 * pairs * 64 * 64 + lin)
