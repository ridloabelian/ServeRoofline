import pytest

from serveroofline import batch1_specs as cs, moe


@pytest.mark.parametrize("spec", [cs.QWEN3_5_9B, cs.GEMMA4_26B])
def test_parameter_count_matches_the_checkpoint(spec):
    assert spec.total_params == pytest.approx(cs.SAFETENSORS_TEXT_PARAMS[spec.name], rel=0.01)


def test_doubled_peak_keeps_the_literature_ratio_to_h200():
    from serveroofline.specs import H200
    assert H200.peak_flops_fp8 / cs.A100.peak_flops_fp8 == pytest.approx(989 / 312, rel=0.01)
    assert cs.true_peak(cs.A100).peak_flops_fp8 == 312e12


def test_dense_model_reads_flat_weights_as_the_batch_grows():
    hw = cs.with_link(cs.A100, 600e9)
    small = moe.decode_step(cs.QWEN3_5_9B, hw, moe.BF16, 1, 1536, gpus=1)
    large = moe.decode_step(cs.QWEN3_5_9B, hw, moe.BF16, 64, 1536, gpus=1)
    weights = cs.QWEN3_5_9B.total_params * 2
    assert small.t_memory * hw.mem_bw < weights and large.t_memory > small.t_memory


def test_gemma_reads_more_experts_as_the_batch_grows():
    assert moe.experts_touched(cs.GEMMA4_26B, 64) > moe.experts_touched(cs.GEMMA4_26B, 1)


def test_sliding_window_bounds_gemma_cache_growth():
    g = cs.GEMMA4_26B
    grown = g.cached_elems(9000) - g.cached_elems(2000)
    assert grown == pytest.approx(7000 * g.full_layers * 1024)
