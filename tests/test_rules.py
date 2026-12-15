"""The compute peak for every precision label and GPU, and the weights each engine holds."""
import pytest

from serveroofline import api, moe, rules
from serveroofline import roofline as rf
from serveroofline.specs import LLAMA_3_3_70B

TF = 1e12
# BF16, FP8 and FP4 peaks in TFLOPS; None where no peak is listed for that precision on that GPU.
EXPECTED = {
    "h100": (989.5, 1979, 1979), "h200": (989.5, 1979, 1979),
    "b200": (2250, 4500, 9000), "b300": (2250, 4500, 13500),
    "mi300x": (1307.4, 2614.9, 2614.9), "mi325x": (1307.4, 2614.9, 2614.9),
    "mi355x": (2500, 5000, 10000), "mi350x": (2300, 4600, 9200),
    "a100": (312, 312, None), "rtxa6000": (154.8, 154.8, None), "a40": (149.7, 149.7, None),
    "rtx6000pro": (500, 1000, None), "l40s": (362.05, 733, None), "rtx4090": (165.2, 330.3, None),
    "l4": (121, 242, None), "rtx5090": (209.5, 419, None), "rtxpro4500": (203, 405.5, None),
    "rtxpro4500ws": (203, 405.5, None),
}


def test_table_covers_every_gpu():
    assert set(EXPECTED) == set(api.GPUS)


@pytest.mark.parametrize("gpu", sorted(EXPECTED))
def test_peak_by_precision(gpu):
    hw, (bf16, fp8, fp4) = api.GPUS[gpu], EXPECTED[gpu]
    assert rules.peak(hw, "bf16") == pytest.approx(bf16 * TF, rel=1e-12)
    assert rules.peak(hw, "fp8") == pytest.approx(fp8 * TF, rel=1e-12)
    assert rules.peak(hw, "int4") == rules.peak(hw, "fp8")
    if fp4 is None:
        with pytest.raises(ValueError, match="no peak is listed"):
            rules.peak(hw, "fp4")
    else:
        assert rules.peak(hw, "fp4") == pytest.approx(fp4 * TF, rel=1e-12)
    with pytest.raises(ValueError, match="unknown precision label"):
        rules.peak(hw, "")


def test_feature_peak_is_the_bf16_peak():
    for hw in api.GPUS.values():
        assert rules.feature_peak(hw) == hw.peak_flops_bf16


def test_bf16_model_computes_at_the_bf16_peak():
    spec, hw = api.KNOWN["Qwen/Qwen3-8B"].spec, api.GPUS["l40s"]
    step = moe.decode_step(spec, hw, moe.BF16, 64, 1024)
    # Every product of a BF16 model, with weights or between activations, reads the BF16 peak.
    assert step.t_compute == pytest.approx(step.flops / 362.05e12, rel=1e-9)


def test_prefill_computes_the_head_for_one_position_per_request():
    m, hw, p, tokens = LLAMA_3_3_70B, api.GPUS["h100"], rf.Precision(), 1024
    expected = (2 * m.layers * m.block_matmul_params * tokens + 2 * m.lm_head_params
                + 2 * m.layers * tokens ** 2 * m.d_attn)
    assert rf.prefill(m, hw, p, tokens).flops == pytest.approx(expected, rel=1e-12)


def test_llama_path_splits_its_groups():
    hw, p = api.GPUS["a100"], rf.Precision()
    d = rf.decode_step(LLAMA_3_3_70B, hw, p, 4, 1000)
    # FP8 blocks on a GPU without FP8 units, the BF16 head and the attention products all read the BF16 peak.
    assert d.t_compute == pytest.approx(d.flops / 312e12, rel=1e-12)


def test_weights_as_loaded():
    gemma, qwen4 = api.KNOWN["google/gemma-4-26B-A4B-it"].spec, api.KNOWN["Qwen/Qwen3-4B"].spec
    table = gemma.vocab * gemma.d_model
    loaded = moe.weight_bytes_per_gpu(gemma, moe.BF16, 2)
    plain = moe.weight_bytes_per_gpu(gemma, moe.BF16, 2, framework="trt")
    # vLLM splits the embedding (half a table saved on two GPUs), holds the tied head once (a table saved), and
    # loads Gemma 4's vision weights whole on each GPU.
    assert plain - loaded == pytest.approx(table + table - 572_794_416 * 2, rel=1e-9)
    assert moe.weight_bytes_per_gpu(qwen4, moe.BF16, 1) == pytest.approx(qwen4.total_params * 2, rel=2e-3)
    untied = api.KNOWN["Qwen/Qwen3-8B"].spec
    assert moe.weight_bytes_per_gpu(untied, moe.BF16, 1) == pytest.approx(untied.total_params * 2, rel=2e-3)
    q9 = api.KNOWN["Qwen/Qwen3.5-9B"].spec
    # Qwen3.5-9B's vision weights are split across GPUs.
    assert (moe.weight_bytes_per_gpu(q9, moe.BF16, 2) - moe.weight_bytes_per_gpu(q9, moe.BF16, 2, framework="trt")
            == pytest.approx(456_010_480 - q9.vocab * q9.d_model, rel=1e-9))
    assert rules.weights_as_loaded("vllm") and rules.weights_as_loaded("sglang")
    assert not rules.weights_as_loaded("trt") and not rules.weights_as_loaded("atom")
