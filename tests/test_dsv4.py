import pytest

from serveroofline import moe
from serveroofline.specs import B200, DEEPSEEK_V4_PRO as V, H200, HARDWARE


def test_parameter_counts_match_the_checkpoint():
    # Main checkpoint, 1,598B tensors, without its one prediction layer of about 25.5B.
    assert V.total_params == pytest.approx(1598e9 - 25.5e9, rel=0.005)
    # Card: 49B activated.
    assert V.active_params == pytest.approx(49e9, rel=0.01)


def test_cache_is_per_entry_and_not_split_by_tp():
    assert V.cached_entries(128 + 400, 4) == 128 + 100
    assert V.attended(100000, 4) == 128 + 1024
    assert V.attended(100000, 128) == 128 + (100000 - 128) / 128
    one = moe.max_batch_by_kv(V, B200, moe.V4_NVFP4, 2000, gpus=8, mem_fraction=0.9)
    per = V.cache_bytes(2000, 1.0)
    assert one * per == pytest.approx(
        B200.mem_bytes * 0.9 - moe.weight_bytes_per_gpu(V, moe.V4_NVFP4, 8))


def test_state_is_counted_once_per_request():
    assert V.cache_bytes(0, 1.0) == 30 * 8 * 2048 * 4 + 31 * 128 * 1024 * 4


def test_experts_dominate_at_large_batch():
    e = moe.decode_step(V, H200, moe.V4_FP8, 64, 8000, gpus=8)
    cache = 64 * V.read_bytes(8000, 1.0)
    assert cache < 0.1 * e.bytes


def test_fp8_label_keeps_packed_experts_so_the_weights_fit_on_8_h200():
    assert moe.weight_bytes_per_gpu(V, moe.V4_FP8, 8) < 0.9 * HARDWARE["h200"].mem_bytes
    assert moe.weight_bytes_per_gpu(V, moe.FP8, 8) > HARDWARE["h200"].mem_bytes


def test_kimi_int4_and_m3_precisions():
    from serveroofline.round3_recipes import BF16_RUNS, ROUND3_TEST, minimaxm3
    assert not BF16_RUNS
    assert minimaxm3({"run_url": "x/runs/28671299958/attempts/1"}).kv_bytes == 1.0
    assert ROUND3_TEST["kimik2.5"]["fp4"]["int4"].ffn == 0.5625
