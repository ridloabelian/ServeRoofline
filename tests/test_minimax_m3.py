import pytest

from serveroofline import moe
from serveroofline.specs import H200, MINIMAX_M3 as M


def test_parameter_counts_match_the_card():
    # Card: about 428B total and 23B active; checkpoint 427.04B with a vision tower.
    assert M.total_params == pytest.approx(428e9, rel=0.01)
    assert M.active_params == pytest.approx(23e9, rel=0.08)


def test_decode_reads_top_blocks_and_every_index_key():
    ctx = 10_000
    e = 2 * 4 * 128
    assert M.read_bytes(ctx, 1.0) == (3 * ctx + 57 * 2048) * e
    assert M.index_bytes(ctx, 1.0) == 57 * 128 * ctx


def test_index_key_is_not_split_by_tensor_parallelism():
    a = moe.decode_step(M, H200, moe.FP8, 1, 10_000, gpus=4)
    b = moe.decode_step(M, H200, moe.FP8, 1, 0, gpus=4)
    main = (3 * 10_000 + 57 * 2048) * 1024 / 4
    assert a.bytes - b.bytes == pytest.approx(main + 57 * 128 * 10_000)


def test_decode_core_flops_by_hand():
    a = moe.decode_step(M, H200, moe.FP8, 1, 10_000).flops
    b = moe.decode_step(M, H200, moe.FP8, 1, 0).flops
    core = 4 * (3 * 10_000 + 57 * 2048) * 64 * 128 + 2 * 57 * 4 * 128 * 10_000
    assert a - b == pytest.approx(core)
