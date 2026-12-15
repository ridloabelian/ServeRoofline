import pytest

from serveroofline import moe
from serveroofline.specs import H200, QWEN3_5 as Q


def test_parameter_counts_match_the_card():
    # Card: 397B in total and 17B activated.
    assert Q.total_params == pytest.approx(397e9, rel=0.005)
    assert Q.active_params == pytest.approx(17e9, rel=0.06)


def test_state_size_is_fixed_and_cache_covers_full_layers_only():
    assert Q.state_bytes(4.0) == 45 * (64 * 128 * 128 * 4 + 3 * 12288 * 2)
    assert Q.cached_elems(1000) == 15 * 1000 * 2 * 2 * 256


def test_state_is_split_across_gpus():
    a = moe.decode_step(Q, H200, moe.FP8, 1, 0, gpus=4).bytes
    b = moe.decode_step(Q, H200, moe.FP8, 2, 0, gpus=4).bytes
    # Touching more experts adds bytes too, so the state is a lower limit on the step.
    assert b - a > Q.state_bytes(4.0) / 4
