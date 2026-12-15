import json
from pathlib import Path

import pytest
from conftest import needs_snapshot

from serveroofline import calibrate as cal
from serveroofline import moe
from serveroofline import dsr1_recipes
from serveroofline.specs import DEEPSEEK_R1, H200, MINIMAX_M2_5 as M

ROOT = Path(__file__).resolve().parents[1]


def test_parameter_count_matches_the_checkpoint():
    # The checkpoint holds 228,689,764,864 values; 48,774,656 of them are
    # F32, the routers (62 x 256 x 3072 = 48,758,784) and their score biases,
    # which the count leaves out.
    assert M.total_params + 62 * 256 * 3072 == pytest.approx(228_689_764_864, rel=2e-5)


def test_cache_is_two_heads_times_eight_per_layer():
    assert M.kv_elems_per_token == 62 * 2 * 8 * 128


def test_tensor_parallelism_splits_grouped_query_cache():
    one = moe.max_batch_by_kv(M, H200, moe.FP8, 2048, gpus=4)
    # Four GPUs hold a quarter of each request's cache, unlike MLA.
    w = moe.weight_bytes_per_gpu(M, moe.FP8, 4)
    assert one == pytest.approx((H200.mem_bytes * 0.85 - w) / (2048 * M.kv_elems_per_token / 4))


def test_decode_attention_matches_the_dense_count():
    e = moe.decode_step(M, H200, moe.FP8, 1, 1000)
    e0 = moe.decode_step(M, H200, moe.FP8, 1, 0)
    assert e.flops - e0.flops == pytest.approx(4 * 62 * 1000 * 48 * 128)


@needs_snapshot
def test_generic_builder_reproduces_deepseek_r1():
    sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]
    rows = json.loads((ROOT / "data/raw/2026-10-28/benchmarks_deepseek_r1_0528.json").read_bytes())
    a = cal.dsr1_runs(rows, sp, {"train", "validation"}, recipe=True)
    b = cal.moe_runs(rows, sp, {"train", "validation"}, DEEPSEEK_R1, dsr1_recipes.settings,
                     {"nvidia": moe.NVFP4, "amd": moe.MXFP4})
    assert [x[2] for x in a] == [x[2] for x in b]
