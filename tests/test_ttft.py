import pytest

from serveroofline import calibrate as cal
from serveroofline import roofline as rf
from serveroofline.specs import H200, LLAMA_3_3_70B as M

P = rf.Precision()
STEP = rf.decode_step(M, H200, P, 4, 1536)
PRE = rf.prefill(M, H200, P, 1024)


def test_trt_batch_wait_by_hand():
    # 4 requests, 1,024 out: k = 4 / 1024 arrivals per step. The token
    # threshold (14,745.6 tokens) is far away, so the window is 20 steps.
    # Arrivals in a window 1 + 20k = 1.078125; mean wait
    # 20 (1 + 0.0390625) / 1.078125 = 19.2754, plus half a step.
    t = cal.ttft_terms("trt", "nvidia", 1, 1024, 1024, 4, 4, STEP, PRE)
    assert t[0][3] == pytest.approx(0.5 + 19.2754, abs=1e-3)


def test_no_batch_wait_on_8_gpus_or_other_shapes():
    for tp, isl in ((8, 1024), (1, 8192)):
        t = cal.ttft_terms("trt", "nvidia", tp, isl, 1024, 4, 4, STEP, PRE)
        assert t[0][3] == 0.5


def test_vllm_chunks_by_budget():
    # 8,192 prompt tokens with 64 decodes in an 8,192-token budget: 2 chunks.
    t = cal.ttft_terms("vllm", "nvidia", 1, 8192, 1024, 64, 64, STEP, PRE)
    assert t[2][3] == 2
    # AMD recipes allow 131,072 tokens per step: 1 chunk.
    t = cal.ttft_terms("vllm", "amd", 1, 8192, 1024, 64, 64, STEP, PRE)
    assert t[2][3] == 1


def test_queue_only_when_memory_is_full():
    free = cal.ttft_terms("vllm", "nvidia", 1, 1024, 1024, 64, 64, STEP, PRE)
    full = cal.ttft_terms("vllm", "nvidia", 1, 1024, 1024, 64, 32, STEP, PRE)
    assert len(free) == 4 and len(full) == 10
    # 64 requests for 32 slots: each waits (64 / 32 - 1) = 1 full request.
    assert full[8][3] == pytest.approx(1 * 1024)
