import pytest

from serveroofline import roofline as rf
from serveroofline.specs import H200, LLAMA_3_3_70B as M

P = rf.Precision()


def test_param_count_matches_model_size():
    # Llama 3.3 70B has about 70.6B parameters.
    assert 70.5e9 < M.total_params < 70.6e9


def test_kv_elements_per_token():
    # 2 (K and V) x 80 layers x 8 KV heads x 128 head dim
    assert M.kv_elems_per_token == 163_840


def test_hardware_ridge_point():
    assert H200.ridge_fp8 == pytest.approx(1979e12 / 4.8e12)


def test_weight_bytes():
    blocks = M.layers * M.block_matmul_params
    assert rf.weight_bytes(M, P) == blocks * 1.0 + M.lm_head_params * 2.0


def test_batch_one_decode_is_memory_bound_and_hits_the_weight_read_time():
    e = rf.decode_step(M, H200, P, batch=1, context=0)
    assert e.bound == "memory"
    assert e.t_memory == pytest.approx(rf.weight_bytes(M, P) / H200.mem_bw)
    assert e.time == e.t_memory


def test_decode_time_is_flat_in_batch_until_compute_takes_over():
    t1 = rf.decode_step(M, H200, P, 1, 0).time
    t16 = rf.decode_step(M, H200, P, 16, 0).time
    assert t16 == pytest.approx(t1)
    big = rf.decode_step(M, H200, P, 2048, 0)
    assert big.bound == "compute"
    assert big.time > 5 * t1


def test_ridge_batch_is_the_crossover_without_kv():
    b = rf.ridge_batch(M, H200, P)
    below = rf.decode_step(M, H200, P, int(b) - 1, 0)
    above = rf.decode_step(M, H200, P, int(b) + 2, 0)
    assert below.bound == "memory" and above.bound == "compute"


def test_kv_traffic_grows_decode_time():
    short = rf.decode_step(M, H200, P, 64, 128).time
    long = rf.decode_step(M, H200, P, 64, 4096).time
    assert long > short


def test_prefill_1024_is_compute_bound():
    e = rf.prefill(M, H200, P, tokens=1024)
    assert e.bound == "compute"
    assert e.intensity > H200.ridge_fp8


def test_tensorrt_memory_rule_leaves_more_room_than_vllm_rule():
    vllm = rf.max_batch_by_kv(M, H200, P, 2048)
    trt = rf.max_batch_by_kv(M, H200, P, 2048, fraction_of_free=True)
    assert trt > vllm


def test_kv_capacity_shrinks_with_context():
    assert rf.max_batch_by_kv(M, H200, P, 2048) < rf.max_batch_by_kv(M, H200, P, 1024)


# Hand-checkable formulas on a toy model small enough to work out on paper.


def _toy():
    from serveroofline.specs import HardwareSpec, ModelSpec
    m = ModelSpec(name="toy", layers=2, d_model=4, n_heads=2, n_kv_heads=1,
                  head_dim=2, d_ff=8, vocab=10)
    hw = HardwareSpec(name="toy", mem_bytes=1e3, mem_bw=10.0,
                      peak_flops_fp8=100.0, peak_flops_bf16=50.0, arch="hopper")
    p = rf.Precision(block_weight=1.0, lm_head_weight=1.0, kv=1.0)
    return m, hw, p


def test_toy_parameter_count_by_hand():
    m, _, _ = _toy()
    # q 4x4=16, k and v 2x(4x2)=16, o 4x4=16, mlp 3x4x8=96 -> 144 per block
    assert m.block_matmul_params == 144
    # 2 blocks, plus output head and embedding of 10x4 each
    assert m.total_params == 2 * 144 + 40 + 40
    # K and V, 2 layers, 1 KV head of size 2
    assert m.kv_elems_per_token == 8


def test_toy_decode_step_by_hand():
    m, hw, p = _toy()
    e = rf.decode_step(m, hw, p, batch=3, context=5)
    matmul = 2 * 144 + 40                      # weights that take part in matmuls
    attn = 4 * 5 * 4 * 2                       # 4 x context x d_attn x layers
    assert e.flops == 3 * (2 * matmul + attn)
    assert e.bytes == matmul * 1.0 + 3 * 5 * 8  # weights once, then KV per request
    # FP8 blocks at the FP8 peak; the BF16 head and the attention products at the BF16 peak.
    assert e.t_compute == pytest.approx(3 * 2 * 2 * 144 / 100.0 + 3 * 2 * 40 / 50.0 + 3 * attn / 50.0)
    assert e.time == max(e.t_compute, e.bytes / 10.0)


def test_toy_prefill_by_hand():
    m, hw, p = _toy()
    e = rf.prefill(m, hw, p, tokens=6)
    matmul = 2 * 144 + 40
    attn = 2 * 2 * 6 ** 2 * 4                  # 2 x layers x tokens^2 x d_attn
    # The blocks see every prompt token; the head computes the last position only.
    assert e.flops == 2 * 2 * 144 * 6 + 2 * 40 + attn
    assert e.bytes == matmul + 6 * 8           # weights once, KV written per token


def test_decode_attention_matches_hoffmann_per_token_form():
    # Hoffmann et al. 2022, Appendix F, per layer over a sequence of length s:
    # QK^T 2 s^2 d_attn and AV 2 s^2 d_attn. Per token that is 4 s d_attn.
    m, hw, p = _toy()
    ctx = 7
    no_ctx = rf.decode_step(m, hw, p, batch=1, context=0).flops
    with_ctx = rf.decode_step(m, hw, p, batch=1, context=ctx).flops
    assert with_ctx - no_ctx == m.layers * 4 * ctx * m.d_attn


def test_prefill_attention_is_causal_half_of_hoffmann_and_matches_kaplan():
    m, hw, p = _toy()
    s = 6
    attn = (rf.prefill(m, hw, p, tokens=s).flops - 2 * m.layers * m.block_matmul_params * s
            - 2 * m.lm_head_params)
    hoffmann_full_square = m.layers * 4 * s ** 2 * m.d_attn
    kaplan_per_token = 2 * m.layers * s * m.d_attn  # Table 1, "Attention: Mask"
    assert attn == hoffmann_full_square / 2
    assert attn == kaplan_per_token * s


def test_mean_decode_context_is_the_average_over_steps():
    prompt, output = 10, 5
    steps = [prompt + i for i in range(output)]  # cache length at each decode step
    assert rf.mean_decode_context(prompt, output) == sum(steps) / len(steps)


def test_tensor_parallel_splits_memory_and_adds_communication():
    one = rf.decode_step(M, H200, P, 64, 1536, tp=1)
    two = rf.decode_step(M, H200, P, 64, 1536, tp=2)
    assert one.t_comm == 0
    assert two.t_memory == pytest.approx(one.t_memory / 2)
    assert two.t_comm > 0
    assert two.time == pytest.approx(max(two.t_compute, two.t_memory) + two.t_comm)


def test_allreduce_time_matches_the_nccl_formula():
    # 2 (n - 1) / n x S / B, here n = 4, S = 1 MB, B = 900 GB/s
    assert rf.allreduce_time(1e6, 4, H200) == pytest.approx(2 * 3 / 4 * 1e6 / 900e9)
    assert rf.allreduce_time(1e6, 1, H200) == 0


def test_toy_decode_communication_by_hand():
    from serveroofline.specs import HardwareSpec, ModelSpec
    m = ModelSpec(name="toy", layers=2, d_model=4, n_heads=2, n_kv_heads=2,
                  head_dim=2, d_ff=8, vocab=10)
    hw = HardwareSpec(name="toy", mem_bytes=1e3, mem_bw=10.0, peak_flops_fp8=100.0,
                      peak_flops_bf16=50.0, link_bw=8.0, arch="hopper")
    e = rf.decode_step(m, hw, rf.Precision(1.0, 1.0, 1.0), batch=3, context=5, tp=2)
    # 2 all-reduces per layer, 2 layers, each of 3 x 4 x 2 bytes, factor 2(2-1)/2 = 1
    assert e.t_comm == 2 * 2 * (1 * 3 * 4 * 2 / 8.0)


def test_tensor_parallel_beyond_kv_heads_is_rejected():
    with pytest.raises(ValueError):
        rf.decode_step(M, H200, P, 1, 0, tp=16)


def test_tensor_parallel_scales_memory_capacity():
    assert rf.max_batch_by_kv(M, H200, P, 2048, tp=2) > 2 * rf.max_batch_by_kv(M, H200, P, 2048)


def test_serving_tpot_adds_prefill_interference_by_hand():
    m, hw, p = _toy()
    e = rf.serving_tpot(m, hw, p, concurrency=4, prompt=6, output=3, overhead=0.5)
    step = rf.decode_step(m, hw, p, 4, rf.mean_decode_context(6, 3))
    assert e.t_interference == pytest.approx(4 / 3 * rf.prefill(m, hw, p, 6).time)
    assert e.time == pytest.approx(step.time + e.t_interference + 0.5)
