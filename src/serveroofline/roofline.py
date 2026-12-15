"""Roofline estimate of one forward pass on one accelerator.

Every function returns an upper bound on speed, meaning a lower bound on time.
Time is max(compute time, memory time), with compute time = FLOPs / peak and
memory time = bytes / bandwidth, as in the roofline model and in Eq. 1 of GenZ.
No communication, scheduling or kernel overheads are modeled.
"""
from dataclasses import dataclass

from . import rules
from .specs import HardwareSpec, ModelSpec


ACTIVATION_BYTES = 2  # activations exchanged between GPUs are BF16


@dataclass(frozen=True)
class Precision:
    """Bytes per element for each kind of tensor."""

    block_weight: float = 1.0   # FP8 weights in the transformer blocks
    lm_head_weight: float = 2.0  # output head kept in BF16 (assumption)
    kv: float = 1.0             # FP8 KV cache, as set in the InferenceX Llama 70B recipes
    block_dtype: str = "fp8"    # precision label of the block weights, which selects their compute peak
    head_dtype: str = "bf16"


@dataclass(frozen=True)
class Estimate:
    flops: float
    bytes: float
    t_compute: float
    t_memory: float
    t_comm: float = 0.0

    @property
    def time(self) -> float:
        # Communication is added, not overlapped, as GenZ assumes for current
        # serving frameworks.
        return max(self.t_compute, self.t_memory) + self.t_comm

    @property
    def bound(self) -> str:
        return "compute" if self.t_compute >= self.t_memory else "memory"

    @property
    def intensity(self) -> float:
        """FLOP per byte of this pass."""
        return self.flops / self.bytes


def weight_bytes(m: ModelSpec, p: Precision) -> float:
    """Bytes read once per pass. Embedding lookups read only a few rows and are ignored."""
    return (m.layers * m.block_matmul_params * p.block_weight
            + m.lm_head_params * p.lm_head_weight)


def kv_bytes_per_token(m: ModelSpec, p: Precision) -> float:
    return m.kv_elems_per_token * p.kv


def mean_decode_context(prompt: int, output: int) -> float:
    """Average KV cache length over the decode steps of one request.

    The cache holds prompt, prompt + 1, ..., prompt + output - 1 tokens at the
    successive steps (TPOT of the i-th token grows with prompt + i, as GenZ
    notes), so the mean is prompt + (output - 1) / 2. Decode memory time is
    linear in context, so the step time at this mean equals the mean step time
    while the step is memory bound.
    """
    return prompt + (output - 1) / 2


def allreduce_time(nbytes: float, tp: int, hw: HardwareSpec) -> float:
    """Best-case all-reduce of `nbytes` over `tp` GPUs, 2(n - 1) / n x S / B.

    From the bus-bandwidth definition in the nccl-tests performance notes.
    """
    if tp == 1:
        return 0.0
    return 2 * (tp - 1) / tp * nbytes / hw.link_bw


def _estimate(m: ModelSpec, p: Precision, block_flops: float, head_flops: float, attn_flops: float,
              nbytes: float, hw: HardwareSpec, tp: int, activation_bytes: float) -> Estimate:
    """Per-GPU estimate for a tensor-parallel group of `tp` GPUs.

    Megatron-LM tensor parallelism needs two all-reduces of the activations
    per layer in the forward pass (Shoeybi et al. 2019, Section 3). The block and head matmuls compute at the peak of
    their weights' precision, and the attention products, which multiply activations, at the BF16 peak.
    """
    if not 1 <= tp <= m.n_kv_heads:
        raise ValueError(f"tensor parallelism {tp} must be between 1 and {m.n_kv_heads}")
    t_comm = 2 * m.layers * allreduce_time(activation_bytes, tp, hw)
    flops = block_flops + head_flops + attn_flops
    t_compute = (block_flops / rules.peak(hw, p.block_dtype) + head_flops / rules.peak(hw, p.head_dtype)
                 + attn_flops / rules.peak(hw, "bf16")) / tp
    return Estimate(flops / tp, nbytes / tp, t_compute, nbytes / tp / hw.mem_bw, t_comm)


def decode_step(m: ModelSpec, hw: HardwareSpec, p: Precision,
                batch: int, context: float, tp: int = 1) -> Estimate:
    """One decode iteration that emits one token for each of `batch` requests.

    `context` is the number of tokens already in each request's KV cache.
    """
    # 2 FLOP per weight per token (Kaplan et al. 2020, Table 1). The new token
    # attends to all `context` tokens, 2 x context x d_attn FLOP for QK^T and
    # the same for AV (per-token form of Hoffmann et al. 2022, Appendix F).
    attn_flops_per_token = 4 * context * m.d_attn * m.layers
    nbytes = weight_bytes(m, p) + batch * context * kv_bytes_per_token(m, p)
    return _estimate(m, p, batch * 2 * m.layers * m.block_matmul_params, batch * 2 * m.lm_head_params,
                     batch * attn_flops_per_token, nbytes, hw, tp, ACTIVATION_BYTES * batch * m.d_model)


def prefill(m: ModelSpec, hw: HardwareSpec, p: Precision,
            tokens: int, batch: int = 1, tp: int = 1) -> Estimate:
    """Process `tokens` prompt tokens per request for `batch` requests at once."""
    # Hoffmann et al. (2022, Appendix F) count 4 x tokens^2 x d_attn per layer
    # for QK^T and AV over the full square. A causal mask leaves half the
    # pairs, which gives Kaplan et al.'s per-token 2 x n_ctx x d_attn summed
    # over the prompt. Halving assumes the kernel skips masked pairs.
    attn_flops = 2 * m.layers * tokens ** 2 * m.d_attn
    nbytes = weight_bytes(m, p) + batch * tokens * kv_bytes_per_token(m, p)
    # The head computes the last position of each prompt only.
    return _estimate(m, p, batch * 2 * m.layers * m.block_matmul_params * tokens,
                     batch * 2 * m.lm_head_params, batch * attn_flops, nbytes, hw, tp,
                     ACTIVATION_BYTES * batch * tokens * m.d_model)


@dataclass(frozen=True)
class TpotEstimate:
    """Time per output token in steady serving, split into its parts."""

    step: Estimate          # one decode step, roofline plus communication
    t_interference: float   # other requests' prefills landing on each step
    t_overhead: float       # fixed per-step overhead, fitted in stage 2

    @property
    def time(self) -> float:
        return self.step.time + self.t_interference + self.t_overhead


def serving_tpot(m: ModelSpec, hw: HardwareSpec, p: Precision, concurrency: int,
                 prompt: int, output: int, tp: int = 1,
                 overhead: float = 0.0) -> TpotEstimate:
    """TPOT of a server holding `concurrency` requests of `prompt` + `output` tokens.

    While one request decodes its `output` tokens, each of the other requests
    in flight starts once, so about concurrency / output prefills land on every
    decode step and delay it. This term comes from the same roofline and is not
    fitted. `overhead` is the fixed per-step overhead, zero until stage 2 fits it.
    """
    step = decode_step(m, hw, p, concurrency, mean_decode_context(prompt, output), tp=tp)
    interference = concurrency / output * prefill(m, hw, p, prompt, tp=tp).time
    return TpotEstimate(step, interference, overhead)


def ridge_batch(m: ModelSpec, hw: HardwareSpec, p: Precision) -> float:
    """Batch size where decode weight traffic and weight matmuls balance.

    Ignores attention and KV traffic, so it is the lower edge of the compute
    bound region for short contexts.
    """
    t_mem_per_step = weight_bytes(m, p) / hw.mem_bw
    t_flop_per_request = (2 * m.layers * m.block_matmul_params / rules.peak(hw, p.block_dtype)
                          + 2 * m.lm_head_params / rules.peak(hw, p.head_dtype))
    return t_mem_per_step / t_flop_per_request


def max_batch_by_kv(m: ModelSpec, hw: HardwareSpec, p: Precision,
                    context: float, mem_fraction: float = 0.9,
                    fraction_of_free: bool = False, tp: int = 1, reserve: float = 0.0,
                    embedding: bool = False) -> float:
    """Requests whose KV cache fits next to the weights, for a given context.

    vLLM gives its weights and cache a fraction of total memory
    (gpu-memory-utilization). TensorRT-LLM by default gives the cache a fraction
    of the memory still free after loading, so pass fraction_of_free=True.
    `reserve` is memory per GPU the engine keeps beside weights and cache, for activations and CUDA graphs.
    With `embedding`, the BF16 input embedding, which `weight_bytes` leaves out because a step reads only a few of its
    rows, also counts as held in memory, split across GPUs.
    """
    w = (weight_bytes(m, p) + (m.vocab * m.d_model * 2 if embedding else 0)) / tp
    free = (hw.mem_bytes - w) * mem_fraction if fraction_of_free \
        else hw.mem_bytes * mem_fraction - w - reserve
    return free / (context * kv_bytes_per_token(m, p) / tp)
