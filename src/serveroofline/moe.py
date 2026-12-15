"""Roofline estimate for mixture-of-experts models with latent attention (MLA).

Per-GPU time = max(FLOPs / peak, bytes / bandwidth) + communication, as in
`roofline.py`. What changes for these models:

- Only the experts chosen by some token in the batch are read in a decode step.
  With uniform routing, a batch of B tokens touches E (1 - (1 - k/E)^B) of the
  E routed experts on average. This is derived, not quoted, and assumes the
  load balancing described in the DeepSeek-V3 report.
- MLA caches one latent per token and layer, so tensor parallelism cannot
  split it and duplicates it on every GPU (SGLang v0.4 notes). Data-parallel
  attention gives each GPU its own share of the requests instead.
- Experts and dense feed-forward weights are spread over all GPUs, by expert or
  tensor parallelism. The bytes per GPU are the same either way.
"""
from dataclasses import dataclass

from . import rules
from .roofline import ACTIVATION_BYTES, Estimate, allreduce_time
from .specs import GQAMoESpec, HardwareSpec, MoESpec


@dataclass(frozen=True)
class MoEPrecision:
    """Bytes per element for each group of tensors."""

    attn_proj: float  # query and key-value projections
    o_proj: float
    ffn: float        # dense feed-forward blocks and experts
    lm_head: float
    kv: float
    dense_ffn: float | None = None  # dense feed-forward layers, if not as `ffn`
    state: float = 4.0              # linear-attention state, bytes per element
    # Precision label of each group of weights (bf16, fp8, fp4 or int4), which selects its compute peak. It is
    # stated for each checkpoint and not read from the bytes per value, since two formats can share a size.
    attn_dtype: str = ""
    o_dtype: str = ""
    ffn_dtype: str = ""
    dense_dtype: str | None = None  # dense feed-forward layers, if not as `ffn_dtype`
    head_dtype: str = "bf16"
    shared: float | None = None      # shared experts, bytes per element, if not as `ffn`
    shared_dtype: str | None = None  # shared experts, if not as `ffn_dtype`


# FP8 checkpoint. The output head is assumed to stay in BF16.
FP8 = MoEPrecision(attn_proj=1.0, o_proj=1.0, ffn=1.0, lm_head=2.0, kv=1.0,
                   attn_dtype="fp8", o_dtype="fp8", ffn_dtype="fp8")
# NVFP4 checkpoint (nvidia/DeepSeek-R1-0528-FP4-V2). Its quantization config
# excludes the query and key-value projections and the output head, which are
# taken as BF16. NVFP4 stores 4.5 bits per value (NVIDIA, 4 bits plus one FP8
# scale per 16 values).
NVFP4 = MoEPrecision(attn_proj=2.0, o_proj=4.5 / 8, ffn=4.5 / 8, lm_head=2.0, kv=1.0,
                     attn_dtype="bf16", o_dtype="fp4", ffn_dtype="fp4")
# MXFP4 checkpoint (amd/DeepSeek-R1-0528-MXFP4-Preview), one 8-bit scale per 32
# values, 4.25 bits per value. Every attention projection, output projection
# included, and the head stay BF16 (safetensors headers).
MXFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0,
                     attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4")


BF16 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=2.0, lm_head=2.0, kv=2.0,
                    attn_dtype="bf16", o_dtype="bf16", ffn_dtype="bf16")
# Qwen3.5 FP4 checkpoints, from their safetensors headers. The first releases
# (nvidia/Qwen3.5-397B-A17B-NVFP4, amd/Qwen3.5-397B-A17B-MXFP4) keep attention, the
# shared expert and the head in BF16. The second NVIDIA release (-NVFP4-V2) stores
# attention and the shared expert in FP8, and the AMD one (-MXFP4-AttnFP8-V2)
# stores attention in FP8 and the shared expert in MXFP4.
QWEN_NVFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.5 / 8, lm_head=2.0, kv=1.0, shared=2.0,
                          attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4", shared_dtype="bf16")
QWEN_NVFP4_V2 = MoEPrecision(attn_proj=1.0, o_proj=1.0, ffn=4.5 / 8, lm_head=2.0, kv=1.0, shared=1.0,
                             attn_dtype="fp8", o_dtype="fp8", ffn_dtype="fp4", shared_dtype="fp8")
QWEN_MXFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0, shared=2.0,
                          attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4", shared_dtype="bf16")
QWEN_MXFP4_ATTN_FP8 = MoEPrecision(attn_proj=1.0, o_proj=1.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0,
                                   attn_dtype="fp8", o_dtype="fp8", ffn_dtype="fp4")
# MiniMax-M2.5 FP4 checkpoints (nvidia/MiniMax-M2.5-NVFP4, amd/MiniMax-M2.5-MXFP4)
# exclude every attention projection, output projection included, and the
# head, so those stay BF16 (data/raw/model_configs).
GQA_NVFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.5 / 8, lm_head=2.0, kv=1.0,
                         attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4")
GQA_MXFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0,
                         attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4")


# gpt-oss-120b ships with MXFP4 experts, 4.25 bits per value, and BF16
# attention, router, embedding and head (config.json; model card, Section 2.1).
GPTOSS_MXFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0,
                            attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4")


# nvidia/GLM-5-NVFP4 keeps every attention and indexer projection and the head in
# BF16; the dense layers and the experts are NVFP4 (safetensors headers).
GLM_NVFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.5 / 8, lm_head=2.0, kv=1.0,
                         attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4")
# amd/GLM-5.1-MXFP4 excludes every attention and indexer projection, the
# dense feed-forward layers and the head, which stay BF16; the routed and
# shared experts are MXFP4 (data/raw/model_configs).
GLM_MXFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0,
                         dense_ffn=2.0,
                         attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4", dense_dtype="bf16")


# MiniMax-M3 checkpoints, from their safetensors headers. MiniMax-M3-MXFP8 stores every
# projection outside the head in MXFP8, one 8-bit scale per 32 values. The NVFP4
# checkpoint stores the routed experts in NVFP4 and the rest in the same MXFP8. MXFP4
# keeps attention and the dense layers in BF16. The head stays BF16 in all three.
MXFP8_BYTES = 33 / 32
M3_MXFP8 = MoEPrecision(attn_proj=MXFP8_BYTES, o_proj=MXFP8_BYTES, ffn=MXFP8_BYTES, lm_head=2.0, kv=1.0,
                        attn_dtype="fp8", o_dtype="fp8", ffn_dtype="fp8")
M3_NVFP4 = MoEPrecision(attn_proj=MXFP8_BYTES, o_proj=MXFP8_BYTES, ffn=4.5 / 8, lm_head=2.0, kv=1.0,
                        dense_ffn=MXFP8_BYTES, shared=MXFP8_BYTES,
                        attn_dtype="fp8", o_dtype="fp8", ffn_dtype="fp4", dense_dtype="fp8", shared_dtype="fp8")
M3_MXFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0,
                        dense_ffn=2.0,
                        attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4", dense_dtype="bf16")


# Every DeepSeek-V4-Pro run loads the main checkpoint, deepseek-ai/DeepSeek-V4-Pro:
# MXFP4 routed experts, FP8 attention and shared experts, and a BF16 head
# (safetensors headers). Runs labelled FP8 hold the experts as packed bytes too
# (config expert_dtype "fp4", vLLM mxfp4.py): they could not fit 8 H200s at one
# byte per value, and the kernels only widen them while computing. Engine logs imply
# about 0.62 and 0.58 bytes per expert value on B200 and MI355X (data/audit).
V4_MXFP4 = MoEPrecision(attn_proj=1.0, o_proj=1.0, ffn=4.25 / 8, lm_head=2.0, kv=1.0, shared=1.0,
                        attn_dtype="fp8", o_dtype="fp8", ffn_dtype="fp4", shared_dtype="fp8")
V4_NVFP4 = V4_FP8 = V4_MXFP4


# moonshotai/Kimi-K2.5, pack-quantized INT4 routed experts with BF16 scales per 32 values,
# 0.5625 bytes per value from its file sizes. Attention, shared experts, dense layers and
# the head stay BF16. Memory on the GPU is inferred from the files, since no log survives.
KIMI_INT4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=0.5625, lm_head=2.0, kv=2.0, dense_ffn=2.0,
                         shared=2.0, attn_dtype="bf16", o_dtype="bf16", ffn_dtype="int4",
                         dense_dtype="bf16", shared_dtype="bf16")
# nvidia/Kimi-K2.5-NVFP4 stores the dense layers and all experts in NVFP4 and keeps
# attention and the head in BF16 (safetensors headers).
KIMI_NVFP4 = MoEPrecision(attn_proj=2.0, o_proj=2.0, ffn=4.5 / 8, lm_head=2.0, kv=1.0,
                          attn_dtype="bf16", o_dtype="bf16", ffn_dtype="fp4")


def _kv_split(spec, gpus: int, dp_attention: bool) -> int:
    """GPUs that share one request's cache. MLA keeps one latent per token, so
    tensor parallelism duplicates it; grouped-query attention splits the key
    and value heads, up to one head per GPU."""
    if dp_attention:
        return gpus
    return 1 if spec.attention in ("mla", "compressed") else min(gpus, spec.n_kv_heads)


def experts_touched(spec: MoESpec, tokens: float) -> float:
    """Expected routed experts chosen by at least one of `tokens`, plus shared ones."""
    e, k = spec.n_routed, spec.k_active
    return e * (1 - (1 - k / e) ** tokens) + spec.n_shared


def _pass(spec: MoESpec, hw: HardwareSpec, p: MoEPrecision, tokens: float,
          kv_bytes_read: float, attn_core_flops: float, gpus: int,
          dp_attention: bool, index_bytes: float = 0.0, state_bytes: float = 0.0,
          head_tokens: float | None = None) -> Estimate:
    """One forward pass over `tokens` tokens on a group of `gpus` GPUs, per GPU.

    The output head computes `head_tokens` positions, every token unless given.
    """
    n = gpus
    head_tokens = tokens if head_tokens is None else head_tokens
    attn_w = spec.layers * (spec.attn_proj_params * p.attn_proj + spec.o_proj_params * p.o_proj)
    proj_f = 2 * spec.layers * spec.attn_proj_params * tokens
    o_f = 2 * spec.layers * spec.o_proj_params * tokens
    attn_f = 2 * spec.layers * (spec.attn_proj_params + spec.o_proj_params) * tokens + attn_core_flops
    kv = (kv_bytes_read / _kv_split(spec, n, dp_attention) + index_bytes / (n if dp_attention else 1)
          + state_bytes / n)
    if dp_attention:
        # Each GPU runs attention for its own 1/n of the requests with a full
        # copy of the attention weights.
        attn_bytes, attn_flops, kv_bytes = attn_w, attn_f / n, kv
    else:
        # Heads are split. An MLA latent cache is held whole on every GPU.
        attn_bytes, attn_flops, kv_bytes = attn_w / n, attn_f / n, kv
    touched = experts_touched(spec, tokens)
    shared_bytes = p.shared or p.ffn
    ffn_bytes = (spec.dense_layers * spec.dense_ffn_params * (p.dense_ffn or p.ffn)
                 + spec.moe_layers * ((touched - spec.n_shared) * p.ffn + spec.n_shared * shared_bytes)
                 * spec.expert_params) / n
    dense_flops = 2 * tokens * spec.dense_layers * spec.dense_ffn_params / n
    expert_flops = 2 * tokens * spec.moe_layers * spec.k_active * spec.expert_params / n
    shared_flops = 2 * tokens * spec.moe_layers * spec.n_shared * spec.expert_params / n
    ffn_flops = 2 * tokens * (spec.dense_layers * spec.dense_ffn_params
                              + spec.moe_layers * (spec.k_active + spec.n_shared)
                              * spec.expert_params) / n
    head_bytes = spec.vocab * spec.d_model * p.lm_head / n
    head_flops = 2 * head_tokens * spec.vocab * spec.d_model / n
    flops = attn_flops + ffn_flops + head_flops
    nbytes = attn_bytes + kv_bytes + ffn_bytes + head_bytes
    # One all-reduce-sized exchange around each layer's feed-forward block, and
    # one more after attention when attention is tensor parallel.
    per_layer = 1 if dp_attention else 2
    t_comm = per_layer * spec.layers * allreduce_time(
        ACTIVATION_BYTES * tokens * spec.d_model, n, hw)
    # Each group of weights at the peak of its precision; products between activations at the BF16 peak.
    t_compute = (proj_f / n / rules.peak(hw, p.attn_dtype) + o_f / n / rules.peak(hw, p.o_dtype)
                 + attn_core_flops / n / rules.peak(hw, "bf16")
                 + dense_flops / rules.peak(hw, p.dense_dtype or p.ffn_dtype)
                 + expert_flops / rules.peak(hw, p.ffn_dtype)
                 + shared_flops / rules.peak(hw, p.shared_dtype or p.ffn_dtype) + head_flops / rules.peak(hw, p.head_dtype))
    return Estimate(flops, nbytes, t_compute, nbytes / hw.mem_bw, t_comm)


def decode_step(spec: MoESpec, hw: HardwareSpec, p: MoEPrecision, batch: int,
                context: float, gpus: int = 1, dp_attention: bool = False) -> Estimate:
    """One decode step emitting one token for each of `batch` requests.

    Attention runs in the latent space, the way MLA kernels absorb the
    up-projections, 2 x heads x context x (latent + RoPE + latent) FLOP per
    token and layer for the scores and the weighted sum.
    """
    if spec.attention == "gqa":
        # Scores and weighted sum, 4 x context x d_attn per token and layer,
        # as in roofline.decode_step.
        # Sliding-window layers attend to at most the window.
        core = (4 * batch * spec.attended(context) * spec.d_attn
                + 2 * batch * spec.sparse_layers * spec.index_heads * spec.index_dim * context
                + batch * spec.linear_layers * spec.linear_flops)
    elif spec.attention == "compressed":
        # Scores and weighted sum over the entries each layer reads; the indexer
        # scores every compressed entry of the C4 layers with each of its heads.
        core = (4 * batch * spec.n_heads * spec.head_dim
                * (spec.c4_layers * spec.attended(context, 4)
                   + spec.c128_layers * spec.attended(context, 128))
                + 2 * batch * spec.c4_layers * spec.index_heads * spec.index_head_dim * context / 4)
    else:
        # With DSA the latent attention reads only the selected tokens, and the
        # indexer scores every earlier token with each of its heads.
        core = (2 * batch * spec.layers * spec.n_heads * spec.attended(context)
                * (2 * spec.kv_lora + spec.qk_rope)
                + 2 * batch * spec.layers * spec.index_heads * spec.index_head_dim * context)
    return _pass(spec, hw, p, batch, batch * spec.read_bytes(context, p.kv), core, gpus,
                 dp_attention, batch * spec.index_bytes(context, p.kv),
                 batch * spec.state_bytes(p.state))


def prefill(spec: MoESpec, hw: HardwareSpec, p: MoEPrecision, tokens: int,
            gpus: int = 1, dp_attention: bool = False) -> Estimate:
    """Prefill one prompt of `tokens` tokens, causal attention over half the pairs."""
    if spec.attention == "gqa":
        # Causal attention over s^2 / 2 pairs, 4 x d_attn FLOP each, as in
        # roofline.prefill; a sliding layer sees about s W - W^2 / 2 pairs.
        def limited(w):
            return tokens ** 2 / 2 if tokens <= w else tokens * w - w * w / 2
        pairs = ((spec.layers - spec.sliding_layers - spec.sparse_layers - spec.linear_layers)
                 * tokens ** 2 / 2
                 + spec.sliding_layers * limited(spec.sliding_window)
                 + spec.sparse_layers * limited(spec.sparse_tokens))
        # The index scores all pairs with each of its heads (report, Eq. 12).
        core = (4 * pairs * spec.d_attn
                + spec.sparse_layers * spec.index_heads * spec.index_dim * tokens ** 2
                + tokens * spec.linear_layers * spec.linear_flops)
    elif spec.attention == "compressed":
        # Each token reads the window and the compressed entries before it: t / ratio
        # entries at position t, up to the indexer's top k on C4 layers.
        w, k, s = spec.window, spec.index_topk, tokens
        c128 = s * min(s, w) + s * s / (2 * 128)
        c4 = s * min(s, w) + (s * s / 8 if s / 4 <= k else s * k - 2 * k * k)
        core = (4 * spec.n_heads * spec.head_dim * (spec.c4_layers * c4 + spec.c128_layers * c128)
                + spec.c4_layers * spec.index_heads * spec.index_head_dim * s * s / 4)
    else:
        # Causal pairs, s^2 / 2, or about s k - k^2 / 2 when DSA keeps the top k;
        # the indexer scores all s^2 / 2 pairs with each of its heads.
        k = spec.index_topk
        pairs = tokens ** 2 / 2 if not k or tokens <= k else tokens * k - k * k / 2
        core = (2 * pairs * spec.layers * spec.n_heads * (spec.qk_nope + spec.qk_rope + spec.v_head)
                + spec.layers * spec.index_heads * spec.index_head_dim * tokens ** 2)
    # Every layer writes the prompt's keys and values once.
    return _pass(spec, hw, p, tokens, spec.write_bytes(tokens, p.kv), core, gpus, dp_attention,
                 spec.index_bytes(tokens, p.kv), spec.state_bytes(p.state),
                 head_tokens=1)


def weight_bytes_per_gpu(spec: MoESpec, p: MoEPrecision, gpus: int = 1,
                         dp_attention: bool = False, framework: str = "vllm",
                         vision: tuple[int, str] | None = None) -> float:
    """Weights held by each GPU, as `framework` loads them.

    The output head is split across GPUs. With vLLM and SGLang, the BF16 input embedding is split across the GPUs that
    share attention (all of them, or one with data-parallel attention), a head
    tied to the embedding adds no matrix of its own, and the vision weights the engine loads are added. Other engines
    hold the embedding whole on each GPU and count a tied head as a second matrix. `vision`, (parameters, layout),
    gives the BF16 vision weights a run's engine held, split across the GPUs that share attention, whole on each,
    or none; it replaces the rule by engine.
    """
    loaded = rules.weights_as_loaded(framework)
    table = spec.vocab * spec.d_model
    head = 0.0 if loaded and getattr(spec, "tied_head", False) else table * p.lm_head / gpus
    # The engines split the embedding over the attention tensor-parallel group, which data-parallel attention
    # reduces to one GPU.
    embedding = table * 2 / (gpus if loaded and not dp_attention else 1)
    params, layout = vision or (rules.NONTEXT.get(spec.name, (0, "split")) if loaded else (0, "split"))
    nontext = 0.0 if layout == "none" else params * 2 / (gpus if layout == "split" and not dp_attention else 1)
    return (spec.layers * (spec.attn_proj_params * p.attn_proj + spec.o_proj_params * p.o_proj)
            * (1 if dp_attention else 1 / gpus)
            + (spec.dense_layers * spec.dense_ffn_params * (p.dense_ffn or p.ffn)
               + spec.moe_layers * (spec.n_routed * p.ffn + spec.n_shared * (p.shared or p.ffn)) * spec.expert_params)
            / gpus
            + head + embedding + nontext)


def max_batch_by_kv(spec: MoESpec, hw: HardwareSpec, p: MoEPrecision, context: float,
                    gpus: int = 1, dp_attention: bool = False,
                    mem_fraction: float = 0.85, of_free: bool = False, reserve: float = 0.0,
                    framework: str = "vllm", vision: tuple[int, str] | None = None) -> float:
    """Requests whose latent cache fits beside the weights on every GPU.

    With `of_free` the fraction applies to the memory left after the weights,
    as in TensorRT-LLM; otherwise to total memory, as in vLLM and SGLang. `reserve` is memory per GPU the engine
    keeps beside weights and cache, for activations and CUDA graphs.
    """
    weights = weight_bytes_per_gpu(spec, p, gpus, dp_attention, framework, vision)
    free = ((hw.mem_bytes - weights) * mem_fraction if of_free
            else hw.mem_bytes * mem_fraction - weights - reserve)
    per_request = (spec.cache_bytes(context, p.kv) / _kv_split(spec, gpus, dp_attention)
                   + spec.index_bytes(context, p.kv) / (gpus if dp_attention else 1)
                   + spec.state_bytes(p.state) / gpus)
    return max(free, 0) / per_request
