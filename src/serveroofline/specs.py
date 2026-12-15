"""Model and hardware descriptions used by the roofline estimator."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelSpec:
    """Dense decoder-only transformer with grouped-query attention."""

    name: str
    layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab: int

    @property
    def d_attn(self) -> int:
        """Width of the concatenated attention heads."""
        return self.n_heads * self.head_dim

    @property
    def block_matmul_params(self) -> int:
        """Weights in the matmuls of one transformer block."""
        q = self.d_model * self.d_attn
        kv = 2 * self.d_model * self.n_kv_heads * self.head_dim
        o = self.d_attn * self.d_model
        mlp = 3 * self.d_model * self.d_ff  # gate, up and down projections
        return q + kv + o + mlp

    @property
    def lm_head_params(self) -> int:
        return self.vocab * self.d_model

    @property
    def total_params(self) -> int:
        """Block matmuls plus untied input embedding and output head.

        Norm weights are omitted, they are a negligible share.
        """
        return (self.layers * self.block_matmul_params
                + self.lm_head_params          # output head
                + self.vocab * self.d_model)   # input embedding

    @property
    def kv_elems_per_token(self) -> int:
        """Key and value elements stored per token, over all layers."""
        return 2 * self.layers * self.n_kv_heads * self.head_dim


@dataclass(frozen=True)
class HardwareSpec:
    """One accelerator. Compute peaks are dense, in FLOP per second.

    `link_bw` is the per-GPU bandwidth used in the all-reduce time, taken as
    the vendor's GPU-to-GPU figure. Vendors do not state it in the same way
    (aggregate or per direction), so the communication efficiency factor
    absorbs the difference.
    """

    name: str
    mem_bytes: float
    mem_bw: float            # bytes per second
    peak_flops_fp8: float
    peak_flops_bf16: float | None = None
    link_bw: float | None = None
    vendor: str = ""
    arch: str = ""                        # GPU architecture, which decides the precisions its tensor units multiply
    peak_flops_fp4: float | None = None   # peak for 4-bit floating-point weights, where the vendor publishes one

    @property
    def ridge_fp8(self) -> float:
        """FLOP per byte where the roofline turns from memory to compute bound."""
        return self.peak_flops_fp8 / self.mem_bw


# Architecture from the model's config.json (Llama 3.3 70B Instruct).
LLAMA_3_3_70B = ModelSpec(
    name="Llama-3.3-70B-Instruct",
    layers=80, d_model=8192, n_heads=64, n_kv_heads=8, head_dim=128,
    d_ff=28672, vocab=128256,
)

# NVIDIA H200 SXM product page, retrieved 2026-10-28. The page lists
# 141 GB, 4.8 TB/s, FP8 3,958 TFLOPS and BF16 1,979 TFLOPS, with the
# tensor core figures marked "with sparsity". Dense peaks are half of these,
# as NVIDIA states on its DGX B200 page ("Dense performance is 1/2 sparse spec
# shown"). The page marks the specifications as preliminary.
H200 = HardwareSpec(
    name="H200 SXM",
    mem_bytes=141e9,
    mem_bw=4.8e12,
    peak_flops_fp8=3958e12 / 2,
    peak_flops_bf16=1979e12 / 2,
    link_bw=900e9,
    vendor="nvidia",
    arch="hopper",
)

# The figures below and their sources are listed in docs/hardware_sources.md.
H100 = HardwareSpec(name="H100 SXM", mem_bytes=80e9, mem_bw=3.35e12,
                    peak_flops_fp8=3958e12 / 2, peak_flops_bf16=1979e12 / 2,
                    link_bw=900e9, vendor="nvidia", arch="hopper")
# DGX B200 totals divided by 8. Bandwidth is between 7.7 and 8 TB/s. The BF16 and FP4 peaks are from NVIDIA's HGX
# page, 36 PFLOPS with sparsity and 72 PFLOPS without it for eight GPUs.
B200 = HardwareSpec(name="B200", mem_bytes=180e9, mem_bw=8e12,
                    peak_flops_fp8=72e15 / 2 / 8, peak_flops_bf16=36e15 / 2 / 8, link_bw=14.4e12 / 8,
                    vendor="nvidia", arch="blackwell", peak_flops_fp4=72e15 / 8)
# AMD lists dense peaks directly. Link bandwidth is the links to the other 7
# GPUs of an 8-GPU platform times the per-link figure.
MI300X = HardwareSpec(name="MI300X", mem_bytes=192e9, mem_bw=5.3e12,
                      peak_flops_fp8=2614.9e12, peak_flops_bf16=1307.4e12,
                      link_bw=7 * 128e9, vendor="amd", arch="cdna3")
MI325X = HardwareSpec(name="MI325X", mem_bytes=256e9, mem_bw=6e12,
                      peak_flops_fp8=2614.9e12, peak_flops_bf16=1307.4e12,
                      link_bw=7 * 128e9, vendor="amd", arch="cdna3")
MI355X = HardwareSpec(name="MI355X", mem_bytes=288e9, mem_bw=8e12,
                      peak_flops_fp8=5e15, peak_flops_bf16=2.5e15,
                      link_bw=7 * 144e9, vendor="amd", arch="cdna4", peak_flops_fp4=10e15)

# Memory in bytes as the engines see it, not the datasheet figure, whose unit
# varies by vendor and product. NVIDIA totals are the driver-reported totals
# in MiB recorded in InferenceX server logs (data/raw/gpu_memory, not stored in this repository). AMD totals
# are the "VRAM (GiB)" column of AMD's GPU specifications page. See
# docs/hardware_sources.md.
MEMORY_MIB = {"h100": 81559, "h200": 143771, "b200": 183359, "b300": 275040,
              "mi300x": 192 * 1024, "mi325x": 256 * 1024, "mi355x": 288 * 1024}
# Held-out GPU. DGX B300 FP8 total divided by 8 and halved for dense, as for
# B200; 8 TB/s and 1.8 TB/s from NVIDIA's Blackwell Ultra technical blog.
# The BF16 and FP4 peaks are from NVIDIA's HGX page, 36 PFLOPS with sparsity and 108 PFLOPS without it for eight GPUs.
B300 = HardwareSpec(name="B300", mem_bytes=0, mem_bw=8e12,
                    peak_flops_fp8=72e15 / 2 / 8, peak_flops_bf16=36e15 / 2 / 8, link_bw=14.4e12 / 8,
                    vendor="nvidia", arch="blackwell", peak_flops_fp4=108e15 / 8)
H100, H200, B200, B300, MI300X, MI325X, MI355X = (
    replace(g, mem_bytes=MEMORY_MIB[k] * 2 ** 20) for k, g in
    zip(("h100", "h200", "b200", "b300", "mi300x", "mi325x", "mi355x"),
        (H100, H200, B200, B300, MI300X, MI325X, MI355X)))

HARDWARE = {"h100": H100, "h200": H200, "b200": B200, "b300": B300,
            "mi300x": MI300X, "mi325x": MI325X, "mi355x": MI355X}


@dataclass(frozen=True)
class MoESpec:
    """Mixture-of-experts decoder with multi-head latent attention (MLA).

    Follows the DeepSeek-V3 technical report (Sections 2.1 and 4.2). The first
    `dense_layers` layers use a dense feed-forward block, the rest use
    `n_shared` shared and `n_routed` routed experts, `k_active` routed experts
    per token. Only the compressed latent (kv_lora) and the decoupled RoPE key
    (qk_rope) are cached per token and layer.
    """

    name: str
    layers: int
    d_model: int
    n_heads: int
    vocab: int
    dense_layers: int
    d_ff_dense: int
    d_ff_expert: int
    n_routed: int
    n_shared: int
    k_active: int
    q_lora: int
    kv_lora: int
    qk_nope: int
    qk_rope: int
    v_head: int
    # DeepSeek sparse attention (DSA): a lightning indexer of `index_heads`
    # heads of `index_head_dim` scores every earlier token, and attention reads
    # only the `index_topk` best. Zero means dense MLA.
    index_heads: int = 0
    index_head_dim: int = 0
    index_topk: int = 0

    @property
    def moe_layers(self) -> int:
        return self.layers - self.dense_layers

    @property
    def attn_proj_params(self) -> int:
        """Query and key-value projections of one MLA layer, without the output projection."""
        h, d = self.n_heads, self.d_model
        q = d * self.q_lora + self.q_lora * h * (self.qk_nope + self.qk_rope)
        kv = d * (self.kv_lora + self.qk_rope) + self.kv_lora * h * (self.qk_nope + self.v_head)
        return q + kv + self.index_params

    @property
    def o_proj_params(self) -> int:
        return self.n_heads * self.v_head * self.d_model

    @property
    def expert_params(self) -> int:
        """One expert, gate, up and down projections."""
        return 3 * self.d_model * self.d_ff_expert

    @property
    def dense_ffn_params(self) -> int:
        return 3 * self.d_model * self.d_ff_dense

    @property
    def total_params(self) -> int:
        return (self.layers * (self.attn_proj_params + self.o_proj_params)
                + self.dense_layers * self.dense_ffn_params
                + self.moe_layers * (self.n_routed + self.n_shared) * self.expert_params
                + 2 * self.vocab * self.d_model)  # input embedding and output head

    @property
    def active_params(self) -> int:
        """Parameters used per token, counting the output head but not the embedding."""
        return (self.layers * (self.attn_proj_params + self.o_proj_params)
                + self.dense_layers * self.dense_ffn_params
                + self.moe_layers * (self.k_active + self.n_shared) * self.expert_params
                + self.vocab * self.d_model)

    @property
    def kv_elems_per_token(self) -> int:
        return self.layers * (self.kv_lora + self.qk_rope)

    def cached_elems(self, context: float) -> float:
        """Cached elements of one request holding `context` tokens."""
        return context * self.kv_elems_per_token

    @property
    def index_params(self) -> int:
        """Indexer projections of one layer: queries from the query latent,
        one shared key and per-head weights from the hidden state."""
        if not self.index_heads:
            return 0
        return (self.q_lora * self.index_heads * self.index_head_dim
                + self.d_model * (self.index_head_dim + self.index_heads))

    @property
    def index_bytes_per_token(self) -> float:
        """Indexer key cache, FP8 values plus one FP32 scale per 128
        (SGLang DSATokenToKVPool: index_head_dim + index_head_dim // 128 * 4)."""
        if not self.index_heads:
            return 0
        return self.layers * (self.index_head_dim + self.index_head_dim // 128 * 4)

    def attended(self, context: float) -> float:
        """Latent positions attention reads per layer."""
        return min(context, self.index_topk) if self.index_topk else context

    def cache_bytes(self, context: float, kv: float) -> float:
        """Memory held by one request of `context` tokens."""
        return context * (self.kv_elems_per_token * kv + self.index_bytes_per_token)

    def read_bytes(self, context: float, kv: float) -> float:
        """Cache read by one request in one decode step."""
        return (self.layers * self.attended(context) * (self.kv_lora + self.qk_rope) * kv
                + context * self.index_bytes_per_token)

    def write_bytes(self, tokens: float, kv: float) -> float:
        """Cache written by a prefill of `tokens` tokens."""
        return tokens * (self.kv_elems_per_token * kv + self.index_bytes_per_token)

    def state_bytes(self, dtype_bytes: float) -> float:
        return 0.0

    def index_bytes(self, context: float, kv: float) -> float:
        return 0.0  # DSA's indexer key is counted in cache_bytes and read_bytes

    attention = "mla"


@dataclass(frozen=True)
class GQAMoESpec:
    """Mixture-of-experts decoder with grouped-query attention.

    Every layer has `n_routed` routed experts of width `d_ff_expert`, of which
    `k_active` serve each token, plus `n_shared` shared experts. Keys and values
    are cached for `n_kv_heads` heads per layer. `sliding_layers` of the
    layers attend only to the last `sliding_window` tokens and keep only those
    in the cache.
    """

    name: str
    layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    d_ff_expert: int
    n_routed: int
    k_active: int
    n_shared: int = 0
    dense_layers: int = 0
    d_ff_dense: int = 0
    sliding_window: int = 0
    sliding_layers: int = 0
    # MiniMax sparse attention: on `sparse_layers` layers attention reads at most
    # `sparse_tokens` tokens per query, chosen by an index of `index_heads` heads
    # of `index_dim` that scans every earlier token, with one cached key per token.
    sparse_layers: int = 0
    sparse_tokens: int = 0
    index_heads: int = 0
    index_dim: int = 0
    # Hybrid linear attention: `linear_layers` layers run a Gated DeltaNet, whose
    # state for one request has a fixed size whatever the context.
    linear_layers: int = 0
    linear_state_elems: int = 0   # temporal state per layer, stored in its own dtype
    linear_conv_elems: int = 0    # convolution state per layer, in BF16
    linear_flops: int = 0         # FLOP per token and layer
    linear_params: int = 0        # projections per linear layer
    query_gate: int = 1           # query projection width factor with a gated output

    attention = "gqa"

    @property
    def moe_layers(self) -> int:
        return self.layers - self.dense_layers

    @property
    def attn_proj_params(self) -> int:
        """Query, key and value projections of one layer, averaged index projections."""
        index = (self.sparse_layers / self.layers * self.d_model
                 * self.index_dim * (self.index_heads + 1)) if self.sparse_layers else 0
        share = 1 - self.linear_layers / self.layers
        return (share * self.d_model * (self.query_gate * self.n_heads + 2 * self.n_kv_heads) * self.head_dim
                + index + self.linear_layers / self.layers * self.linear_params)

    @property
    def o_proj_params(self) -> int:
        return (1 - self.linear_layers / self.layers) * self.n_heads * self.head_dim * self.d_model

    @property
    def d_attn(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def expert_params(self) -> int:
        """One expert, gate, up and down projections."""
        return 3 * self.d_model * self.d_ff_expert

    @property
    def dense_ffn_params(self) -> int:
        return 3 * self.d_model * self.d_ff_dense

    @property
    def total_params(self) -> int:
        return (self.layers * (self.attn_proj_params + self.o_proj_params)
                + self.dense_layers * self.dense_ffn_params
                + self.moe_layers * (self.n_routed + self.n_shared) * self.expert_params
                + 2 * self.vocab * self.d_model)

    @property
    def active_params(self) -> int:
        """Parameters used per token, counting the output head but not the embedding."""
        return (self.layers * (self.attn_proj_params + self.o_proj_params)
                + self.dense_layers * self.dense_ffn_params
                + self.moe_layers * (self.k_active + self.n_shared) * self.expert_params
                + self.vocab * self.d_model)

    @property
    def kv_elems_per_token(self) -> int:
        return self.layers * 2 * self.n_kv_heads * self.head_dim

    def attended(self, context: float) -> float:
        """Tokens attended per layer, summed over layers, at this context."""
        return ((self.layers - self.sliding_layers - self.sparse_layers - self.linear_layers) * context
                + self.sliding_layers * min(context, self.sliding_window)
                + self.sparse_layers * min(context, self.sparse_tokens or context))

    def cached_elems(self, context: float) -> float:
        """Key and value elements of one request holding `context` tokens."""
        return (((self.layers - self.sliding_layers - self.linear_layers) * context
                 + self.sliding_layers * min(context, self.sliding_window))
                * 2 * self.n_kv_heads * self.head_dim)

    def index_bytes(self, context: float, kv: float) -> float:
        """Index keys of one request, one vector per token, never split by tensor parallelism."""
        return self.sparse_layers * self.index_dim * context * kv

    def cache_bytes(self, context: float, kv: float) -> float:
        return self.cached_elems(context) * kv

    def read_bytes(self, context: float, kv: float) -> float:
        return self.attended(context) * 2 * self.n_kv_heads * self.head_dim * kv

    def write_bytes(self, tokens: float, kv: float) -> float:
        return tokens * (self.layers - self.linear_layers) * 2 * self.n_kv_heads * self.head_dim * kv

    def state_bytes(self, dtype_bytes: float) -> float:
        """Linear-attention state of one request, split across GPUs with its heads."""
        return self.linear_layers * (self.linear_state_elems * dtype_bytes + self.linear_conv_elems * 2)


# From the config.json of MiniMaxAI/MiniMax-M2.5 (data/raw/model_configs). All
# 62 layers use full attention and experts; the multi-token-prediction modules
# serve speculative decoding only and are not counted.
MINIMAX_M2_5 = GQAMoESpec(
    name="MiniMax-M2.5", layers=62, d_model=3072, n_heads=48, n_kv_heads=8, head_dim=128,
    vocab=200064, d_ff_expert=1536, n_routed=256, k_active=8)


# From the config.json of deepseek-ai/DeepSeek-R1-0528, which matches the
# DeepSeek-V3 report.
DEEPSEEK_R1 = MoESpec(
    name="DeepSeek-R1-0528", layers=61, d_model=7168, n_heads=128, vocab=129280,
    dense_layers=3, d_ff_dense=18432, d_ff_expert=2048, n_routed=256, n_shared=1,
    k_active=8, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v_head=128,
)

# From the config.json of openai/gpt-oss-120b (data/raw/model_configs) and the
# model card (arXiv 2508.10925, Section 2). Layers alternate between a
# 128-token banded window and dense attention, so 18 of the 36 are sliding.
# Biases and the attention sinks are not counted.
GPT_OSS_120B = GQAMoESpec(
    name="gpt-oss-120b", layers=36, d_model=2880, n_heads=64, n_kv_heads=8, head_dim=64,
    vocab=201088, d_ff_expert=2880, n_routed=128, k_active=4,
    sliding_window=128, sliding_layers=18)

# From the config.json of zai-org/GLM-5.1, identical to zai-org/GLM-5 apart
# from the transformers version (data/raw/model_configs). MLA with a 2,048-rank
# query latent and 256-wide heads (GLM-5 report, arXiv 2602.15763, Section
# 2.1), DSA with 32 indexer heads of 128 and top 2,048 tokens, 3 dense layers
# then 256 routed experts and 1 shared per layer. The multi-token-prediction
# layer serves speculative decoding only and is not counted.
GLM_5 = MoESpec(
    name="GLM-5", layers=78, d_model=6144, n_heads=64, vocab=154880,
    dense_layers=3, d_ff_dense=12288, d_ff_expert=2048, n_routed=256, n_shared=1,
    k_active=8, q_lora=2048, kv_lora=512, qk_nope=192, qk_rope=64, v_head=256,
    index_heads=32, index_head_dim=128, index_topk=2048)

# From text_config in the config.json of moonshotai/Kimi-K2.5 (data/raw/model_configs).
# The DeepSeek-V3 design with 64 heads, 1 dense layer and 384 routed experts. The
# vision tower in the checkpoint is not counted; the benchmark sends text only.
KIMI_K2_5 = MoESpec(
    name="Kimi-K2.5", layers=61, d_model=7168, n_heads=64, vocab=163840,
    dense_layers=1, d_ff_dense=18432, d_ff_expert=2048, n_routed=384, n_shared=1,
    k_active=8, q_lora=1536, kv_lora=512, qk_nope=128, qk_rope=64, v_head=128)

# From the config.json of MiniMaxAI/MiniMax-M3 (data/raw/model_configs). MiniMax
# sparse attention (arXiv 2606.13392) on 57 of the 60 layers, top 16 blocks of 128
# tokens. The vision tower and multi-token-prediction modules are not counted.
MINIMAX_M3 = GQAMoESpec(
    name="MiniMax-M3", layers=60, d_model=6144, n_heads=64, n_kv_heads=4, head_dim=128,
    vocab=200064, d_ff_expert=3072, n_routed=128, k_active=4, n_shared=1,
    dense_layers=3, d_ff_dense=12288, sparse_layers=57, sparse_tokens=2048,
    index_heads=4, index_dim=128)

# From the config.json of Qwen/Qwen3.5-397B-A17B (data/raw/model_configs) and the
# Gated DeltaNet in Transformers v5.4.0 (data/raw/engine_sources). 45 linear and 15
# gated-attention layers. The state holds 64 value heads of 128 x 128 per layer, and
# 3 positions of the 12,288-wide convolution input. Per token a layer does 4 matrix
# products of the state size (update and output of the delta rule), derived here.
QWEN3_5 = GQAMoESpec(
    name="Qwen3.5-397B", layers=60, d_model=4096, n_heads=32, n_kv_heads=2, head_dim=256,
    vocab=248320, d_ff_expert=1024, n_routed=512, k_active=10, n_shared=1, query_gate=2,
    linear_layers=45, linear_state_elems=64 * 128 * 128, linear_conv_elems=3 * 12288,
    linear_flops=4 * 2 * 64 * 128 * 128,
    linear_params=4096 * (2 * 2048 + 2 * 8192 + 128) + 8192 * 4096)


@dataclass(frozen=True)
class CompressedMoESpec:
    """Mixture-of-experts decoder with compressed attention (DeepSeek-V4).

    Layers keep the last `window` tokens and earlier tokens compressed at one of
    two ratios. Only `c4_layers` have an indexer, which scores the compressed
    entries, and attention reads the `index_topk` best. Each layer also keeps a
    rolling compressor state per request. Layouts follow vLLM's deepseek_v4
    attention and compressor (data/raw/engine_sources).
    """

    name: str
    layers: int
    c4_layers: int
    d_model: int
    n_heads: int
    head_dim: int
    qk_rope: int
    q_lora: int
    o_lora: int
    o_groups: int
    vocab: int
    d_ff_expert: int
    n_routed: int
    n_shared: int
    k_active: int
    window: int
    hc_mult: int
    index_heads: int
    index_head_dim: int
    index_topk: int
    dense_layers: int = 0
    dense_ffn_params: int = 0

    attention = "compressed"

    @property
    def c128_layers(self) -> int:
        return self.layers - self.c4_layers

    @property
    def moe_layers(self) -> int:
        return self.layers

    @property
    def expert_params(self) -> int:
        return 3 * self.d_model * self.d_ff_expert

    @property
    def attn_proj_params(self) -> float:
        """Query, key-value, compressor, indexer and mHC parameters, per layer on average."""
        d, h = self.d_model, self.head_dim
        base = self.q_lora * self.n_heads * h + d * (self.q_lora + h)
        c128 = d * 2 * h
        c4 = (d * 4 * h + self.q_lora * self.index_heads * self.index_head_dim
              + d * self.index_heads + d * 4 * self.index_head_dim)
        # Two manifold-constrained residual mixes per layer, stored in float32.
        mhc = 2 * (2 + self.hc_mult) * self.hc_mult * self.hc_mult * d
        return base + mhc + (self.c128_layers * c128 + self.c4_layers * c4) / self.layers

    @property
    def o_proj_params(self) -> int:
        return (self.n_heads * self.head_dim // self.o_groups * self.o_groups * self.o_lora
                + self.o_groups * self.o_lora * self.d_model)

    @property
    def total_params(self) -> float:
        return (self.layers * (self.attn_proj_params + self.o_proj_params)
                + self.layers * (self.n_routed + self.n_shared) * self.expert_params
                + 2 * self.vocab * self.d_model)

    @property
    def active_params(self) -> float:
        return (self.layers * (self.attn_proj_params + self.o_proj_params)
                + self.layers * (self.k_active + self.n_shared) * self.expert_params
                + self.vocab * self.d_model)

    def _entry_bytes(self, kv: float) -> float:
        """One token's row. FP8 packs 448 + 128 bytes and an 8-byte scale."""
        return 584.0 if kv == 1.0 else (self.head_dim + self.qk_rope) * kv

    def _index_entry_bytes(self, kv: float) -> float:
        return self.index_head_dim + 4 if kv == 1.0 else self.index_head_dim * kv

    def _state_bytes_per_request(self) -> float:
        """Float32 compressor states. Holds 2 x ratio x overlap entries of
        2 x overlap x head_dim values on C4 layers, and ratio entries of
        2 x head_dim on C128 layers."""
        c4 = 8 * 4 * self.head_dim * 4
        c128 = 128 * 2 * self.head_dim * 4
        return self.c4_layers * c4 + self.c128_layers * c128

    def cached_entries(self, context: float, ratio: int) -> float:
        return min(context, self.window) + max(context - self.window, 0) / ratio

    def attended(self, context: float, ratio: int) -> float:
        """Entries attention reads per layer. The indexer limits C4 layers only."""
        compressed = max(context - self.window, 0) / ratio
        if ratio == 4:
            compressed = min(compressed, self.index_topk)
        return min(context, self.window) + compressed

    def cached_elems(self, context: float) -> float:
        return ((self.c4_layers * self.cached_entries(context, 4)
                 + self.c128_layers * self.cached_entries(context, 128))
                * (self.head_dim + self.qk_rope))

    def cache_bytes(self, context: float, kv: float) -> float:
        """Memory held by one request of `context` tokens."""
        return ((self.c4_layers * self.cached_entries(context, 4)
                 + self.c128_layers * self.cached_entries(context, 128)) * self._entry_bytes(kv)
                + self.c4_layers * context / 4 * self._index_entry_bytes(kv)
                + self._state_bytes_per_request())

    def read_bytes(self, context: float, kv: float) -> float:
        """Cache read by one request in one decode step, with one state entry per layer."""
        return ((self.c4_layers * self.attended(context, 4)
                 + self.c128_layers * self.attended(context, 128)) * self._entry_bytes(kv)
                + self.c4_layers * context / 4 * self._index_entry_bytes(kv)
                + (self.c4_layers * 4 + self.c128_layers * 2) * self.head_dim * 4)

    def write_bytes(self, tokens: float, kv: float) -> float:
        return self.cache_bytes(tokens, kv)

    def state_bytes(self, dtype_bytes: float) -> float:
        return 0.0  # Compressor states are per request, counted in cache_bytes.

    def index_bytes(self, context: float, kv: float) -> float:
        return 0.0


DEEPSEEK_V4_PRO = CompressedMoESpec(
    name="DeepSeek-V4-Pro", layers=61, c4_layers=30, d_model=7168, n_heads=128, head_dim=512,
    qk_rope=64, q_lora=1536, o_lora=1024, o_groups=16, vocab=129280, d_ff_expert=3072,
    n_routed=384, n_shared=1, k_active=6, window=128, hc_mult=4, index_heads=64,
    index_head_dim=128, index_topk=1024,
)
