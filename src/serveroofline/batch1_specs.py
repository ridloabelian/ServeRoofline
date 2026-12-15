"""GPUs and models of batch 1.

GPU figures are from NVIDIA datasheets, and models from their config.json and safetensors headers.
The A100 and RTX A6000 have no FP8 units: `rules.peak` runs FP8 weights on them at the BF16 peak, and their FP8 field
holds twice the dense BF16 peak only for the adapted WattGPU baseline, which reads that field.
"""
from dataclasses import dataclass, replace

from .specs import GQAMoESpec, HardwareSpec

# A100 80GB datasheet, 2,039 GB/s, BF16 312 TF dense, NVLink 600 GB/s. Memory as the driver reports it.
A100 = HardwareSpec(name="A100 80GB", mem_bytes=81920 * 2 ** 20, mem_bw=2039e9, peak_flops_fp8=2 * 312e12,
                    peak_flops_bf16=312e12, link_bw=600e9, vendor="nvidia", arch="ampere")
# RTX A6000 datasheet, 768 GB/s. Its 309.7 TF tensor figure is given with sparsity, so the dense BF16 peak is half,
# 154.8 TF: 336 tensor cores at 1.8 GHz, each 256 FLOP per clock on this chip (GA102), half the A100's per core. The A40,
# the same chip at 1.74 GHz, lists 149.7 TF dense.
# Set `link_bw` from the measured topology with `with_link`.
RTX_A6000 = HardwareSpec(name="RTX A6000", mem_bytes=49140 * 2 ** 20, mem_bw=768e9, peak_flops_fp8=2 * 154.8e12,
                         peak_flops_bf16=154.8e12, link_bw=None, vendor="nvidia", arch="ampere")

# RTX PRO 6000 Blackwell Server Edition, Lenovo product guide LP2263: 96 GB GDDR7, up to 1,597 GB/s, PCIe 5.0 x16,
# no NVLink, BF16 1 PFLOPS and FP8 2 PFLOPS peak. Those peaks match the 2:4 sparse figures that third-party sheets
# give, so the dense peaks are half, FP8 1,000 TF and BF16 500 TF. This GPU has FP8 units, so no doubling is
# needed. Memory as the driver reports it. The link is PCIe 5.0 x16, 126 GB/s in total across both directions, on the
# same convention as the RTX A6000. It adds no communication time at one GPU, but the learned correction reads it.
RTX_PRO_6000 = HardwareSpec(name="RTX PRO 6000 Blackwell Server Edition", mem_bytes=97887 * 2 ** 20, mem_bw=1597e9,
                            peak_flops_fp8=1000e12, peak_flops_bf16=500e12, link_bw=126e9, vendor="nvidia",
                            arch="blackwell")

def with_link(hw: HardwareSpec, link_bw: float) -> HardwareSpec:
    return replace(hw, link_bw=link_bw)


def true_peak(hw: HardwareSpec) -> HardwareSpec:
    """The sensitivity check, with the dense BF16 peak in place of the doubled value."""
    return replace(hw, peak_flops_fp8=hw.peak_flops_bf16)


# Dense feed-forward layers, with 24 linear and 8 full-attention layers. `n_routed` of 1 with `k_active`
# of 0 means no experts. Linear projections are in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj.
QWEN3_5_9B = GQAMoESpec(
    name="Qwen3.5-9B", layers=32, d_model=4096, n_heads=16, n_kv_heads=4, head_dim=256, vocab=248320,
    d_ff_expert=1, n_routed=1, k_active=0, dense_layers=32, d_ff_dense=12288, query_gate=2,
    linear_layers=24, linear_state_elems=32 * 128 * 128, linear_conv_elems=3 * 8192,
    linear_flops=4 * 2 * 32 * 128 * 128, linear_params=4096 * (8192 + 4096 + 64 + 4096))


@dataclass(frozen=True)
class Gemma4Spec(GQAMoESpec):
    """Gemma 4, with a dense block and experts in every layer and tied embeddings.

    `sliding_layers` have keys and values of `n_kv_heads` x `head_dim`. The other `full_layers` attend to
    the whole context with `full_heads` query heads of `full_head_dim`, and with `full_kv_heads` heads
    whose single projection serves as both key and value.
    """

    full_layers: int = 0
    full_heads: int = 0
    full_head_dim: int = 0
    full_kv_heads: int = 0
    tied_head = True  # one matrix serves as embedding and output head

    @property
    def moe_layers(self) -> int:
        return self.layers

    @property
    def attn_proj_params(self) -> float:
        sliding = self.d_model * (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        full = self.d_model * (self.full_heads + self.full_kv_heads) * self.full_head_dim
        return (self.sliding_layers * sliding + self.full_layers * full) / self.layers

    @property
    def o_proj_params(self) -> float:
        return (self.sliding_layers * self.n_heads * self.head_dim
                + self.full_layers * self.full_heads * self.full_head_dim) * self.d_model / self.layers

    @property
    def total_params(self) -> float:
        # One tied matrix serves as embedding and output head.
        return super().total_params - self.vocab * self.d_model

    def _full_kv(self) -> int:
        return self.full_kv_heads * self.full_head_dim

    @property
    def kv_elems_per_token(self) -> float:
        return self.sliding_layers * 2 * self.n_kv_heads * self.head_dim + self.full_layers * self._full_kv()

    def attended(self, context: float) -> float:
        # In units of `d_attn`, so a full layer counts its wider heads.
        return (self.sliding_layers * min(context, self.sliding_window)
                + self.full_layers * context * self.full_heads * self.full_head_dim / self.d_attn)

    def cached_elems(self, context: float) -> float:
        return (self.sliding_layers * min(context, self.sliding_window) * 2 * self.n_kv_heads * self.head_dim
                + self.full_layers * context * self._full_kv())

    def read_bytes(self, context: float, kv: float) -> float:
        return self.cached_elems(context) * kv

    def write_bytes(self, tokens: float, kv: float) -> float:
        return tokens * self.kv_elems_per_token * kv


GEMMA4_26B = Gemma4Spec(
    name="Gemma-4-26B-A4B", layers=30, d_model=2816, n_heads=16, n_kv_heads=8, head_dim=256, vocab=262144,
    d_ff_expert=704, n_routed=128, k_active=8, dense_layers=30, d_ff_dense=2112, sliding_window=1024,
    sliding_layers=25, full_layers=5, full_heads=16, full_head_dim=512, full_kv_heads=2)

# Text parameters from the safetensors headers, without vision and speculative-decoding layers.
SAFETENSORS_TEXT_PARAMS = {"Qwen3.5-9B": 8953803264, "Gemma-4-26B-A4B": 25233141790}
