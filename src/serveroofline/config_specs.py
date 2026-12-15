"""Model specifications read from a Hugging Face config.json.

Builds the grouped-query spec the frozen estimators already use for dense models (as for Qwen3.5-9B and the Qwen3
series), so a new model needs no hand-written constants. Supported designs are dense feed-forward layers with
grouped-query or multi-head attention, sliding-window layers listed in `layer_types`, Qwen3.5's Gated DeltaNet
linear-attention layers, and Nemotron-H's hybrid of Mamba-2, attention and feed-forward blocks. Anything else raises
an error instead of being guessed.
"""
from dataclasses import dataclass

from .specs import GQAMoESpec


@dataclass(frozen=True)
class TiedGQAMoESpec(GQAMoESpec):
    """Grouped-query spec whose output head shares the input embedding's weights."""

    tied_head = True

    @property
    def total_params(self) -> int:
        return super().total_params - self.vocab * self.d_model


@dataclass(frozen=True)
class NemotronHSpec(GQAMoESpec):
    """Nemotron-H: each of its `layers` blocks is one of attention, Mamba-2 or a feed-forward MLP.

    Mapped onto the grouped-query spec. The `linear_layers` are the blocks without attention (Mamba-2 and MLP), so
    only `layers - linear_layers` blocks keep a key-value cache; `dense_layers` are the MLP blocks. Projections are
    averaged over all blocks, as the spec expects. Mamba-2 follows Dao and Gu (ICML 2024): per head, the state is a
    head_dim x state_size matrix updated as h = a h + x B^T with a scalar decay a, and read as y = h C. Per token and
    head that is 5 x head_dim x state_size FLOP (the decay, the outer product and its addition, and the contraction
    with C), derived here. As in vLLM 0.32.0, the state is (heads, head_dim, state_size) in the SSM cache dtype, which
    vLLM sets to float32 for Nemotron-H, and the convolution keeps conv_kernel - 1 earlier inputs of the
    intermediate_size + 2 x n_groups x state_size channels, in the model dtype. The input projection produces x, the
    gate z, B, C and one dt per head; the output projection follows the gated norm. The MLP is up and down
    projections with a squared ReLU. Communication counts two exchanges per block, twice what Nemotron-H needs, which
    matters only on more than one GPU.
    """

    attn_layers: int = 0
    mamba_layers: int = 0
    mamba_heads: int = 0
    mamba_head_dim: int = 0
    ssm_state: int = 0
    n_groups: int = 0
    conv_kernel: int = 0

    @property
    def mamba_inner(self) -> int:
        return self.mamba_heads * self.mamba_head_dim

    @property
    def mamba_conv_dim(self) -> int:
        return self.mamba_inner + 2 * self.n_groups * self.ssm_state

    @property
    def attn_proj_params(self) -> int:
        attn = self.d_model * (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        mamba = self.d_model * (2 * self.mamba_inner + 2 * self.n_groups * self.ssm_state + self.mamba_heads)
        return (self.attn_layers * attn + self.mamba_layers * mamba) / self.layers

    @property
    def o_proj_params(self) -> int:
        return (self.attn_layers * self.n_heads * self.head_dim + self.mamba_layers * self.mamba_inner) \
            * self.d_model / self.layers

    @property
    def dense_ffn_params(self) -> int:
        return 2 * self.d_model * self.d_ff_dense

    @property
    def kv_elems_per_token(self) -> int:
        return self.attn_layers * 2 * self.n_kv_heads * self.head_dim

    def state_bytes(self, dtype_bytes: float) -> float:
        """Mamba-2 state of one request: the SSM state in its own dtype, the convolution state in BF16."""
        return self.mamba_layers * (self.mamba_heads * self.mamba_head_dim * self.ssm_state * dtype_bytes
                                    + (self.conv_kernel - 1) * self.mamba_conv_dim * 2)


def _nemotron_h(c: dict, name: str) -> NemotronHSpec:
    pattern = c["hybrid_override_pattern"]
    if len(pattern) != c["num_hidden_layers"] or set(pattern) - set("M*-"):
        raise NotImplementedError(f"{name}: block pattern {pattern} is not modelled")
    attn, mamba, mlp = pattern.count("*"), pattern.count("M"), pattern.count("-")
    heads, head_dim, state = c["mamba_num_heads"], c["mamba_head_dim"], c["ssm_state_size"]
    return NemotronHSpec(
        name=name, layers=len(pattern), d_model=c["hidden_size"], n_heads=c["num_attention_heads"],
        n_kv_heads=c["num_key_value_heads"], head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
        vocab=c["vocab_size"], d_ff_expert=1, n_routed=1, k_active=0, dense_layers=mlp,
        d_ff_dense=c["intermediate_size"], linear_layers=mamba + mlp,
        linear_flops=mamba * 5 * heads * head_dim * state / (mamba + mlp),
        attn_layers=attn, mamba_layers=mamba, mamba_heads=heads, mamba_head_dim=head_dim, ssm_state=state,
        n_groups=c["n_groups"], conv_kernel=c["conv_kernel"])


SUPPORTED = {"LlamaForCausalLM", "GraniteForCausalLM", "Qwen3ForCausalLM", "Olmo3ForCausalLM",
             "Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"}


def spec_from_config(config: dict, name: str) -> GQAMoESpec:
    """The spec of a dense model, read from its config.json. Multimodal checkpoints are read for their text model."""
    arch = (config.get("architectures") or [""])[0]
    if arch == "NemotronHForCausalLM":
        if config.get("mamba_ssm_cache_dtype", "float32") != "float32" or config.get("num_experts") \
                or config.get("n_routed_experts"):
            raise NotImplementedError(f"{name}: this Nemotron-H variant is not modelled")
        return _nemotron_h(config, name)
    if arch not in SUPPORTED:
        raise NotImplementedError(
            f"{name}: architecture {arch} is not modelled; supported architectures are {', '.join(sorted(SUPPORTED))} "
            "and NemotronHForCausalLM, without mixture-of-experts layers")
    c = config.get("text_config", config)
    for key in ("num_experts", "num_local_experts", "n_routed_experts", "hybrid_override_pattern"):
        if c.get(key):
            raise NotImplementedError(f"{name}: {key} is not modelled by this reader")
    layers = c["num_hidden_layers"]
    head_dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    types = c.get("layer_types") or ["full_attention"] * layers
    if len(types) != layers or set(types) - {"full_attention", "sliding_attention", "linear_attention"}:
        raise NotImplementedError(f"{name}: layer types {sorted(set(types))} are not modelled")
    sliding, linear = types.count("sliding_attention"), types.count("linear_attention")
    kw = dict(name=name, layers=layers, d_model=c["hidden_size"], n_heads=c["num_attention_heads"],
              n_kv_heads=c.get("num_key_value_heads") or c["num_attention_heads"], head_dim=head_dim,
              vocab=c["vocab_size"], d_ff_expert=1, n_routed=1, k_active=0, dense_layers=layers,
              d_ff_dense=c["intermediate_size"])
    if sliding:
        kw.update(sliding_layers=sliding, sliding_window=c["sliding_window"])
    if linear:
        # Gated DeltaNet, as in the Qwen3.5-9B spec: the temporal state is one value-head-by-key-head matrix per
        # value head; the convolution keeps kernel - 1 earlier inputs of the query, key and value streams; the
        # projections are in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj.
        nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        key_dim, value_dim = nk * dk, nv * dv
        conv_dim = 2 * key_dim + value_dim
        kw.update(linear_layers=linear, linear_state_elems=nv * dk * dv,
                  linear_conv_elems=(c["linear_conv_kernel_dim"] - 1) * conv_dim,
                  linear_flops=4 * 2 * nv * dk * dv,
                  linear_params=c["hidden_size"] * (conv_dim + value_dim + 2 * nv + value_dim))
    if c.get("attn_output_gate"):
        kw.update(query_gate=2)
    tied = config.get("tie_word_embeddings", c.get("tie_word_embeddings", False))
    return (TiedGQAMoESpec if tied else GQAMoESpec)(**kw)
