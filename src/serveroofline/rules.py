"""The compute peak for each precision of weights, and the weights each engine holds in memory.

Each group of weights computes at the peak without sparsity that the GPU publishes for the precision of that group,
or for the next wider precision the GPU supports. With vLLM and SGLang, the weights held on each GPU are those the
engine loads. The sources are listed in docs/hardware_sources.md.
"""

# Architectures whose tensor units multiply FP8 values, and those without them.
FP8_UNITS = {"ada", "hopper", "blackwell", "cdna3", "cdna4", "custom_fp8"}
NO_FP8_UNITS = {"ampere", "custom_no_fp8"}
# FP4 weights on these architectures are widened to FP8 before the product, and on these to BF16.
FP4_AS_FP8 = {"hopper", "cdna3", "custom_fp8"}
FP4_AS_BF16 = {"custom_no_fp8"}
LABELS = ("bf16", "fp8", "fp4", "int4")


def peak(hw, label: str) -> float:
    """Compute peak without sparsity, in FLOP per second, for products with weights of precision `label`.

    A precision the GPU publishes no peak for takes the next wider one it does publish. INT4 has no published peak
    on any GPU and reads as FP8. Raises for a precision and GPU that the table of sources does not cover.
    """
    if label not in LABELS:
        raise ValueError(f"unknown precision label {label!r}")
    if hw.peak_flops_bf16 is None:
        raise ValueError(f"{hw.name} has no BF16 peak")
    if label == "bf16":
        return hw.peak_flops_bf16
    if hw.arch in NO_FP8_UNITS and label in ("fp8", "int4"):
        return hw.peak_flops_bf16
    if hw.arch in FP8_UNITS and label in ("fp8", "int4"):
        return hw.peak_flops_fp8
    if label == "fp4":
        if hw.peak_flops_fp4 is not None:
            return hw.peak_flops_fp4
        if hw.arch in FP4_AS_FP8:
            return hw.peak_flops_fp8
        if hw.arch in FP4_AS_BF16:
            return hw.peak_flops_bf16
    raise ValueError(f"no peak is listed for {label} weights on {hw.name} (architecture {hw.arch or 'not set'})")


def feature_peak(hw) -> float:
    """The GPU's compute peak as the learned models and the scaling baselines read it: the BF16 peak."""
    if hw.peak_flops_bf16 is None:
        raise ValueError(f"{hw.name} has no BF16 peak")
    return hw.peak_flops_bf16


# Weights outside the text model that the engine loads, from each checkpoint's safetensors headers: parameters, and
# whether tensor parallelism splits them across GPUs or holds them whole on each one. They are BF16.
NONTEXT = {"Qwen3.5-9B": (456_010_480, "split"), "Qwen3.6-35B-A3B": (446_571_248, "split"),
           "Gemma-4-26B-A4B": (572_794_416, "whole")}
# Engines whose loading code the weight rules were read from.
WEIGHT_RULE_ENGINES = {"vllm", "sglang"}


def weights_as_loaded(framework: str) -> bool:
    """Whether the weights held in memory follow the engine's loading code: true for vLLM and SGLang."""
    return framework in WEIGHT_RULE_ENGINES
