"""GPUs of batch 3.

H200 SXM and B200 are `specs.H200` and `specs.B200`, as in training. Memory is the size the driver reports.
Every GPU here has FP8 units, so, as for the L40S and RTX PRO 6000, the dense FP8 peak is the peak the roofline uses.
Links follow the L40S convention, the PCIe x16 total across both directions: 64 GB/s for Gen4 and 128 GB/s for the
RTX 5090's Gen5; every run is on one GPU.

Sources, retrieved 2026-11-07:
- RTX 4090: NVIDIA Ada GPU Architecture whitepaper, Appendix A, Table 2: 1008 GB/sec; peak FP8 tensor
  330.3 TFLOPS dense with FP32 accumulate (660.6 with FP16 accumulate); peak BF16 tensor 165.2 TFLOPS dense, listed
  with FP32 accumulate only. The FP32-accumulate figures are used, since vLLM accumulates in FP32: cuBLAS runs BF16
  matrix products only with FP32 compute, and vLLM's FP8 kernels for this GPU (sm89) use a float accumulator.
  GeForce GPUs run FP32 accumulation at half the FP16-accumulate rate. Announced 20 September 2022
  (NVIDIA press release "Introduces New Era of Neural Rendering With GeForce RTX 40 Series"), 24 GB GDDR6X.
- L4: NVIDIA L4 product page and the whitepaper, Appendix D, Table 5: 24 GB GDDR6, 300 GB/s; FP8 242 and BF16
  121 TFLOPS dense ("485" and "242" with sparsity). Announced 21 March 2023 (NVIDIA press release "NVIDIA Launches
  Inference Platforms for Large Language Models and Generative AI Workloads").
- RTX 5090: NVIDIA RTX Blackwell GPU Architecture whitepaper, Appendix A, Table 3: 32 GB GDDR7 at 28 Gbps,
  1792 GB/sec; peak FP8 tensor 419 TFLOPS dense with FP32 accumulate (838 with FP16 accumulate); peak BF16 tensor
  209.5 TFLOPS dense, listed with FP32 accumulate only. The FP32-accumulate figures are used, as for the RTX 4090;
  vLLM's FP8 kernels for this GPU (sm120) also use a float accumulator. Announced 6 January 2025 (NVIDIA press release "NVIDIA Blackwell GeForce RTX 50 Series Opens New
  World of AI Computer Graphics").
"""
from .specs import B200, H200, GQAMoESpec, HardwareSpec

MIB = 2 ** 20

RTX_4090 = HardwareSpec(name="RTX 4090", mem_bytes=24564 * MIB, mem_bw=1008e9, peak_flops_fp8=330.3e12,
                        peak_flops_bf16=165.2e12, link_bw=64e9, vendor="nvidia", arch="ada")
L4 = HardwareSpec(name="L4", mem_bytes=23034 * MIB, mem_bw=300e9, peak_flops_fp8=242e12, peak_flops_bf16=121e12,
                  link_bw=64e9, vendor="nvidia", arch="ada")
RTX_5090 = HardwareSpec(name="RTX 5090", mem_bytes=32607 * MIB, mem_bw=1792e9, peak_flops_fp8=419e12,
                        peak_flops_bf16=209.5e12, link_bw=128e9, vendor="nvidia", arch="blackwell")

GPUS = {"rtx4090": RTX_4090, "l4": L4, "rtx5090": RTX_5090, "h200": H200, "b200": B200}
# Most similar GPU measured with our runner: same architecture, then nearest memory bandwidth.
SIBLING = {"rtx4090": "l40s", "l4": "l40s", "rtx5090": "rtx6000pro", "h200": "h100", "b200": "rtx6000pro"}
MEMORY_TYPE = {"rtx4090": "GDDR6X", "l4": "GDDR6", "rtx5090": "GDDR7"}
RELEASE_YEAR = {"rtx4090": 2022, "l4": 2023, "rtx5090": 2025}

# Qwen/Qwen3.6-35B-A3B at revision 345d467, the text model of a multimodal checkpoint, served text-only as Qwen3.5-9B
# is. Its config.json and model card agree: 40 layers in 10 groups of three Gated DeltaNet layers and one gated
# attention layer, hidden size 2048, 16 query and 2 key-value heads of 256, 32 value and 16 query-key linear heads of
# 128, 256 experts of 512 with 8 routed and 1 shared. Same architecture class as Qwen3.5-397B-A17B in training
# (Qwen3_5MoeForConditionalGeneration), and specified the same way as `specs.QWEN3_5`. Its safetensors headers hold
# 34,660,610,688 text, 446,571,248 vision and 844,640,768 multi-token-prediction parameters; this spec counts
# 34,638,397,440, the difference being routers, convolution weights and norms. Vision and multi-token prediction are
# not counted, as for Qwen3.5-397B.
QWEN3_6_35B = GQAMoESpec(
    name="Qwen3.6-35B-A3B", layers=40, d_model=2048, n_heads=16, n_kv_heads=2, head_dim=256, vocab=248320,
    d_ff_expert=512, n_routed=256, k_active=8, n_shared=1, query_gate=2,
    linear_layers=30, linear_state_elems=32 * 128 * 128, linear_conv_elems=3 * 8192,
    linear_flops=4 * 2 * 32 * 128 * 128, linear_params=2048 * (2 * 2048 + 2 * 4096 + 64) + 4096 * 2048)
MODELS = {"qwen36_35b": QWEN3_6_35B}
REVISIONS = {"Qwen/Qwen3.6-35B-A3B": "345d467b117d1fd5eda9b879a5988de9ae5f47a7"}
