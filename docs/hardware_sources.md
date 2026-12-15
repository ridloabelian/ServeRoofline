# Hardware specifications and their sources

Per-GPU figures for the InferenceX GPUs, retrieved 2026-10-29 from vendor pages, and for the GPUs of
ServeRoofline-Bench (last section). Compute figures are dense, without sparsity.

| GPU | Memory | Bandwidth | FP8 dense | BF16 dense | FP4 | GPU-to-GPU link |
|---|---|---|---|---|---|---|
| H100 SXM | 80 GB | 3.35 TB/s | 1,979 TFLOPS | 989 TFLOPS | none | NVLink 900 GB/s |
| H200 SXM | 141 GB | 4.8 TB/s | 1,979 TFLOPS | 989 TFLOPS | none | NVLink 900 GB/s |
| B200 | 180 GB | 8 TB/s | 4.5 PFLOPS | 2.25 PFLOPS | 9 PFLOPS dense | NVLink 1.8 TB/s |
| B300 | 288 GB | 8 TB/s | 4.5 PFLOPS | 2.25 PFLOPS | 13.5 PFLOPS dense | NVLink 1.8 TB/s |
| MI300X | 192 GB | 5.3 TB/s | 2,614.9 TFLOPS | 1,307.4 TFLOPS | none | 8 Infinity Fabric links, 128 GB/s each |
| MI325X | 256 GB | 6 TB/s | 2,614.9 TFLOPS | 1,307.4 TFLOPS | none | 8 Infinity Fabric links, 128 GB/s each |
| MI355X | 288 GB | 8 TB/s | 5 PFLOPS (OCP-FP8) | 2.5 PFLOPS | 10.1 PFLOPS (MXFP4) | 7 Infinity Fabric links, 144 GB/s each |

Memory in the table is the datasheet figure. The estimator uses the memory
the engines see instead, because vendors use the unit "GB" inconsistently.

| GPU | Memory used by the estimator | Source |
|---|---|---|
| H100 SXM | 81,559 MiB (85.5 x 10^9 bytes) | driver total in InferenceX run 40258062314 |
| H200 SXM | 143,771 MiB (150.8 x 10^9 bytes) | driver total in InferenceX run 39960029311 |
| B200 | 183,359 MiB (192.3 x 10^9 bytes) | driver total in InferenceX run 40535321029 |
| B300 | 275,040 MiB (288.4 x 10^9 bytes) | driver total in InferenceX run 40285747600 |
| MI300X | 192 GiB (206.2 x 10^9 bytes) | AMD GPU specifications page, "VRAM (GiB)" |
| MI325X | 256 GiB (274.9 x 10^9 bytes) | same |
| MI355X | 288 GiB (309.2 x 10^9 bytes) | same; the SGLang log of run 39540045682 reports 277 GiB free before loading |

The NVIDIA totals come from the `gpu` block of `recipe.lock.yaml` in each
run's server_logs artifact, saved locally in `data/raw/gpu_memory`, which this repository does not include. The H100, H200
and B200 datasheet figures are therefore close to GiB, about 7% more bytes
than read as 10^9, while the B300's 288 GB is close to 10^9 bytes. The AMD
page is https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html,
retrieved 2026-10-30.

## How each figure was obtained

- **H100 SXM.** NVIDIA H100 product page lists 80 GB, 3.35 TB/s, FP8 3,958 and
  BF16 1,979 TFLOPS, marked "With sparsity", and NVLink 900 GB/s. Dense values
  are half, as stated on the DGX B200 page below.
- **H200 SXM.** NVIDIA H200 product page lists 141 GB, 4.8 TB/s, FP8 3,958 and
  BF16 1,979 TFLOPS with sparsity, and NVLink 900 GB/s. Its pages are marked as
  preliminary specifications. AMD's MI325X page also halves NVIDIA's H200
  figures to 1,978.9 TFLOPS FP8 dense for its comparison.
- **B200.** NVIDIA DGX B200 page gives totals for 8 GPUs, 1,440 GB, 64 TB/s,
  FP8 72 PFLOPS with the footnote "Specification shown in sparse. Dense
  performance is ½ sparse spec shown", FP4 144 PFLOPS sparse and 72 PFLOPS dense,
  and NVLink 14.4 TB/s aggregate. Per-GPU values are the totals divided by 8.
- **B300.** NVIDIA DGX B300 page gives totals for 8 GPUs, FP8 72 PFLOPS sparse
  with "Dense is ½ sparse spec shown", FP4 108 PFLOPS dense, and NVLink 14.4 TB/s
  aggregate. Bandwidth, 8 TB/s per GPU, is from NVIDIA's technical blog "Inside
  NVIDIA Blackwell Ultra", which rounds FP8 dense to 5 PFLOPS for both B200 and
  B300. The DGX figures are used for both, so the two stay comparable.
- **B200 and B300 BF16.** The DGX pages do not list BF16. NVIDIA's HGX page gives
  36 PFLOPS with sparsity for eight GPUs, so 2.25 PFLOPS dense per GPU.
- **MI300X, MI325X, MI355X.** AMD Instinct product pages, specification tables.
  AMD lists dense and structured-sparsity figures separately. The values above
  are the dense rows. The estimator reads the MI355X's MXFP4 peak as 10 PFLOPS.

## Assumptions about the GPUs

- The B200's bandwidth is 8 TB/s, as NVIDIA's Blackwell Ultra blog gives it. AMD's MI355X comparison chart lists
  7.7 TB/s.
- H100 in the dataset is treated as the SXM part. The benchmark configuration
  runs H100 on 8-GPU HGX and DGX cluster nodes, which use SXM modules, but no
  run record states the form factor directly.
- H200 in the dataset is the SXM part. InferenceX lists its H200 clusters as
  8-GPU DGX and HGX servers (`h200_dgxc_8x`, `h200_hgx_8x`), and the run logs
  name the GPU `NVIDIA H200`.
- The A100 of ServeRoofline-Bench is the 80 GB SXM module. The driver reports
  `NVIDIA A100-SXM4-80GB` with a 400 W power limit, and the H100 SXM reports
  `NVIDIA H100 80GB HBM3` with a 700 W power limit.
- GB200 and GB300 are not collected; their runs are multi-node and out of scope.
- The MI300X and MI325X links are modelled as 7 of their 8 Infinity Fabric links, 7 x 128 = 896 GB/s, the links
  that reach the other seven GPUs.
- The all-reduce time uses this link figure alone, without the topology of the 8-GPU platform.

## GPUs of ServeRoofline-Bench

Figures as the estimators read them (`batch1_specs.py`, `batch2_specs.py`, `batch3_specs.py`, `batch4_specs.py`).
Memory is the size the driver reported on our servers. Compute is dense. For GPUs without FP8 units (A100, RTX A6000,
A40), the specs' FP8 field holds twice the dense BF16 peak, the scale the estimators were trained on; FP8 weights
still compute at the BF16 peak, and `serveroofline gpus` shows no FP8 figure for these GPUs. Links are the PCIe x16
total across both directions where there is no NVLink. The A100 servers of batch 1 use NVLink (600 GB/s); the RTX A6000
link, 63 GB/s, and the RTX PRO 6000 link, 126 GB/s, are PCIe totals as the scoring of batch 1 set them. Our RTX PRO 4500 reported the workstation edition's memory
clock, 896 GB/s, and its runs are scored with that entry (`rtxpro4500ws`); the server edition's 800 GB/s entry
(`rtxpro4500`) is also built in.

| GPU | Memory (driver) | Bandwidth | BF16 dense | FP8 field | Source of the compute figures |
|---|---|---|---|---|---|
| A100 80GB | 81,920 MiB | 2,039 GB/s | 312 TF | 624 TF | A100 datasheet, dense BF16 |
| RTX A6000 | 49,140 MiB | 768 GB/s | 154.8 TF | 309.6 TF | Datasheet "Tensor performance 309.7 TFLOPS", footnoted as effective with sparsity, halved |
| A40 | 46,068 MiB | 696 GB/s | 149.7 TF | 299.4 TF | A40 datasheet, dense (299.4 with sparsity) |
| L40S | 46,068 MiB | 864 GB/s | 362.05 TF | 733 TF | L40S product page, dense ("733*" and "1,466*" with sparsity) |
| L4 | 23,034 MiB | 300 GB/s | 121 TF | 242 TF | L4 datasheet, dense |
| RTX 4090 | 24,564 MiB | 1,008 GB/s | 165.2 TF | 330.3 TF | Ada whitepaper, dense with FP32 accumulate |
| RTX 5090 | 32,607 MiB | 1,792 GB/s | 209.5 TF | 419 TF | RTX Blackwell whitepaper, dense with FP32 accumulate |
| RTX PRO 6000 Blackwell Server | 97,887 MiB | 1,597 GB/s | 500 TF | 1,000 TF | Product page lists BF16 1 PFLOP and FP8 2 PFLOPS, sparse per the RTX PRO whitepaper, halved |
| RTX PRO 4500 Blackwell | 32,623 MiB | 896 GB/s | 203 TF | 405.5 TF | Server product page lists BF16 406 and FP8 811 TFLOPS, sparse by the RTX PRO ratios below, halved |
| H100 SXM | 81,559 MiB | 3,350 GB/s | 989.5 TF | 1,979 TF | As above |
| MI350X | 294,896 MiB | 8,000 GB/s | 2,300 TF | 4,600 TF | AMD product page, dense |

NVIDIA's GeForce whitepapers list each tensor figure with FP16 and with FP32 accumulation, and GeForce GPUs run
FP32 accumulation at half the FP16-accumulate rate. vLLM accumulates in FP32: cuBLAS runs BF16 matrix products only
with FP32 compute (the cublasGemmEx type table), and vLLM's FP8 kernels for these GPUs use a float accumulator
(csrc/quantization/w8a8/cutlass, sm89 and sm120, v0.32.0). The RTX 4090 and RTX 5090 entries therefore use the
FP32-accumulate rows; the FP16-accumulate rows are 330.3 and 660.6 TF, and 419 and 838 TF. Data-centre and RTX PRO
GPUs run FP32 accumulation at full rate, so their single published figure already applies.

NVIDIA's RTX PRO Blackwell GPU Architecture whitepaper (v1.0, Table 4) lists the rates of the RTX PRO 6000
Workstation Edition, which shares the GB202 chip of the Server Edition we ran, as dense and with sparsity: FP32 126.0,
BF16 503.8/1,007.6, FP8 1,007.6/2,015.2 and FP4 2,015.2/4,030.4 TFLOPS. The Server Edition's BF16 1 PFLOP, FP8
2 PFLOPS and FP4 4 PFLOPS are the sparse rates, rounded, at its slightly lower clock (FP32 120), so the dense peaks are
half. On these cards, dense BF16 is 4 and dense FP8 8 times the FP32 rate, so the RTX PRO 4500's 406 and 811 TFLOPS
(FP32 51) are also sparse. Whitepaper:
https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf
