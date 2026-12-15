"""GPUs and models of batch 4.

Model specs are read from the saved config.json of each pinned revision (data/raw/model_configs_2026-11-13) by
`config_specs.spec_from_config`. `spec` and `revision` read that folder in a clone of the repository, and the
installed package keeps its own copies in `estimators/model_configs`. Memory is the size the driver reports, except
for the RTX PRO 4500 Server Edition, which takes the data sheet's.

GPU sources, retrieved 2026-11-13:
- A40: NVIDIA A40 data sheet: 48 GB GDDR6 with ECC, 696 GB/s; peak BF16 tensor 149.7 TFLOPS dense (299.4 with
  structural sparsity); PCIe Gen4 64 GB/s. It has no FP8 units, so, as for the A100 and RTX A6000, the FP8 field holds
  twice the dense BF16 peak.
- RTX PRO 4500 Blackwell Server Edition: NVIDIA product page: 32 GB GDDR7, 800 GB/s, FP8 tensor 811 TFLOPS, BF16
  406 TFLOPS, PCIe 5.0 x16, 165 W. As for the RTX PRO 6000 Server Edition, these peaks match 2:4 sparse figures, so
  the dense peaks are half, FP8 405.5 and BF16 203 TFLOPS.
- RTX PRO 4500 Blackwell Workstation Edition: NVIDIA data sheet: 32 GB GDDR7, 896 GB/s, PCIe 5.0 x16, 200 W, 10,496
  CUDA cores as on the server edition. NVIDIA lists no FP8 or BF16 peak for it, so it takes the server edition's.
Links follow the L40S convention, the PCIe x16 total across both directions: 64 GB/s for Gen4, 128 GB/s for Gen5.
"""
import json
from pathlib import Path

from .config_specs import spec_from_config
from .specs import H100, HardwareSpec

GB = 10 ** 9
# Memory as the driver reports it, 46,068 MiB.
A40 = HardwareSpec(name="A40", mem_bytes=46068 * 2 ** 20, mem_bw=696e9, peak_flops_fp8=2 * 149.7e12,
                   peak_flops_bf16=149.7e12, link_bw=64e9, vendor="nvidia", arch="ampere")
# Memory is the data sheet's 32 GB, read as 2^30 bytes per GB like the other entries' sizes.
RTX_PRO_4500_SERVER = HardwareSpec(name="RTX PRO 4500 Blackwell Server Edition", mem_bytes=32 * 2 ** 30, mem_bw=800e9,
                                   peak_flops_fp8=405.5e12, peak_flops_bf16=203e12, link_bw=128e9, vendor="nvidia",
                                   arch="blackwell")
# The driver reports "NVIDIA RTX PRO 4500 Blackwell", 32,623 MiB, a 200 W power limit and a 14,001 MHz memory clock
# (28 Gbps on a 256-bit bus, 896 GB/s), the workstation edition's figures.
RTX_PRO_4500_WORKSTATION = HardwareSpec(name="RTX PRO 4500 Blackwell", mem_bytes=32623 * 2 ** 20, mem_bw=896e9,
                                        peak_flops_fp8=405.5e12, peak_flops_bf16=203e12, link_bw=128e9,
                                        vendor="nvidia", arch="blackwell")
# AMD MI350X product page and CDNA 4 materials, retrieved 2026-11-13: 288 GB HBM3E, 8 TB/s; dense FP16 and BF16
# 2.3 PFLOPS and dense OCP-FP8 4.6 PFLOPS (twice these with structured sparsity). The MI350X is the MI355X's chip at a
# lower clock, so its link follows the MI355X entry. Memory as the driver reports it, 294,896 MiB.
MI350X = HardwareSpec(name="MI350X", mem_bytes=294896 * 2 ** 20, mem_bw=8e12, peak_flops_fp8=4.6e15, peak_flops_bf16=2.3e15,
                      link_bw=7 * 144e9, vendor="amd", arch="cdna4", peak_flops_fp4=9.2e15)
GPUS = {"h100": H100, "a40": A40, "rtxpro4500": RTX_PRO_4500_SERVER, "rtxpro4500ws": RTX_PRO_4500_WORKSTATION,
        "mi350x": MI350X}

CONFIGS = Path(__file__).resolve().parents[2] / "data/raw/model_configs_2026-11-13"
# Run key, Hugging Face repo, display name. Revisions are the `sha` saved with each config.
MODELS = {"qwen38_27b": ("Qwen/Qwen3.8-27B", "Qwen3.8-27B"),
          "granite42_8b": ("ibm-granite/granite-4.2-8b", "Granite 4.2 8B"),
          "olmo3_7b": ("allenai/Olmo-3-7B-Instruct", "OLMo 3 7B"),
          "minicpm5_2b": ("openbmb/MiniCPM5-2B", "MiniCPM5 2B"),
          "nemotron3_nano_4b": ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", "Nemotron 3 Nano 4B")}


def saved(repo: str) -> dict:
    return json.loads((CONFIGS / f"{repo.replace('/', '__')}.json").read_text())


def spec(key: str):
    repo, name = MODELS[key]
    return spec_from_config(saved(repo)["config"], name)


def revision(key: str) -> str:
    return saved(MODELS[key][0])["sha"]
