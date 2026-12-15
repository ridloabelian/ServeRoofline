"""GPUs and models of batch 2.

H100 SXM is `specs.H100`, as in training. Model fields come from each checkpoint's config.json at the revision
listed, and each model's parameter count here is within 0.01% of the count in its safetensors metadata, the
difference being norm weights.
"""
from dataclasses import dataclass

from .specs import HardwareSpec, ModelSpec

# NVIDIA L40S product page: 48 GB GDDR6, 864 GB/s, PCIe Gen4 x16 64 GB/s bidirectional, no NVLink;
# FP8 733 and BF16 362.05 TF dense ("1,466*" and "733*" with sparsity). Ada has FP8 units, so the dense FP8 peak
# is used, as for the RTX PRO 6000. Memory as the driver reports it, 46068 MiB. The link follows the RTX PRO 6000's
# convention, total across both directions.
L40S = HardwareSpec(name="L40S", mem_bytes=46068 * 2 ** 20, mem_bw=864e9, peak_flops_fp8=733e12, peak_flops_bf16=362.05e12,
                    link_bw=64e9, vendor="nvidia", arch="ada")


@dataclass(frozen=True)
class TiedModelSpec(ModelSpec):
    """Dense model whose output head shares the input embedding's weights."""

    @property
    def total_params(self) -> int:
        return super().total_params - self.vocab * self.d_model


# Qwen3 dense models, revisions on hf.co/Qwen. Qwen3-4B ties its embeddings; the larger ones do not.
QWEN3_4B = TiedModelSpec(name="Qwen3-4B", layers=36, d_model=2560, n_heads=32, n_kv_heads=8, head_dim=128,
                         d_ff=9728, vocab=151936)  # revision 1cfa9a7, 4,022,468,096 parameters
QWEN3_8B = ModelSpec(name="Qwen3-8B", layers=36, d_model=4096, n_heads=32, n_kv_heads=8, head_dim=128,
                     d_ff=12288, vocab=151936)  # revision b968826, 8,190,735,360 parameters
QWEN3_14B = ModelSpec(name="Qwen3-14B", layers=40, d_model=5120, n_heads=40, n_kv_heads=8, head_dim=128,
                      d_ff=17408, vocab=151936)  # revision 40c0698, 14,768,307,200 parameters
QWEN3_32B = ModelSpec(name="Qwen3-32B", layers=64, d_model=5120, n_heads=64, n_kv_heads=8, head_dim=128,
                      d_ff=25600, vocab=151936)  # revision 9216db5, 32,762,123,264 parameters
LLAMA_3_1_8B = ModelSpec(name="Llama-3.1-8B-Instruct", layers=32, d_model=4096, n_heads=32, n_kv_heads=8,
                         head_dim=128, d_ff=14336, vocab=128256)  # revision 0e9e39f, 8,030,261,248 parameters

SAFETENSORS_PARAMS = {"Qwen3-4B": 4022468096, "Qwen3-8B": 8190735360, "Qwen3-14B": 14768307200,
                      "Qwen3-32B": 32762123264, "Llama-3.1-8B-Instruct": 8030261248}
REVISIONS = {"Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
             "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
             "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
             "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
             "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659"}
