"""GPU fields that the WattGPU baseline uses and our hardware table lacks.

Kept apart from specs.py and batch1_specs.py so the frozen estimator's inputs do not change.
Release year is the year the vendor announced the GPU, matching the release dates WattGPU takes
from TechPowerUp (for example the A30, announced in April 2021).

Sources:
- H100: NVIDIA press release "NVIDIA Announces Hopper Architecture", 22 March 2022, "first to utilize HBM3".
- H200: NVIDIA press release "NVIDIA Supercharges Hopper", 13 November 2023, "first GPU to offer HBM3e".
- B200: NVIDIA GTC 2024 press kit (March 2024); DGX B200 page, "64 TB/s HBM3e bandwidth".
- B300: NVIDIA press release "NVIDIA Blackwell Ultra AI Factory Platform", GTC March 2025; Blackwell Ultra
  technical blog, 288 GB HBM3e per GPU.
- MI300X: AMD press release, 6 December 2023, "192 GB of HBM3".
- MI325X: AMD press release, 10 October 2024, "256GB of HBM3E".
- MI355X: AMD MI355X datasheet, 288 GB HBM3E; AMD MLPerf Inference v5.1 blog, launched in 2025.
- A100 80GB: NVIDIA press release "NVIDIA Doubles Down: Announces A100 80GB GPU", 16 November 2020, HBM2e.
- RTX A6000: NVIDIA product page, "48 GB GDDR6"; NVIDIA results for the third quarter of fiscal 2021
  (quarter ended October 2020), "introduced the NVIDIA RTX A6000".
- L40S: NVIDIA L40S product page, "48GB GDDR6 with ECC"; announced at SIGGRAPH, August 2023.
- RTX PRO 6000 Blackwell Server Edition: NVIDIA press release "NVIDIA Blackwell RTX PRO Comes to
  Workstations and Servers", GTC March 2025, GDDR7.

Dense BF16 peaks for B200 and B300, which specs.py does not set: NVIDIA HGX page, 36 PFLOPS FP16/BF16 for
eight GPUs, "Specification in Sparse. Dense is 1/2 sparse spec shown", so 36e15 / 2 / 8 per GPU.
"""

MEMORY_TYPE = {"h100": "HBM3", "h200": "HBM3e", "b200": "HBM3e", "b300": "HBM3e",
               "mi300x": "HBM3", "mi325x": "HBM3e", "mi355x": "HBM3e",
               "a100": "HBM2e", "rtxa6000": "GDDR6", "rtx6000pro": "GDDR7", "l40s": "GDDR6"}
RELEASE_YEAR = {"h100": 2022, "h200": 2023, "b200": 2024, "b300": 2025,
                "mi300x": 2023, "mi325x": 2024, "mi355x": 2025,
                "a100": 2020, "rtxa6000": 2020, "rtx6000pro": 2025, "l40s": 2023}
BF16_PEAK = {"b200": 36e15 / 2 / 8, "b300": 36e15 / 2 / 8}
