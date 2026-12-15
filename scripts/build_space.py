"""Assemble a Hugging Face Space for the demo, with the files its two data-free views need.

The Space runs `app/streamlit_app.py` with the package source and the blind-test results of this repository. The
views that read the InferenceX snapshot are left out, since the snapshot is not redistributed.

Usage: python -I scripts/build_space.py <new output folder>
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; give a new folder")
RESULTS = ["data/results/bench/scores.csv", "data/results/bench/scores_1k8k.csv", "data/results/bench/scores_rtx6000pro.csv",
           *(f"data/results/evaluation/{t}/calibration.csv"
             for t in ("second_test", "batch3", "batch4", "batch4_mi350x", "batch4_mi350x_aiter", "batch5"))]
PACKAGES = ("numpy", "scipy", "scikit-learn", "xgboost", "pandas", "altair", "streamlit")

lock = (ROOT / "requirements.lock").read_text()
pins = [re.search(rf"^{p}==[^\s]+", lock, re.M).group(0) for p in PACKAGES]
for rel in ["app/streamlit_app.py", "docs/formulas.md", "LICENSE", *RESULTS]:
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / rel, OUT / rel)
shutil.copytree(ROOT / "src/serveroofline", OUT / "src/serveroofline", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(ROOT / ".streamlit", OUT / ".streamlit")
(OUT / "requirements.txt").write_text("\n".join(pins) + "\n")
(OUT / "README.md").write_text(f"""---
title: ServeRoofline
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
license: apache-2.0
short_description: Estimate LLM serving latency for a model and GPU
---

# ServeRoofline demo

Estimates the median time per output token of a language model served with vLLM or SGLang on a GPU, from the model's
`config.json` and the GPU's data sheet, and shows the blind tests of the paper *Estimating LLM Serving Latency Near and
Beyond the Training Data*. The code, the command line and the Python interface are at
https://github.com/ymoslem/ServeRoofline, and the measured runs at https://hf.co/collections/ymoslem/serveroofline.
""")
# Spaces run Streamlit in a Docker container. XGBoost needs the OpenMP runtime, which the slim image lacks. Uploads
# reach the app through the Space's proxy, so Streamlit's XSRF check is turned off.
(OUT / "Dockerfile").write_text("""FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false"]
""")
print(f"Space files written to {OUT}")
