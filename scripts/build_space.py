"""Write the two files of the Hugging Face Space that runs the demo: its card and a Dockerfile.

The Space holds no copy of the code. Its Dockerfile clones this repository at one commit, installs the pinned
packages and starts `app/streamlit_app.py`, so updating the Space means building it again with a newer commit. The
views that read the InferenceX snapshot do not appear there, since the snapshot is not redistributed.

Usage: python -I scripts/build_space.py <new output folder> [<commit>]
The commit defaults to HEAD, which must already be on GitHub.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; give a new folder")
REPO = "https://github.com/ymoslem/ServeRoofline"
PACKAGES = ("numpy", "scipy", "scikit-learn", "xgboost", "pandas", "altair", "streamlit")

commit = sys.argv[2] if len(sys.argv) > 2 else subprocess.run(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
lock = (ROOT / "requirements.lock").read_text()
pins = " ".join(re.search(rf"^{p}==[^\s]+", lock, re.M).group(0) for p in PACKAGES)
OUT.mkdir(parents=True)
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
`config.json` and the GPU's data sheet, and shows the main finding and blind tests of the paper *Estimating LLM Serving
Latency Near and Beyond the Training Data*. This Space runs the code of {REPO} at commit `{commit[:7]}`; the measured
runs are at https://hf.co/collections/ymoslem/serveroofline.
""")
# XGBoost needs the OpenMP runtime, which the slim image lacks. Uploads reach the app through the Space's proxy, so
# Streamlit's XSRF check is turned off.
(OUT / "Dockerfile").write_text(f"""FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME
RUN git clone {REPO}.git app && git -C app checkout {commit}
WORKDIR $HOME/app
RUN pip install --no-cache-dir {pins}
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]
""")
print(f"Space files for commit {commit[:7]} written to {OUT}")
