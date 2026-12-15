"""Fetch the single-node DeepSeek-R1 recipe used by each train and validation run.

For every GitHub Actions run behind a DeepSeek-R1 train or validation row,
looks up the commit the run used and downloads the single-node script for
that GPU, framework and precision at that commit, into
data/raw/inferencex_recipes/dsr1/<commit>_<script>. Existing files are kept.
Prints the lines that set memory and batching, for review.

Usage: python -I scripts/fetch_dsr1_recipes.py data/raw/<snapshot> data/splits/<snapshot>.json
"""
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "repos/SemiAnalysisAI/InferenceX"
OUT = ROOT / "data/raw/inferencex_recipes/dsr1"
KEYS = re.compile(r"mem[-_]fraction|gpu[-_]memory[-_]utilization|free_gpu_memory_fraction|"
                  r"chunked[-_]prefill|max[-_]num[-_]tokens|max[-_]running|max[-_]num[-_]seqs|"
                  r"max_batch_size|kv[-_]cache[-_]dtype|dp[-_]attention|enable[-_]dp|"
                  r"batch_wait|block[-_]size|attention[-_]backend|ep[-_]size|expert[-_]parallel")


def gh(path):
    return subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout


snap, split_file = Path(sys.argv[1]), Path(sys.argv[2])
split = json.loads(split_file.read_bytes())["assignment"]
rows = json.loads((snap / "benchmarks_deepseek_r1_0528.json").read_bytes())
groups = {}
for r in rows:
    if (split.get(r["id"]) in ("train", "validation") and r["spec_method"] == "none"
            and not r["disagg"] and not r["is_multinode"]):
        run = r["run_url"].split("/runs/")[1].split("/")[0]
        groups.setdefault(run, set()).add((r["hardware"], r["framework"], r["precision"]))

OUT.mkdir(parents=True, exist_ok=True)
for run, cells in sorted(groups.items()):
    sha = json.loads(gh(f"{REPO}/actions/runs/{run}"))["head_sha"]
    tree = [t["path"] for t in json.loads(gh(f"{REPO}/git/trees/{sha}?recursive=1"))["tree"]]
    for hw, fw, prec in sorted(cells):
        suffix = {"sglang": "", "trt": "_trt", "atom": "_atom"}[fw]
        names = [f"dsr1_{prec}_{hw}{suffix}.sh", f"dsr1_{prec}_{hw}{suffix}_docker.sh",
                 f"dsr1_{prec}_{hw}{suffix}_slurm.sh"]
        if fw == "sglang":
            names += [f"dsr1_{prec}_{hw}_sglang.sh"]
        hits = [p for p in tree if p.rsplit("/", 1)[-1] in names and "multi_node" not in p]
        print(f"run {run} commit {sha[:9]} {hw} {fw} {prec}: {hits or 'NO SCRIPT FOUND'}")
        for path in hits:
            dest = OUT / f"{sha[:9]}_{path.replace('/', '__')}"
            if not dest.exists():
                body = json.loads(gh(f"{REPO}/contents/{path}?ref={sha}"))["content"]
                dest.write_bytes(base64.b64decode(body))
            for i, line in enumerate(dest.read_text().splitlines(), 1):
                if KEYS.search(line):
                    print(f"    {dest.name}:{i}: {line.strip()[:150]}")
