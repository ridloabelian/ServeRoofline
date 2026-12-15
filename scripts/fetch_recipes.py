"""Fetch the single-node recipe used by each train and validation run of a model.

For every GitHub Actions run behind a train or validation row, looks up the
commit the run used and downloads the single-node script for that GPU,
framework and precision at that commit, into
data/raw/inferencex_recipes/<prefix>/<commit>_<script>. A script named with
the framework (for example _trt or _atom) is preferred; otherwise the script
without a framework suffix is taken. Existing files are kept. Prints the
lines that set memory, batching and cache precision, for review.

With `test` as a last argument, covers the test rows instead. Only commits and
recipes are read, never measurements.

Usage: python -I scripts/fetch_recipes.py data/raw/<snapshot> data/splits/<snapshot>.json <benchmarks file> <script prefix> [test]
"""
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "repos/SemiAnalysisAI/InferenceX"
KEYS = re.compile(r"mem[-_]fraction|gpu[-_]memory[-_]utilization|free_gpu_memory_fraction|"
                  r"chunked[-_]prefill|max[-_]num[-_]tokens|max[-_]running|max[-_]num[-_]seqs|"
                  r"max[-_]num[-_]batched|max_batch_size|kv[-_]cache[-_]dtype|dtype: fp8|"
                  r"dp[-_]attention|enable[-_]dp|batch_wait|block[-_]size|expert[-_]parallel|"
                  r"ep[-_]size|MODEL=|--model |quantization")
FRAMEWORKS = ("trt", "atom", "sglang", "vllm")


def gh(path):
    return subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout


snap, split_file, bench, prefix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
out_dir = ROOT / "data/raw/inferencex_recipes" / prefix
test = len(sys.argv) > 5 and sys.argv[5] == "test"
split = json.loads(split_file.read_bytes())["assignment"]
rows = json.loads((snap / bench).read_bytes())
groups = {}
for r in rows:
    s = split.get(r["id"]) or ""
    if ((s.startswith("test") if test else s in ("train", "validation"))
            and r["benchmark_type"] == "single_turn"
            and r["spec_method"] == "none" and not r["disagg"] and not r["is_multinode"]):
        run = r["run_url"].split("/runs/")[1].split("/")[0]
        groups.setdefault(run, set()).add((r["hardware"], r["framework"], r["precision"]))

out_dir.mkdir(parents=True, exist_ok=True)
for run, cells in sorted(groups.items()):
    try:
        sha = json.loads(gh(f"{REPO}/actions/runs/{run}"))["head_sha"]
    except subprocess.CalledProcessError:
        print(f"run {run}: NOT FOUND")
        continue
    tree = [t["path"] for t in json.loads(gh(f"{REPO}/git/trees/{sha}?recursive=1"))["tree"]]
    for hw, fw, prec in sorted(cells):
        stem = f"{prefix}_{prec}_{hw}"
        cands = [p for p in tree if p.rsplit("/", 1)[-1].startswith(stem) and p.endswith(".sh")
                 and "multi_node" not in p and "agentic" not in p and "experimental" not in p]
        named = [p for p in cands if f"_{fw}" in p.rsplit("/", 1)[-1][len(stem):]]
        plain = [p for p in cands if not any(f"_{f}" in p.rsplit("/", 1)[-1][len(stem):]
                                             for f in FRAMEWORKS)]
        hits = named or plain
        print(f"run {run} commit {sha[:9]} {hw} {fw} {prec}: {hits or 'NO SCRIPT FOUND'}")
        for path in hits:
            dest = out_dir / f"{sha[:9]}_{path.replace('/', '__')}"
            if not dest.exists():
                body = json.loads(gh(f"{REPO}/contents/{path}?ref={sha}"))["content"]
                dest.write_bytes(base64.b64decode(body))
            for i, line in enumerate(dest.read_text().splitlines(), 1):
                if KEYS.search(line) and not line.strip().startswith("#"):
                    print(f"    {dest.name}:{i}: {line.strip()[:150]}")
