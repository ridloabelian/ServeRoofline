"""Account for every row of the snapshot: used in the evaluation, or the first reason it is not.

Reads settings only, never measurements, apart from checking that the target exists. An
existing output is never overwritten.

Usage: python -I scripts/eval_exclusions.py
"""
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline.specs import HARDWARE  # noqa: E402

OUT = ROOT / "data/audit/evaluation_exclusions.txt"
if OUT.exists():
    sys.exit(f"{OUT.name} exists")
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]
used = {r["id"] for r in csv.DictReader(open(ROOT / "data/results/evaluation/eval_predictions.csv"))}
FLAGGED = {"24943464864", "25037366122"}
ESTIMATED = {"llama70b", "dsr1", "kimik2.5", "glm5", "glm5.1", "minimaxm2.5", "gptoss120b", "minimaxm3", "qwen3.5", "dsv4"}
reasons, detail = Counter(), defaultdict(Counter)
total = 0
for f in sorted(glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json"))):
    for r in json.loads(Path(f).read_bytes()):
        total += 1
        if r["id"] in used:
            why = "USED"
        elif r["benchmark_type"] != "single_turn":
            why = "agentic traces"
        elif r["model"] not in ESTIMATED:
            why = "model has no estimator"
        elif r["spec_method"] != "none":
            why = "speculative decoding"
        elif r["disagg"]:
            why = "disaggregated"
        elif r["is_multinode"]:
            why = "multi-node, not disaggregated"
        elif r["decode_tp"] != r["prefill_tp"]:
            why = "prefill and decode TP differ"
        elif r["hardware"] not in HARDWARE:
            why = "GPU not in hardware table"
        elif r["precision"] == "int4":
            why = "INT4"
        elif r["model"] == "llama70b" and r["precision"] != "fp8":
            why = "Llama not FP8"
        elif r["model"] == "llama70b" and r["decode_ep"] != 1:
            why = "Llama with expert parallelism"
        elif r["run_url"] and r["run_url"].split("/runs/")[1].split("/")[0] in FLAGGED:
            why = "eager mode or no CUDA graphs"
        elif sp.get(r["id"]) not in ("train", "validation", "test_hardware", "test_model", "test_both"):
            why = f"split is {sp.get(r['id'])}"
        else:
            why = "UNEXPLAINED"
        reasons[why] += 1
        detail[why][(r["model"], r["hardware"], r["framework"], r["precision"])] += 1
lines = [f"{total} rows"]
for k, v in reasons.most_common():
    lines.append(f"{v:6}  {k}")
for k in reasons:
    if k not in ("USED", "agentic traces", "speculative decoding", "disaggregated", "model has no estimator"):
        lines.append(f"\n{k}:")
        for g, n in detail[k].most_common(40):
            lines.append(f"  {n:4} {g}")
for k in ("model has no estimator", "multi-node, not disaggregated"):
    if k in detail:
        lines.append(f"\n{k} by model: {dict(Counter({m: 0 for m in []}))}")
text = "\n".join(lines) + "\n"
OUT.write_text(text)
print(text)
