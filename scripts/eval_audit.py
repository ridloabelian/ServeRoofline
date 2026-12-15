"""Recipe audit over every usable run of the nine models, reading settings only.

Traces each run to its commit through data/audit, finds its saved recipe, and checks:
a recipe exists; the precision label agrees with recipe flags and notes; eager mode or
disabled CUDA graphs; and, where the study has a settings rule, that its memory
fraction and cache precision appear in the recipe. Measurements are never read.
An existing output is never overwritten.

Usage: python -I scripts/eval_audit.py
"""
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline.models import MOE_MODELS, ROUND3_MODELS  # noqa: E402
from serveroofline.round3_recipes import ROUND3_TEST  # noqa: E402
from serveroofline.specs import HARDWARE  # noqa: E402

OUT = ROOT / "data/audit/2026-10-31_eval_recipe_audit.txt"
if OUT.exists():
    sys.exit(f"{OUT.name} exists")
sp = json.loads((ROOT / "data/splits/2026-10-28.json").read_bytes())["assignment"]
FILES = {"llama70b": "benchmarks_llama_3_3_70b_instruct_fp8.json", "dsr1": "benchmarks_deepseek_r1_0528.json",
         "minimaxm2.5": "benchmarks_minimax_m2_5.json", "gptoss": "benchmarks_gpt_oss_120b.json",
         "glm": "benchmarks_glm_5.json", "kimik2.5": "benchmarks_kimi_k2_5.json",
         "minimaxm3": "benchmarks_minimax_m3.json", "qwen3.5": "benchmarks_qwen_3_5_397b_a17b.json",
         "dsv4": "benchmarks_deepseek_v4_pro.json"}
trained = {"dsr1": "dsr1", "minimaxm2.5": "minimaxm2.5", "gptoss": "gptoss", "glm": "glm5.1",
           "minimaxm3": "minimaxm3", "qwen3.5": "qwen3.5", "dsv4": "dsv4"}
commit = {}
for f in glob.glob(str(ROOT / "data/audit/*recipes.txt")):
    for m in re.finditer(r"^run (\d+) commit (\w+) ", Path(f).read_text(), re.M):
        commit[m.group(1)] = m.group(2)
recipes = defaultdict(list)
for f in glob.glob(str(ROOT / "data/raw/inferencex_recipes/**/*"), recursive=True):
    p = Path(f)
    if p.is_file() and "_mtp" not in p.name:
        recipes[p.name.split("_")[0]].append(p)


def pick(paths, row):
    hw, fw, prec = row["hardware"], row["framework"], row["precision"]
    hits = [p for p in paths if f"_{hw}" in p.name and f"_{prec}_" in p.name + "_"]
    named = [p for p in hits if f"_{fw}" in p.name]
    return named or hits


lines, problems = [], Counter()
detail = defaultdict(lambda: defaultdict(int))
flagged = Counter()
for key, name in FILES.items():
    rows = json.loads((ROOT / "data/raw/2026-10-28" / name).read_bytes())
    use = [r for r in rows if sp.get(r["id"]) in ("train", "validation", "test_hardware", "test_model", "test_both")
           and r["benchmark_type"] == "single_turn" and r["spec_method"] == "none" and not r["disagg"]
           and not r["is_multinode"] and r["decode_tp"] == r["prefill_tp"] and r["hardware"] in HARDWARE
           and r["precision"] != "int4"]
    for r in use:
        run = r["run_url"].split("/runs/")[1].split("/")[0]
        where = (key, run, r["hardware"], r["framework"], r["precision"], commit.get(run, "?"))
        c = commit.get(run)
        if not c:
            detail["no commit in audit"][where] += 1
            continue
        paths = pick(recipes[c[:9]], r)
        if not paths:
            detail["no matching recipe (log or defaults)"][where] += 1
            continue
        text = "\n".join(p.read_text(errors="ignore") for p in paths)
        if any("speedbench" in p.name for p in paths) and not any("fixed_seq" in p.name or "__single_node__" + key in p.name for p in paths):
            detail["speedbench recipe only"][where] += 1
        if re.search(r"does\s+NOT imply|ONLY a naming convention|unquantized", text):
            detail["recipe note contradicts name"][where] += 1
        q = set(re.findall(r"--quantization[ =]\"?([\w-]+)", text))
        prec = r["precision"]
        if (prec == "bf16" and q) or (prec == "fp4" and any("fp8" in x and "deepseek" not in x for x in q)) or (prec == "fp8" and any("fp4" in x for x in q)):
            detail[f"quantization flag {sorted(q)} against label"][where] += 1
        if re.search(r"^(?!\s*#).*(--enforce-eager|--disable-cuda-graph(\s|$))", text, re.M):
            detail["eager or no CUDA graphs"][where] += 1
            flagged[key] += 1
        table = ROUND3_TEST if sp[r["id"]].startswith("test") else {**MOE_MODELS, **ROUND3_MODELS}
        mk = {"glm": "glm5" if sp[r["id"]].startswith("test") else "glm5.1"}.get(key, key)
        if mk in table and not (key == "llama70b"):
            st = table[mk]["settings"](r)
            if st.log_tokens is None:
                fr = {float(x) for x in re.findall(r"(?:mem[-_]fraction[-_]static|MEM_FRAC\w*|MEM_FRACTION_STATIC|gpu[-_]memory[-_]utilization|GPU_MEM_UTIL\w*|FREE_MEM_FRACTION\w*|free_gpu_memory_fraction)[=: \"'$\{\w:-]*?(0?\.\d+)", text)}
                if fr and not any(abs(st.mem_fraction - x) < 1e-9 for x in fr):
                    detail[f"fraction {st.mem_fraction} not in recipe {sorted(fr)}"][where] += 1
                has = re.search(r"kv-cache-dtype[ =]\"?(\S+)|dtype: fp8", text)
                if has and st.kv_bytes != 1.0 and "fp8" in has.group(0):
                    detail["cache bytes 2 but recipe sets FP8"][where] += 1
                if not has and st.kv_bytes == 1.0 and prec != "fp4" and r["framework"] in ("sglang", "vllm"):
                    detail["cache bytes 1 but recipe sets no dtype"][where] += 1
    lines.append(f"{key}: {len(use)} usable runs")
lines.append(f"\nflagged eager or no CUDA graphs, runs per model: {dict(flagged)}")
for k, v in sorted(detail.items()):
    lines.append(f"\n{k}: {sum(v.values())} rows")
    for w, n in sorted(v.items(), key=str):
        lines.append(f"  {w}: {n}")
text = "\n".join(lines) + "\n"
OUT.write_text(text)
print(text)
