"""Check the paper's dataset subsection and table against the three released datasets.

Usage: python scripts/check_dataset_section.py <paper directory> <ServeRoofline-Bench folder>
       <ServeRoofline-InferenceX-Audit folder> <ServeRoofline-Predictions folder>
"""
import re
import sys
from pathlib import Path

import pandas as pd

def strip_notes(tex):
    """The paper may carry review notes in the margin while it is revised; checks read it without them."""
    return re.sub(r"\\[jr]note\{[^{}]*\}", "", tex)


paper, bench, audit, preds = (Path(p) for p in sys.argv[1:5])
text = " ".join(strip_notes((paper / "main.tex").read_text()).split())
table = (paper / "tables/datasets.tex").read_text()
section = text[text.index(r"\subsection{ServeRoofline datasets}"):text.index(r"\section{Method}")]
# The detailed paragraphs live in the appendix on the released datasets.
section += text[text.index(r"\section{Released datasets in detail}"):text.index(r"\section{Batch 1: baselines and 1k/8k runs}")]
runs = pd.concat([pd.read_parquet(bench / f"runs/{s}.parquet") for s in ("train", "test")], ignore_index=True)
requests = pd.concat([pd.read_parquet(bench / f"requests/{s}.parquet") for s in ("train", "test")], ignore_index=True)
audit_runs = pd.read_csv(audit / "runs.csv")
bench_predictions = pd.read_parquet(preds / "bench.parquet")
inferencex_predictions = pd.read_parquet(preds / "inferencex.parquet")
measured_all = runs[runs.run_type == "measured"]
repeats_all = runs[runs.run_type.str.startswith("repeat")]
# Statements about batch 1 are checked on its 1k/1k and 8k/1k runs, as the appendix describes them.
measured = measured_all[(measured_all.batch == "1") & (measured_all["shape"] != "1k8k")]
repeats = runs[(runs.run_type == "repeat_new_server") & (runs.batch == "1")]
warmups = runs[runs.run_type == "warmup"]
failed = []
count = [0]


def check(ok, what):
    count[0] += 1
    if not ok:
        failed.append(what)


def cell(n):
    return f"{n:,}"


check(f"& {cell(len(runs))} \\\\" in table, "Bench runs")
check(f"& {len(measured_all)}, {len(repeats_all)}, {len(warmups)} \\\\" in table, "run types")
check(f"& {cell(len(requests))} \\\\" in table, "requests")
check(f"& {cell(len(audit_runs))} \\\\" in table, "Audit runs")
check(f"ServeRoofline-Bench runs & {len(bench_predictions)} \\\\" in table, "Bench predictions")
check(f"InferenceX runs & {cell(len(inferencex_predictions))} \\\\" in table, "InferenceX predictions")
check(not {"frozen_estimator_predictions.parquet"} & {p.name for p in bench.iterdir()}
      and not (audit / "predictions.csv").exists(), "predictions kept out of the data")
scored = measured_all[measured_all.batch != "reference"]
keys = scored[["server_id", "run"]].merge(bench_predictions[["server_id", "run"]], how="outer", indicator=True)
check((keys._merge == "both").all(), "one prediction for each measured run of batches 1 to 5")
WORDS = {1: "one", 2: "two", 10: "ten", 11: "eleven"}
amd = {"MI350X"}
# Qwen3-32B FP8 is a second checkpoint of Qwen3-32B, so the paper counts 13 models and 14 checkpoints.
n_models = measured_all.model.str.replace(" FP8", "").nunique()
check(f"holds {len(measured_all)} measured runs of {n_models} models on {WORDS[measured_all.gpu.nunique() - len(amd)]} NVIDIA "
      f"GPUs and {WORDS[len(amd)]} AMD GPU" in section
      and "The runs are served with vLLM 0.32.0, and those of batch 5 also with SGLang 0.5.22" in section
      and set(measured_all.gpu) & amd == amd and n_models == 13 and measured_all.model.nunique() == 14, "totals")
batches = (paper / "tables/batches.tex").read_text()
# Batch 4's MI350X runs have their own row.
on_amd = runs.gpu.isin(amd)
rows = {"1": ("1", None), "2": ("2", None), "3": ("3", None), "4": ("4", False), "4, MI350X": ("4", True),
        "5": ("5", None), "reference": ("reference", None)}
labels = {"1": "Gemma 4, Qwen3.5-9B", "2": "all models but Llama 3.3 70B", "3": "though the models are in batch 2",
          "4": "though two are in batch 2", "4, MI350X": "kernels & All models", "5": "All models", "reference": "Never scored"}
for row, (b, amd_only) in rows.items():
    sel = (runs.batch == b) & (True if amd_only is None else on_amd == amd_only)
    n_measured = (sel & (runs.run_type == "measured")).sum()
    check(f"{labels[row]} & {n_measured} & {sel.sum()} &" in batches, f"batch {row} measured and all-run counts")
check(f"Total & {measured_all.gpu.nunique()} distinct GPUs & {n_models} distinct models, {measured_all.model.nunique()} checkpoints & & {len(measured_all)} & {cell(len(runs))} &" in batches
      and "All runs adds the repeats, used only to measure noise, and one warm-up run per server" in batches and warmups.server_id.nunique() == len(warmups), "batches total row")
# What each batch adds relative to the InferenceX training runs.
IX_GPU = {"H100 SXM": "h100"}
IX_MODEL = {"Llama 3.3 70B": "llama70b"}
ix_gpus, ix_models = set(audit_runs.hardware), set(audit_runs.model)
def absent(b):
    m = measured_all[measured_all.batch == b]
    gpus = sorted(g for g in set(m.gpu) if IX_GPU.get(g) not in ix_gpus)
    models = sorted(x for x in set(m.model) if IX_MODEL.get(x) not in ix_models)
    return gpus, models, sorted(set(m.gpu)), sorted(set(m.model))
both_absent = (measured_all.gpu.map(lambda g: IX_GPU.get(g) not in ix_gpus)
               & measured_all.model.map(lambda x: IX_MODEL.get(x) not in ix_models))
check(both_absent.mean() > 0.5 and "We release these 866 runs as ServeRoofline-Bench." in text and len(measured_all) == 866,
      "abstract: the 866 released runs, most on a GPU and a model both absent from InferenceX")
g1, m1, a1, _ = absent("1"); g2, m2, _, am2 = absent("2"); g3, m3, a3, am3 = absent("3"); g5, m5, _, am5 = absent("5")
nv4 = measured_all[(measured_all.batch == "4") & ~measured_all.gpu.isin(amd)]
g4 = sorted(g for g in set(nv4.gpu) if IX_GPU.get(g) not in ix_gpus)
m4 = sorted(x for x in set(nv4.model) if IX_MODEL.get(x) not in ix_models)
in_b2 = {x for x in m4 if x.replace(" FP8", "") in set(am2)}
check(g4 == ["A40", "RTX PRO 4500"] and m4 == sorted(set(nv4.model)) and len({x.replace(" FP8", "") for x in in_b2}) == 2
      and "A40, RTX PRO 4500; all models, though two are in batch 2" in batches, "batch 4 absent from training")
check(g1 == a1 and m1 == ["Gemma 4 26B", "Qwen3.5-9B"] and "All GPUs; Gemma 4, Qwen3.5-9B" in batches, "batch 1 absent from training")
check(g2 == ["L40S"] and m2 == sorted(set(am2) - {"Llama 3.3 70B"}) and "L40S; all models but Llama 3.3 70B" in batches, "batch 2 absent from training")
check(g3 == a3 and m3 == am3 and set(am3) <= set(am2) and "All GPUs and models, though the models are in batch 2" in batches, "batch 3 absent from training")
check(g5 == [] and m5 == am5 and "& All models & 56 & 72 & Test" in batches, "batch 5 absent from training")
check(f"{len(measured_all)} measured runs on {WORDS[measured_all.gpu.nunique()]} GPUs from two vendors, with train and test splits." in text,
      "datasets contribution")
check(set(runs[runs.split == "test"].batch) == {"3", "4", "5"} and set(runs[runs.split == "train"].batch) == {"1", "2", "reference"}
      and "Batches 1 and 2 form the train split, and batches 3 to 5 the test split" in text, "splits")
check("our released runs calibrate deployments on their own engine, vLLM for all but the SGLang runs of batch 5" in text
      and set(runs[runs.engine == "sglang"].batch) == {"5"}, "calibration engines")
check(set(inferencex_predictions.id.astype(str)) == set(audit_runs.id.astype(str)), "InferenceX predictions cover the audited runs")
setups = measured.groupby(["model", "gpu", "gpus"]).server_id.nunique()
check(f"in {len(setups)} setups" in section and (setups == 1).all(), "setups, each on its own server")
check(set(measured.model) == {"Llama 3.3 70B", "Gemma 4 26B", "Qwen3.5-9B"}, "models")
check(set(measured.gpu) == {"A100 80GB", "RTX A6000", "RTX PRO 6000"} and "on A100, RTX A6000 and RTX PRO 6000 GPUs" in section, "GPUs")
vllm_runs = runs[runs.engine == "vllm"]
check(vllm_runs.engine_version.str.startswith("0.32.0").all() and set(runs[runs.engine == "sglang"].engine_version) == {"0.5.22"}
      and set(runs[runs.engine == "sglang"].batch) == {"5"} and "vLLM 0.32.0" in section, "engine versions")
check("Batches 1 to 4 and the reference runs are served with vLLM, and batch 5 with SGLang and, as its control, vLLM" in batches
      and set(runs[runs.batch != "5"].engine) == {"vllm"} and set(runs[runs.batch == "5"].engine) == {"vllm", "sglang"},
      "engine of each batch")
check(set(measured["shape"]) == {"1k1k", "8k1k"} and sorted(measured.concurrency.unique()) == [1, 2, 4, 8, 16, 32, 64],
      "shapes and concurrency 1 to 64")
check((warmups.groupby("server_id").size() == 1).all() and warmups.server_id.nunique() == runs.server_id.nunique(),
      "one warm-up per server")
groups = repeats.groupby(["server_id", "shape", "concurrency"]).size()
check(repeats.server_id.nunique() == 6 and (groups == 3).all() and (groups.groupby(level=0).size() == 2).all()
      and set(repeats.gpu) == {"A100 80GB", "RTX A6000"}
      and "Six more servers on A100 and RTX A6000 repeated two of these settings three times each" in section, "repeats")
check(f"For the {cell(len(audit_runs))} InferenceX runs" in section, "Audit runs text")
check(inferencex_predictions.level.nunique() == 6 and inferencex_predictions.columns[3:].size == 6, "six levels and six methods")
check("median_tpot_sha256" in audit_runs and "tpot" not in " ".join(c for c in audit_runs.columns if c != "median_tpot_sha256"),
      "Audit holds hashes and no measured values")
check("measured" not in bench_predictions.columns, "predictions hold no measured values")
stalls = requests[requests.stall]
check(bool((~stalls.first_wave).all()), "stalls lie outside the first wave")
for f in failed:
    print("FAIL", f)
n = count[0]
print(f"{len(failed)} of {n} checks failed" if failed else f"{n} checks passed")
sys.exit(1 if failed else 0)
