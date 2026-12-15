"""Assign every single-turn InferenceX row to a split, once, before any fitting.

Splits
- test_hardware: GPUs held out entirely (one NVIDIA, one AMD), seen models only.
- test_model: models held out entirely, seen GPUs only.
- test_both: held-out models on held-out GPUs.
- test_hardware_small: GPUs with too few rows for a headline number.
- validation: whole curves held out from the remaining data.
- train: everything else.
- excluded: models with too few rows to say anything.

A curve is one (model, hardware, framework, precision, speculation,
disaggregation, isl, osl) sweep over concurrency. Validation takes whole curves
so that neighbouring concurrency points of one curve never sit on both sides.

Usage: python -I scripts/make_splits.py data/raw/<snapshot> data/splits/<snapshot>.json
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

TEST_HARDWARE = {"b300", "mi325x"}       # newest single-node NVIDIA, mid AMD
TEST_HARDWARE_SMALL = {"tpuv7", "rtx6000pro"}
TEST_MODELS = {"kimik2.5", "glm5"}        # two MoE families on 7 to 8 GPUs
EXCLUDED_MODELS = {"glm5.3", "kimik2.6"}  # 1 and 6 single-turn rows
VALIDATION_SHARE = 0.15
SEED = "2026-10-28"

snap, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for f in sorted(snap.glob("benchmarks_*.json")):
    rows += json.loads(f.read_bytes())
rows = [r for r in rows if r["benchmark_type"] == "single_turn"]


def curve(r):
    return (r["model"], r["hardware"], r["framework"], r["precision"],
            r["spec_method"], r["disagg"], r["isl"], r["osl"])


def in_validation(c):
    # Stable pseudo-random choice per curve, independent of row order.
    h = hashlib.sha256((SEED + repr(c)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64 < VALIDATION_SHARE


def assign(r):
    m, hw = r["model"], r["hardware"]
    if m in EXCLUDED_MODELS:
        return "excluded"
    if hw in TEST_HARDWARE_SMALL:
        return "test_hardware_small"
    if m in TEST_MODELS and hw in TEST_HARDWARE:
        return "test_both"
    if m in TEST_MODELS:
        return "test_model"
    if hw in TEST_HARDWARE:
        return "test_hardware"
    return "validation" if in_validation(curve(r)) else "train"


split = {r["id"]: assign(r) for r in rows}
counts = Counter(split.values())
curves_by_split = {}
for r in rows:
    curves_by_split.setdefault(split[r["id"]], set()).add(curve(r))

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "snapshot": snap.name,
    "benchmark_type": "single_turn",
    "rules": {"test_hardware": sorted(TEST_HARDWARE),
              "test_hardware_small": sorted(TEST_HARDWARE_SMALL),
              "test_models": sorted(TEST_MODELS),
              "excluded_models": sorted(EXCLUDED_MODELS),
              "validation_share_of_curves": VALIDATION_SHARE, "seed": SEED},
    "counts": dict(sorted(counts.items())),
    "assignment": split,
}, indent=1))

print(f"{len(rows)} single-turn rows written to {out}")
for name in ("train", "validation", "test_hardware", "test_model", "test_both",
             "test_hardware_small", "excluded"):
    n = counts.get(name, 0)
    sub = [r for r in rows if split[r["id"]] == name]
    print(f"  {name:20} {n:5} rows {100 * n / len(rows):5.1f}%  "
          f"{len(curves_by_split.get(name, ())):4} curves  "
          f"models {len({r['model'] for r in sub}):2}  gpus {len({r['hardware'] for r in sub}):2}")

# Leakage checks, which must hold for the split to mean what it says.
train = [r for r in rows if split[r["id"]] == "train"]
assert not {r["hardware"] for r in train} & (TEST_HARDWARE | TEST_HARDWARE_SMALL)
assert not {r["model"] for r in train} & (TEST_MODELS | EXCLUDED_MODELS)
assert not curves_by_split["train"] & curves_by_split["validation"]
val = [r for r in rows if split[r["id"]] == "validation"]
assert {r["model"] for r in val} <= {r["model"] for r in train}
assert {r["hardware"] for r in val} <= {r["hardware"] for r in train}
print("leakage checks passed")

# Duplicate checks. Ids are unique, every row is assigned exactly once, no two
# rows carry identical measurements, and a configuration measured more than
# once never ends up in two different splits.
ids = [r["id"] for r in rows]
assert len(ids) == len(set(ids)) == len(split)
metric_maps = Counter(json.dumps(r["metrics"], sort_keys=True) for r in rows)
assert max(metric_maps.values()) == 1, "identical measurements in two rows"
config_keys = ("model", "hardware", "framework", "precision", "spec_method", "disagg",
               "isl", "osl", "conc", "prefill_tp", "prefill_ep", "prefill_dp_attention",
               "decode_tp", "decode_ep", "decode_dp_attention", "num_prefill_gpu",
               "num_decode_gpu", "offload_mode")
by_config = {}
for r in rows:
    by_config.setdefault(tuple(r[k] for k in config_keys), set()).add(split[r["id"]])
assert all(len(s) == 1 for s in by_config.values()), "a repeated configuration spans splits"
n_repeat = len(rows) - len(by_config)
print(f"duplicate checks passed ({n_repeat} repeated configurations, each within one split)")
