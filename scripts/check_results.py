"""Re-derive every evaluation number and test every comparative claim. Fails on any mismatch.

Recomputes results from saved out-of-fold predictions and raw measurements, checks fold
definitions, recomputes the time-based milestone from code, and asserts the claims.
The stability and restored-runs columns need a full refit, so they are not re-derived here.

Usage: python -I scripts/check_results.py [--without-posthoc]
"""
import csv
import glob
import json
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline.round3_recipes import BF16_RUNS  # noqa: E402

RES = ROOT / "data/results/evaluation"
WITHOUT_POSTHOC = "--without-posthoc" in sys.argv
FAIL = []
N = {"checked": 0}


def check(ok, what):
    N["checked"] += 1
    if not ok:
        FAIL.append(what)


def found(pattern, text, what, flags=0):
    """The match, or None with a recorded failure, so a missing line never stops the other checks."""
    match = re.search(pattern, text, flags)
    check(match is not None, what)
    return match


METHODS = ("uncalibrated", "median efficiency", "boosting", "direct hybrid", "correction hybrid", "roofline")
FAMILY = {"h100": "hopper", "h200": "hopper", "b200": "blackwell", "b300": "blackwell",
          "mi300x": "mi300", "mi325x": "mi300", "mi355x": "mi355x"}
DESIGN = {"llama70b": "dense", "dsr1": "mla", "kimik2.5": "mla", "glm5": "sparse", "glm5.1": "sparse",
          "minimaxm2.5": "gqa", "gptoss120b": "sliding", "minimaxm3": "index", "qwen3.5": "linear", "dsv4": "compressed"}
FLAGGED = {"24943464864", "25037366122"}

if not (RES / "eval_predictions.csv").exists() or not glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json")):
    sys.exit("The InferenceX measured values are needed: run scripts/fetch_inferencex.py and scripts/restore_measured.py "
             "first, as REPRODUCE.md describes")
raw = {}
for f in glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json")):
    for r in json.loads(Path(f).read_bytes()):
        raw[r["id"]] = r
rows = list(csv.DictReader(open(RES / "eval_predictions.csv")))
by = defaultdict(list)
for r in rows:
    by[r["level"]].append(r)


def run_of(q):
    return q["run_url"].split("/runs/")[1].split("/")[0]


for level, rs in by.items():
    ids = [r["id"] for r in rs]
    check(len(ids) == len(set(ids)), f"{level}: a run is scored twice")
    for r in rs:
        q = raw[r["id"]]
        check(abs(float(r["measured"]) - q["metrics"]["median_tpot"]) < 1e-12, f"{r['id']} measured differs from raw")
        check(q["benchmark_type"] == "single_turn" and q["spec_method"] == "none" and not q["disagg"] and not q["is_multinode"], f"{r['id']} not usable")
        check(run_of(q) not in FLAGGED, f"{r['id']} flagged run scored")
        fold = r["fold"]
        ok = {"near GPU": q["hardware"] == fold, "GPU family": FAMILY[q["hardware"]] == fold,
              "newer generation": q["hardware"] in ("b200", "b300", "mi355x"), "model": q["model"] == fold,
              "architecture": DESIGN[q["model"]] == fold,
              "both": fold == str((FAMILY[q["hardware"]], DESIGN[q["model"]]))}[level]
        check(ok, f"{level} {fold}: run {r['id']} does not belong")
check(len(by) == 6, "six levels expected")
for level in ("near GPU", "GPU family", "model", "architecture", "both"):
    check(len(by[level]) == 3286, f"{level} should score 3286 runs")
check(len(by["newer generation"]) == 2188, "newer generation should score 2188 runs")
check({r["fold"] for r in by["near GPU"]} == set(FAMILY), "seven GPUs expected")
check(len({r["fold"] for r in by["model"]}) == 10, "ten models expected")
check(len({r["fold"] for r in by["architecture"]}) == 8, "eight designs expected")
check(len({r["fold"] for r in by["both"]}) == 32, "32 both folds expected")

near = by["near GPU"]
over = [r["id"] for r in near if float(r["uncalibrated"]) > 1.02 * float(r["measured"])]
check(not over, f"runs more than 2% faster than the roofline limit: {over}")

stats = {}
txt = (RES / "eval_results.txt").read_text()
for level, rs in by.items():
    y = np.array([float(r["measured"]) for r in rs])
    folds = [r["fold"] for r in rs]
    block = txt.split(f"\n{level}: ")[1].split("\n\n")[0]
    st = stats[level] = {}
    for m in METHODS:
        p = np.array([float(r[m]) for r in rs])
        e = np.abs(p / y - 1)
        worst = max(np.median(e[[f == u for f in folds]]) for u in dict.fromkeys(folds))
        st[m] = dict(median=np.median(e), p90=np.percentile(e, 90), worst=worst, err=e)
        line = found(rf"^\s+{m}\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", block, f"{level} {m} missing from results", re.M)
        for g, k in zip(line.groups() if line else (), ("median", "p90", "worst")):
            check(abs(float(g) - round(st[m][k] * 100, 1)) < 0.051, f"{level} {m} {k}: file {g}, derived {st[m][k]:.3%}")

    def key(r):
        q = raw[r["id"]]
        prec = "bf16" if run_of(q) in BF16_RUNS else q["precision"]
        return (q["model"], q["hardware"], q["framework"], prec, q["isl"], q["osl"])
    keys = [key(r) for r in rs]
    cs = sorted(set(keys), key=str)
    groups = [np.flatnonzero([k == c for k in keys]) for c in cs]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([groups[i] for i in b]) for b in rng.integers(0, len(cs), size=(2000, len(cs)))]
    st["ci"] = {}
    for m in ("boosting", "direct hybrid", "correction hybrid"):
        d = [np.median(st["roofline"]["err"][i]) - np.median(st[m]["err"][i]) for i in boots]
        lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
        st["ci"][m] = (lo, hi)
        g = found(rf"roofline minus {m}: ([+-][\d.]+)%, 95% interval ([+-][\d.]+)% to ([+-][\d.]+)%", block, f"{level}: interval {m} missing")
        check(g is not None and abs(float(g.group(2)) - round(lo * 100, 1)) < 0.051 and abs(float(g.group(3)) - round(hi * 100, 1)) < 0.051,
              f"{level} {m}: interval file {g.groups()}, derived {lo:.3%} {hi:.3%}")



def beats(level, a, b):
    """Method a has lower median error than b, with the paired interval excluding zero."""
    s = stats[level]
    if a == "roofline":
        return s[a]["median"] < s[b]["median"] and s["ci"][b][1] < 0
    if b == "roofline":
        return s[a]["median"] < s[b]["median"] and s["ci"][a][0] > 0
    raise ValueError


# Claim 1, accuracy falls with distance.
c = [stats[x]["correction hybrid"]["median"] for x in ("near GPU", "GPU family", "newer generation")]
check(c[0] < c[1] < c[2], "claim 1: correction hybrid should worsen with GPU distance")
check(all(stats[x]["correction hybrid"]["median"] > c[0] for x in ("model", "architecture", "both")), "claim 1: near GPU should be easiest")
for level in ("near GPU", "GPU family", "newer generation"):
    check(beats(level, "correction hybrid", "roofline"), f"claim 2: correction hybrid should beat roofline at {level}")
for level in ("model", "architecture", "both"):
    lo_, hi_ = stats[level]["ci"]["correction hybrid"]
    check(lo_ < 0 < hi_, f"correction hybrid versus roofline should be a tie at {level}")
# Claim 3, comparisons beat a spec-sheet rule when the gap is clear.
rt = (RES / "eval_ratio.txt").read_text()
for level in stats:
    b_ = rt.split(f"\n{level}: ")[1].split("\n\n")[0]
    c_ = found(r"correction hybrid\s+[\d.]+%\s+[\d.]+%\s+[\d.]+%\s+\d+%\s+(\d+)%", b_, f"{level}: correction hybrid missing from eval_ratio.txt")
    s2 = found(r"spec sheet\s+\d+%\s+(\d+)%", b_, f"{level}: spec sheet missing from eval_ratio.txt")
    check(c_ is not None and s2 is not None and int(c_.group(1)) > int(s2.group(1)), f"claim 3: correction hybrid should beat the spec sheet at {level}")

# Time-based milestone, recomputed from code.
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "t.txt"
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/eval_time.py"), str(out)], check=True, capture_output=True)
    check(out.read_text() == (RES / "eval_time.txt").read_text(), "time-based milestone does not reproduce")
cuts = re.findall(r"cut (\S+):.*\n  roofline\s+all\s+([\d.]+)%.*\n  correction\s+all\s+([\d.]+)%.*\n  direct\s+all\s+([\d.]+)%", (RES / "eval_time.txt").read_text())
check(len(cuts) == 7, "seven cuts expected")
check(all(float(c[2]) < float(c[1]) for c in cuts), "time: correction hybrid should beat roofline at every cut")

# Post-hoc.
# Post-hoc predictions hold measured values, and scripts/eval_posthoc.py rebuilds them.
POSTHOC = (RES / "eval_posthoc_predictions.csv").exists()
if not POSTHOC and not WITHOUT_POSTHOC:
    check(False, "eval_posthoc_predictions.csv missing: run scripts/eval_posthoc.py, or pass --without-posthoc")
if POSTHOC:
    ph = list(csv.DictReader(open(RES / "eval_posthoc_predictions.csv")))
    pb = defaultdict(list)
    for r in ph:
        pb[r["level"]].append(r)
    ptxt = (RES / "eval_posthoc.txt").read_text()
    cov = {}
    for level, rs in pb.items():
        idx = {(r["fold"], r["id"]): r for r in by[level]}
        y = np.array([float(r["measured"]) for r in rs])
        block = ptxt.split(f"\n{level}: ")[1].split("\n\n")[0]
        h = np.array([float(r["hierarchical"]) for r in rs])
        he = np.abs(h / y - 1)
        hm = found(r"hierarchical\s+([\d.]+)%", block, f"{level}: hierarchical missing from eval_posthoc.txt")
        check(hm is not None and abs(float(hm.group(1)) - round(np.median(he) * 100, 1)) < 0.051, f"{level} hierarchical median")
        cov[level] = {}
        for name, col, qc in (("correction", "correction hybrid", "q_correction"), ("roofline", "roofline", "q_roofline")):
            p = np.array([float(idx[(r["fold"], r["id"])][col]) for r in rs])
            q = np.array([float(r[qc]) for r in rs])
            c = float((np.abs(np.log(p / y)) <= q).mean())
            cov[level][name] = c
            g = found(rf"{name}\s+[\d.]+%\s+[\d.]+%\s+[\d.]+%\s+([\d.]+)%", block, f"{level}: {name} coverage missing")
            check(g is not None and abs(float(g.group(1)) - round(c * 100, 1)) < 0.051, f"{level} {name} coverage")
        check(np.median(he) > stats[level]["correction hybrid"]["median"], f"{level}: hierarchical should lose to correction")
    for level, m in stats.items():
        if level == "near GPU":
            check(float(np.median(np.abs(np.array([float(r["hierarchical"]) for r in pb[level]]) / np.array([float(r["measured"]) for r in pb[level]]) - 1))) < m["roofline"]["median"], "hierarchical should beat roofline on near GPU")

print(f"{N['checked']} checks, {len(FAIL)} failed")
if not POSTHOC:
    print("Not checked: the post-hoc hierarchical model and interval coverage, since eval_posthoc_predictions.csv is missing.")
print("Not re-derived, since they need a full refit: the stability and with-flagged columns of eval_results.txt.")
for f in FAIL[:40]:
    print("FAIL", f)
sys.exit(1 if FAIL else 0)
