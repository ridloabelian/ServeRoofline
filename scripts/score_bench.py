"""Score the frozen estimator on batch 1 of ServeRoofline-Bench.

The saved results in data/results/bench are the single scoring pass of each test, scores for A100 and RTX A6000 and
scores_rtx6000pro for RTX PRO 6000. Rerunning writes to a new folder, to reproduce them.

Usage: python scripts/score_bench.py <ServeRoofline-Bench folder> <new output folder>
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serveroofline import calibrate as cal, batch1_specs as cs, frozen  # noqa: E402
from serveroofline.api import SERVED  # noqa: E402
from serveroofline.specs import HARDWARE, LLAMA_3_3_70B  # noqa: E402

BENCH, FOLDER = Path(sys.argv[1]), Path(sys.argv[2])
if FOLDER.exists():
    sys.exit(f"{FOLDER} exists, results files are never overwritten")
LINKS = {"a100": 600e9, "rtxa6000": 63e9, "rtx6000pro": cs.RTX_PRO_6000.link_bw}
GPUS = {"a100": cs.A100, "rtxa6000": cs.RTX_A6000, "rtx6000pro": cs.RTX_PRO_6000}
GPU_KEYS = {"A100 80GB": "a100", "RTX A6000": "rtxa6000", "RTX PRO 6000": "rtx6000pro"}
# Each test was scored once, with its own declared peak-speed check and its own output files.
TESTS = {"scores": ("a100", "rtxa6000"), "scores_rtx6000pro": ("rtx6000pro",)}
SENSITIVITY = {"a100": "true BF16 peak", "rtxa6000": "true BF16 peak", "rtx6000pro": "2,000 TF FP8 peak"}
SPECS = {"qwen35_9b": cs.QWEN3_5_9B, "gemma4_26b": cs.GEMMA4_26B, "llama33": LLAMA_3_3_70B}
NAMES = {"qwen35_9b": "Qwen3.5-9B", "gemma4_26b": "Gemma 4 26B", "llama33": "Llama 3.3 70B"}
FW = frozen.FRAMEWORKS


def measured_runs():
    """Measured runs in a fixed order of setup, then of saved run name."""
    runs = pd.read_parquet(BENCH / "runs.parquet")
    runs = runs[runs.run_type == "measured"].copy()
    runs["key"] = runs.model.map({name: key for key, name in NAMES.items()})
    runs["gpu_key"] = runs.gpu.map(GPU_KEYS)
    runs["setup"] = runs.key + "_" + runs.gpu_key + "_tp" + runs.gpus.astype(str)
    return [r for _, r in runs.sort_values(["setup", "run"]).iterrows()]


def row(gpu, model, shape, conc, tp, tpot):
    isl, osl = (1024, 1024) if shape == "1k1k" else (8192, 1024)
    return {"id": "x", "hardware": gpu, "framework": "vllm", "model": model, "isl": isl, "osl": osl, "conc": conc,
            "decode_tp": tp, "prefill_tp": tp, "decode_ep": 1, "decode_dp_attention": False, "spec_method": "none",
            "disagg": False, "is_multinode": False, "precision": "fp8" if model == "llama33" else "bf16",
            "metrics": {"median_tpot": tpot}}


def times(r, spec):
    wanted = {"x": "t"}
    if spec is LLAMA_3_3_70B:
        return cal.llama70b_runs([r], wanted, {"t"}, metric="median_tpot", recipe=True, fp4=True)[0][2]
    return cal.moe_runs([r], wanted, {"t"}, spec, lambda _: SERVED, {}, metric="median_tpot")[0][2]


def score(true_peak):
    for key, hw in GPUS.items():
        hw = cs.with_link(hw, LINKS[key])
        if true_peak:
            hw = replace(hw, peak_flops_fp8=2000e12) if key == "rtx6000pro" else cs.true_peak(hw)
        HARDWARE[key] = hw
    model, meta = frozen.load()
    assert meta["features"][:4] == ["log2_batch", "log2_isl", "log2_osl", "tp"] and len(meta["features"]) == 26
    fit = meta["roofline"]
    b = next(v for v in cal.VARIANTS if v.name == fit["variant"])
    roofline = cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout,
                           shared_penalty=fit["penalty"], overhead_per=fit["overhead_per"])
    roofline.scale = tuple(np.array(x) for x in fit["scale"])
    theta = np.array(fit["theta"])
    rows = []
    for saved in measured_runs():
        key, gpu, tp, shape, conc = saved.key, saved.gpu_key, saved.gpus, saved["shape"], saved.concurrency
        r = row(gpu, key, shape, conc, tp, saved.median_tpot_ms / 1e3)
        run = times(r, SPECS[key])
        limit = float(cal.v0_tpot([run])[0])
        x = frozen.features(SPECS[key], HARDWARE[gpu], r["precision"], r["isl"], r["osl"], run, limit)
        hybrid = frozen.corrected(model, x, limit)
        rows.append(dict(model=NAMES[key], gpu=gpu, tp=tp, shape=shape, conc=conc, batch=run.batch,
                         measured=saved.median_tpot_ms, hybrid=hybrid * 1e3, limit=limit * 1e3,
                         roofline=float(roofline.predict(theta, [run])[0]) * 1e3, failed=saved.failed,
                         p90_ttft=saved.p90_ttft_ms, median_ttft=saved.median_ttft_ms))
    return pd.DataFrame(rows)


def table(df, by):
    lines = []
    for name, g in df.groupby(by, sort=False):
        e = {m: 100 * (g[m] - g.measured).abs() / g.measured for m in ("hybrid", "roofline", "limit")}
        over = 100 * (g.hybrid > g.measured).mean()
        ratio = g.hybrid / g.measured
        lines.append(f"  {str(name):32} n={len(g):3}  hybrid {e['hybrid'].median():6.1f}% p90 {e['hybrid'].quantile(.9):6.1f}% "
                     f"p99 {e['hybrid'].quantile(.99):6.1f}%  roofline {e['roofline'].median():6.1f}%  limit {e['limit'].median():6.1f}%  "
                     f"over {over:3.0f}%  ratio {ratio.min():.2f} to {ratio.max():.2f}")
    return lines


def report(primary):
    gpus = sorted(set(primary.gpu))
    out = [f"Independent test on {', '.join(gpus)}, frozen estimator, one scoring pass.", ""]
    out += ["By model"] + table(primary, "model") + ["", "By GPU"] + table(primary, "gpu")
    out += ["", "By setup"] + table(primary, ["model", "gpu", "tp"])
    out += ["", "By prompt shape"] + table(primary, "shape")
    below = primary[primary.measured < primary.limit]
    out += ["", f"Runs measured below the roofline limit, {len(below)} of {len(primary)}"]
    e = 100 * (primary.sens_hybrid - primary.measured).abs() / primary.measured
    out += ["", f"Sensitivity, {SENSITIVITY[gpus[0]]}"]
    for name, g in primary.groupby("model", sort=False):
        out.append(f"  {name:32} hybrid {e[g.index].median():6.1f}%")
    out += ["", "Running batch below concurrency"]
    for name, g in primary.groupby("model", sort=False):
        out.append(f"  {name:32} {(g.batch < g.conc).sum()} of {len(g)}")
    return out


def main():
    primary = score(False)
    sensitivity = score(True)
    assert len(primary) == 224 and (primary.failed == 0).all()
    primary["sens_hybrid"], primary["sens_limit"] = sensitivity.hybrid, sensitivity.limit
    FOLDER.mkdir(parents=True)
    for name, gpus in TESTS.items():
        part = primary[primary.gpu.isin(gpus)].reset_index(drop=True)
        (FOLDER / f"{name}.csv").write_text(part.to_csv(index=False))
        (FOLDER / f"{name}.txt").write_text("\n".join(report(part)) + "\n")
        print(f"{name}: {len(part)} runs")


if __name__ == "__main__":
    main()
