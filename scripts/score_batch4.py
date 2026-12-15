"""Score batch 4 against its hypotheses.

Every method is frozen; nothing is refitted. Each run is predicted by the roofline TPOT, the correction hybrid and
calibrated roofline trained on InferenceX (data/frozen/final), the same two trained with batches 1 and 2
(data/frozen/retrained), and WattGPU as released, which is reported but tests no hypothesis. One and two runs on the
target calibrate the hybrids, the calibrated roofline and the roofline TPOT as in batch 3: 1k/1k at the concurrency
nearest 8, then 8k/1k at the concurrency nearest 64. Check runs are every main run that is not a calibration run.

Only the seven settings of batch 3 are scored. Arm A's one-GPU runs of Qwen3-32B and Gemma 4 are batch 2's runs on
H100 SXM, at the same seven settings.

- H7, GPU count (arm A, H100 SXM at 1, 2 and 4 GPUs, Qwen3-32B and Gemma 4 26B-A4B): for every arm A model, the median
  share of the bound (roofline TPOT over measured TPOT, over its main runs at that GPU count) falls strictly from 1 to 2
  to 4 GPUs, and the correction hybrid trained on InferenceX has a lower median error on 4 GPUs than on 1.
- H8, new families (Granite 4.2 8B, OLMo 3 7B, MiniCPM5 2B, Nemotron 3 Nano 4B, on any GPU): the correction hybrid
  trained with batches 1 and 2 has a lower median error than the one trained on InferenceX alone, with a 95% interval
  resampling GPU and model groups.
- H1, repeated (the same new-family runs): the roofline TPOT rescaled by one run has a median error below 10% on the
  check runs.
- Reported without a hypothesis: Qwen3-32B in FP8 against BF16 on one H100 SXM, and WattGPU.

Usage: python -I scripts/score_batch4.py <new output folder> <run root> [<run root> ...]
"""
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
# Folder of the estimators trained with batches 1 and 2; SERVEROOFLINE_RETRAINED overrides it.
RETRAINED = Path(os.environ.get("SERVEROOFLINE_RETRAINED", ROOT / "data/frozen/retrained"))
OUT, ROOTS = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["score_new.py", str(OUT / "unused"), "-"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import score_new as sn  # noqa: E402
from serveroofline import batch4_specs as b4, calibrate as cal, frozen  # noqa: E402
from serveroofline import wattgpu_specs as ws  # noqa: E402

sn.GPUS.update(b4.GPUS)
sn.HARDWARE.update(b4.GPUS)
# WattGPU's memory and year features. A40: GDDR6, announced October 2020. RTX PRO 4500 Blackwell: GDDR7, announced
# March 2025.
ws.MEMORY_TYPE.update({"a40": "GDDR6", "rtxpro4500": "GDDR7", "rtxpro4500ws": "GDDR7", "mi350x": "HBM3e"})
ws.RELEASE_YEAR.update({"a40": 2020, "rtxpro4500": 2025, "rtxpro4500ws": 2025, "mi350x": 2025})
# Spec for the estimators, spec for WattGPU, and the attention-design label WattGPU reads. Nemotron-H's fixed-size
# Mamba-2 state takes the label of the closest design WattGPU knows, linear attention.
DESIGN = {"granite42_8b": "dense", "olmo3_7b": "sliding", "minicpm5_2b": "dense", "nemotron3_nano_4b": "linear"}
for key, label in DESIGN.items():
    sn.MODELS[key] = (b4.spec(key), b4.spec(key), label)
# Qwen3-32B and Gemma 4 keep the specs batch 2 scored them with; the FP8 checkpoint has the BF16 one's shape.
sn.MODELS["qwen3_32b_fp8"] = sn.MODELS["qwen3_32b"]
FP8 = {"qwen3_32b_fp8"}
_precision = sn.precision
sn.precision = lambda model: "fp8" if model in FP8 else _precision(model)

ARM_A = {"qwen3_32b", "gemma4_26b"}
NEW = {"granite42_8b", "olmo3_7b", "minicpm5_2b", "nemotron3_nano_4b"}
SETTINGS = {("1k1k", 1), ("1k1k", 8), ("1k1k", 64), ("8k1k", 2), ("8k1k", 16), ("8k1k", 64), ("1k8k", 8)}
CAL = ["hybrid", "roofline", "limit", "re_hybrid", "re_roofline"]
NAME = re.compile(r"^(?:(?P<kind>repeat)_)?(?P<model>" + "|".join(sorted(ARM_A | NEW | FP8, key=len, reverse=True))
                  + r")_(?P<gpu>" + "|".join(b4.GPUS) + r")_tp(?P<tp>\d)_(?P<id>[0-9T]+)$")


def collect(roots):
    rows = []
    for d in sorted(p for root in roots for p in root.rglob("*") if p.is_dir()):
        m = NAME.match(d.name)
        if not m:
            continue
        for f in sorted(d.glob("*conc*.json")):
            s = re.search(r"(1k1k|8k1k|1k8k)_conc(\d+)", f.name)
            if not s:
                continue
            res = json.loads(f.read_bytes())
            if (s[1], int(s[2])) not in SETTINGS:
                continue
            rows.append(dict(run=d.name, kind=m["kind"] or "main", model=m["model"], gpu=m["gpu"], tp=int(m["tp"]),
                             shape=s[1], conc=int(s[2]), file=f.name, requests=res["completed"],
                             failed=res.get("failed", 0), measured=res["median_tpot_ms"]))
    return pd.DataFrame(rows)


def predict(df):
    """Zero-shot predictions in milliseconds, the load two-run calibration uses, and the share of the bound."""
    df = sn.score(df)  # hybrid, roofline, limit, batch, wattgpu
    re_meta = json.loads((RETRAINED / "freeze.json").read_bytes())
    re_hyb = XGBRegressor()
    re_hyb.load_model(RETRAINED / "correction_hybrid.json")
    _, meta = frozen.load()
    fit = meta["roofline"]
    b = next(v for v in cal.VARIANTS if v.name == fit["variant"])
    re_roof = cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, frozen.FRAMEWORKS, layout=b.layout,
                          shared_penalty=fit["penalty"], overhead_per=fit["overhead_per"])
    re_roof.scale = tuple(np.array(x) for x in re_meta["roofline"]["scale"])
    re_theta = np.array(re_meta["roofline"]["theta"])
    rh, rr, load = [], [], []
    for x in df.itertuples():
        isl, osl = sn.SHAPES[x.shape]
        r, run = sn.runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)
        limit = float(cal.v0_tpot([run])[0])
        rh.append(frozen.corrected(re_hyb, frozen.features(sn.MODELS[x.model][0], sn.GPUS[x.gpu], r["precision"], isl,
                                                           osl, run, limit), limit) * 1e3)
        rr.append(float(re_roof.predict(re_theta, [run])[0]) * 1e3)
        load.append(np.log(x.conc * run.context))
    df = df.assign(re_hybrid=rh, re_roofline=rr, load=load)
    return df.assign(share=df.limit / df.measured)


def pick(g, shape, target, higher):
    s = g[g["shape"] == shape]
    if s.empty:
        return None
    gap = (np.log(s.conc) - np.log(target)).abs().round(9)
    return s.assign(gap=gap, tie=-s.conc if higher else s.conc).sort_values(["gap", "tie"]).index[0]


def rescale(rows, method, first, second, two):
    """One run rescales by its log ratio; two runs interpolate the log ratio along the load, clipped at both ends."""
    r1 = np.log(rows.at[first, "measured"] / rows.at[first, method])
    pred, load = rows[method], rows["load"]
    if not two or second is None or rows.at[first, "load"] == rows.at[second, "load"]:
        return pred * np.exp(r1)
    r2 = np.log(rows.at[second, "measured"] / rows.at[second, method])
    x1, x2 = rows.at[first, "load"], rows.at[second, "load"]
    return pred * np.exp(r1 + np.clip((load - x1) / (x2 - x1), 0, 1) * (r2 - r1))


def calibrate(main):
    """One and two runs on the target, per GPU, GPU count and model; marks the calibration runs."""
    main = main.copy()
    main["calibration_run"] = ""
    for _, g in main.groupby(["gpu", "tp", "model"]):
        first, second = pick(g, "1k1k", 8, False), pick(g, "8k1k", 64, True)
        main.loc[first, "calibration_run"] = "first"
        if second is not None:
            main.loc[second, "calibration_run"] = "second"
        rows = main.loc[g.index]
        for m in CAL:
            main.loc[g.index, f"{m}_one"] = rescale(rows, m, first, second, False)
            main.loc[g.index, f"{m}_two"] = rescale(rows, m, first, second, True)
    return main


def errors(df, col):
    return 100 * (df[col] / df.measured - 1).abs()


def boot(df, a, b, keys=("gpu", "model"), n=2000, seed=0):
    """Median error of a minus that of b, with a 95% interval resampling the groups named by `keys`."""
    groups = list(df.groupby(list(keys)).groups.values())
    ea, eb = errors(df, a), errors(df, b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(ea.loc[idx].median() - eb.loc[idx].median())
    return ea.median() - eb.median(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def hypotheses(main):
    """The three hypotheses on scored main runs. Returns a dict of outcomes and the report lines."""
    out, L = {}, []
    a = main[main.model.isin(ARM_A) & (main.gpu == "h100")]
    h7 = []
    for model, g in a.groupby("model"):
        shares = g.groupby("tp").share.median()
        err = g.assign(e=errors(g, "hybrid")).groupby("tp").e.median()
        ok = list(shares.index) == [1, 2, 4] and shares.is_monotonic_decreasing and shares.is_unique \
            and bool(err[4] < err[1])
        h7.append(ok)
        L.append(f"  H7 {model}: median share by GPU count " + ", ".join(f"{t}: {v:.2f}" for t, v in shares.items())
                 + "; hybrid median error " + ", ".join(f"{t}: {v:.1f}%" for t, v in err.items())
                 + f" -> {'holds' if ok else 'does not hold'}")
    out["H7"] = bool(h7) and all(h7)
    L.append(f"  H7 -> {'holds' if out['H7'] else 'does not hold'} for {'every' if h7 else 'no'} arm A model")
    check = main[main.model.isin(NEW) & (main.calibration_run == "") & (main.gpu != "mi350x")]
    if check.empty:
        out["H8"] = out["H1"] = None
        L.append("  H8, H1: no new-family check runs")
        return out, L
    d = boot(check, "re_hybrid", "hybrid")
    out["H8"] = d[0] < 0
    L.append(f"  H8 hybrid trained with batches 1 and 2 against InferenceX alone: {d[0]:+.1f} ({d[1]:+.1f}, {d[2]:+.1f}),"
             f" n={len(check)} -> {'holds' if out['H8'] else 'does not hold'}")
    h1 = errors(check, "limit_one").median()
    out["H1"] = h1 < 10
    L.append(f"  H1 roofline TPOT with one run: {h1:.1f}% -> {'holds' if out['H1'] else 'does not hold'}")
    return out, L


def line(df, col, label):
    e = errors(df, col)
    slow = 100 * (df[col] > df.measured).mean()
    return f"  {label:34} {e.median():6.1f}% ({e.quantile(.9):4.0f}, {e.quantile(.99):4.0f})  too slow {slow:3.0f}%  n={len(df)}"


def main():
    df = collect(ROOTS)
    assert len(df), "no runs found"
    failed = df[df.failed > 0]
    df = predict(df[df.failed == 0].reset_index(drop=True))
    main_runs = calibrate(df[df.kind == "main"])
    out, lines = hypotheses(main_runs)
    OUT.mkdir(parents=True)
    df.to_csv(OUT / "scores.csv", index=False)
    main_runs.to_csv(OUT / "calibration.csv", index=False)
    check = main_runs[main_runs.calibration_run == ""]
    L = ["Batch 4, scored once.", "Median TPOT error (90th, 99th percentile), share predicted too slow, on check runs.", "",
         f"Main benchmarks {len(main_runs)}, check runs {len(check)}, benchmarks with failed requests excluded "
         f"{len(failed)}", ""]
    for (gpu, tp), g in check.groupby(["gpu", "tp"]):
        L.append(f"{gpu} x{tp} (n={len(g)})")
        for m in ("hybrid", "roofline", "limit", "re_hybrid", "re_roofline", "wattgpu"):
            L.append(line(g, m, f"{m}, zero-shot"))
        for m in CAL:
            L.append(line(g, f"{m}_one", f"{m}, one run"))
        L.append("")
    amd = main_runs[(main_runs.gpu == "mi350x") & (main_runs.calibration_run == "")]
    if len(amd):
        d = boot(amd, "re_hybrid", "hybrid", keys=("model",))
        out["H8c"], out["H1c"] = d[0] < 0, errors(amd, "limit_one").median() < 10
        lines += [f"  H8c (MI350X) hybrid trained with batches 1 and 2 against InferenceX alone: {d[0]:+.1f} ({d[1]:+.1f}, "
                  f"{d[2]:+.1f}), n={len(amd)} -> {'holds' if out['H8c'] else 'does not hold'}",
                  f"  H1c (MI350X) roofline TPOT with one run: {errors(amd, 'limit_one').median():.1f}% -> "
                  f"{'holds' if out['H1c'] else 'does not hold'}"]
    L += ["Hypotheses"] + lines + ["", "FP8 against BF16, Qwen3-32B on one H100 SXM (median share of the bound; "
                                        "median error of the hybrid trained on InferenceX)"]
    for model in ("qwen3_32b", "qwen3_32b_fp8"):
        g = main_runs[(main_runs.model == model) & (main_runs.gpu == "h100") & (main_runs.tp == 1)]
        if len(g):
            L.append(f"  {model}: share {g.share.median():.2f}, hybrid {errors(g, 'hybrid').median():.1f}%, n={len(g)}")
    (OUT / "batch4.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return out


if __name__ == "__main__":
    main()
