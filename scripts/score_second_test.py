"""Score every method on batch 2 (H100 SXM, L40S, 2x L40S).

Every method is frozen; nothing is refitted.

- Correction hybrid, calibrated roofline, roofline TPOT and WattGPU as released: score_new.py, unchanged.
- WattGPU, notebook version: the frozen model in data/frozen/wattgpu_notebook, checked against its hash.
- GenZ at its defaults and with the frozen calibration factor, on the models it ships configs for. Its GPU systems
  are built from our hardware table as in eval_genz.py, and must equal the frozen systems where those exist.
- Bandwidth scaling from the A100 runs of batch 1, the median over matching references.
- One- and two-run calibration per GPU and model, scored on the runs that are not calibration runs.
Also GenZ on batch 1's 1k/8k Llama 3.3 70B runs.

Usage: python -I scripts/score_second_test.py <measurements repository> <new output folder>
"""
import hashlib
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
CLOUD = EXP / "data/results/cloud"
ONPREM = EXP / "data/results/onprem"
# Runs from the thermally throttled H100 host (h100/INVALID_throttled_host.txt) are excluded.
INVALID = {"qwen3_4b_h100_tp1_20261105T220753"}
sys.argv = ["score_new.py", str(OUT / "unused")] + [str(CLOUD / p) for p in ("h100", "l40s", "l40s_tp2")]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import score_new as sn  # noqa: E402
from GenZ import decode_moddeling  # noqa: E402
from serveroofline import batch1_specs as cs  # noqa: E402
from serveroofline import rules  # noqa: E402

FROZEN_GENZ = json.loads((ROOT / "data/frozen/genz/freeze.json").read_text())
FROZEN_NB = json.loads((ROOT / "data/frozen/wattgpu_notebook/freeze.json").read_text())
# GenZ ships configs for these of our models (genz-llm 0.0.16); it has none for Qwen3, Qwen3.5 or Gemma 4.
GENZ_MODEL = {"llama33": "meta-llama/Llama-3.1-70B", "llama31_8b": "meta-llama/Llama-3.1-8B"}
BW_REF = cs.A100.mem_bw
FIRST_TEST_NAMES = {"Gemma 4 26B": "gemma4_26b", "Qwen3.5-9B": "qwen35_9b", "Llama 3.3 70B": "llama33"}
METHODS = ["hybrid", "roofline", "limit", "wattgpu", "wattgpu_notebook"]
NAMES = {"hybrid": "correction hybrid", "roofline": "calibrated roofline", "limit": "roofline TPOT",
         "wattgpu": "WattGPU (paper)", "wattgpu_notebook": "WattGPU (notebook)", "genz": "GenZ",
         "genz_calibrated": "GenZ, calibrated", "bandwidth": "bandwidth scaling"}
CALIBRATED = ["hybrid", "roofline", "limit"]


def system(hw):
    """A GenZ system from our hardware table, as in eval_genz.py."""
    return {"Flops": rules.feature_peak(hw) / 1e12, "Memory_size": hw.mem_bytes / 1e9, "Memory_BW": hw.mem_bw / 1e9,
            "ICN": hw.link_bw / 1e9, "real_values": True}


def genz(model, hw, precision, concurrency, prompt, output, tp):
    """GenZ decode step in seconds, or NaN when GenZ cannot place the model, as in eval_genz.py."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = decode_moddeling(model=model, batch_size=int(concurrency), input_tokens=int(prompt),
                                   output_tokens=int(round((output - 1) / 2)), Bb=1, system_name=system(hw),
                                   bits=precision, tensor_parallel=int(tp))
        return out["Latency"] / 1e3
    except ValueError:
        return float("nan")


def summary(pred, measured):
    pred, measured = np.asarray(pred, float), np.asarray(measured, float)
    ok = np.isfinite(pred)
    if not ok.any():
        return "no prediction"
    e = np.abs(pred[ok] / measured[ok] - 1)
    slow = (pred[ok] > measured[ok]).mean()
    return f"{np.median(e):6.1%} ({np.percentile(e, 90):5.0%}, {np.percentile(e, 99):5.0%})  too slow {slow:4.0%}  n={ok.sum()}"


def add_predictions(df):
    """WattGPU notebook, GenZ and bandwidth scaling, beside the frozen estimators from score_new.py."""
    blob = (ROOT / "data/frozen/wattgpu_notebook/model.pkl").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == FROZEN_NB["model_sha256"], "WattGPU notebook model changed"
    nb = pickle.loads(blob)
    w = sys.modules["eval_wattgpu"]
    isl = df["shape"].map(lambda s: sn.SHAPES[s][0])
    osl = df["shape"].map(lambda s: sn.SHAPES[s][1])
    feats = [w.features(x.conc, i, o, x.tp, sn.precision(x.model), "vllm", sn.MODELS[x.model][2], sn.MODELS[x.model][1],
                        x.gpu, sn.GPUS[x.gpu], False) for x, i, o in zip(df.itertuples(), isl, osl)]
    df["wattgpu_notebook"] = np.exp(nb.predict(pd.DataFrame(feats))) * 1e3

    for gpu, hw in sn.GPUS.items():
        if gpu in FROZEN_GENZ["systems"]:
            assert system(hw) == FROZEN_GENZ["systems"][gpu], f"GenZ system for {gpu} differs from the freeze"
    g = [genz(GENZ_MODEL[x.model], sn.GPUS[x.gpu], sn.precision(x.model), x.conc, i, o, x.tp) * 1e3
         if x.model in GENZ_MODEL else np.nan for x, i, o in zip(df.itertuples(), isl, osl)]
    df["genz"] = g
    df["genz_calibrated"] = df.genz * FROZEN_GENZ["calibration_factor"]

    first = pd.read_csv(ONPREM / "batch1_scores.csv")
    first["model"] = first.model.map(FIRST_TEST_NAMES)
    third = pd.read_csv(ONPREM / "batch3_scores/scores.csv")
    refs = pd.concat([first, third[third.kind == "main"]])
    refs = refs[refs.gpu == "a100"]
    bw = []
    for x in df.itertuples():
        r = refs[(refs.model == x.model) & (refs.tp == x.tp) & (refs["shape"] == x.shape) & (refs.conc == x.conc)]
        bw.append(np.median(r.measured * BW_REF / sn.GPUS[x.gpu].mem_bw) if len(r) else np.nan)
    df["bandwidth"] = bw
    return df


def calibration(main):
    """One- and two-run calibration per GPU and model."""
    main = main.copy()
    main["load"] = [np.log(x.conc * sn.runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)[1].context)
                    for x in main.itertuples()]
    main["calibration_run"] = ""
    for m in CALIBRATED:
        main[f"{m}_one"] = main[m]
        main[f"{m}_two"] = main[m]
    for (gpu, model), g in main.groupby(["gpu", "model"]):
        def pick(shape, target, higher):
            s = g[g["shape"] == shape]
            if s.empty:
                return None
            gap = (np.log(s.conc) - np.log(target)).abs().round(9)
            return s.assign(gap=gap, tie=-s.conc if higher else s.conc).sort_values(["gap", "tie", "tp"]).index[0]
        first = pick("1k1k", 8, False)
        second = pick("8k1k", 64, True)
        if second is None:
            second = pick("1k8k", 64, True)
        assert first is not None, (gpu, model)
        main.loc[first, "calibration_run"] = "first"
        if second is not None:
            main.loc[second, "calibration_run"] = "second"
        for m in CALIBRATED:
            r1 = np.log(main.at[first, "measured"] / main.at[first, m])
            main.loc[g.index, f"{m}_one"] = main.loc[g.index, m] * np.exp(r1)
            if second is None:
                main.loc[g.index, f"{m}_two"] = main.loc[g.index, m] * np.exp(r1)
                continue
            r2 = np.log(main.at[second, "measured"] / main.at[second, m])
            x1, x2 = main.at[first, "load"], main.at[second, "load"]
            t = np.clip((main.loc[g.index, "load"] - x1) / (x2 - x1), 0, 1)
            main.loc[g.index, f"{m}_two"] = main.loc[g.index, m] * np.exp(r1 + t * (r2 - r1))
    return main


def long_output_genz():
    """GenZ on the first test's 1k/8k Llama 3.3 70B runs, which were measured after GenZ was frozen."""
    third = pd.read_csv(ROOT / "data/results/bench/scores_1k8k.csv")
    t = third[(third.kind == "main") & (third.model == "llama33")].copy()
    hw = {"a100": cs.with_link(cs.A100, 600e9), "rtxa6000": cs.with_link(cs.RTX_A6000, 63e9), "rtx6000pro": cs.RTX_PRO_6000}
    for gpu, h in hw.items():
        assert system(h) == FROZEN_GENZ["systems"][gpu], gpu
    t["genz"] = [genz(GENZ_MODEL["llama33"], hw[x.gpu], "fp8", x.conc, 1024, 8192, x.tp) * 1e3 for x in t.itertuples()]
    t["genz_calibrated"] = t.genz * FROZEN_GENZ["calibration_factor"]
    return t


def main():
    df = sn.collect()
    df = df[~df.run.isin(INVALID)].reset_index(drop=True)
    assert len(df) and (df.failed == 0).all()
    df = add_predictions(sn.score(df))
    interim = set(pd.read_csv(CLOUD / "scores_interim_20261106/scores.csv").run)
    df["seen_interim"] = df.run.isin(interim)
    main_runs = calibration(df[df.kind == "main"])
    OUT.mkdir(parents=True)
    df.to_csv(OUT / "scores.csv", index=False)
    main_runs.to_csv(OUT / "calibration.csv", index=False)
    (OUT / "comparisons.txt").write_text("\n".join(sn.comparisons(df)) + "\n")

    lines = ["Second independent test, scored once with every frozen method.",
             "Median TPOT error (90th, 99th percentile), share predicted too slow, number of runs.", "",
             f"Main benchmarks {len(main_runs)} from {main_runs.run.nunique()} setups; repeat benchmarks "
             f"{int((df.kind == 'repeat').sum())}; setups with interim scores viewed before the baselines were fixed: "
             f"{', '.join(sorted(set(main_runs.run[main_runs.seen_interim])))}", ""]
    groups = [("All", main_runs)] + [(f"{gpu.upper()}", g) for gpu, g in main_runs.groupby("gpu")]
    groups += [("Setups not seen before", main_runs[~main_runs.seen_interim])]
    for label, g in groups:
        lines.append(f"{label} (n={len(g)})")
        for m in METHODS:
            lines.append(f"  {NAMES[m]:22} {summary(g[m], g.measured)}")
        lines.append("")
    for base in ("genz", "bandwidth"):
        cov = main_runs[main_runs[base].notna()]
        lines.append(f"{NAMES[base]}, on the runs it covers: {len(cov)} of {len(main_runs)}, models "
                     f"{', '.join(sorted(cov.model.unique()))}")
        for label, g in [("All", cov)] + [(gpu.upper(), h) for gpu, h in cov.groupby("gpu")]:
            lines.append(f"  {label} (n={len(g)})")
            for m in ([base, "genz_calibrated"] if base == "genz" else [base]) + METHODS:
                lines.append(f"    {NAMES[m]:22} {summary(g[m], g.measured)}")
        lines.append("")
    scored = main_runs[main_runs.calibration_run == ""]
    lines.append(f"Calibration on one or two runs per GPU and model, scored on the {len(scored)} runs that are not "
                 f"calibration runs ({main_runs.groupby(['gpu', 'model']).ngroups} GPU-model groups)")
    for label, g in [("All", scored)] + [(gpu.upper(), h) for gpu, h in scored.groupby("gpu")]:
        lines.append(f"  {label} (n={len(g)})")
        for m in CALIBRATED:
            for v, suffix in (("none", ""), ("one run", "_one"), ("two runs", "_two")):
                lines.append(f"    {NAMES[m]:20} {v:9} {summary(g[m + suffix], g.measured)}")
        for m in ("wattgpu", "wattgpu_notebook"):
            lines.append(f"    {NAMES[m]:20} {'none':9} {summary(g[m], g.measured)}")
    lines.append("")
    t = long_output_genz()
    t.to_csv(OUT / "batch1_1k8k_genz.csv", index=False)
    lines.append(f"GenZ on the first test's 1k/8k Llama 3.3 70B runs (n={len(t)}, placed {int(t.genz.notna().sum())})")
    placed = t[t.genz.notna()]
    for m in ("genz", "genz_calibrated", "hybrid", "roofline", "limit", "wattgpu"):
        lines.append(f"  {NAMES[m]:22} {summary(placed[m], placed.measured)}")
    (OUT / "second_test.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
