"""Score batch 3, the test of one-run calibration on GPUs absent from every training set.

Every method is frozen; nothing is refitted.

- Zero-shot: the frozen correction hybrid, calibrated roofline and roofline TPOT; WattGPU in both versions; GenZ on
  the models it ships; bandwidth scaling from the most similar measured GPU's run with the same setting.
- Trained with batches 1 and 2: the correction hybrid, calibrated roofline and both WattGPU versions
  frozen in data/frozen/retrained.
- One and two runs on the target, for the hybrid, calibrated roofline and roofline TPOT, original and retrained.
- Constant baseline: the first calibration run's measured TPOT for every check run.
- Borrowed calibration from the most similar measured GPU, from the most similar model on the target, and from both.
Check runs are every main run that is not a calibration run. Hypotheses 1 to 5 are scored by median TPOT error,
with 95% bootstrap intervals of the difference, resampling GPU and model groups.

Usage: python -I scripts/score_confirmatory.py <measurements repository> <run root> <new output folder>
"""
import json
import pickle
import re
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
# Folder of the estimators trained with batches 1 and 2; SERVEROOFLINE_RETRAINED overrides it.
RETRAINED = Path(os.environ.get("SERVEROOFLINE_RETRAINED", ROOT / "data/frozen/retrained"))
EXP, RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["score_new.py", str(OUT / "unused"), "-"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import score_new as sn  # noqa: E402
from serveroofline import calibrate as cal, batch3_specs as cf, frozen, rules  # noqa: E402
from serveroofline import wattgpu_specs as ws  # noqa: E402

sn.GPUS.update(cf.GPUS)
sn.HARDWARE.update(cf.GPUS)
ws.MEMORY_TYPE.update(cf.MEMORY_TYPE)
ws.RELEASE_YEAR.update(cf.RELEASE_YEAR)
# Models new in this test: the same spec for the estimators and WattGPU, and their attention design.
for key, spec in cf.MODELS.items():
    sn.MODELS[key] = (spec, spec, "linear")
SECOND = ROOT / "data/results/evaluation/second_test"
GENZ_MODEL = {"llama33": "meta-llama/Llama-3.1-70B", "llama31_8b": "meta-llama/Llama-3.1-8B"}
QWEN3_SIZE = {"qwen3_4b": 4.02, "qwen3_8b": 8.19, "qwen3_14b": 14.77, "qwen3_32b": 32.76}
NAME = re.compile(r"^(?:(?P<kind>repeat)_)?(?P<model>[a-z0-9.]+(?:_[a-z0-9.]+)*?)_(?P<gpu>" + "|".join(cf.GPUS)
                  + r")_tp(?P<tp>\d)_(?P<id>[0-9T]+)$")
CAL = ["hybrid", "roofline", "limit", "re_hybrid", "re_roofline"]
ZERO = ["hybrid", "roofline", "limit", "wattgpu", "wattgpu_notebook", "re_hybrid", "re_roofline", "re_wattgpu",
        "re_wattgpu_notebook", "genz", "genz_calibrated", "bandwidth"]
BORROW = ["hybrid", "roofline", "limit"]


def collect():
    rows = []
    for d in sorted(p for p in RUNS.rglob("*") if p.is_dir()):
        m = NAME.match(d.name)
        if not m:
            continue
        for f in sorted(d.glob("*conc*.json")):
            s = re.search(r"(1k1k|8k1k|1k8k)_conc(\d+)", f.name)
            if not s:
                continue
            res = json.loads(f.read_bytes())
            rows.append(dict(run=d.name, kind=m["kind"] or "main", model=m["model"], gpu=m["gpu"], tp=int(m["tp"]),
                             shape=s[1], conc=int(s[2]), file=f.name, requests=res["completed"],
                             failed=res.get("failed", 0), measured=res["median_tpot_ms"]))
    return pd.DataFrame(rows)


FIRST = {"Gemma 4 26B": "gemma4_26b", "Qwen3.5-9B": "qwen35_9b", "Llama 3.3 70B": "llama33"}


def reference_runs(root):
    """Reference runs on the RTX PRO 6000 of the RTX 5090's models, measured alongside this test and never scored,
    with the frozen predictions that calibration borrows."""
    pat = re.compile(r"^(?P<model>qwen3_4b|qwen3_8b|llama31_8b)_rtx6000pro_tp1_\d+$")
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = pat.match(d.name)
        if not m:
            continue
        for f in sorted(d.glob("*conc*.json")):
            s = re.search(r"(1k1k|8k1k|1k8k)_conc(\d+)", f.name)
            res = json.loads(f.read_bytes())
            if s and res.get("failed", 0) == 0:
                rows.append(dict(gpu="rtx6000pro", model=m["model"], tp=1, shape=s[1], conc=int(s[2]),
                                 measured=res["median_tpot_ms"], kind="main"))
    ref = pd.DataFrame(rows)
    assert sorted(ref.groupby("model").size()) == [7, 7, 7], "each reference model needs its seven runs"
    return sn.score(ref)


def sibling_runs():
    """Main runs on the GPUs measured with our runner, with each method's prediction, load and calibration-run
    marks: the second test (H100 SXM, L40S) and the first test's RTX PRO 6000, including its 1k/8k batch, and the reference runs of the RTX 5090's models on it."""
    second = pd.read_csv(SECOND / "calibration.csv")
    g = EXP / "data/results/onprem"
    bench = ROOT / "data/results/bench"
    pro = pd.concat([pd.read_csv(bench / "scores_rtx6000pro.csv").assign(kind="main"), pd.read_csv(bench / "scores_1k8k.csv")])
    pro = pro[(pro.gpu == "rtx6000pro") & (pro.kind == "main")].copy()
    pro["model"] = pro.model.map(lambda m: FIRST.get(m, m))
    pro = pd.concat([pro, reference_runs(g / "confirm")], ignore_index=True)
    pro["load"] = [np.log(x.conc * sn.runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)[1].context)
                   for x in pro.itertuples()]
    pro = pro.reset_index(drop=True)
    pro["calibration_run"] = np.nan
    for _, h in pro.groupby("model"):
        pro.loc[pick(h, "1k1k", 8, False), "calibration_run"] = "first"
        s2 = pick(h, "8k1k", 64, True)
        if s2 is not None:
            pro.loc[s2, "calibration_run"] = "second"
    cols = ["gpu", "model", "tp", "shape", "conc", "measured", "hybrid", "roofline", "limit", "load", "calibration_run"]
    return pd.concat([second[cols], pro[cols]], ignore_index=True)


def genz_pred(df):
    from GenZ import decode_moddeling
    out = []
    for x in df.itertuples():
        if x.model not in GENZ_MODEL:
            out.append(np.nan)
            continue
        hw = sn.GPUS[x.gpu]
        system = {"Flops": rules.feature_peak(hw) / 1e12, "Memory_size": hw.mem_bytes / 1e9, "Memory_BW": hw.mem_bw / 1e9,
                  "ICN": hw.link_bw / 1e9, "real_values": True}
        isl, osl = sn.SHAPES[x.shape]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = decode_moddeling(model=GENZ_MODEL[x.model], batch_size=int(x.conc), input_tokens=isl,
                                     output_tokens=int(round((osl - 1) / 2)), Bb=1, system_name=system,
                                     bits=sn.precision(x.model), tensor_parallel=int(x.tp))
            out.append(r["Latency"])
        except ValueError:
            out.append(np.nan)
    return np.array(out, dtype=float)


def predict(df):
    """Every zero-shot prediction, in milliseconds, and the load used by two-run calibration."""
    df = sn.score(df)  # hybrid, roofline, limit, batch, wattgpu
    w = sys.modules["eval_wattgpu"]
    nb = pickle.loads((ROOT / "data/frozen/wattgpu_notebook/model.pkl").read_bytes())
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
    re_wp = pickle.loads((RETRAINED / "wattgpu_paper.pkl").read_bytes())
    re_wn = pickle.loads((RETRAINED / "wattgpu_notebook.pkl").read_bytes())
    feats, rh, rr, load = [], [], [], []
    for x in df.itertuples():
        isl, osl = sn.SHAPES[x.shape]
        r, run = sn.runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)
        limit = float(cal.v0_tpot([run])[0])
        rh.append(frozen.corrected(re_hyb, frozen.features(sn.MODELS[x.model][0], sn.GPUS[x.gpu], r["precision"], isl, osl,
                                                           run, limit), limit) * 1e3)
        rr.append(float(re_roof.predict(re_theta, [run])[0]) * 1e3)
        load.append(np.log(x.conc * run.context))
        feats.append(w.features(x.conc, isl, osl, x.tp, r["precision"], "vllm", sn.MODELS[x.model][2], sn.MODELS[x.model][1],
                                x.gpu, sn.GPUS[x.gpu], False))
    f = pd.DataFrame(feats)
    df = df.assign(wattgpu_notebook=np.exp(nb.predict(f)) * 1e3, re_hybrid=rh, re_roofline=rr,
                   re_wattgpu=re_wp.predict(f) * 1e3, re_wattgpu_notebook=np.exp(re_wn.predict(f)) * 1e3, load=load)
    df["genz"] = genz_pred(df)
    gz = json.loads((ROOT / "data/frozen/genz/freeze.json").read_bytes())
    df["genz_calibrated"] = df.genz * gz["calibration_factor"]
    ref = sibling_runs()
    bw = []
    for x in df.itertuples():
        sib = cf.SIBLING[x.gpu]
        r = ref[(ref.gpu == sib) & (ref.model == x.model) & (ref.tp == x.tp) & (ref["shape"] == x.shape) & (ref.conc == x.conc)]
        bw.append(np.median(r.measured * sn.GPUS[sib].mem_bw / sn.GPUS[x.gpu].mem_bw) if len(r) else np.nan)
    df["bandwidth"] = bw
    return df


def pick(g, shape, target, higher):
    s = g[g["shape"] == shape]
    if s.empty:
        return None
    gap = (np.log(s.conc) - np.log(target)).abs().round(9)
    return s.assign(gap=gap, tie=-s.conc if higher else s.conc).sort_values(["gap", "tie", "tp"]).index[0]


def factors(rows, method, first, second):
    """Log ratios at the two calibration runs and their loads; None for the second when absent."""
    r1 = np.log(rows.at[first, "measured"] / rows.at[first, method])
    if second is None:
        return r1, None, rows.at[first, "load"], None
    return r1, np.log(rows.at[second, "measured"] / rows.at[second, method]), rows.at[first, "load"], rows.at[second, "load"]


def apply(pred, load, f, two):
    r1, r2, x1, x2 = f
    if not two or r2 is None or x1 == x2:
        return pred * np.exp(r1)
    t = np.clip((load - x1) / (x2 - x1), 0, 1)
    return pred * np.exp(r1 + t * (r2 - r1))


def calibrate(main, first_rule=("1k1k", 8)):
    """Own-run, borrowed and constant predictions; marks calibration runs."""
    main = main.copy()
    main["calibration_run"] = ""
    groups = {}
    for (gpu, model), g in main.groupby(["gpu", "model"]):
        first = pick(g, first_rule[0], first_rule[1], False)
        second = pick(g, "8k1k", 64, True) if first_rule == ("1k1k", 8) else None
        groups[gpu, model] = (first, second)
        main.loc[first, "calibration_run"] = "first"
        if second is not None:
            main.loc[second, "calibration_run"] = "second"
        main.loc[g.index, "constant"] = main.at[first, "measured"]
        for m in CAL:
            f = factors(main, m, first, second)
            main.loc[g.index, f"{m}_one"] = apply(main.loc[g.index, m], main.loc[g.index, "load"], f, False)
            main.loc[g.index, f"{m}_two"] = apply(main.loc[g.index, m], main.loc[g.index, "load"], f, True)
    sib = sibling_runs()
    for (gpu, model), g in main.groupby(["gpu", "model"]):
        s = sib[(sib.gpu == cf.SIBLING[gpu]) & (sib.model == model)]
        near = None
        if model in QWEN3_SIZE:
            others = [m for m in main[main.gpu == gpu].model.unique() if m in QWEN3_SIZE and m != model]
            if others:
                near = min(others, key=lambda m: (abs(np.log(QWEN3_SIZE[m] / QWEN3_SIZE[model])), QWEN3_SIZE[m]))
        sm = sib[(sib.gpu == cf.SIBLING[gpu]) & (sib.model == near)] if near else sib.iloc[:0]
        for m in BORROW:
            for v, two in (("one", False), ("two", True)):
                if len(s):
                    s1 = s[s.calibration_run == "first"].index[0]
                    s2 = s[s.calibration_run == "second"].index
                    f = factors(sib, m, s1, s2[0] if len(s2) else None)
                    main.loc[g.index, f"{m}_gpu_{v}"] = apply(main.loc[g.index, m], main.loc[g.index, "load"], f, two)
                if near:
                    n1, n2 = groups[gpu, near]
                    f = factors(main, m, n1, n2)
                    main.loc[g.index, f"{m}_model_{v}"] = apply(main.loc[g.index, m], main.loc[g.index, "load"], f, two)
                if len(sm):
                    s1 = sm[sm.calibration_run == "first"].index[0]
                    s2 = sm[sm.calibration_run == "second"].index
                    f = factors(sib, m, s1, s2[0] if len(s2) else None)
                    main.loc[g.index, f"{m}_both_{v}"] = apply(main.loc[g.index, m], main.loc[g.index, "load"], f, two)
        main.loc[g.index, "borrowed_model"] = near or ""
    return main


def err(df, col):
    ok = df[col].notna() if col in df else pd.Series(False, index=df.index)
    return (100 * (df.loc[ok, col] / df.loc[ok, "measured"] - 1).abs()), ok


def line(df, col, label):
    e, ok = err(df, col)
    if not ok.any():
        return f"  {label:34} no prediction"
    slow = 100 * (df.loc[ok, col] > df.loc[ok, "measured"]).mean()
    return f"  {label:34} {e.median():6.1f}% ({e.quantile(.9):4.0f}, {e.quantile(.99):4.0f})  too slow {slow:3.0f}%  n={ok.sum()}"


def boot(df, a, b, n=2000, seed=0):
    """Median error of a minus that of b, with a 95% interval resampling GPU and model groups."""
    ok = df[a].notna() & df[b].notna()
    d = df[ok]
    keys = list(d.groupby(["gpu", "model"]).groups.values())
    ea, eb = 100 * (d[a] / d.measured - 1).abs(), 100 * (d[b] / d.measured - 1).abs()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([keys[i] for i in rng.integers(0, len(keys), len(keys))])
        diffs.append(ea.loc[idx].median() - eb.loc[idx].median())
    return ea.median() - eb.median(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), int(ok.sum())


def main():
    df = collect()
    assert len(df), "no runs found"
    failed = df[df.failed > 0]
    df = df[df.failed == 0].reset_index(drop=True)
    df = predict(df)
    main_runs = calibrate(df[df.kind == "main"])
    check = main_runs[main_runs.calibration_run == ""]
    OUT.mkdir(parents=True)
    df.to_csv(OUT / "scores.csv", index=False)
    main_runs.to_csv(OUT / "calibration.csv", index=False)
    L = ["Confirmatory test of one-run calibration, scored once.",
         "Median TPOT error (90th, 99th percentile), share predicted too slow, number of runs, on check runs.", "",
         f"Main benchmarks {len(main_runs)}, check runs {len(check)}, GPU-model groups "
         f"{main_runs.groupby(['gpu', 'model']).ngroups}, repeat benchmarks {int((df.kind == 'repeat').sum())}, "
         f"benchmarks with failed requests excluded {len(failed)}", ""]
    for label, g in [("All", check)] + [(k, h) for k, h in check.groupby("gpu")]:
        L.append(f"{label} (n={len(g)})")
        for m in ZERO:
            L.append(line(g, m, f"{m}, zero-shot"))
        L.append(line(g, "constant", "constant baseline"))
        for m in CAL:
            for v in ("one", "two"):
                L.append(line(g, f"{m}_{v}", f"{m}, {v} run{'s' if v == 'two' else ''}"))
        for m in BORROW:
            for src in ("gpu", "model", "both"):
                L.append(line(g, f"{m}_{src}_one", f"{m}, borrowed from similar {src}"))
        L.append("")
    L.append("Hypotheses (difference in median error, 95% interval resampling GPU and model groups)")
    h1 = err(check, "limit_one")[0].median()
    L.append(f"  1. roofline TPOT with one run below 10%: {h1:.1f}% -> {'holds' if h1 < 10 else 'does not hold'}")
    d = boot(check, "limit_one", "constant")
    L.append(f"  2. against the constant baseline: {d[0]:+.1f} ({d[1]:+.1f}, {d[2]:+.1f}), n={d[3]} -> {'holds' if d[0] < 0 else 'does not hold'}")
    held = []
    for m in ZERO:
        if m in check and check[m].notna().any():
            d = boot(check, "limit_one", m)
            held.append(d[0] < 0)
            L.append(f"  3. against {m} zero-shot: {d[0]:+.1f} ({d[1]:+.1f}, {d[2]:+.1f}), n={d[3]}")
    L.append(f"  3. -> {'holds' if all(held) else 'does not hold'} against every zero-shot method")
    for k, src in ((4, "gpu"), (5, "model")):
        for m in BORROW:
            col = f"{m}_{src}_one"
            if col in check and check[col].notna().any():
                d = boot(check, col, m)
                own = boot(check, col, f"{m}_one")
                L.append(f"  {k}. {m} borrowed from similar {src} against zero-shot: {d[0]:+.1f} ({d[1]:+.1f}, {d[2]:+.1f}), "
                         f"n={d[3]} -> {'holds' if d[0] < 0 else 'does not hold'}; against its own run {own[0]:+.1f}")
            else:
                L.append(f"  {k}. {m} borrowed from similar {src}: no covered run")
    L.append("")
    sens = calibrate(df[df.kind == "main"], first_rule=("1k1k", 64))
    sens = sens[(sens.calibration_run == "") & (main_runs.calibration_run == "")]
    L.append(f"Sensitivity: calibration on 1k/1k at concurrency 64, scored on the other check runs (n={len(sens)})")
    for m in CAL:
        L.append(line(sens, f"{m}_one", f"{m}, one run"))
    L.append(line(sens, "constant", "constant baseline"))
    rep = df[df.kind == "repeat"]
    if len(rep):
        L += ["", "Noise: Qwen3-8B 1k/1k at concurrency 8. Repeatability is the spread (max/min - 1) of the three repeats",
              "on one server; intermediate precision is the main run, on another server, against the repeats' median (JCGM 200:2012)."]
        for gpu, g in rep.groupby("gpu"):
            m = main_runs[(main_runs.gpu == gpu) & (main_runs.model == "qwen3_8b") & (main_runs["shape"] == "1k1k") & (main_runs.conc == 8)]
            within = 100 * (g.measured.max() / g.measured.min() - 1)
            between = 100 * (m.measured.iloc[0] / g.measured.median() - 1) if len(m) else float("nan")
            L.append(f"  {gpu}: repeatability {within:.1f}% over {len(g)} runs, intermediate precision {between:+.1f}%")
    (OUT / "confirmatory.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
