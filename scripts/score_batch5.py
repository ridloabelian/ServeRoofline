"""Score batch 5 against its hypotheses.

Batch 5 serves Qwen3-8B, Llama 3.1 8B, Qwen3-32B and Gemma 4 26B-A4B on one H100 SXM with SGLang and, on the same server,
with vLLM, at the seven settings of batches 3 and 4. Every method is frozen before batch 3; nothing is refitted. Each run
is predicted with its own engine as the methods' engine feature. One run on the target calibrates as in batches 3 and
4: the 1k/1k run at concurrency 8, then the 8k/1k run at concurrency 64 for two runs. Check runs are the other five.

- H9, one run on another engine: on the SGLang check runs, the roofline TPOT rescaled by the SGLang 1k/1k run at
  concurrency 8 has a median error below 10%.
- H10, calibration across engines: on the same runs, the roofline TPOT rescaled by the vLLM 1k/1k run at concurrency 8
  of the same model on the same server has a median error below 10%. Reported with its difference from H9 and a 95%
  interval resampling models.
- Reported without a hypothesis: every method's zero-shot and one-run error for each engine, the same calibration across
  engines for the fitted methods, the share of the bound for each engine and model, the KV cache each server reported,
  the spread of the repeats, and the change from batch 2's vLLM runs on another H100 server.

Folders: sglang_<model>_h100_tp1_<id> and vllm_<model>_h100_tp1_<id> (with repeat_ before either for repeats) are batch
5; <model>_h100_tp1_<id> is batch 2's vLLM run of the same model, used only for the change between servers.

Usage: python -I scripts/score_batch5.py <new output folder> <run root> [<run root> ...]
"""
import json
import pickle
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
from serveroofline import api, calibrate as cal, frozen  # noqa: E402

assert api.SERVED == sn.SERVED

MODELS = ("qwen3_8b", "llama31_8b", "qwen3_32b", "gemma4_26b")
SETTINGS = {("1k1k", 1), ("1k1k", 8), ("1k1k", 64), ("8k1k", 2), ("8k1k", 16), ("8k1k", 64), ("1k8k", 8)}
CAL = ["hybrid", "roofline", "limit", "re_hybrid", "re_roofline"]
NAME = re.compile(r"^(?:(?P<kind>repeat)_)?(?:(?P<engine>sglang|vllm)_)?(?P<model>" + "|".join(MODELS)
                  + r")_h100_tp1_(?P<id>[0-9T]+)$")
KV = [re.compile(r"GPU KV cache size: ([\d,]+) tokens"), re.compile(r"max_total_num_tokens=(\d+)"),
      re.compile(r"KV Cache is allocated\. #tokens: (\d+)")]


def kv_tokens(folder):
    log = folder / "serve.log"
    text = log.read_text(errors="ignore") if log.exists() else ""
    for p in KV:
        m = p.search(text)
        if m:
            return int(m[1].replace(",", ""))
    return np.nan


def collect(roots):
    rows = []
    for d in sorted(p for root in roots for p in root.rglob("*") if p.is_dir()):
        m = NAME.match(d.name)
        if not m:
            continue
        source = "batch5" if m["engine"] else "batch2"
        for f in sorted(d.glob("*conc*.json")):
            s = re.search(r"(1k1k|8k1k|1k8k)_conc(\d+)", f.name)
            if not s or (s[1], int(s[2])) not in SETTINGS:
                continue
            res = json.loads(f.read_bytes())
            rows.append(dict(run=d.name, source=source, kind=m["kind"] or "main", engine=m["engine"] or "vllm",
                             model=m["model"], gpu="h100", tp=1, shape=s[1], conc=int(s[2]), file=f.name,
                             requests=res["completed"], failed=res.get("failed", 0), measured=res["median_tpot_ms"],
                             kv_tokens=kv_tokens(d)))
    return pd.DataFrame(rows)


def runtimes(model, shape, conc, tpot, engine):
    """As score_new.runtimes, with the run's engine as the methods see it."""
    isl, osl = sn.SHAPES[shape]
    r = {"id": "x", "hardware": "h100", "framework": engine, "model": model, "isl": isl, "osl": osl, "conc": conc,
         "decode_tp": 1, "prefill_tp": 1, "decode_ep": 1, "decode_dp_attention": False, "spec_method": "none",
         "disagg": False, "is_multinode": False, "precision": sn.precision(model), "metrics": {"median_tpot": tpot}}
    return r, cal.moe_runs([r], {"x": "t"}, {"t"}, sn.MODELS[model][0], lambda _: api.served(engine), {}, metric="median_tpot")[0][2]


def predict(df):
    """Zero-shot predictions in milliseconds of every frozen method, the load two-run calibration uses, and the share."""
    hyb, meta = frozen.load()
    fit = meta["roofline"]
    b = next(v for v in cal.VARIANTS if v.name == fit["variant"])

    def variant(scale):
        v = cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, frozen.FRAMEWORKS, layout=b.layout,
                        shared_penalty=fit["penalty"], overhead_per=fit["overhead_per"])
        v.scale = tuple(np.array(x) for x in scale)
        return v
    roof, theta = variant(fit["scale"]), np.array(fit["theta"])
    re_meta = json.loads((RETRAINED / "freeze.json").read_bytes())
    re_hyb = XGBRegressor()
    re_hyb.load_model(RETRAINED / "correction_hybrid.json")
    re_roof, re_theta = variant(re_meta["roofline"]["scale"]), np.array(re_meta["roofline"]["theta"])
    watt = pickle.loads((ROOT / "data/frozen/wattgpu/model.pkl").read_bytes())
    sys.argv = ["eval_wattgpu.py", "-", str(ROOT / "data/results/evaluation/wattgpu_unused")]
    import eval_wattgpu as w
    cols = {k: [] for k in ("hybrid", "roofline", "limit", "batch", "re_hybrid", "re_roofline", "load")}
    wf = []
    for x in df.itertuples():
        r, run = runtimes(x.model, x.shape, x.conc, x.measured / 1e3, x.engine)
        assert run.framework == x.engine
        isl, osl = sn.SHAPES[x.shape]
        limit = float(cal.v0_tpot([run])[0])
        feats = frozen.features(sn.MODELS[x.model][0], sn.GPUS["h100"], r["precision"], isl, osl, run, limit)
        cols["hybrid"].append(frozen.corrected(hyb, feats, limit) * 1e3)
        cols["re_hybrid"].append(frozen.corrected(re_hyb, feats, limit) * 1e3)
        cols["roofline"].append(float(roof.predict(theta, [run])[0]) * 1e3)
        cols["re_roofline"].append(float(re_roof.predict(re_theta, [run])[0]) * 1e3)
        cols["limit"].append(limit * 1e3)
        cols["batch"].append(run.batch)
        cols["load"].append(np.log(x.conc * run.context))
        wf.append(w.features(x.conc, isl, osl, 1, r["precision"], x.engine, sn.MODELS[x.model][2], sn.MODELS[x.model][1],
                             "h100", sn.GPUS["h100"], False))
    df = df.assign(**cols)
    df = df.assign(wattgpu=watt.predict(pd.DataFrame(wf)) * 1e3)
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
    """One and two runs of the run's own engine, per source, engine and model; for SGLang runs also one vLLM run of the
    same model on the same server (columns *_xeng). Marks the calibration runs."""
    main = main.copy()
    main["calibration_run"] = ""
    firsts = {}
    for key, g in main.groupby(["source", "engine", "model"]):
        first, second = pick(g, "1k1k", 8, False), pick(g, "8k1k", 64, True)
        if first is None:
            continue
        firsts[key] = first
        main.loc[first, "calibration_run"] = "first"
        if second is not None:
            main.loc[second, "calibration_run"] = "second"
        rows = main.loc[g.index]
        for m in CAL:
            main.loc[g.index, f"{m}_one"] = rescale(rows, m, first, second, False)
            main.loc[g.index, f"{m}_two"] = rescale(rows, m, first, second, True)
    # A model with no vLLM run on this server (Qwen3-32B) takes batch 2's vLLM run on another H100
    # server instead, in separate columns (*_xpod), so H10 keeps only same-server calibration.
    for (source, engine, model), first in firsts.items():
        if source != "batch5" or engine != "sglang":
            continue
        idx = main.index[(main.source == source) & (main.engine == engine) & (main.model == model)]
        for suffix, donor in (("xeng", firsts.get(("batch5", "vllm", model))), ("xpod", firsts.get(("batch2", "vllm", model)))):
            if donor is None or (suffix == "xpod" and ("batch5", "vllm", model) in firsts):
                continue
            for m in CAL:
                main.loc[idx, f"{m}_{suffix}"] = main.loc[idx, m] * main.at[donor, "measured"] / main.at[donor, m]
    return main


def errors(df, col):
    return 100 * (df[col] / df.measured - 1).abs()


def boot(df, a, b, keys=("model",), n=2000, seed=0):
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
    """H9 on every SGLang check run of batch 5; H10 on those with a vLLM run of the same model on the same server, with its
    difference from H9 on the same runs. Returns a dict of outcomes and the report lines."""
    check = main[(main.source == "batch5") & (main.engine == "sglang") & (main.calibration_run == "")]
    if check.empty:
        return {"H9": None, "H10": None}, ["  H9, H10: no SGLang check runs"]
    h9 = errors(check, "limit_one").median()
    out = {"H9": bool(h9 < 10), "H10": None}
    L = [f"  H9 roofline TPOT with one SGLang run: {h9:.1f}%, n={len(check)} -> {'holds' if out['H9'] else 'does not hold'}"]
    same = check[check.limit_xeng.notna()] if "limit_xeng" in check else check.iloc[:0]
    if same.empty:
        return out, L + ["  H10: no SGLang check runs with a vLLM run of the same model on the same pod"]
    h10, d = errors(same, "limit_xeng").median(), boot(same, "limit_xeng", "limit_one")
    out.update(H10=bool(h10 < 10), H10_minus_H9=d)
    L += [f"  H10 roofline TPOT with one vLLM run on the same pod: {h10:.1f}%, n={len(same)}, models "
          f"{', '.join(sorted(same.model.unique()))} -> {'holds' if out['H10'] else 'does not hold'}",
          f"  H10 minus H9 on the same runs: {d[0]:+.1f} points ({d[1]:+.1f}, {d[2]:+.1f})"]
    if "limit_xpod" in check:
        xp = check[check.limit_xpod.notna()]
        for model, g in xp.groupby("model"):
            L.append(f"  {model}, one vLLM run of batch 2 on another H100 pod (no hypothesis): "
                     f"{errors(g, 'limit_xpod').median():.1f}%, with its own SGLang run {errors(g, 'limit_one').median():.1f}%, n={len(g)}")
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
    main_runs = calibrate(df[df.kind == "main"].reset_index(drop=True))
    out, hyp = hypotheses(main_runs)
    OUT.mkdir(parents=True)
    df.to_csv(OUT / "scores.csv", index=False)
    main_runs.to_csv(OUT / "calibration.csv", index=False)
    b5 = main_runs[main_runs.source == "batch5"]
    check = b5[b5.calibration_run == ""]
    L = ["Batch 5, scored once.", "Median TPOT error (90th, 99th percentile), share predicted too slow, on check runs.", "",
         f"Batch 5 main benchmarks {len(b5)}, check runs {len(check)}, benchmarks with failed requests excluded {len(failed)}", ""]
    for engine, g in check.groupby("engine"):
        L.append(f"{engine} (n={len(g)})")
        for m in ("hybrid", "roofline", "limit", "re_hybrid", "re_roofline", "wattgpu"):
            L.append(line(g, m, f"{m}, zero-shot"))
        for m in CAL:
            L.append(line(g, f"{m}_one", f"{m}, one run of the same engine"))
        if engine == "sglang" and f"{CAL[0]}_xeng" in g:
            for m in CAL:
                L.append(line(g[g[f"{m}_xeng"].notna()], f"{m}_xeng", f"{m}, one vLLM run, same pod"))
        if engine == "sglang" and f"{CAL[0]}_xpod" in g:
            for m in CAL:
                L.append(line(g[g[f"{m}_xpod"].notna()], f"{m}_xpod", f"{m}, one vLLM run, batch 2's pod"))
        L.append("")
    L += ["Hypotheses"] + hyp + ["", "Median share of the bound, main runs"]
    for (model, engine), g in b5.groupby(["model", "engine"]):
        L.append(f"  {model:12} {engine:7} {g.share.median():.2f}  KV cache tokens {g.kv_tokens.max():,.0f}  n={len(g)}")
    rep = df[(df.kind == "repeat") & (df.source == "batch5")]
    if len(rep):
        L += ["", "Repeats, 1k/1k at concurrency 8 on a fresh server: spread of the three and the main run (max / min - 1)"]
        for (model, engine), g in rep.groupby(["model", "engine"]):
            m = b5[(b5.model == model) & (b5.engine == engine) & (b5["shape"] == "1k1k") & (b5.conc == 8)].measured
            v = pd.concat([g.measured, m])
            L.append(f"  {model} {engine}: repeats {g.measured.max() / g.measured.min() - 1:.1%}, with the main run "
                     f"{v.max() / v.min() - 1:.1%}, n={len(v)}")
    b2 = main_runs[main_runs.source == "batch2"]
    if len(b2):
        k = ["model", "shape", "conc"]
        r = (b5[b5.engine == "vllm"].set_index(k).measured / b2.set_index(k).measured).dropna()
        L += ["", "vLLM on this pod over batch 2's vLLM on another H100 pod, measured TPOT ratio"]
        for model, g in r.groupby(level="model"):
            L.append(f"  {model}: median {g.median():.3f}, range {g.min():.3f} to {g.max():.3f}, n={len(g)}")
        if len(r):
            L.append(f"  all: median {r.median():.3f}, range {r.min():.3f} to {r.max():.3f}, n={len(r)}")
    (OUT / "batch5.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return out


if __name__ == "__main__":
    main()
