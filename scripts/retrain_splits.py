"""Does adding our measurements to training help on held-out GPUs and models? Splits A to D.

Each split holds out whole GPUs or whole models; a held-out GPU's or model's runs leave training entirely, InferenceX runs included. Each is fitted twice and
scored on the same held-out runs: on InferenceX alone (baseline) and on InferenceX plus the rest of our runs
(treatment). The correction hybrid and both WattGPU versions keep their fixed settings. The calibrated roofline's
variant, overhead and penalty are chosen in inner folds on each fit's training runs, holding out each GPU (splits A
and B) or each model (C and D) in turn, as in the evaluation. Our held-out runs are also scored with one-run
calibration. Differences carry 95% intervals from resampling whole concurrency curves.

Split A, the RTX PRO 6000 held out, is the RTX PRO 6000 row of split B.

The check (--equal-weight) gives InferenceX and our runs equal total weight in the treatment, by repeating each
of our training runs round(InferenceX runs / our runs) times, which weights every method's fit alike without changing
its code.

Usage: python -I scripts/retrain_splits.py <measurements repository> <new output folder> [--dry] [--equal-weight]
       [--from <saved output folder>]
--dry builds the data and splits, checks the feature path against the frozen estimator, and prints counts, without
fitting or scoring any split. --from writes the report from a saved folder's predictions, without fitting.
"""
import os
import sys
from itertools import product
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DRY = "--dry" in sys.argv[3:]
EQUAL = "--equal-weight" in sys.argv[3:]
FROM = Path(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv[3:] else None
if OUT.exists() and not DRY:
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["score_new.py", str(ROOT / "data/results/evaluation/unused_retrain"), "-"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import score_new as sn  # noqa: E402
from serveroofline import calibrate as cal, frozen  # noqa: E402

sys.argv = ["eval_wattgpu.py", "-", str(ROOT / "data/results/evaluation/unused_retrain")]
import eval_wattgpu as w  # noqa: E402

FW = frozen.FRAMEWORKS
FIRST = {"Gemma 4 26B": "gemma4_26b", "Qwen3.5-9B": "qwen35_9b", "Llama 3.3 70B": "llama33"}
# Our model keys and InferenceX's name the same model differently for Llama 3.3 70B.
SAME_MODEL = {"llama33": "llama70b"}
OUR_GPUS = ["a100", "rtxa6000", "rtx6000pro", "l40s", "h100"]
NEW_MODELS = ["gemma4_26b", "qwen35_9b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "qwen3_32b", "llama31_8b"]
PHYS = list(product(("V1", "V2", "V3", "V4"), (None, "layers", "moe_layers"), (0.1, 1.0, 10.0)))
BASES = {v.name: v for v in cal.VARIANTS}
BASES["V4"] = cal.Variant("V4", True, True, True, layout=True)


def build():
    """InferenceX and our main runs, with hybrid and WattGPU features, roofline runs and curve keys."""
    rows, R, X, WX = [], [], [], []
    v0 = cal.v0_tpot([d[1] for d in w.DATA])
    for (row, r, s), lim in zip(w.DATA, v0):
        rows.append(dict(source="inferencex", gpu=row["hardware"], model=row["model"], engine=r.framework,
                         precision=row["precision"], isl=row["isl"], osl=row["osl"], tp=r.tp, conc=row["conc"],
                         measured=r.measured, limit=lim))
        R.append(r)
        X.append(frozen.features(s, w.HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r, lim))
    WX.append(w.frame(False))
    g = EXP / "data/results/onprem"
    parts = [pd.read_csv(g / "batch1_scores.csv"), pd.read_csv(g / "batch2_scores.csv")]
    parts = [p.assign(model=p.model.map(FIRST), source="first test") for p in parts]
    b3 = pd.read_csv(g / "batch3_scores/scores.csv")
    parts.append(b3[b3.kind == "main"].assign(source="first test"))
    st = pd.read_csv(EXP / "data/results/cloud/second_test_20261107/scores.csv")
    parts.append(st[st.kind == "main"].assign(source="second test"))
    ours = pd.concat(parts, ignore_index=True)
    assert len(ours) == 530, len(ours)
    wx = []
    for x in ours.itertuples():
        isl, osl = sn.SHAPES[x.shape]
        r, run = sn.runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)
        lim = float(cal.v0_tpot([run])[0])
        rows.append(dict(source=x.source, gpu=x.gpu, model=SAME_MODEL.get(x.model, x.model), engine="vllm",
                         precision=r["precision"], isl=isl, osl=osl, tp=x.tp, conc=x.conc, measured=x.measured / 1e3,
                         limit=lim, shape=x.shape))
        R.append(run)
        X.append(frozen.features(sn.MODELS[x.model][0], sn.GPUS[x.gpu], r["precision"], isl, osl, run, lim))
        wx.append(w.features(x.conc, isl, osl, x.tp, r["precision"], "vllm", sn.MODELS[x.model][2], sn.MODELS[x.model][1],
                             x.gpu, sn.GPUS[x.gpu], False))
    WX.append(pd.DataFrame(wx))
    d = pd.DataFrame(rows)
    d["curve"] = d.groupby(["source", "gpu", "model", "engine", "precision", "isl", "osl", "tp"]).ngroup()
    return d, R, np.array(X, dtype=float), pd.concat(WX, ignore_index=True)


D, RUNS, X, WX = build()
Y, V0 = D.measured.to_numpy(), D.limit.to_numpy()
OURS = (D.source != "inferencex").to_numpy()


def splits():
    out = [("B", g, "gpu", (D.gpu == g).to_numpy()) for g in OUR_GPUS]
    out += [("C", m, "model", (D.model == m).to_numpy()) for m in NEW_MODELS]
    out.append(("D", "qwen3_4b+qwen3_32b", "model", D.model.isin(["qwen3_4b", "qwen3_32b"]).to_numpy()))
    return out


def variant(c):
    b = BASES[c[0]]
    return cal.Variant(c[0], b.batch_context, b.vendor, b.vendor_overhead, FW, layout=b.layout,
                       shared_penalty=c[2], overhead_per=c[1])


def roofline(c, tr, te):
    v = variant(c)
    return v.predict(v.fit([RUNS[i] for i in tr]), [RUNS[i] for i in te])


def choose(tr, unit):
    """The roofline settings with the lowest median error over inner folds holding out each `unit` value."""
    best = None
    u = D[unit].to_numpy()[tr]
    for c in PHYS:
        p = np.zeros(len(tr))
        for val in sorted(set(u.tolist())):
            s = u == val
            p[s] = roofline(c, tr[~s], tr[s])
        # A fit that predicts any non-finite TPOT scores an infinite error, so a failed fit is never chosen.
        err = np.abs(p / Y[tr] - 1)
        e = float(np.median(err)) if np.isfinite(err).all() else np.inf
        if best is None or e < best[1]:
            best = (c, e)
    assert np.isfinite(best[1]), "every roofline setting failed"
    return best[0]


def fit_all(tr, te, unit):
    c = choose(tr, unit)
    hyb = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X[tr], np.log(Y[tr] / V0[tr]))
    w.SETTINGS = dict(max_depth=5, n_estimators=200, reg_lambda=100)
    wp = w.model().fit(WX.iloc[tr], Y[tr])
    w.SETTINGS = dict(max_depth=5, n_estimators=100, reg_lambda=100)
    wn = w.model().fit(WX.iloc[tr], np.log(Y[tr]))
    return c, {"hybrid": V0[te] * np.exp(hyb.predict(X[te])), "roofline": roofline(c, tr, te), "limit": V0[te],
               "wattgpu": wp.predict(WX.iloc[te]), "wattgpu_notebook": np.exp(wn.predict(WX.iloc[te]))}


def one_split(name, unit_value, unit, held):
    te = np.flatnonzero(held)
    out = {}
    for arm, pool in (("baseline", ~OURS), ("treatment", np.ones(len(D), bool))):
        tr = np.flatnonzero(pool & ~held)
        assert not set(tr) & set(te)
        if arm == "treatment" and EQUAL:
            ix, ours = tr[~OURS[tr]], tr[OURS[tr]]
            tr = np.concatenate([ix, np.repeat(ours, round(len(ix) / len(ours)))])
        out[arm] = fit_all(tr, te, unit)
    return name, unit_value, te, out


def pick(g, shape, target, higher):
    s = g[g["shape"] == shape]
    if s.empty:
        return None
    gap = (np.log(s.conc) - np.log(target)).abs().round(9)
    return s.assign(gap=gap, tie=-s.conc if higher else s.conc).sort_values(["gap", "tie", "tp"]).index[0]


def one_run(frame, col):
    """One-run calibration on our runs, per GPU, GPU count and model: rescaled by the 1k/1k run at concurrency nearest 8."""
    out = frame[col].copy()
    keep = pd.Series(True, index=frame.index)
    for _, g in frame[frame.source != "inferencex"].groupby(["gpu", "tp", "model"]):
        first = pick(g, "1k1k", 8, False)
        out[g.index] = g[col] * g.at[first, "measured"] / g.at[first, col]
        keep[first] = False
    return out, keep


def summary(pred, measured):
    err = np.abs(pred / measured - 1)
    return f"{np.median(err):6.1%} ({np.percentile(err, 90):4.0%}) too slow {np.mean(pred > measured):4.0%}"


def main():
    sp = splits()
    print(f"runs: InferenceX {int((~OURS).sum())}, ours {int(OURS.sum())}" + (", equal-weight check" if EQUAL else ""))
    # The feature path must match the frozen estimator's: refit on InferenceX alone and compare with the freeze.
    model0, _ = frozen.load()
    ix = np.flatnonzero(~OURS)
    refit = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X[ix], np.log(Y[ix] / V0[ix]))
    assert np.allclose(refit.predict(X[ix]), model0.predict(X[ix]), atol=1e-6), "features differ from the freeze"
    print("feature path reproduces the frozen correction hybrid on InferenceX")
    for name, val, unit, held in sp:
        print(f"  {name} {val:20} held out {int(held.sum()):5} (ours {int((held & OURS).sum())}), "
              f"baseline train {int((~OURS & ~held).sum())}, treatment train {int((~held).sum())}")
    if DRY:
        return
    methods = ["hybrid", "roofline", "limit", "wattgpu", "wattgpu_notebook"]
    if FROM:
        saved = pd.read_csv(FROM / "retrain_predictions.csv", float_precision="round_trip")
        frames = [f for _, f in saved.groupby(["split", "held_out"], sort=False)]
    else:
        res = Parallel(n_jobs=int(os.environ.get("RETRAIN_JOBS", "8")), backend="loky")(delayed(one_split)(*s) for s in sp)
        frames = []
        for name, val, te, out in res:
            f = D.iloc[te].copy()
            for arm in ("baseline", "treatment"):
                for m in methods:
                    f[f"{arm}_{m}"] = out[arm][1][m]
                f[f"{arm}_settings"] = str(out[arm][0])
            frames.append(f.assign(split=name, held_out=val))
    OUT.mkdir(parents=True)
    lines = ["Retraining splits A to D. Median TPOT error (90th percentile), baseline (InferenceX) against treatment",
             "(InferenceX and our runs), and the difference with a 95% interval resampling whole concurrency curves.", ""]
    for f in frames:
        name, val = f.split.iloc[0], f.held_out.iloc[0]
        lines.append(f"{name} {val}: held-out runs {len(f)} (ours {int((f.source != 'inferencex').sum())}); roofline settings "
                     f"baseline {f.baseline_settings.iloc[0]}, treatment {f.treatment_settings.iloc[0]}")
        curves = [np.flatnonzero(f.curve.to_numpy() == c) for c in sorted(f.curve.unique())]
        rng = np.random.default_rng(0)
        boots = [np.concatenate([curves[i] for i in b]) for b in rng.integers(0, len(curves), size=(2000, len(curves)))]
        for m in methods:
            eb = np.abs(f[f"baseline_{m}"].to_numpy() / f.measured.to_numpy() - 1)
            et = np.abs(f[f"treatment_{m}"].to_numpy() / f.measured.to_numpy() - 1)
            diff = [np.median(et[i]) - np.median(eb[i]) for i in boots]
            y = f.measured.to_numpy()
            lines.append(f"  {m:18} baseline {summary(f[f'baseline_{m}'].to_numpy(), y)}  treatment "
                         f"{summary(f[f'treatment_{m}'].to_numpy(), y)}  difference "
                         f"{np.median(et) - np.median(eb):+.1%} ({np.percentile(diff, 2.5):+.1%}, {np.percentile(diff, 97.5):+.1%})")
        if name in ("B", "C") and (f.source != "inferencex").any():
            o = f[f.source != "inferencex"].copy()
            o["shape"] = o["shape"].fillna("")
            for m in ("hybrid", "roofline", "limit"):
                for arm in ("baseline", "treatment"):
                    cal1, keep = one_run(o, f"{arm}_{m}")
                    lines.append(f"  {m:18} {arm:9} with one run, our runs {summary(cal1[keep].to_numpy(), o.measured[keep].to_numpy())}"
                                 f"  n={int(keep.sum())}")
        lines.append("")
    pd.concat(frames).to_csv(OUT / "retrain_predictions.csv", index=False)
    (OUT / "retrain_splits.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
