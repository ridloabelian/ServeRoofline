"""Fit and freeze the estimators trained on InferenceX with batches 1 and 2.

The correction hybrid and the calibrated roofline keep the settings frozen in data/frozen/final: the hybrid's XGBoost settings and the
roofline's variant, overhead and penalty. Nothing is tuned. WattGPU is refitted the same way, in its paper version
(TPOT, 200 trees) and its notebook version (log TPOT, 100 trees).

Our runs are the main runs of batch 1, its 1k/8k runs and batch 2, read from their score files; repeats, driver
checks and the throttled H100 host are not among them. Before fitting, the
script refits on InferenceX alone and checks that it reproduces the original freezes, so both training sets are
built by the same code path. An existing freeze is never overwritten.

Usage: python -I scripts/freeze_retrained.py <measurements repository>
"""
import datetime
import hashlib
import json
import os
import pickle
import sys
from importlib.metadata import version
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = Path(sys.argv[1])
# Folder of the freeze; SERVEROOFLINE_RETRAINED overrides it.
OUT = Path(os.environ.get("SERVEROOFLINE_RETRAINED", ROOT / "data/frozen/retrained"))
if OUT.exists():
    sys.exit(f"{OUT} exists, a freeze is never overwritten")
sys.argv = ["score_new.py", str(ROOT / "data/results/evaluation/unused_retrained"), "-"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import score_new as sn  # noqa: E402
from serveroofline import calibrate as cal, frozen  # noqa: E402

sys.argv = ["eval_wattgpu.py", "-", str(ROOT / "data/results/evaluation/unused_retrained")]
import eval_wattgpu as w  # noqa: E402

# InferenceX, exactly as frozen: the runs of eval_wattgpu.py, which are those of freeze_final.py.
DATA = w.DATA
assert len(DATA) == 3286
R_IX = [d[1] for d in DATA]
Y_IX = np.array([r.measured for r in R_IX])
V0_IX = cal.v0_tpot(R_IX)
X_IX = np.array([frozen.features(s, w.HARDWARE[row["hardware"]], row["precision"], row["isl"], row["osl"], r, v)
                 for (row, r, s), v in zip(DATA, V0_IX)], dtype=float)

FIRST = {"Gemma 4 26B": "gemma4_26b", "Qwen3.5-9B": "qwen35_9b", "Llama 3.3 70B": "llama33"}


def our_runs():
    """Main runs of the first test, its 1k/8k batch and the second test, with source labels."""
    g = EXP / "data/results/onprem"
    parts = []
    for f, source in (("batch1_scores.csv", "first test"), ("batch2_scores.csv", "first test")):
        d = pd.read_csv(g / f)
        parts.append(d.assign(model=d.model.map(FIRST), source=source))
    d = pd.read_csv(g / "batch3_scores/scores.csv")
    parts.append(d[d.kind == "main"].assign(source="first test 1k/8k"))
    d = pd.read_csv(EXP / "data/results/cloud/second_test_20261107/scores.csv")
    parts.append(d[d.kind == "main"].assign(source="second test"))
    d = pd.concat(parts, ignore_index=True)[["source", "model", "gpu", "tp", "shape", "conc", "measured"]]
    assert d.notna().all().all() and len(d) == 182 + 42 + 48 + 258, len(d)
    return d


def main():
    model0, meta0 = frozen.load()
    fit = meta0["roofline"]
    b = next(v for v in cal.VARIANTS if v.name == fit["variant"]) if fit["variant"] != "V4" else cal.Variant("V4", True, True, True, layout=True)
    variant = lambda: cal.Variant(b.name, b.batch_context, b.vendor, b.vendor_overhead, frozen.FRAMEWORKS, layout=b.layout,
                                  shared_penalty=fit["penalty"], overhead_per=fit["overhead_per"])

    # Check: InferenceX alone reproduces the original freezes.
    xgb0 = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X_IX, np.log(Y_IX / V0_IX))
    assert np.allclose(xgb0.predict(X_IX), model0.predict(X_IX), atol=1e-6), "hybrid refit differs from the freeze"
    v0 = variant()
    theta0 = v0.fit(R_IX)
    assert np.allclose(theta0, fit["theta"], rtol=1e-4, atol=1e-6), "roofline refit differs from the freeze"
    nb0 = pickle.loads((ROOT / "data/frozen/wattgpu_notebook/model.pkl").read_bytes())
    wp0 = pickle.loads((ROOT / "data/frozen/wattgpu/model.pkl").read_bytes())
    WX_IX = w.frame(False)
    assert np.allclose(w.model().fit(WX_IX, Y_IX).predict(WX_IX), wp0.predict(WX_IX), rtol=1e-6), "WattGPU paper refit differs"
    w.SETTINGS = dict(max_depth=5, n_estimators=100, reg_lambda=100)
    assert np.allclose(w.model().fit(WX_IX, np.log(Y_IX)).predict(WX_IX), nb0.predict(WX_IX), rtol=1e-6), "WattGPU notebook refit differs"

    ours = our_runs()
    X, R, V0, WX = [], [], [], []
    for x in ours.itertuples():
        isl, osl = sn.SHAPES[x.shape]
        r, run = sn.runtimes(x.model, x.gpu, x.shape, x.conc, x.tp, x.measured / 1e3)
        limit = float(cal.v0_tpot([run])[0])
        X.append(frozen.features(sn.MODELS[x.model][0], sn.GPUS[x.gpu], r["precision"], isl, osl, run, limit))
        R.append(run)
        V0.append(limit)
        WX.append(w.features(x.conc, isl, osl, x.tp, r["precision"], "vllm", sn.MODELS[x.model][2], sn.MODELS[x.model][1],
                             x.gpu, sn.GPUS[x.gpu], False))
    X, V0 = np.array(X, dtype=float), np.array(V0)
    Y = ours.measured.to_numpy() / 1e3
    assert np.allclose([r.measured for r in R], Y)

    X_all, Y_all, V0_all = np.vstack([X_IX, X]), np.concatenate([Y_IX, Y]), np.concatenate([V0_IX, V0])
    xgb = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X_all, np.log(Y_all / V0_all))
    v = variant()
    theta = v.fit(R_IX + R)
    WX_all = pd.concat([WX_IX, pd.DataFrame(WX)], ignore_index=True)
    w.SETTINGS = dict(max_depth=5, n_estimators=200, reg_lambda=100)
    watt_paper = w.model().fit(WX_all, Y_all)
    w.SETTINGS = dict(max_depth=5, n_estimators=100, reg_lambda=100)
    watt_notebook = w.model().fit(WX_all, np.log(Y_all))

    OUT.mkdir(parents=True)
    xgb.save_model(OUT / "correction_hybrid.json")
    blobs = {"wattgpu_paper.pkl": pickle.dumps(watt_paper), "wattgpu_notebook.pkl": pickle.dumps(watt_notebook)}
    for name, blob in blobs.items():
        (OUT / name).write_bytes(blob)
    loaded = XGBRegressor()
    loaded.load_model(OUT / "correction_hybrid.json")
    assert np.allclose(loaded.predict(X_all), xgb.predict(X_all))
    files = ["scripts/freeze_retrained.py", "scripts/score_new.py", "scripts/eval_wattgpu.py", "src/serveroofline/calibrate.py",
             "src/serveroofline/moe.py", "src/serveroofline/roofline.py", "src/serveroofline/rules.py",
             "src/serveroofline/checkpoints.py", "src/serveroofline/data/run_checkpoints.csv",
             "src/serveroofline/frozen.py", "src/serveroofline/specs.py", "src/serveroofline/batch1_specs.py",
             "src/serveroofline/batch2_specs.py", "src/serveroofline/wattgpu_specs.py", "data/frozen/final/freeze.json"]
    inputs = {"batch1_a100_rtxa6000_scores.csv": EXP / "data/results/onprem/batch1_scores.csv",
              "batch1_rtx6000pro_scores.csv": EXP / "data/results/onprem/batch2_scores.csv",
              "batch1_1k8k_scores.csv": EXP / "data/results/onprem/batch3_scores/scores.csv",
              "batch2_scores.csv": EXP / "data/results/cloud/second_test_20261107/scores.csv"}
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = {"frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "runs": {"inferencex": len(Y_IX), **ours.source.value_counts().to_dict()},
            "features": meta0["features"], "correction_settings": cal.HYBRID_SETTINGS,
            "roofline": {"variant": fit["variant"], "overhead_per": fit["overhead_per"], "penalty": fit["penalty"],
                         "theta": np.asarray(theta).tolist(), "scale": [np.asarray(x).tolist() for x in v.scale]},
            "wattgpu": {"paper": {"settings": dict(max_depth=5, n_estimators=200, reg_lambda=100), "target": "TPOT in seconds"},
                        "notebook": {"settings": dict(max_depth=5, n_estimators=100, reg_lambda=100), "target": "log TPOT in seconds"}},
            "model_sha256": {"correction_hybrid.json": sha(OUT / "correction_hybrid.json"),
                             **{k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}},
            "training_error_not_an_accuracy_claim": float(np.median(np.abs(V0_all * np.exp(xgb.predict(X_all)) / Y_all - 1))),
            "sha256": {f: sha(ROOT / f) for f in files} | {name: sha(p) for name, p in inputs.items()},
            "packages": {p: version(p) for p in ("xgboost", "scikit-learn", "numpy", "pandas", "scipy")}}
    (OUT / "freeze.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("froze", OUT, meta["runs"], "training median error, not an accuracy claim",
          round(meta["training_error_not_an_accuracy_claim"], 4))
    print("checks: InferenceX-only refits reproduce the hybrid, roofline theta; WattGPU frozen models loaded",
          type(nb0).__name__, type(wp0).__name__)


if __name__ == "__main__":
    main()
