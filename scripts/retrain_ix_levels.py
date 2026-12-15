"""Does training the correction hybrid with our runs cost accuracy on InferenceX? A descriptive check.

For each fold of the six hold-out levels, the correction hybrid is fitted on the InferenceX training runs of that fold (baseline) and on those plus the
main runs of batches 1 and 2 (treatment), and both are scored on the held-out InferenceX runs. Our runs of a held-out
GPU, family, model or design leave the treatment's training too. The baseline must reproduce the paper's
cross-validated predictions.

Usage: python -I scripts/retrain_ix_levels.py <measurements repository> <new output folder>
"""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP, OUT = sys.argv[1], Path(sys.argv[2])
if OUT.exists():
    sys.exit(f"{OUT} exists, results files are never overwritten")
sys.argv = ["retrain_splits.py", EXP, str(ROOT / "data/results/evaluation/unused_retrain_ix"), "--dry"]
sys.path.insert(0, str(ROOT / "scripts"))
import retrain_splits as rs  # noqa: E402
from serveroofline import calibrate as cal  # noqa: E402

D, X, Y, V0, OURS = rs.D.copy(), rs.X, rs.Y, rs.V0, rs.OURS
FAMILY = {"h100": "hopper", "h200": "hopper", "b200": "blackwell", "b300": "blackwell", "mi300x": "mi300", "mi325x": "mi300",
          "mi355x": "mi355x", "a100": "ampere", "rtxa6000": "ampere", "rtx6000pro": "blackwell", "l40s": "ada"}
NEWER = {"b200", "b300", "mi355x", "rtx6000pro"}
IX_DESIGN = {"llama70b": "dense", "dsr1": "mla", "kimik2.5": "mla", "glm5": "sparse", "glm5.1": "sparse", "minimaxm2.5": "gqa",
             "gptoss120b": "sliding", "minimaxm3": "index", "qwen3.5": "linear", "dsv4": "compressed"}
OUR_DESIGN = {m: v[2] for m, v in rs.sn.MODELS.items()}
OUR_DESIGN["llama70b"] = "dense"
D["family"] = D.gpu.map(FAMILY)
D["design"] = [IX_DESIGN[m] if s == "inferencex" else OUR_DESIGN[m] for s, m in zip(D.source, D.model)]
assert D.family.notna().all() and D.design.notna().all()
D["id"] = [str(row["id"]) for row, _, _ in rs.w.DATA] + [""] * int(OURS.sum())

pred = pd.read_csv(ROOT / "data/results/evaluation/eval_predictions.csv", dtype={"id": str})
LEVELS = ["near GPU", "GPU family", "newer generation", "model", "architecture", "both"]


def excluded(level, fold):
    """Runs a fold removes from training, InferenceX and ours alike, mirroring the paper's levels."""
    if level == "near GPU":
        return (D.gpu == fold).to_numpy()
    if level == "GPU family":
        return (D.family == fold).to_numpy()
    if level == "newer generation":
        return D.gpu.isin(NEWER).to_numpy()
    if level == "model":
        return (D.model == fold).to_numpy()
    if level == "architecture":
        return (D.design == fold).to_numpy()
    family, design = fold.strip("()").replace("'", "").split(", ")
    return ((D.family == family) | (D.design == design)).to_numpy()


def one_fold(level, fold, ids):
    held = (~OURS) & D.id.isin(ids).to_numpy()
    out = excluded(level, fold)
    assert not (held & ~out).any(), (level, fold)
    te = np.flatnonzero(held)
    res = {}
    for arm, pool in (("baseline", ~OURS), ("treatment", np.ones(len(D), bool))):
        tr = np.flatnonzero(pool & ~out)
        m = XGBRegressor(random_state=0, n_jobs=1, **cal.HYBRID_SETTINGS).fit(X[tr], np.log(Y[tr] / V0[tr]))
        res[arm] = V0[te] * np.exp(m.predict(X[te]))
        res[arm + "_ours"] = int((OURS[tr]).sum())
    return level, fold, te, res


def main():
    jobs = [(l, f, set(g.id)) for l in LEVELS for f, g in pred[pred.level == l].groupby("fold")]
    res = Parallel(n_jobs=int(os.environ.get("RETRAIN_JOBS", "8")), backend="loky")(delayed(one_fold)(*j) for j in jobs)
    rows = []
    for level, fold, te, r in res:
        f = D.iloc[te][["id", "gpu", "model", "curve", "measured"]].copy()
        f["level"], f["fold"] = level, fold
        f["baseline"], f["treatment"], f["ours_in_training"] = r["baseline"], r["treatment"], r["treatment_ours"]
        rows.append(f)
    out = pd.concat(rows, ignore_index=True)
    # The baseline must reproduce the paper's cross-validated correction hybrid.
    check = out.merge(pred[["level", "id", "correction hybrid"]], on=["level", "id"], validate="one_to_one")
    assert len(check) == len(out) and np.allclose(check.baseline, check["correction hybrid"], rtol=1e-6), "baseline differs"
    lines = ["Correction hybrid on held-out InferenceX runs, trained on InferenceX alone (baseline) and with batches 1 and 2",
             "(treatment). Median TPOT error (90th percentile), share too slow, and the difference with a 95% interval",
             "resampling whole concurrency curves. The baseline reproduces the paper's cross-validated predictions.", ""]
    for level in LEVELS:
        f = out[out.level == level]
        y = f.measured.to_numpy()
        eb, et = np.abs(f.baseline.to_numpy() / y - 1), np.abs(f.treatment.to_numpy() / y - 1)
        curves = [np.flatnonzero((f.fold + f.curve.astype(str)).to_numpy() == c) for c in sorted(set(f.fold + f.curve.astype(str)))]
        rng = np.random.default_rng(0)
        diffs = []
        for b in rng.integers(0, len(curves), size=(2000, len(curves))):
            i = np.concatenate([curves[k] for k in b])
            diffs.append(np.median(et[i]) - np.median(eb[i]))
        lines.append(f"{level:17} n={len(f):5}  baseline {np.median(eb):6.1%} ({np.percentile(eb, 90):4.0%}) too slow "
                     f"{np.mean(f.baseline > f.measured):4.0%}  treatment {np.median(et):6.1%} ({np.percentile(et, 90):4.0%}) "
                     f"too slow {np.mean(f.treatment > f.measured):4.0%}  difference {np.median(et) - np.median(eb):+.1%} "
                     f"({np.percentile(diffs, 2.5):+.1%}, {np.percentile(diffs, 97.5):+.1%})  our runs in training "
                     f"{f.ours_in_training.min()} to {f.ours_in_training.max()}")
    OUT.mkdir(parents=True)
    out.to_csv(OUT / "predictions.csv", index=False)
    (OUT / "retrain_ix_levels.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
