"""Rebuild the saved results that hold InferenceX measured values, from an InferenceX snapshot.

ServeRoofline-InferenceX-Audit holds a hash of each run's measured median TPOT, and ServeRoofline-Predictions holds
the held-out predictions, but neither holds measured values. This joins them with a snapshot from
scripts/fetch_inferencex.py into data/results/evaluation/eval_predictions.csv, and stops on any run that is missing or
whose value has changed. It then fills the empty measured cells of each `<name>_without_measured.csv` in
data/results/evaluation from the same snapshot, and writes the file as `<name>`. An existing output is never
overwritten.

Usage: python -I scripts/restore_measured.py [local copy of the audit dataset] [local copy of the predictions dataset]
"""
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/raw/2026-10-28"
RES = ROOT / "data/results/evaluation"
OUT = RES / "eval_predictions.csv"
# The dataset calls one level "attention design", which the scripts here name "architecture".
LEVEL_NAMES = {"attention design": "architecture"}
# Result files released without InferenceX measured values: each measured column and the snapshot metric it holds.
STRIPPED = {
    "ttft/ttft_predictions.csv": {"measured_ttft": "median_ttft", "measured_e2el": "median_e2el"},
    "cross_engine/cross_engine_predictions.csv": {"measured": "median_tpot"},
    "one_run/one_run_predictions.csv": {"measured": "median_tpot"},
    "retrain_ix_levels/predictions.csv": {"measured": "median_tpot"},
    "wattgpu/cv_adapted.csv": {"measured": "median_tpot"},
    "wattgpu/cv_as_released.csv": {"measured": "median_tpot"},
    "wattgpu_notebook/cv_notebook.csv": {"measured": "median_tpot"},
    "bandwidth/cv_bandwidth.csv": {"measured": "median_tpot"},
    "genz/cv_genz.csv": {"measured": "median_tpot"},
    "retrain_splits/retrain_predictions.csv": {"measured": "median_tpot"},
    "retrain_splits_equal_weight/retrain_predictions.csv": {"measured": "median_tpot"},
}
# Columns computed from the measured value, emptied with it and computed again on restore.
DERIVED = {
    "cross_engine/cross_engine_predictions.csv": {"err": lambda r: abs(float(r["one"]) / float(r["measured"]) - 1)},
}


def without_measured(path: Path) -> Path:
    """The released copy of a result file, without InferenceX measured values."""
    return path.with_name(path.stem + "_without_measured.csv")


def load_snapshot() -> dict:
    runs = {str(r["id"]): r for p in glob.glob(str(SNAPSHOT / "benchmarks_*.json")) for r in json.loads(Path(p).read_bytes())}
    if not runs:
        sys.exit(f"No benchmark files in {SNAPSHOT}, run scripts/fetch_inferencex.py first")
    return runs


def restore_predictions(snapshot: dict, audit: Path, predictions_dir: Path) -> None:
    import pandas as pd

    measured = {i: r["metrics"].get("median_tpot") for i, r in snapshot.items()}
    with open(audit / "runs.csv") as f:
        runs = list(csv.DictReader(f))
    missing = [r["id"] for r in runs if r["id"] not in measured]
    changed = [r["id"] for r in runs if r["id"] in measured
               and hashlib.sha256(repr(measured[r["id"]]).encode()).hexdigest() != r["median_tpot_sha256"]]
    if missing or changed:
        sys.exit(f"Snapshot differs from the paper's: {len(missing)} runs missing, {len(changed)} changed, "
                 f"for example {(missing + changed)[:5]}")
    rows = [{k: (repr(v) if isinstance(v, float) else str(v)) for k, v in r.items()}
            for r in pd.read_parquet(predictions_dir / "inferencex.parquet").to_dict("records")]
    fields = list(rows[0])
    fields.insert(fields.index("id") + 1, "measured")
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "level": LEVEL_NAMES.get(r["level"], r["level"]), "measured": measured[r["id"]]})
    print(f"{len(runs)} runs verified, {len(rows)} predictions written to {OUT.relative_to(ROOT)}")


def restore_stripped(snapshot: dict) -> None:
    for name, columns in STRIPPED.items():
        path = RES / name
        if path.exists():
            print(f"{path.relative_to(ROOT)} exists, left as it is")
            continue
        with open(without_measured(path), newline="") as f:
            reader = csv.DictReader(f)
            fields, rows = list(reader.fieldnames), list(reader)
        key = "id" if "id" in fields else "inferencex_id"
        filled = 0
        for r in rows:
            i = r[key]
            if i in snapshot:
                for col, metric in columns.items():
                    r[col] = repr(snapshot[i]["metrics"][metric])
                for col, value in DERIVED.get(name, {}).items():
                    r[col] = repr(value(r))
                filled += 1
        if key == "inferencex_id":
            fields.remove(key)
            for r in rows:
                del r[key]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{path.relative_to(ROOT)}: {filled} rows filled")


if __name__ == "__main__":
    snapshot = load_snapshot()
    if OUT.exists():
        print(f"{OUT.relative_to(ROOT)} exists, left as it is")
    else:
        if len(sys.argv) > 2:
            audit, predictions_dir = Path(sys.argv[1]), Path(sys.argv[2])
        else:
            from huggingface_hub import snapshot_download

            audit = Path(snapshot_download("ymoslem/ServeRoofline-InferenceX-Audit", repo_type="dataset"))
            predictions_dir = Path(snapshot_download("ymoslem/ServeRoofline-Predictions", repo_type="dataset"))
        restore_predictions(snapshot, audit, predictions_dir)
    restore_stripped(snapshot)
