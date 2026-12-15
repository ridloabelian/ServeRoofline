"""Write a copy of each saved result file without InferenceX measured values, for release.

Each file named in `STRIPPED` gets a copy `<name>_without_measured.csv` beside it, in which the measured cells of
InferenceX runs, and the cells of `DERIVED` computed from them, are empty. A file without an `id` column gets one, `inferencex_id`, so that
scripts/restore_measured.py can fill the cells again from a snapshot. Every measured cell is checked against the
snapshot before it is removed. An existing copy is never overwritten.

Usage: python -I scripts/strip_measured.py
"""
import csv
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from restore_measured import DERIVED, STRIPPED, without_measured  # noqa: E402

RES = ROOT / "data/results/evaluation"
snapshot = {str(r["id"]): r for p in glob.glob(str(ROOT / "data/raw/2026-10-28/benchmarks_*.json"))
            for r in json.loads(Path(p).read_bytes())}
if not snapshot:
    sys.exit("No benchmark files in data/raw/2026-10-28, run scripts/fetch_inferencex.py first")
order = [r["id"] for r in csv.DictReader(open(RES / "eval_predictions.csv"))]
by_value = {}
for i, r in snapshot.items():
    by_value.setdefault(r["metrics"]["median_tpot"], []).append(i)


def ids_of(name, rows):
    """The InferenceX id of each row, or '' for a row of our own runs."""
    if "id" in rows[0]:
        return [r["id"] if r["id"] in snapshot else "" for r in rows]
    if name.startswith("wattgpu"):
        # These rows follow the order of eval_predictions.csv.
        assert len(rows) == len(order)
        return order
    out = []
    for r in rows:
        if r["source"] != "inferencex":
            out.append("")
            continue
        found = by_value[float(r["measured"])]
        assert len(found) == 1 and snapshot[found[0]]["hardware"] == r["gpu"] and str(snapshot[found[0]]["conc"]) == r["conc"]
        out.append(found[0])
    return out


written = 0
for name, columns in STRIPPED.items():
    path = RES / name
    out = without_measured(path)
    if out.exists():
        sys.exit(f"{out.relative_to(ROOT)} exists, results files are never overwritten")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    ids = ids_of(name, rows)
    if "id" not in fields:
        fields.append("inferencex_id")
    for r, i in zip(rows, ids):
        if "id" not in r:
            r["inferencex_id"] = i
        if not i:
            continue
        for col, metric in columns.items():
            assert math.isclose(float(r[col]), snapshot[i]["metrics"][metric], rel_tol=1e-12), (name, i, col)
            r[col] = ""
        for col in DERIVED.get(name, {}):
            r[col] = ""
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    written += 1
    print(f"{out.relative_to(ROOT)}: {sum(bool(i) for i in ids)} InferenceX rows emptied")
print(f"{written} files written")
