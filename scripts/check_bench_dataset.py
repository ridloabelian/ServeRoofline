"""Verify ServeRoofline-Bench's counts and that each run's median TPOT follows from its requests.

Usage: python scripts/check_bench_dataset.py <ServeRoofline-Bench folder>
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(sys.argv[1])
runs = pd.read_parquet(HERE / "runs.parquet")
requests = pd.read_parquet(HERE / "requests.parquet", columns=["server_id", "run", "tpot_ms", "stall"])
problems = []
if (runs.run_type == "measured").sum() != 224 or (runs.run_type == "repeat_new_server").sum() != 36:
    problems.append("run counts")
if runs.failed.sum():
    problems.append("failed requests")
if runs.requests.sum() != len(requests):
    problems.append("request counts")
medians = requests.groupby(["server_id", "run"]).tpot_ms.median().rename("from_requests").reset_index()
joined = runs.merge(medians, on=["server_id", "run"])
if len(joined) != len(runs) or ((joined.from_requests / joined.median_tpot_ms - 1).abs() > 1e-6).any():
    problems.append("median TPOT does not follow from requests")
if problems:
    sys.exit("Failed: " + "; ".join(problems))
print(f"{len(runs)} runs and {len(requests)} requests verified")
