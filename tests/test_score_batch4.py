"""Batch 4 scoring: the hypotheses are decided correctly on made-up runs, and the whole pipeline runs end to end."""
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import needs_snapshot

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [("1k1k", 1), ("1k1k", 8), ("1k1k", 64), ("8k1k", 2), ("8k1k", 16), ("8k1k", 64), ("1k8k", 8)]


@pytest.fixture(scope="module")
def sb(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("b4")
    sys.argv = ["score_batch4.py", str(tmp / "out"), str(tmp / "runs")]
    sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("score_batch4")


def arm_a(shares, hybrid_err):
    rows = []
    for tp in (1, 2, 4):
        for i, (shape, conc) in enumerate(SETTINGS):
            rows.append(dict(model="qwen3_32b", gpu="h100", tp=tp, shape=shape, conc=conc, measured=10.0,
                             share=shares[tp], hybrid=10.0 * (1 + hybrid_err[tp]), calibration_run=""))
    return rows


def arm_b(re_better, one_err):
    rows = []
    for gpu in ("a40", "rtxpro4500"):
        for model in ("granite42_8b", "olmo3_7b"):
            for i, (shape, conc) in enumerate(SETTINGS):
                cal = "first" if (shape, conc) == ("1k1k", 8) else ""
                rows.append(dict(model=model, gpu=gpu, tp=1, shape=shape, conc=conc, measured=10.0, share=0.8,
                                 hybrid=10.0 * (1.5 if re_better else 1.1), re_hybrid=10.0 * (1.1 if re_better else 1.5),
                                 limit_one=10.0 * (1 + one_err), calibration_run=cal))
    return rows


@pytest.mark.parametrize("shares, err, expected", [
    ({1: 0.8, 2: 0.6, 4: 0.4}, {1: 0.9, 2: 0.5, 4: 0.2}, True),   # share falls, hybrid improves
    ({1: 0.4, 2: 0.6, 4: 0.8}, {1: 0.9, 2: 0.5, 4: 0.2}, False),  # share rises
    ({1: 0.8, 2: 0.6, 4: 0.4}, {1: 0.2, 2: 0.5, 4: 0.9}, False),  # hybrid worsens
])
def test_h7(sb, shares, err, expected):
    df = pd.DataFrame(arm_a(shares, err) + arm_b(True, 0.05))
    assert sb.hypotheses(df)[0]["H7"] is expected


@pytest.mark.parametrize("re_better, one_err, h8, h1", [(True, 0.05, True, True), (False, 0.2, False, False)])
def test_h8_h1(sb, re_better, one_err, h8, h1):
    df = pd.DataFrame(arm_a({1: 0.8, 2: 0.6, 4: 0.4}, {1: 0.9, 2: 0.5, 4: 0.2}) + arm_b(re_better, one_err))
    out = sb.hypotheses(df)[0]
    assert bool(out["H8"]) is h8 and bool(out["H1"]) is h1


@needs_snapshot
def test_pipeline_runs_on_made_up_folders(tmp_path):
    """One folder per planned setup, each with the seven settings, scored by the real script."""
    plan = [("qwen3_32b", "h100", 1), ("qwen3_32b", "h100", 2), ("qwen3_32b", "h100", 4), ("gemma4_26b", "h100", 1),
            ("gemma4_26b", "h100", 2), ("gemma4_26b", "h100", 4), ("qwen3_32b_fp8", "h100", 1),
            ("nemotron3_nano_4b", "h100", 1), ("granite42_8b", "a40", 1), ("olmo3_7b", "rtxpro4500", 1),
            ("minicpm5_2b", "a40", 1), ("granite42_8b", "mi350x", 1), ("nemotron3_nano_4b", "mi350x", 1)]
    for model, gpu, tp in plan:
        d = tmp_path / "runs" / f"{model}_{gpu}_tp{tp}_20261114T000000"
        d.mkdir(parents=True)
        for shape, conc in SETTINGS:
            (d / f"{shape}_conc{conc}.json").write_text(json.dumps({"completed": 64, "failed": 0, "median_tpot_ms": 20.0}))
        # A setting outside batch 3's seven, as batch 2's one-GPU runs have, must be ignored.
        (d / "1k1k_conc32.json").write_text(json.dumps({"completed": 64, "failed": 0, "median_tpot_ms": 20.0}))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/score_batch4.py"), str(out), str(tmp_path / "runs")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    cal = pd.read_csv(out / "calibration.csv")
    assert len(cal) == 13 * 7 and (cal.calibration_run == "first").sum() == 13
    assert np.isfinite(cal[["hybrid", "roofline", "limit", "re_hybrid", "re_roofline", "limit_one"]]).all().all()
    # FP8 weights halve the bytes a step reads, so the bound is faster at low concurrency, and they leave room for at
    # least as many running requests.
    fp8 = cal[(cal.model == "qwen3_32b_fp8") & (cal.conc <= 8)].sort_values(["shape", "conc"])
    bf16 = cal[(cal.model == "qwen3_32b") & (cal.tp == 1) & (cal.conc <= 8)].sort_values(["shape", "conc"])
    assert (fp8.limit.values < bf16.limit.values).all() and (fp8.batch.values >= bf16.batch.values).all()
    report = (out / "batch4.txt").read_text()
    assert "H7 qwen3_32b" in report and "H7 gemma4_26b" in report and "qwen3_32b_fp8: share" in report
    assert "H8c (MI350X)" in report and "H1c (MI350X)" in report


def test_missing_runs_are_reported_not_fatal(sb):
    """If every new-family model fails to start, H8 and H1 are reported as untested; a missing GPU count fails H7."""
    df = pd.DataFrame([r for r in arm_a({1: 0.8, 2: 0.6, 4: 0.4}, {1: 0.9, 2: 0.5, 4: 0.2}) if r["tp"] != 4])
    out, lines = sb.hypotheses(df)
    assert out["H7"] is False and out["H8"] is None and out["H1"] is None
