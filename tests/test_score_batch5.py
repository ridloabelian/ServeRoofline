"""Batch 5 scoring: hypotheses decided correctly on made-up runs, calibration across engines uses the vLLM run of the same
model, and the whole pipeline runs end to end on made-up folders."""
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
MODELS = ("qwen3_8b", "llama31_8b", "qwen3_32b", "gemma4_26b")


@pytest.fixture(scope="module")
def sb(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("b5")
    sys.argv = ["score_batch5.py", str(tmp / "out"), str(tmp / "runs")]
    sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("score_batch5")


def runs(sglang_factor, vllm_factor):
    """Main runs of both engines. The roofline TPOT is 10 ms everywhere; SGLang measures 10 * sglang_factor except at
    its calibration run, and vLLM 10 * vllm_factor, so one SGLang run calibrates exactly and one vLLM run is off by
    sglang_factor / vllm_factor."""
    rows = []
    for engine, factor in (("sglang", sglang_factor), ("vllm", vllm_factor)):
        for model in MODELS:
            for shape, conc in SETTINGS:
                rows.append(dict(source="batch5", engine=engine, model=model, shape=shape, conc=conc,
                                 measured=10.0 * factor, load=np.log(conc), **{m: 10.0 for m in
                                 ("hybrid", "roofline", "limit", "re_hybrid", "re_roofline")}))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("vllm_factor, h10", [(1.0, True), (1.05, True), (1.3, False)])
def test_h9_h10(sb, vllm_factor, h10):
    main = sb.calibrate(runs(1.0, vllm_factor))
    out, lines = sb.hypotheses(main)
    assert out["H9"] is True and out["H10"] is h10
    check = main[(main.engine == "sglang") & (main.calibration_run == "")]
    assert len(check) == 20
    # The vLLM run rescales SGLang's prediction by vLLM's measured over predicted, 10 * vllm_factor / 10.
    assert np.allclose(check.limit_xeng, 10.0 * vllm_factor)


def test_vllm_runs_get_no_cross_engine_column(sb):
    main = sb.calibrate(runs(1.0, 1.2))
    assert main[main.engine == "vllm"].limit_xeng.isna().all()


def test_no_vllm_run_leaves_h10_untested(sb):
    main = sb.calibrate(runs(1.0, 1.0).query("engine == 'sglang'").reset_index(drop=True))
    out, _ = sb.hypotheses(main)
    assert out["H9"] is True and out["H10"] is None  # H9 needs no vLLM run; H10 is untested


@needs_snapshot
def test_pipeline_runs_on_made_up_folders(tmp_path):
    """Both engines for every model, the repeats, and batch 2's vLLM folders with settings beyond the seven."""
    root = tmp_path / "runs"
    folders = [f"{e}_{m}_h100_tp1_20261117T000000" for e in ("sglang", "vllm") for m in MODELS]
    folders += [f"repeat_{e}_qwen3_8b_h100_tp1_20261117T010000" for e in ("sglang", "vllm")]
    folders += [f"{m}_h100_tp1_20261106T000000" for m in MODELS]
    for name in folders:
        d = root / name
        d.mkdir(parents=True)
        tpot = 22.0 if name.startswith(("sglang", "repeat_sglang")) else 20.0
        files = [f"repeat{i}_1k1k_conc8" for i in (1, 2, 3)] if name.startswith("repeat") else [f"{s}_conc{c}" for s, c in SETTINGS]
        if not name.startswith(("sglang", "vllm", "repeat")):
            files.append("1k1k_conc32")  # batch 2 ran the full grid; settings beyond the seven are ignored
        for f in files:
            (d / f"{f}.json").write_text(json.dumps({"completed": 64, "failed": 0, "median_tpot_ms": tpot}))
        log = "KV Cache is allocated. #tokens: 400000" if name.startswith("sglang") else "GPU KV cache size: 350,000 tokens"
        (d / "serve.log").write_text(log + "\n")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/score_batch5.py"), str(out), str(root)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    cal = pd.read_csv(out / "calibration.csv")
    b5 = cal[cal.source == "batch5"]
    assert len(b5) == 8 * 7 and len(cal[cal.source == "batch2"]) == 4 * 7
    assert np.isfinite(b5[["hybrid", "roofline", "limit", "re_hybrid", "re_roofline", "wattgpu", "limit_one"]]).all().all()
    sg = b5[(b5.engine == "sglang") & b5.calibration_run.isna()]  # empty strings read back as missing
    assert len(sg) == 20 and sg.limit_xeng.notna().all()
    # The engine feature reaches the fitted methods: the same run predicted for two engines differs.
    a = b5[(b5.engine == "sglang") & (b5.model == "gemma4_26b")].sort_values(["shape", "conc"]).hybrid.values
    b = b5[(b5.engine == "vllm") & (b5.model == "gemma4_26b")].sort_values(["shape", "conc"]).hybrid.values
    assert not np.allclose(a, b)
    assert set(b5[b5.engine == "sglang"].kv_tokens) == {400000} and set(b5[b5.engine == "vllm"].kv_tokens) == {350000}
    report = (out / "batch5.txt").read_text()
    assert "H9 roofline TPOT with one SGLang run" in report and "H10 roofline TPOT with one vLLM run" in report
    assert "qwen3_8b sglang: repeats 0.0%, with the main run 0.0%, n=4" in report
    assert "all: median 1.000" in report


def test_qwen3_32b_from_batch_2(sb):
    """Without a same-server vLLM run of Qwen3-32B, H9 still covers all 20 SGLang check runs, H10 the other 15, and
    Qwen3-32B is calibrated from batch 2's vLLM run in its own columns."""
    df = runs(1.0, 1.0)
    df = df[~((df.engine == "vllm") & (df.model == "qwen3_32b"))]
    b2 = runs(1.0, 1.2).query("engine == 'vllm' and model == 'qwen3_32b'").assign(source="batch2")
    main = sb.calibrate(pd.concat([df, b2], ignore_index=True))
    out, lines = sb.hypotheses(main)
    check = main[(main.source == "batch5") & (main.engine == "sglang") & (main.calibration_run == "")]
    assert len(check) == 20 and out["H9"] is True and out["H10"] is True
    assert check.limit_xeng.notna().sum() == 15 and check[check.model == "qwen3_32b"].limit_xeng.isna().all()
    assert np.allclose(check[check.model == "qwen3_32b"].limit_xpod, 12.0) and check[check.model != "qwen3_32b"].limit_xpod.isna().all()
    assert any("qwen3_32b, one vLLM run of batch 2" in l for l in lines)
