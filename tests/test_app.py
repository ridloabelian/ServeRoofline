import csv
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from serveroofline import frozen  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
if not (Path(APP).parents[1] / "data/results/evaluation/eval_predictions.csv").exists():
    pytest.skip("needs scripts/restore_measured.py", allow_module_level=True)


def test_app_renders_without_errors():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    for v in at.radio(key="view").options:
        at.radio(key="view").set_value(v).run()
        assert not at.exception, v


def test_held_out_view_matches_the_saved_results():
    results = (Path(APP).parents[1] / "data/results/evaluation/eval_results.txt").read_text()
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="view").set_value("Held-out predictions").run()
    for level in ("near GPU", "GPU family", "newer generation", "model", "architecture", "both"):
        at.selectbox(key="held_level").set_value(level).run()
        assert not at.exception, level
        block = results.split(f"\n{level}: ")[1]
        expected = re.search(r"correction hybrid\s+([\d.]+)%", block).group(1)
        assert next(m for m in at.metric if m.label == "Median error across this level").value == f"{expected}%"


def test_blind_test_view_matches_the_paper():
    """Each test's medians in the view equal the blind-test rows of the paper's main table."""
    reference = json.loads((Path(APP).parents[1] / "src/serveroofline/estimators/reference_errors.json").read_text())
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="view").set_value("Blind tests").run()
    assert not at.exception
    for test in at.selectbox(key="test_batch").options:
        at.selectbox(key="test_batch").set_value(test).run()
        assert not at.exception, test
        row = reference[test]
        assert _metric(at, f"Correction hybrid, all of {test.lower()}") == f"{row['hybrid_ix']:.1f}%", test
        assert _metric(at, f"Roofline TPOT, all of {test.lower()}") == f"{row['roofline']:.1f}%", test
        if row["hybrid_ixb"] is not None:
            at.radio(key=f"test_trained_{test}").set_value("InferenceX with batches 1 and 2").run()
            assert _metric(at, f"Correction hybrid, all of {test.lower()}") == f"{row['hybrid_ixb']:.1f}%", test
            at.radio(key=f"test_trained_{test}").set_value("InferenceX alone").run()
        if row["roofline_one_run"] is not None:
            at.radio(key=f"test_run_{test}").set_value("One run").run()
            assert _metric(at, f"Roofline TPOT, all of {test.lower()}") == f"{row['roofline_one_run']:.1f}%", test
            at.radio(key=f"test_run_{test}").set_value("No run").run()


def test_your_model_and_gpu_view_matches_the_package():
    import serveroofline as sr
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.radio(key="view").value == "Your model and GPU" and not at.exception
    e = sr.predict("ibm-granite/granite-4.2-8b", "a40", [1, 8, 64])[-1]
    assert _metric(at, "TPOT at 64 requests") == f"{e.best_ms:.2f} ms"
    assert _metric(at, "Roofline TPOT") == f"{e.roofline_ms:.2f} ms"
    at.radio(key="your_gpu_source").set_value("Describe a GPU").run()
    a10 = {"name": "A10", "memory_gb": 24, "bandwidth_gb_s": 600, "bf16_tflops": 125, "link_gb_s": 64,
           "vendor": "nvidia", "tflops": "dense"}
    e = sr.predict("ibm-granite/granite-4.2-8b", a10, [1, 8, 64])[-1]
    assert not at.exception and _metric(at, "TPOT at 64 requests") == f"{e.best_ms:.2f} ms"
    at.radio(key="your_gpu_source").set_value("Built-in GPU").run()
    at.radio(key="your_run_source").set_value("Our example run (Granite 4.2 8B, A40)").run()
    run = sr.calibration(str(Path(APP).parents[1] / "docs/examples/run.json"), "ibm-granite/granite-4.2-8b", "a40", 1024, 1024)
    e = sr.predict("ibm-granite/granite-4.2-8b", "a40", [1, 8, 64], calibration=run)[-1]
    assert not at.exception and _metric(at, "TPOT at 64 requests") == f"{e.calibrated_ms:.2f} ms"
    at.radio(key="your_run_source").set_value("None").run()
    at.selectbox(key="your_model_choice").set_value("Qwen/Qwen3.5-9B").run()
    at.selectbox(key="your_gpu").set_value("rtx5090").run()
    assert any("vision encoder" in w.value for w in at.warning) and at.error


def _explorer():
    at = AppTest.from_file(APP, default_timeout=60).run()
    return at.radio(key="view").set_value("Workload explorer").run()


def _metric(at, label):
    return next(m for m in at.metric if m.label == label).value


def test_explorer_shows_the_frozen_correction_hybrid():
    model, _ = frozen.load()
    tpot, limit, _ = frozen.estimate(model, "h200", "vllm", "fp8", 1024, 1024, 64, 1)
    at = _explorer()
    assert not at.exception
    assert _metric(at, "TPOT, estimated") == f"{tpot * 1e3:.2f} ms"
    assert _metric(at, "Roofline TPOT") == f"{limit * 1e3:.2f} ms"
    assert tpot >= limit


def test_frozen_limit_matches_every_saved_llama_prediction():
    root = Path(APP).parents[1]
    rows = json.loads((root / "data/raw/2026-10-28/benchmarks_llama_3_3_70b_instruct_fp8.json").read_bytes())
    rows = {str(r["id"]): r for r in rows}
    model, _ = frozen.load()
    with open(root / "data/results/evaluation/eval_predictions.csv") as f:
        saved = [r for r in csv.DictReader(f) if r["level"] == "near GPU" and r["id"] in rows]
    assert len(saved) == 681
    for s in saved:
        r = rows[s["id"]]
        est, limit, _ = frozen.estimate(model, r["hardware"], r["framework"], r["precision"], int(r["isl"]),
                                        int(r["osl"]), int(r["conc"]), int(r["decode_tp"]))
        assert abs(limit / float(s["uncalibrated"]) - 1) < 1e-9 and est >= limit


def test_explorer_caps_the_batch_when_memory_runs_out():
    at = _explorer()
    at.select_slider[0].set_value(8192)          # prompt
    at.select_slider[1].set_value(8192)          # output
    at.select_slider[2].set_value(1024).run()    # concurrent requests
    assert int(_metric(at, "Running batch")) < 1024
    assert at.warning and not at.exception


def test_explorer_warns_outside_the_measured_settings():
    at = _explorer()
    at.select_slider[0].set_value(2048).run()
    assert any("Rough guide" in w.value for w in at.warning)


def test_explorer_measured_value_comes_from_the_snapshot():
    at = _explorer()
    assert _metric(at, "Measured here").endswith(" ms")
    assert not [w for w in at.warning if "Rough guide" in w.value]


def test_view_survives_a_widget_change():
    at = _explorer()
    at.selectbox[0].set_value("h100").run()
    assert at.radio(key="view").value == "Workload explorer"
    assert not at.exception


def test_main_finding_view_matches_the_paper():
    reference = json.loads((Path(APP).parents[1] / "src/serveroofline/estimators/reference_errors.json").read_text())
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="view").set_value("Main finding").run()
    assert not at.exception
    captions = " ".join(c.value for c in at.caption)
    assert "2% of InferenceX runs and 59% of ours" in captions and "on 96% of them" in captions
    assert reference["Batch 3"]["hybrid_ix"] == 63.0 and reference["Batch 3"]["roofline_one_run"] == 5.5
