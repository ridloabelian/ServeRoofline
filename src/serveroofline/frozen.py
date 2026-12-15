"""The frozen correction hybrid: its inputs for any model, its capped estimate, and Llama 3.3 70B settings.

Builds each setting through the same code path as the training runs, so the features match.
Estimates are capped below at the uncalibrated roofline limit.

`load` and `estimate` read `data/frozen/final` in a clone of the repository and are not part of the installed package;
the package's `api` loads its own copies from `estimators/`. `features` and `corrected` work in both.
"""
import json
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from . import calibrate as cal, rules
from .specs import HARDWARE, LLAMA_3_3_70B as M

FROZEN = Path(__file__).resolve().parents[2] / "data" / "frozen" / "final"
FRAMEWORKS = ("trt", "vllm", "sglang", "atom")


def load():
    """The frozen model and its metadata."""
    model = XGBRegressor()
    model.load_model(FROZEN / "correction_hybrid.json")
    return model, json.loads((FROZEN / "freeze.json").read_bytes())


def llama_run(gpu: str, framework: str, precision: str, isl: int, osl: int, conc: int, tp: int):
    """RunTimes for one Llama 3.3 70B setting, with the recipe's memory and admission rules."""
    row = {"id": "setting", "hardware": gpu, "framework": framework, "precision": precision, "isl": isl, "osl": osl,
           "conc": conc, "decode_tp": tp, "prefill_tp": tp, "decode_ep": 1, "spec_method": "none", "disagg": False,
           "is_multinode": False, "metrics": {"median_tpot": float("nan")}}
    return cal.llama70b_runs([row], {"setting": "train"}, {"train"}, metric="median_tpot", recipe=True, fp4=True)[0][2]


def base_features(spec, hw, precision: str, isl: int, osl: int, run) -> list[float]:
    """Model inputs for one run that do not come from the roofline, in the order saved in freeze.json."""
    active = getattr(spec, "active_params", spec.total_params)
    kv = spec.cache_bytes(1, 1.0) if hasattr(spec, "cache_bytes") else spec.kv_elems_per_token
    return [np.log2(run.batch), np.log2(isl), np.log2(osl), run.tp, *(run.framework == f for f in FRAMEWORKS),
            run.vendor == "amd", precision == "fp4", precision == "int4", run.ep > 1, run.dp_attention, hw.mem_bw,
            rules.feature_peak(hw), hw.mem_bytes, hw.link_bw, np.log(spec.total_params), np.log(active), spec.layers,
            np.log(kv)]


def features(spec, hw, precision: str, isl: int, osl: int, run, limit: float) -> list[float]:
    """Model inputs for one run of any model, in the order saved in freeze.json."""
    return base_features(spec, hw, precision, isl, osl, run) + [
        np.log(limit), np.log(run.tm), np.log(run.tc), np.log(run.pm), np.log(run.pc)]


def corrected(model, x, limit: float) -> float:
    """The correction hybrid's TPOT, capped below at the roofline limit."""
    return max(limit, limit * float(np.exp(model.predict(np.array([x], dtype=float))[0])))


def memory_cap(gpu: str, framework: str, precision: str, isl: int, osl: int, tp: int) -> int:
    """Largest running batch that fits, by the same rules as the training runs, and at least one."""
    return llama_run(gpu, framework, precision, isl, osl, 10**9, tp).batch


def estimate(model, gpu: str, framework: str, precision: str, isl: int, osl: int, conc: int, tp: int):
    """Estimated and fastest possible TPOT in seconds, with the running batch."""
    run = llama_run(gpu, framework, precision, isl, osl, conc, tp)
    limit = float(cal.v0_tpot([run])[0])
    x = features(M, HARDWARE[gpu], precision, isl, osl, run, limit)
    return corrected(model, x, limit), limit, run.batch
