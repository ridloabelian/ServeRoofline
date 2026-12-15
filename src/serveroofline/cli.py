"""Command line for ServeRoofline, with `serveroofline predict`, `serveroofline check` and `serveroofline gpus`."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import __version__, api


def _ints(text: str) -> list[int]:
    try:
        return [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"--concurrency takes whole numbers separated by commas, not {text!r}") from None


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="Hugging Face repo id, or a path to a config.json or its folder")
    p.add_argument("gpu", help="GPU name (see `serveroofline gpus`) or a YAML file describing one")
    p.add_argument("--gpus", type=int, default=1, help="GPUs in the tensor-parallel group (default 1)")
    p.add_argument("--precision", choices=api.PRECISIONS, help="weight precision, by default the checkpoint's")
    p.add_argument("--engine", choices=api.ENGINES, default="vllm", help="serving engine (default vllm)")
    p.add_argument("--isl", type=int, default=1024, help="prompt length, as --random-input-len (default 1024)")
    p.add_argument("--osl", type=int, default=1024, help="output length, as --random-output-len (default 1024)")


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    def cell(c, w):
        return c.rjust(w) if c.replace(".", "").isdigit() else c.ljust(w)
    return "\n".join("  ".join(cell(c, w) for c, w in zip(r, widths)).rstrip() for r in rows)


def predict(a) -> int:
    calibration = None
    if a.run:
        calibration = api.calibration(a.run, a.model, a.gpu, a.run_isl or a.isl, a.run_osl or a.osl, a.gpus, a.precision,
                                    a.run_engine or a.engine)
    est = api.predict(a.model, a.gpu, _ints(a.concurrency), a.isl, a.osl, a.gpus, a.precision, a.engine, calibration,
                      a.estimator)
    if a.json:
        print(json.dumps([{**asdict(e), "preferred": e.preferred, "best_ms": e.best_ms} for e in est], indent=1))
        return 0
    e0 = est[0]
    print(f"{e0.model} on {e0.gpus} x {e0.gpu}, {e0.precision}, {e0.engine}, {e0.isl}/{e0.osl} tokens")
    head = ["concurrency", "running", "roofline TPOT ms", "hybrid ms"] + (["calibrated ms"] if calibration else [])
    rows = [head] + [[str(e.concurrency), str(e.running), f"{e.roofline_ms:.2f}", f"{e.hybrid_ms:.2f}"]
                     + ([f"{e.calibrated_ms:.2f}"] if calibration else []) for e in est]
    print(_table(rows))
    print(e0.reference.describe())
    if calibration:
        print(f"Calibrated by one run at concurrency {calibration.concurrency}: measured {calibration.measured_ms:.2f} ms, "
              f"{calibration.factor:.2f} x the roofline TPOT.")
    else:
        r = e0.reference
        if r.seen:
            lo, hi = api.TESTED_LENGTHS
            measured = lo <= e0.isl <= hi and lo <= e0.osl <= hi
            print("The correction hybrid is preferred, since it was trained on this model and GPU"
                  + ("." if measured else ", though not at these lengths."))
        else:
            better = "correction hybrid" if e0.preferred == "hybrid" else "roofline TPOT"
            best = r.hybrid if e0.preferred == "hybrid" else r.roofline
            note = (" One benchmark run on the target (--run) did better still."
                    if r.roofline_one_run is not None and r.roofline_one_run < best else "")
            tie = r.hybrid is not None and abs(r.hybrid - r.roofline) < 1
            lead = ("The two were within a point there, so the roofline TPOT, which has no fitting, is preferred."
                    if tie else f"The {better} was the more accurate there.")
            print(f"{lead}{note}")
    for w in dict.fromkeys(w for e in est for w in e.warnings):
        print(f"Warning: {w}")
    return 0


def check(a) -> int:
    reasons = api.start_check(a.model, a.gpu, a.gpus, a.precision, a.isl, a.osl, a.engine, a.max_num_seqs)
    lines = [f"May not start: {r}" for r in reasons] or [
        f"Should start with --max-num-seqs {a.max_num_seqs:,} and the other assumed settings."]
    if api.has_vision(a.model):
        lines.append(f"Note: {api.VISION_NOTE}.")
    print("\n".join(lines))
    return 1 if reasons else 0


def gpus(_a) -> int:
    rows = [["name", "GPU", "memory GiB", "bandwidth GB/s", "dense TFLOPS, BF16", "FP8", "FP4", "in ixb training",
             "in ix training"]]
    for k, hw in sorted(api.GPUS.items()):
        fp8 = "--" if k in api.NO_FP8 else f"{hw.peak_flops_fp8 / 1e12:.0f}"
        fp4 = f"{hw.peak_flops_fp4 / 1e12:.0f}" if hw.peak_flops_fp4 else "n/a"
        rows.append([k, hw.name, f"{hw.mem_bytes / 2 ** 30:.1f}", f"{hw.mem_bw / 1e9:.0f}",
                     f"{hw.peak_flops_bf16 / 1e12:.0f}", fp8, fp4, "yes" if k in api.ESTIMATOR_GPUS["ixb"] else "no",
                     "yes" if k in api.ESTIMATOR_GPUS["ix"] else "no"])
    print(_table(rows))
    print("\nMemory is the size the driver reports. Each group of weights computes at the peak for its precision, or "
          "for the next wider one the GPU supports (--).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="serveroofline", description=api.__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="estimate median TPOT at one or more concurrencies")
    _common(p)
    p.add_argument("--concurrency", default="1,8,64", help="comma-separated concurrencies (default 1,8,64)")
    p.add_argument("--run", help="JSON of one `vllm bench serve --save-result` run on the target GPU, to calibrate")
    p.add_argument("--run-isl", type=int, help="the run's --random-input-len, by default --isl")
    p.add_argument("--run-osl", type=int, help="the run's --random-output-len, by default --osl")
    p.add_argument("--run-engine", choices=api.ENGINES, help="the run's engine, by default --engine")
    p.add_argument("--estimator", choices=("ixb", "ix"), default="ixb",
                   help="correction hybrid trained with batches 1 and 2 (ixb, default) or on InferenceX alone (ix)")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(func=predict)
    p = sub.add_parser("check", help="whether the server is likely to start the model with the assumed settings")
    _common(p)
    p.add_argument("--max-num-seqs", type=int, default=api.MAX_NUM_SEQS,
                   help=f"vLLM's --max-num-seqs (default {api.MAX_NUM_SEQS})")
    p.set_defaults(func=check)
    p = sub.add_parser("gpus", help="list the built-in GPUs")
    p.set_defaults(func=gpus)
    a = parser.parse_args(argv)
    try:
        return a.func(a)
    except (ValueError, NotImplementedError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
