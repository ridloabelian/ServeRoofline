"""Roofline estimate against measured InferenceX points.

Llama 3.3 70B (FP8) on one H200 (TP=1), single-turn runs, both frameworks.
Compares predicted and measured mean TPOT, and output throughput per chip.

Usage: python -I scripts/roofline_points.py data/raw/<snapshot> data/results [tag]

With a tag the output is roofline_h200_llama70b_<tag>.csv. An existing file is
never overwritten.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from serveroofline import roofline as rf  # noqa: E402
from serveroofline.specs import H200, LLAMA_3_3_70B as M  # noqa: E402

snap, outdir = Path(sys.argv[1]), Path(sys.argv[2])
tag = f"_{sys.argv[3]}" if len(sys.argv) > 3 else ""
out_csv = outdir / f"roofline_h200_llama70b{tag}.csv"
if out_csv.exists():
    sys.exit(f"{out_csv.name} exists, results files are never overwritten")
outdir.mkdir(parents=True, exist_ok=True)

rows = json.loads((snap / "benchmarks_llama_3_3_70b_instruct_fp8.json").read_bytes())
sel = [r for r in rows
       if r["hardware"] == "h200" and r["benchmark_type"] == "single_turn"
       and r["decode_tp"] == 1 and r["prefill_tp"] == 1
       and not r["disagg"] and r["spec_method"] == "none"
       and r["precision"] == "fp8"]
sel.sort(key=lambda r: (r["framework"], r["isl"], r["osl"], r["conc"]))

P_BF16KV = rf.Precision(kv=2.0)
P_FP8KV = rf.Precision(kv=1.0)

out = []
for r in sel:
    m = r["metrics"]
    isl, osl, conc = int(r["isl"]), int(r["osl"]), r["conc"]
    ctx = rf.mean_decode_context(isl, osl)
    rec = {
        "framework": r["framework"], "isl": isl, "osl": osl, "conc": conc,
        "meas_tpot_ms": m["mean_tpot"] * 1e3,
        "meas_out_tput": m["output_tput_per_gpu"],
        "meas_ttft_ms": m["mean_ttft"] * 1e3,
        "pred_prefill_ms": rf.prefill(M, H200, P_FP8KV, isl).time * 1e3,
    }
    for tag, p in (("kv16", P_BF16KV), ("kv8", P_FP8KV)):
        e = rf.decode_step(M, H200, p, conc, ctx)
        rec[f"pred_tpot_ms_{tag}"] = e.time * 1e3
        rec[f"bound_{tag}"] = e.bound
        rec[f"pred_out_tput_{tag}"] = conc / e.time
        rec[f"eff_tpot_{tag}"] = rec[f"pred_tpot_ms_{tag}"] / rec["meas_tpot_ms"]
        rec[f"kv_fits_{tag}"] = conc <= rf.max_batch_by_kv(
            M, H200, p, isl + osl, fraction_of_free=r["framework"] == "trt")
    out.append(rec)

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"{len(out)} points, Llama 3.3 70B FP8, H200 TP1, snapshot {snap.name}")
print(f"{'fw':5} {'isl':>5} {'osl':>5} {'conc':>4} | {'meas':>6} {'pred16':>6} {'pred8':>6}"
      f" {'eff16':>5} {'eff8':>5} | {'measT':>6} {'pred16T':>7} | KVfit16")
for r in out:
    print(f"{r['framework']:5} {r['isl']:5} {r['osl']:5} {r['conc']:4} | "
          f"{r['meas_tpot_ms']:6.1f} {r['pred_tpot_ms_kv16']:6.1f} {r['pred_tpot_ms_kv8']:6.1f} "
          f"{r['eff_tpot_kv16']:5.2f} {r['eff_tpot_kv8']:5.2f} | "
          f"{r['meas_out_tput']:6.0f} {r['pred_out_tput_kv16']:7.0f} | {r['kv_fits_kv16']}")

for tag in ("kv16", "kv8"):
    eff = [r[f"eff_tpot_{tag}"] for r in out]
    over = [r for r in out if r[f"eff_tpot_{tag}"] > 1]
    fit = [r[f"eff_tpot_{tag}"] for r in out if r[f"kv_fits_{tag}"]]
    print(f"\nKV cache {tag}")
    print(f"  TPOT ratio predicted/measured, all points: min {min(eff):.2f} "
          f"median {statistics.median(eff):.2f} max {max(eff):.2f}")
    print(f"  points where the prediction is slower than the measurement: {len(over)}")
    print(f"  points whose full-context KV fits in memory: {len(fit)}"
          f", median ratio {statistics.median(fit):.2f}")

ttft_ok = [r for r in out if r["meas_ttft_ms"] >= r["pred_prefill_ms"]]
print(f"\nmeasured TTFT >= predicted single-request prefill time: {len(ttft_ok)} of {len(out)}")
