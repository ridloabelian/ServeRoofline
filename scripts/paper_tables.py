"""Rebuild the tables and figures of the ServeRoofline paper from the saved results in this repository.

Every cross-validation value is recomputed from eval_predictions.csv and checked against eval_results.txt before
anything is written. The tables are LaTeX files and the figures PDF files, written to a new folder, which must not exist.
The InferenceX measured values must first be restored with scripts/restore_measured.py.

Usage: python -I scripts/paper_tables.py <output folder>
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "data/results/evaluation"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else None

LEVELS = ["near GPU", "GPU family", "newer generation", "model", "architecture", "both"]
LABELS = ["Near GPU", "GPU family", "Newer generation", "Model", "Attention design", "Both"]
METHODS = ["roofline", "correction hybrid", "direct hybrid", "boosting"]
STYLE = {
    "roofline": ("#2a78d6", "o", "Calibrated roofline"),
    "correction hybrid": ("#eb6834", "D", "Correction hybrid"),
    "direct hybrid": ("#1baf7a", "s", "Direct hybrid"),
    "boosting": ("#eda100", "^", "Boosting"),
}
FAMILIES = {"hopper": "Hopper", "blackwell": "Blackwell", "mi300": "MI300 series", "mi355x": "MI355X"}
DESIGNS = {
    "dense": "Dense", "gqa": "GQA", "sliding": "Sliding", "linear": "Linear",
    "compressed": "Compressed", "sparse": "Sparse", "index": "Index", "mla": "MLA",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WATT = RES / "wattgpu"


def wattgpu_cv(version):
    """WattGPU's cross-validated error by level, checked against the saved summary."""
    cv = pd.read_csv(WATT / f"cv_{version}.csv")
    saved = (WATT / "wattgpu.txt").read_text().split(f"Cross-validation, {version.replace('_', ' ')}")[1]
    out = {}
    for level in LEVELS:
        g = cv[cv.level == level]
        err = 100 * (g.predicted / g.measured - 1).abs()
        out[level] = (err.median(), err.quantile(0.9), err.quantile(0.99))
        line = next(x for x in saved.splitlines() if x.strip().startswith(level + " "))
        assert f"{err.median() / 100:6.1%}" in line, (level, line)
    return out


def wattgpu_test():
    """WattGPU's independent-test error by GPU group and model."""
    df = pd.read_csv(WATT / "bench_as_released.csv")
    out = {}
    for pro, g in df.groupby(df.gpu == "RTX PRO 6000"):
        for name, h in g.groupby("model"):
            err = 100 * (h.predicted / h.measured - 1).abs()
            out[pro, name] = (err.median(), err.quantile(0.9), err.quantile(0.99))
    return out


def errors(frame, method):
    return 100 * (frame[method] - frame.measured).abs() / frame.measured


def summarise(predictions):
    rows = {}
    for level in LEVELS:
        frame = predictions[predictions.level == level]
        for method in METHODS:
            err = errors(frame, method)
            worst = err.groupby(frame.fold).median().max()
            rows[level, method] = (err.median(), err.quantile(0.9), worst, len(frame), err.quantile(0.99))
    return rows


def saved_results():
    """Parse median, p90 and worst fold by level and method from the results file."""
    saved, level, runs = {}, None, None
    for line in (RES / "eval_results.txt").read_text().splitlines():
        head = re.match(r"(.+): (\d+) scored runs", line)
        if head:
            level, runs = head.group(1), int(head.group(2))
            continue
        row = re.match(r"\s+(.+?)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", line)
        if row and level:
            saved[level, row.group(1)] = (*map(float, row.groups()[1:]), runs)
    return saved


def check(computed, saved):
    bad = []
    for key, values in computed.items():
        for got, want in zip(values[:4], saved[key]):
            if abs(round(got, 1) - want) > 0.051:
                bad.append((key, got, want))


def saved_intervals():
    """Parse roofline minus correction hybrid, with its interval, by level."""
    text = (RES / "eval_results.txt").read_text()
    saved = {}
    for level in LEVELS:
        block = text.split(f"{level}: ")[1]
        found = re.search(r"roofline minus correction hybrid: ([+-][\d.]+)%, 95% interval ([+-][\d.]+)% to ([+-][\d.]+)%", block)
        saved[level] = tuple(map(float, found.groups()))
    return saved


def vendor_pairs():
    return pd.read_csv(RES / "eval_ratio_vendor.csv").set_index(["level", "kind"])


def bold_best(values, fmt, lowest=True):
    """Format values, bolding the best as printed, so ties are bolded together."""
    shown = [fmt.format(v) for v in values]
    key = [float(x) for x in shown]
    best = min(key) if lowest else max(key)
    return [rf"\textbf{{{x}}}" if k == best else x for x, k in zip(shown, key)]


def write_comparison(vendors):
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Naming the faster GPU.} Share of GPU pairs with a measured gap above 20\% where the faster GPU is named correctly, in percent, for "
             r"pairs from one vendor and from two. Higher is better, and bold marks the best in each group. Calibrated is the calibrated roofline. The spec-sheet rule prefers higher memory bandwidth, then higher peak speed, "
             r"and pairs it cannot separate count as wrong. On the newer generation, every same-vendor pair is B200 against B300, "
             r"which the rule cannot separate.}\label{tab:comparison}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"& \multicolumn{4}{c}{Same vendor} & \multicolumn{4}{c}{Cross vendor} \\",
             r"Level & Pairs & Hybrid & Calibrated & Rule & Pairs & Hybrid & Calibrated & Rule \\", r"\midrule"]
    for level, label in zip(LEVELS, LABELS):
        cells = []
        for kind in ("same", "cross"):
            v = vendors.loc[(level, kind)]
            cells += [f"{int(v.pairs):,}"] + bold_best([v.hybrid, v.roofline, v.rule], "{:.0f}", lowest=False)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/comparison.tex").write_text("\n".join(lines))


def write_lead():
    ci = pd.read_csv(RES / "eval_ratio_vendor_ci.csv").set_index(["level", "kind"])
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Lead over the rule.} Correction hybrid's lead over the spec-sheet rule in Table~\ref{tab:comparison}, in points, with 95\% intervals from "
             r"resampling groups of runs with the same model, engine, precision, lengths and GPU layout.}\label{tab:lead}",
             r"\begin{center}", r"\begin{tabular}{lrr}", r"\toprule", r"Level & Same vendor & Cross vendor \\", r"\midrule"]
    for level, label in zip(LEVELS, LABELS):
        cells = [f"{ci.loc[(level, k)].lead:+.1f} ({ci.loc[(level, k)].low:+.1f} to {ci.loc[(level, k)].high:+.1f})" for k in ("same", "cross")]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/lead.tex").write_text("\n".join(lines))
    return ci


def fewshot():
    """Median error and 90th percentile of the calibration on one or two runs on the target GPU, re-derived from the
    saved predictions of eval_one_run.py, at the three levels with an unseen GPU."""
    d = pd.read_csv(RES / "one_run/one_run_predictions.csv")
    out = {}
    for (level, method), g in d.groupby(["level", "method"]):
        for v in ("none", "one", "two"):
            e = 100 * (g[v] / g.measured - 1).abs()
            out[level, method, v] = (e.median(), e.quantile(0.9), e.quantile(0.99), len(g))
    return out


def write_fewshot(f):
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{One or two measured runs on the target GPU.} Median TPOT error in percent (90th percentile), at the levels "
             r"with an unseen GPU, after rescaling each method's predictions by its error on one run per GPU, GPU count and model (1k/1k at concurrency near 8), "
             r"or on two runs (adding 8k/1k at concurrency near 64). The calibration runs are not scored, so the None columns differ slightly from Table~\ref{tab:results}. Bold marks the lowest median in each row.}"
             r"\label{tab:fewshot}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{3}{c}{Correction hybrid} & \multicolumn{3}{c}{Calibrated roofline} \\",
             r"Level & None & One run & Two runs & None & One run & Two runs \\", r"\midrule"]
    for level, label in zip(LEVELS[:3], LABELS[:3]):
        vals = [f[level, m, v] for m in ("correction hybrid", "roofline") for v in ("none", "one", "two")]
        meds = bold_best([x[0] for x in vals], "{:.1f}")
        lines.append(f"{label} & " + " & ".join(f"{m} ({x[1]:.0f})" for m, x in zip(meds, vals)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/fewshot.tex").write_text("\n".join(lines))


def write_calibration_run():
    """Tables on the choice of the calibration run and on a run at another GPU count, from eval_calibration_run.py.
    The roofline TPOT's cells are recomputed from each batch's saved predictions."""
    a = pd.read_csv(RES / "calibration_run/each_setting.csv")
    b = pd.read_csv(RES / "calibration_run/other_gpu_count.csv")
    settings = [("1k1k", 1), ("1k1k", 8), ("1k1k", 64), ("8k1k", 2), ("8k1k", 16), ("8k1k", 64), ("1k8k", 8)]
    batches = {"2": "second_test", "3": "batch3", "4": "batch4", "5": "batch5"}
    cells, agree = {}, []
    for batch, folder in batches.items():
        d = pd.read_csv(RES / folder / "calibration.csv")
        d = d[d.kind == "main"]
        d = d[d.source == "batch5"] if folder == "batch5" else d.assign(engine="vllm")
        for shape, conc in settings:
            errs = []
            for _, g in d.groupby(["gpu", "tp", "model", "engine"]):
                run = g[(g["shape"] == shape) & (g.conc == conc)]
                if len(run) == 1:
                    rest = g.drop(index=run.index)
                    errs += list(100 * (rest.limit * run.measured.iloc[0] / run.limit.iloc[0] / rest.measured - 1).abs())
            cells[batch, shape, conc] = (float(np.median(errs)), float(np.percentile(errs, 90)))
            saved = a[(a.batch.astype(str) == batch) & (a.method == "limit") & (a.calibration_run == f"{shape}_{conc}")].iloc[0]
            agree.append(abs(saved["median"] - cells[batch, shape, conc][0]) < 1e-9 and saved.scored == len(errs))
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Choice of the calibration run.} Median TPOT error in percent (90th percentile) of the roofline TPOT "
             r"rescaled by one measured run, with each measured setting used in turn as that run, on the other main runs of the same GPU, "
             r"GPU count, model and engine. The blind tests use 1k/1k at concurrency 8, fixed during batch 2; this comparison was computed after the tests, from their saved "
             r"predictions. The scored runs include the second calibration run of the two-run setting, so cells differ slightly from the blind-test tables. Bold marks the lowest median in each column.}\label{tab:calrun}",
             r"\begin{center}", r"\small", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Lengths & Concurrency & Batch 2 & Batch 3 & Batch 4 & Batch 5 \\", r"\midrule"]
    cols = {batch: bold_best([cells[batch, sh, c][0] for sh, c in settings], "{:.1f}") for batch in batches}
    for k, (shape, conc) in enumerate(settings):
        row = [f"{cols[batch][k]} ({cells[batch, shape, conc][1]:.0f})" for batch in batches]
        lines.append(f"{shape[:2]}/{shape[2:]} & {conc} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/calrun.tex").write_text("\n".join(lines))
    names = {"limit": "Roofline TPOT", "hybrid": "Correction hybrid, IX", "re_hybrid": "Correction hybrid, IX+B"}
    count = {m: {c: err_stats(g[c], g.measured) for c in ("none", "own_count", "one_gpu")} for m, g in b.groupby("method")}
    runs = int((b.method == "limit").sum())
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{A calibration run at another GPU count.} Median TPOT error in percent (90th percentile) on the "
             rf"{runs} check runs of batch 4 on two and four H100 SXM, with no run, with the 1k/1k run at concurrency 8 at the same GPU "
             r"count, and with that setting measured on one H100 SXM. IX and IX+B as in Table~\ref{tab:main}.}\label{tab:calcount}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
             r"Method & No run & Run at the same GPU count & Run on one GPU \\", r"\midrule"]
    for m, name in names.items():
        lines.append(f"{name} & " + " & ".join(f"{count[m][c][0]:.1f} ({count[m][c][1]:.0f})" for c in ("none", "own_count", "one_gpu")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/calcount.tex").write_text("\n".join(lines))
    med = lambda batch, shape, conc: cells[batch, shape, conc][0]
    c = {"calibration run: the roofline TPOT's cells re-derived from the saved predictions": all(agree)}
    gap = {batch: med(batch, "1k1k", 8) - min(med(batch, sh, k) for sh, k in settings) for batch in batches}
    c["calibration run: 1k/1k at concurrency 8 within 1.5 points of the best setting on batches 2 to 4, 2.5 on batch 5"] = (
        all(gap[b] < 1.5 for b in ("2", "3", "4")) and round(gap["5"], 1) == 2.5)
    c["calibration run: at concurrency 64 the error is higher than at 1k/1k and concurrency 8 on batches 2 to 4"] = all(
        med(batch, sh, 64) > med(batch, "1k1k", 8) for batch in ("2", "3", "4") for sh in ("1k1k", "8k1k"))
    c["calibration run: at another GPU count, a run on one GPU leaves every method less accurate than a run at the same count"] = (
        runs == 20 and all(count[m]["one_gpu"][0] > count[m]["own_count"][0] for m in names))
    return c, count


def write_decisions():
    """Table of how often each frozen method names the faster deployment on our runs, from scripts/decision_pairs.py."""
    p = pd.read_csv(RES / "decision_pairs/pairs.csv")
    report = (RES / "decision_pairs/decision_pairs.txt").read_text()
    cols = ("hybrid", "roofline", "limit", "rule")
    names = ("Correction hybrid", "Calibrated roofline", "Roofline TPOT", "Spec-sheet rule")
    sets = [("Same GPU count", True, 0.05, 0.20, "5% to 20% apart"), ("Same GPU count", True, 0.20, 99, "more than 20% apart"),
            ("Different GPU count", False, 0.05, 0.20, "5% to 20% apart"), ("Different GPU count", False, 0.20, 99, "more than 20% apart")]
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Choosing a deployment on our runs.} Fraction of pairs in which each method names the faster "
             r"deployment, for measured main runs of batches 1 to 3 that share model, lengths and concurrency but differ in GPU type "
             r"or GPU count. Pairs within 5\% are dropped as ties, since a setting's repeats differ from its main run by up to 4.4\%. The spec-sheet "
             r"rule picks the deployment with the higher memory bandwidth times GPU count, and breaks ties by peak speed times GPU count. For gaps of 5 to 20\%, the 95\% "
             r"intervals, resampling groups of model, lengths and concurrency, overlap for every method. With different GPU counts and "
             r"gaps above 20\%, the calibrated roofline's interval lies above those of the other three.}\label{tab:decisions}",
             r"\begin{center}", r"\small", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"GPU count & Measured gap & Pairs & Correction hybrid & Calibrated roofline & Roofline TPOT & Spec-sheet rule \\", r"\midrule"]
    # Largest spread between a setting's repeats and its main run, over batches 1 to 3, given in the caption.
    spread = []
    for line in (ROOT / "data/results/bench/repeat_noise.txt").read_text().splitlines():
        m = re.search(r"repeats\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) ms .* batch\s+([\d.]+) ms", line)
        if m:
            v = [float(x) for x in m.groups()]
            spread.append(max(v) / min(v) - 1)
    for name in ("second_test", "batch3"):
        sc = pd.read_csv(RES / f"{name}/scores.csv")
        for _, g in sc.groupby(["model", "gpu", "tp", "shape", "conc"]):
            if (g.kind == "repeat").any():
                spread.append(g.measured.max() / g.measured.min() - 1)
    shares, ok = {}, round(100 * max(spread), 1) == 4.4 and len(spread) >= 20
    for label, same, lo, hi, band in sets:
        f = p[(p.same_count == same) & (p.gap > lo) & (p.gap <= hi)]
        shares[label, band] = [100 * f[c].mean() for c in cols]
        block = report.split(f"{label}, {band}: ")[1].split("\n\n")[0].splitlines()
        ok &= block[0].startswith(f"{len(f)} pairs")
        bounds = []
        for name, c, row in zip(names, cols, block[1:]):
            m = re.match(rf"\s+{name}\s+(\d+)%\s+\((\d+)% to (\d+)%\)", row)
            ok &= bool(m) and int(m[1]) == round(100 * f[c].mean())
            bounds.append((int(m[2]), int(m[3])))
        if lo == 0.05:
            ok &= max(b[0] for b in bounds) <= min(b[1] for b in bounds)
        elif not same:
            ok &= bounds[1][0] > max(b[1] for k, b in enumerate(bounds) if k != 1)
        lines.append(f"{label.split()[0] if lo == 0.05 else ''} & {'5 to 20' if lo == 0.05 else 'Above 20'}\\% & {len(f)} & "
                     + " & ".join(f"{v:.0f}\\%" for v in shares[label, band]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/decisions.tex").write_text("\n".join(lines))
    return shares, ok


def write_bias(predictions):
    """Baselines, signed bias and the roofline's difference from the correction hybrid, by level."""
    intervals = saved_intervals()
    lines = [r"\begin{table}[!t]",
             r"\caption{\textbf{Other baselines and direction of error.} By level. Roofline TPOT and Median efficiency, which scales "
             r"it by a per-engine factor, are given as median error. Bias is the median ratio of predicted to measured TPOT, minus one, so a positive value "
             r"means an overestimate. Calibrated minus hybrid is the calibrated roofline's median error minus the correction "
             r"hybrid's, in points, with a 95\% interval resampling whole concurrency curves, so a positive value favours the hybrid.}\label{tab:bias}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Level & Hybrid bias & Calibrated bias & Calibrated minus hybrid & Roofline TPOT & Median efficiency \\", r"\midrule"]
    for level, label in zip(LEVELS, LABELS):
        g = predictions[predictions.level == level]
        signed = lambda m: 100 * ((g[m] / g.measured).median() - 1)  # noqa: E731
        d, low, high = intervals[level]
        lines.append(f"{label} & {signed('correction hybrid'):+.1f} & {signed('roofline'):+.1f} & {d:+.1f} ({low:+.1f} to {high:+.1f}) & "
                     f"{errors(g, 'uncalibrated').median():.1f} & {errors(g, 'median efficiency').median():.1f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/bias.tex").write_text("\n".join(lines))


def wattcounts_rows():
    text = (ROOT / "data/results/wattcounts/wattcounts.txt").read_text()
    out = {}
    for name in ("all", "GPU seen in training", "GPU new"):
        line = re.search(rf"^{name}\s.*$", text, re.M).group(0)
        n = int(re.search(r"n=\s*(\d+)", line).group(1))
        vals = dict(re.findall(r"(limit|roofline|correction)\s+([\d.]+)%", line))
        out[name] = (n, float(vals["limit"]), float(vals["roofline"]), float(vals["correction"]))
    return out


def wattcounts_bias():
    """Signed error per row group, computed after the test from the same frozen predictions (wattcounts_test.py bias)."""
    text = (ROOT / "data/results/wattcounts/wattcounts_bias.txt").read_text()
    out = {}
    for name in ("all", "GPU seen in training", "GPU new"):
        line = re.search(rf"^{name}\s.*$", text, re.M).group(0)
        share = float(re.search(r"share ([\d.]+)", line)[1])
        b = {k: (float(v), float(t)) for k, v, t in re.findall(r"(limit|roofline|correction) bias ([+-][\d.]+)% too slow (\d+)%", line)}
        out[name] = (share, b)
    return out


def write_wattcounts(rows):
    labels = {"all": "All", "GPU seen in training": "GPU in training", "GPU new": "GPU absent from training"}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{External test.} The Watt Counts subset, one request at a time on one GPU, for dense models. Median error against "
             r"the measured latency, in percent, with the bias in parentheses. Bias is the median ratio of predicted to measured latency, minus one, so a positive value means an overestimate; "
             r"it was computed after the test from the same predictions. The GPU in training is the H200. Bold marks the lowest median in each row.}\label{tab:wattcounts}",
             r"\begin{center}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Rows & Count & Correction hybrid & Calibrated roofline & Roofline TPOT \\", r"\midrule"]
    bias = wattcounts_bias()
    for name, (n, limit, roof, hybrid) in rows.items():
        b = bias[name][1]
        meds = bold_best([hybrid, roof, limit], "{:.1f}")
        cells = [f"{m} ({b[k][0]:+.0f})" for m, k in zip(meds, ("correction", "roofline", "limit"))]
        lines.append(f"{labels[name]} & {n} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/wattcounts.tex").write_text("\n".join(lines))


GPU_NAMES = {"h100": "H100", "h200": "H200", "b200": "B200", "b300": "B300", "mi300x": "MI300X", "mi325x": "MI325X",
             "mi355x": "MI355X"}
MODEL_NAMES = {"llama70b": "Llama 3.3 70B", "minimaxm3": "MiniMax-M3", "minimaxm2.5": "MiniMax-M2.5",
               "gptoss120b": "gpt-oss-120b", "qwen3.5": "Qwen3.5-397B", "dsv4": "DeepSeek-V4-Pro", "dsr1": "DeepSeek-R1",
               "kimik2.5": "Kimi-K2.5", "glm5": "GLM-5", "glm5.1": "GLM-5.1"}
ENGINE_NAMES = {"trt": "TensorRT-LLM", "vllm": "vLLM", "sglang": "SGLang", "atom": "ATOM"}


def near_gpu_groups(predictions):
    """Correction hybrid error with only the GPU held out, by model, GPU and engine."""
    raw = {}
    for path in (ROOT / "data/raw/2026-10-28").glob("benchmarks_*.json"):
        raw.update({str(r["id"]): r for r in json.loads(path.read_bytes())})
    near = predictions[predictions.level == "near GPU"].copy()
    near["id"] = near["id"].astype(str)
    near["error"] = errors(near, "correction hybrid")
    out = []
    for field, label, names in (("model", "Model", MODEL_NAMES), ("hardware", "GPU", GPU_NAMES), ("framework", "Engine", ENGINE_NAMES)):
        values = [raw[i][field] for i in near["id"]]
        for key, g in near.groupby(values):
            out.append(dict(group=label, key=key, name=names[key], median=g.error.median(), p90=g.error.quantile(.9), runs=len(g)))
    return pd.DataFrame(out)


def write_groups(groups):
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Error by model, GPU and engine.} Median TPOT error of the correction hybrid with only the GPU held out, as percentages, by model, GPU and engine. Groups "
             r"overlap.}\label{tab:groups}",
             r"\begin{center}", r"\small", r"\begin{tabular}{llrrr}", r"\toprule",
             r"Group & Member & Median & 90th percentile & Runs \\", r"\midrule"]
    for label in ("Model", "GPU", "Engine"):
        for row in groups[groups.group == label].sort_values("median").itertuples():
            lines.append(f"{label} & {row.name} & {row.median:.1f} & {row.p90:.0f} & {row.runs:,} " + r"\\")
        if label != "Engine":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/groups.tex").write_text("\n".join(lines))


def test_summary(name="scores"):
    df = pd.read_csv(ROOT / f"data/results/bench/{name}.csv")
    out = {}
    for name, g in df.groupby("model"):
        err = {m: 100 * (g[m] - g.measured).abs() / g.measured for m in ("hybrid", "roofline", "limit")}
        out[name] = dict(runs=len(g), med=err["hybrid"].median(), p90=err["hybrid"].quantile(.9), p99=err["hybrid"].quantile(.99),
                         roof=err["roofline"].median(), rp90=err["roofline"].quantile(.9), rp99=err["roofline"].quantile(.99),
                         limit=err["limit"].median(), over=100 * (g.hybrid > g.measured).mean(),
                         bias=100 * ((g.hybrid / g.measured).median() - 1), share=(g["limit"] / g.measured).median())
    return out, df


def write_test(summary, pro, watt):
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Blind test on batch 1.} Error of the methods trained on InferenceX on our measurements, on GPUs absent from "
             r"training. WattGPU, as its paper describes it, is trained on the same 3,286 InferenceX runs as our methods. Median TPOT error, with 90th and 99th percentiles, in percent, with the lowest median of the three methods in bold. Bias is the correction "
             r"hybrid's median ratio of predicted to measured TPOT, minus one, and Overestimated is the fraction of its predictions above the measured "
             r"value.}\label{tab:independent}",
             r"\begin{center}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcrrrrrrr}", r"\toprule",
             r"& & & & \multicolumn{3}{c}{Median TPOT error (90th, 99th percentile)} & & & \\", r"\cmidrule(lr){5-7}",
             r"GPU & Model & In training & Runs & Correction hybrid & Calibrated roofline & WattGPU & Roofline TPOT & Bias & Overestimated \\", r"\midrule"]
    for gpu, table in (("A100, RTX A6000", summary), ("RTX PRO 6000", pro)):
        for name in ("Llama 3.3 70B", "Gemma 4 26B", "Qwen3.5-9B"):
            v = table[name]
            seen = "Yes" if name.startswith("Llama") else "No"
            w = watt[table is pro, name]
            b = bold_best([v["med"], v["roof"], w[0]], "{:.1f}")
            first = name.startswith("Llama")
            cell = rf"\multirow{{3}}{{*}}{{{gpu}}}" if first else ""
            lines.append(f"{cell} & {name} & {seen} & {v['runs']} & {b[0]} ({v['p90']:.0f}, {v['p99']:.0f}) & {b[1]} "
                         f"({v['rp90']:.0f}, {v['rp99']:.0f}) & {b[2]} ({w[1]:.0f}, {w[2]:.0f}) & {v['limit']:.1f} & {v['bias']:+.1f} "
                         f"& {v['over']:.0f} " + r"\\")
        if table is summary:
            lines.append(r"\midrule")
    # All runs pooled, the row a summary figure of the blind tests reads.
    d = pd.concat([pd.read_csv(ROOT / f"data/results/bench/{f}") for f in ("scores.csv", "scores_rtx6000pro.csv")])
    w = pd.read_csv(WATT / "bench_as_released.csv")
    assert len(d) == len(w) == 224
    e = {m: err_stats(d[m], d.measured) for m in ("hybrid", "roofline", "limit")}
    we = 100 * (w.predicted / w.measured - 1).abs()
    b = bold_best([e["hybrid"][0], e["roofline"][0], we.median()], "{:.1f}")
    lines += [r"\midrule",
              f"All & & & {len(d)} & {b[0]} ({e['hybrid'][1]:.0f}, {e['hybrid'][2]:.0f}) & {b[1]} ({e['roofline'][1]:.0f}, {e['roofline'][2]:.0f}) & "
              f"{b[2]} ({we.quantile(0.9):.0f}, {we.quantile(0.99):.0f}) & {e['limit'][0]:.1f} & {100 * ((d.hybrid / d.measured).median() - 1):+.1f} & "
              f"{e['hybrid'][3]:.0f} " + r"\\"]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/independent.tex").write_text("\n".join(lines))


def write_rows():
    """Row accounting from the saved audit, which must sum to the snapshot."""
    text = (ROOT / "data/audit/evaluation_exclusions.txt").read_text().split("\n\n")[0].splitlines()
    total = int(text[0].split()[0])
    rows = [(int(n), label.strip()) for n, label in (line.strip().split(" ", 1) for line in text[1:])]
    names = {"USED": "Used", "speculative decoding": "Speculative decoding", "disaggregated": "Disaggregated prefill and decode",
             "agentic traces": "Agentic traces", "GPU not in hardware table": "GPU without specifications",
             "eager mode or no CUDA graphs": "Eager mode or no CUDA graphs", "model has no estimator": "Model without a roofline model"}
    lines = [r"\begin{table}[!htbp]", r"\caption{\textbf{Snapshot rows.} Every row of the snapshot, by use or first reason for exclusion.}\label{tab:rows}",
             r"\begin{center}", r"\begin{tabular}{lr}", r"\toprule", r"Rows & Count \\", r"\midrule"]
    lines += [f"{names[label]} & {n:,} " + r"\\" for n, label in rows]
    lines += [r"\midrule", f"Snapshot total & {total:,} " + r"\\", r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/rows.tex").write_text("\n".join(lines))


def per_model_means(predictions):
    """Mean over models of the correction hybrid's median error, so each model counts once."""
    raw = {}
    for path in (ROOT / "data/raw/2026-10-28").glob("benchmarks_*.json"):
        raw.update({str(r["id"]): r["model"] for r in json.loads(path.read_bytes())})
    out = {}
    for level in LEVELS:
        g = predictions[predictions.level == level]
        models = [raw[str(i)] for i in g["id"]]
        out[level] = errors(g, "correction hybrid").groupby(models).median().mean()
    return out


TABLE_ORDER = ["correction hybrid", "roofline", "direct hybrid", "boosting"]


def write_table(computed, means, watt):
    nb = pd.read_csv(RES / "wattgpu_notebook/cv_notebook.csv")
    lines = [
        r"\begin{table}[!t]",
        r"\caption{\textbf{Error by hold-out level.} Median TPOT error, with 90th and 99th percentiles in parentheses, by hold-out level. "
        r"WattGPU is the published baseline, as its paper describes it and as its released code runs it. "
        r"The Per model column averages the correction hybrid's median error on each model, so each model counts once. "
        r"Bold marks the lowest median at each level. All values are percentages.}\label{tab:results}",
        r"\begin{center}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& & \multicolumn{7}{c}{Median TPOT error (90th, 99th percentile)} \\", r"\cmidrule(lr){3-9}",
        "Level & Runs & " + " & ".join(STYLE[m][2] + (" & Per model" if m == "correction hybrid" else "") for m in TABLE_ORDER)
        + r" & WattGPU, as described & WattGPU, released \\",
        r"\midrule",
    ]
    for level, label in zip(LEVELS, LABELS):
        w = watt[level]
        g = nb[nb.level == level]
        e = 100 * (g.predicted / g.measured - 1).abs()
        r = (e.median(), e.quantile(0.9), e.quantile(0.99))
        # Bold the lowest median at each level, compared as printed, so ties are bolded together.
        medians = [round(computed[level, m][0], 1) for m in TABLE_ORDER] + [round(w[0], 1), round(r[0], 1)]
        best = min(medians)
        fmt = [rf"\textbf{{{v:.1f}}}" if v == best else f"{v:.1f}" for v in medians]
        cells = [f"{fmt[i]} ({computed[level, m][1]:.0f}, {computed[level, m][4]:.0f})"
                 + (f" & {means[level]:.1f}" if m == "correction hybrid" else "") for i, m in enumerate(TABLE_ORDER)]
        lines.append(f"{label} & {computed[level, TABLE_ORDER[0]][3]:,} & " + " & ".join(cells)
                     + f" & {fmt[-2]} ({w[1]:.0f}, {w[2]:.0f}) & {fmt[-1]} ({r[1]:.0f}, {r[2]:.0f}) " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/results.tex").write_text("\n".join(lines))


def write_mean(predictions):
    """Mean absolute percentage error by hold-out level, beside the median; returns the means by level and method."""
    methods = TABLE_ORDER + ["uncalibrated"]
    names = [STYLE[m][2] for m in TABLE_ORDER] + ["Roofline TPOT"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\caption{\textbf{Mean error by hold-out level.} Mean absolute percentage error of TPOT in cross-validation, with "
        r"the median of Table~\ref{tab:results} in parentheses. Bold marks the lowest mean at each level. All values are "
        r"percentages.}\label{tab:mean}",
        r"\begin{center}",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        "Level & " + " & ".join(names) + r" \\",
        r"\midrule",
    ]
    means = {}
    for level, label in zip(LEVELS, LABELS):
        frame = predictions[predictions.level == level]
        err = {m: errors(frame, m) for m in methods}
        means[level] = {m: err[m].mean() for m in methods}
        best = min(round(means[level][m], 1) for m in TABLE_ORDER)
        cells = [(rf"\textbf{{{means[level][m]:.1f}}}" if m in TABLE_ORDER and round(means[level][m], 1) == best
                  else f"{means[level][m]:.1f}") + f" ({err[m].median():.1f})" for m in methods]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/mean.tex").write_text("\n".join(lines))
    return means


def plot_levels(computed, predictions):
    """Median error at each hold-out level for the five methods scored in cross-validation, on a log scale so the
    unfitted roofline TPOT fits beside the others and equal ratios look equal. Okabe-Ito colours, distinct markers."""
    from matplotlib.ticker import FixedLocator, NullLocator
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(LEVELS))
    bound = [errors(predictions[predictions.level == level], "uncalibrated").median() for level in LEVELS]
    series = [("boosting", "Gradient boosting", "#E69F00", "^"), ("direct hybrid", "Direct hybrid", "#009E73", "s"),
              ("correction hybrid", "Correction hybrid", "#0072B2", "D"), ("roofline", "Calibrated roofline", "#D55E00", "o")]
    for method, label, colour, marker in series:
        ax.plot(x, [computed[level, method][0] for level in LEVELS], color=colour, marker=marker, ms=5, lw=1.6, label=label, zorder=3)
    ax.plot(x, bound, color="#555555", marker="x", ms=5, lw=1.4, ls="--", label="Roofline TPOT, no fitting", zorder=3)
    ax.set_yscale("log")
    ticks = [10, 15, 20, 30, 40, 60, 80]
    ax.set_ylim(9, 85)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([str(t) for t in ticks])
    ax.set_xticks(x, LABELS, fontsize=8, color=INK)
    ax.set_ylabel("Median TPOT error (%), log scale", color=MUTED, fontsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="x", colors=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "figures/levels.pdf")
    plt.close(fig)


def plot_main(predictions):
    """Figure 1: how close InferenceX runs and ours come to the roofline TPOT, and what that does on batch 3."""
    ix = predictions[predictions.level == "near GPU"]
    ix_share = 100 * ix.uncalibrated / ix.measured
    b1 = pd.concat([pd.read_csv(ROOT / f"data/results/bench/{f}") for f in ("scores.csv", "scores_rtx6000pro.csv")])
    b2 = pd.read_csv(RES / "second_test/scores.csv").query("kind == 'main'")
    b3 = pd.read_csv(RES / "batch3/scores.csv").query("kind == 'main'")
    ours = pd.concat([b1, b2, b3])
    ours_share = 100 * ours.limit / ours.measured
    c = pd.read_csv(RES / "batch3/calibration.csv")
    c = c[c.calibration_run.isna() | (c.calibration_run == "")]
    err = lambda col: float(np.median(np.abs(c[col] / c.measured - 1)) * 100)
    bars = [("Correction hybrid,\ntrained on InferenceX", err("hybrid"), "#D55E00"),
            ("Roofline TPOT alone,\nno fitting", err("limit"), "#555555"),
            ("Correction hybrid,\ntrained with our runs", err("re_hybrid"), "#0072B2"),
            ("Roofline TPOT,\nrescaled by one run", err("limit_one"), "#009E73")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.15, 1]})
    bins = np.arange(0, 140, 4)
    for share, colour, label in ((ix_share, "#D55E00", f"InferenceX runs ({len(ix):,})"), (ours_share, "#0072B2", f"Our runs ({len(ours)})")):
        a.hist(share, bins=bins, density=True, color=colour, alpha=0.22, zorder=2)
        a.hist(share, bins=bins, density=True, histtype="step", color=colour, lw=1.6, label=label, zorder=3)
    a.axvline(70, color="#333333", lw=0.9, ls=":", zorder=4)
    a.text(90, a.get_ylim()[1] * 0.62, f"above 70%:\nInferenceX {100 * (ix_share > 70).mean():.0f}%\nours {100 * (ours_share > 70).mean():.0f}%",
           fontsize=7.5, va="top", color="#333333")
    a.set_xlabel("Share of the roofline TPOT's speed a run reaches (%)", fontsize=8.5)
    a.set_ylabel("Share of runs (density)", fontsize=8.5)
    a.set_yticks([])
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title("Where runs sit against the bound", fontsize=9.5, loc="left")
    y = np.arange(len(bars))[::-1]
    b.barh(y, [v for _, v, _ in bars], color=[col for *_, col in bars], height=0.62, zorder=3)
    for yi, (_, v, _) in zip(y, bars):
        b.text(v + 1.5, yi, f"{v:.1f}%", va="center", fontsize=8.5)
    b.set_yticks(y, [l for l, *_ in bars], fontsize=8)
    b.set_xlim(0, 105)
    b.set_xlabel("Median TPOT error on batch 3 (%)", fontsize=8.5)
    b.set_title("Blind test on GPUs no training data contains", fontsize=9.5, loc="left")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    b.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "figures/main.pdf")
    plt.close(fig)
    return dict(ix_runs=len(ix), ours_runs=len(ours), ix_med=ix_share.median(), ours_med=ours_share.median(),
                ix_above=(ix_share > 70).mean(), ours_above=(ours_share > 70).mean(), bars=[v for _, v, _ in bars],
                scored=len(c), hybrid_slow=float((c.hybrid > c.measured).mean()),
                within=bool(ours_share.max() < bins[-1] and ix_share.max() < bins[-1]))


def cell_medians(predictions):
    both = predictions[predictions.level == "both"].copy()
    parts = both.fold.str.extract(r"\('(.+)', '(.+)'\)")
    both["family"], both["design"] = parts[0], parts[1]
    tables = {}
    for method in ("roofline", "correction hybrid"):
        both["error"] = errors(both, method)
        tables[method] = both.groupby(["family", "design"]).error.median().unstack()
    return tables


def plot_both(tables):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "cyan", ["#f3fafc", "#cdeef6", "#93d5e8", "#4fb6d3", "#2589a8", "#16596f"])
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.1), sharex=True)
    for ax, method in zip(axes, tables):
        values = tables[method].loc[list(FAMILIES), list(DESIGNS)].to_numpy()
        ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 60 else INK)
        ax.set_yticks(range(len(FAMILIES)), FAMILIES.values(), fontsize=8)
        ax.set_xticks(range(len(DESIGNS)), DESIGNS.values(), fontsize=8)
        ax.set_title(STYLE[method][2], loc="left", fontsize=9, color=INK)
        ax.tick_params(length=0, colors=INK)
        ax.set_xticks(np.arange(-0.5, len(DESIGNS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(FAMILIES)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("Attention design held out", fontsize=8, color=INK)
    fig.supylabel("GPU family held out", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "figures/both.pdf")
    plt.close(fig)


SECOND = ["hybrid", "roofline", "limit", "wattgpu", "wattgpu_notebook"]
SECOND_NAMES = {"hybrid": "Correction hybrid", "roofline": "Calibrated roofline", "limit": "Roofline TPOT",
                "wattgpu": "WattGPU, as described", "wattgpu_notebook": "WattGPU, released", "genz": "GenZ",
                "genz_calibrated": "GenZ, scaled", "bandwidth": "Bandwidth scaling"}


def second_test():
    """Scores of the second independent test (score_second_test.py): main runs, and the calibration table."""
    d = pd.read_csv(RES / "second_test/scores.csv")
    return d[d.kind == "main"].reset_index(drop=True), pd.read_csv(RES / "second_test/calibration.csv")


def err_stats(pred, measured):
    ok = np.isfinite(pred)
    e = 100 * (pred[ok] / measured[ok] - 1).abs()
    return e.median(), e.quantile(0.9), e.quantile(0.99), 100 * (pred[ok] > measured[ok]).mean(), int(ok.sum())


def write_second(main, cal):
    scored = cal[cal.calibration_run.isna() | (cal.calibration_run == "")]
    late, late_cal = main[~main.seen_interim.astype(bool)], scored[~scored.seen_interim.astype(bool)]
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Blind test on batch 2.} Median TPOT error in percent (90th percentile) on H100 SXM and L40S "
             rf"GPUs rented from a cloud provider, in {main.run.nunique()} setups of eight models. Zero-shot columns score all {len(main)} runs; "
             r"Overestimated is the fraction of those runs predicted above the measured value. The calibration columns rescale each "
             r"method by its error on one or two runs per GPU, GPU count and model, and score the "
             rf"{len(scored)} runs that are not calibration runs. The last two columns score the {late.run.nunique()} setups left out of the "
             rf"preliminary scoring that preceded the baselines and the one-run calibration ({len(late)} runs, and {len(late_cal)} with one run). "
             r"Bold marks the lowest median in each column.}\label{tab:second}",
             r"\begin{center}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"& \multicolumn{4}{c}{Zero-shot} & \multicolumn{2}{c}{Calibrated} & \multicolumn{2}{c}{Last 7 setups} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             rf"Method & H100 SXM ({(main.gpu == 'h100').sum()}) & L40S ({(main.gpu == 'l40s').sum()}) & Both & Overestimated & One run & Two runs "
             r"& Zero-shot & One run \\",
             r"\midrule"]
    cols = []
    for gpu in ("h100", "l40s", None):
        g = main if gpu is None else main[main.gpu == gpu]
        cols.append([err_stats(g[m], g.measured) for m in SECOND])
    for v in ("one", "two"):
        cols.append([err_stats(scored[f"{m}_{v}"], scored.measured) if m in ("hybrid", "roofline", "limit") else None for m in SECOND])
    cols.append([err_stats(late[m], late.measured) for m in SECOND])
    cols.append([err_stats(late_cal[f"{m}_one"], late_cal.measured) if m in ("hybrid", "roofline", "limit") else None for m in SECOND])
    bold = [bold_best([x[0] for x in c if x], "{:.1f}") for c in cols]
    for i, m in enumerate(SECOND):
        cells = []
        for c, b in zip(cols, bold):
            if c[i] is None:
                cells.append("--")
            else:
                k = [j for j in range(len(SECOND)) if c[j]].index(i)
                cells.append(f"{b[k]} ({c[i][1]:.0f})")
        cells.insert(3, f"{cols[2][i][3]:.0f}\\%")
        lines.append(f"{SECOND_NAMES[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/second.tex").write_text("\n".join(lines))
    base = []
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Baselines on batch 2.} Each baseline is compared with our methods on exactly the runs it covers. "
             r"GenZ covers the two Llama models, and bandwidth scaling the settings measured on A100 in batch 1. "
             r"Median TPOT error in percent, with 90th and 99th percentiles, and the fraction of runs overestimated. Bold marks the lowest median in each group.}\label{tab:secondbase}",
             r"\begin{center}", r"\small", r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Runs & Method & Median & 90th & 99th & Overestimated \\", r"\midrule"]
    for key, extra_rows in (("genz", ["genz", "genz_calibrated"]), ("bandwidth", ["bandwidth"])):
        g = main[main[key].notna()]
        rows = extra_rows + ["hybrid", "roofline", "limit"]
        stats = [err_stats(g[m], g.measured) for m in rows]
        b = bold_best([x[0] for x in stats], "{:.1f}")
        for j, (m, x) in enumerate(zip(rows, stats)):
            first = rf"\multirow{{{len(rows)}}}{{*}}{{{len(g)}}}" if j == 0 else ""
            lines.append(f"{first} & {SECOND_NAMES[m]} & {b[j]} & {x[1]:.0f} & {x[2]:.0f} & {x[3]:.0f}\\% " + r"\\")
            base.append((key, m, x))
        if key == "genz":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/secondbase.tex").write_text("\n".join(lines))
    return cols, scored, {(k, m): x for k, m, x in base}


THIRD = [("hybrid", "re_hybrid"), ("roofline", "re_roofline"), ("limit", None), ("wattgpu", "re_wattgpu"),
         ("wattgpu_notebook", "re_wattgpu_notebook"), ("bandwidth", None), ("genz", None)]


def third_test():
    """Batch 3 (score_confirmatory.py, scored once): the check runs, which exclude both calibration runs, and the
    scoring output with its hypothesis intervals."""
    cal = pd.read_csv(RES / "batch3/calibration.csv")
    check = cal[cal.calibration_run.isna() | (cal.calibration_run == "")].reset_index(drop=True)
    return check, (RES / "batch3/confirmatory.txt").read_text()


def write_third(check, report):
    """Table of every method on batch 3's check runs, and table of the five hypotheses."""
    st = {m: err_stats(check[m], check.measured) for m in check.columns if m in
          {c for pair in THIRD for c in pair if c} | {"constant"} | {f"{m}_one" for m in ("hybrid", "roofline", "limit", "re_hybrid", "re_roofline")}}
    # Every median must match the scoring output, which printed them when batch 3 was scored.
    pooled = report.split("\nl4 (n=")[0]
    for m, kind, v in re.findall(r"^  (\S+), (zero-shot|one run)\s+([\d.]+)%", pooled, re.M):
        key = m if kind == "zero-shot" else f"{m}_one"
        if key in st:
            assert abs(st[key][0] - float(v)) < 0.06, (key, st[key][0], v)
    assert abs(st["constant"][0] - float(re.search(r"constant baseline\s+([\d.]+)%", pooled)[1])) < 0.06
    names = dict(SECOND_NAMES)
    lines = [r"\begin{table}[!htbp]",
             rf"\caption{{\textbf{{Blind test on batch 3.}} Median TPOT error in percent (90th percentile) on the {len(check)} check runs of "
             r"RTX 4090, L4 and RTX 5090, which appear in no training data. Each method is trained on InferenceX alone (IX) or on "
             r"InferenceX with batches 1 and 2 (IX+B). Overestimated is the fraction of runs "
             r"predicted above the measured value. One run rescales each method by its error on the 1k/1k run at concurrency 8 "
             rf"for each GPU and model. GenZ covers {int(check.genz.notna().sum())} runs. Bold marks the lowest median in each column.}}\label{{tab:third}}",
             r"\begin{center}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{4}{c}{Zero-shot} & \multicolumn{2}{c}{One run} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
             r"Method & IX & Overestimated & IX+B & Overestimated & IX & IX+B \\", r"\midrule"]
    rows = []
    for a, b in THIRD:
        one_a = st.get(f"{a}_one")
        one_b = st.get(f"{b}_one") if b else None
        rows.append([st[a], st[b] if b else None, one_a, one_b])
    rows.append([None, None, st["constant"], None])
    keys = [a for a, _ in THIRD] + ["constant"]
    names["constant"] = "Constant baseline"
    cols = list(zip(*rows))
    bold = []
    for c in cols:
        vals = [x[0] for x in c if x is not None]
        bold.append(dict(zip([i for i, x in enumerate(c) if x is not None], bold_best(vals, "{:.1f}"))))
    for i, k in enumerate(keys):
        r = rows[i]
        cells = []
        for j, x in enumerate(r):
            cell = "--" if x is None else f"{bold[j][i]} ({x[1]:.0f})"
            cells.append(cell)
            if j in (0, 1):
                cells.append("--" if x is None else f"{x[3]:.0f}\\%")
        lines.append(f"{names[k]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/third.tex").write_text("\n".join(lines))

    hyp = report.split("Hypotheses")[1].split("Sensitivity")[0]
    h1 = float(re.search(r"1\. roofline TPOT with one run below 10%: ([\d.]+)%", hyp)[1])
    num = r"([+-][\d.]+) \(([+-][\d.]+), ([+-][\d.]+)\), n=(\d+)"
    h2 = re.search(r"2\. against the constant baseline: " + num, hyp).groups()
    h3 = {m: re.search(rf"3\. against {m} zero-shot: " + num, hyp).groups() for m in ("bandwidth", "limit", "re_hybrid")}
    h3_all = re.findall(r"3\. against (\S+) zero-shot: " + num, hyp)
    h4 = {m: re.search(rf"4\. {m} borrowed from similar gpu against zero-shot: " + num, hyp).groups() for m in ("hybrid", "roofline", "limit")}
    h5 = {m: re.search(rf"5\. {m} borrowed from similar model against zero-shot: " + num, hyp).groups() for m in ("hybrid", "roofline", "limit")}
    assert abs(h1 - st["limit_one"][0]) < 0.06
    sgn = lambda v: f"{v:+.1f}".replace("-", "$-$")
    fmt = lambda g: f"{sgn(float(g[0]))} ({sgn(float(g[1]))} to {sgn(float(g[2]))})"
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Hypotheses on batch 3.} Fixed before the first run. Each difference is in median TPOT error, in points, "
             r"with a 95\% interval resampling GPU and model groups; a negative value favours the first method. A hypothesis holds "
             r"when its median difference is below zero, as fixed in the scoring script. H3 lists the zero-shot methods "
             r"whose error is closest to that of the roofline TPOT with one run; every other difference and interval lies below zero. "
             rf"H5 is scored on the {int(h5['hybrid'][3])} runs whose model has a similar model measured on the same GPU.}}\label{{tab:hypotheses}}",
             r"\begin{center}", r"\small", r"\begin{tabular}{llr}", r"\toprule", r"Hypothesis & Comparison & Result \\", r"\midrule",
             rf"H1 & Roofline TPOT with one run, median error & {h1:.1f}\% \\",
             rf"H2 & Against the constant baseline & {fmt(h2)} \\",
             rf"H3 & Against bandwidth scaling & {fmt(h3['bandwidth'])} \\",
             rf" & Against the roofline TPOT, zero-shot & {fmt(h3['limit'])} \\",
             rf" & Against the correction hybrid trained with batches 1 and 2, zero-shot & {fmt(h3['re_hybrid'])} \\"]
    for label, d in (("H4", h4), ("H5", h5)):
        src = "GPU" if label == "H4" else "model"
        for j, m in enumerate(("hybrid", "roofline", "limit")):
            lines.append(rf"{label if j == 0 else ''} & {names[m]}, run borrowed from a similar {src}, against zero-shot & {fmt(d[m])} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/hypotheses.tex").write_text("\n".join(lines))
    return st, dict(h1=h1, h2=h2, h3=h3, h3_all=h3_all, h4=h4, h5=h5)


B4_NEW = {"granite42_8b", "olmo3_7b", "minicpm5_2b", "nemotron3_nano_4b"}
B4_NAMES = {"gemma4_26b": "Gemma 4 26B", "qwen3_32b": "Qwen3-32B"}


def fourth_test():
    """Batch 4 (score_batch4.py, scored once). Its one-GPU H100 runs of Qwen3-32B and Gemma 4 are batch 2's, scored again
    for H7 only; the table and check runs leave them out, since the methods trained with batches 1 and 2 saw them."""
    cal = pd.read_csv(RES / "batch4/calibration.csv")
    main = cal[cal.kind == "main"].reset_index(drop=True)
    batch2 = (main.tp == 1) & main.model.isin(list(B4_NAMES))
    check = main[~batch2 & (main.calibration_run.isna() | (main.calibration_run == ""))].reset_index(drop=True)
    return main, check, (RES / "batch4/batch4.txt").read_text()


def write_fourth(main, check, report):
    """Table of every method on batch 4's check runs, by group, and table of the share of the bound by GPU count."""
    groups = {"new": check[check.model.isin(B4_NEW)], "multi": check[check.tp > 1], "all": check}
    ms = ("hybrid", "re_hybrid", "roofline", "re_roofline", "limit", "wattgpu")
    st = {g: {m: err_stats(d[m], d.measured) for m in ms + tuple(f"{m}_one" for m in ms[:5])} for g, d in groups.items()}
    # Every pooled median must match the scoring output for the GPU it printed, when the group is one GPU.
    a40 = check[check.gpu == "a40"]
    block = report.split("a40 x1 (n=")[1].split("\n\n")[0]
    for m, kind, v in re.findall(r"^  (\S+), (zero-shot|one run)\s+([\d.]+)%", block, re.M):
        key = m if kind == "zero-shot" else f"{m}_one"
        assert abs(err_stats(a40[key], a40.measured)[0] - float(v)) < 0.06, (key, v)
    rows = [("hybrid", "re_hybrid"), ("roofline", "re_roofline"), ("limit", None), ("wattgpu", None)]
    names = {"hybrid": "Correction hybrid", "roofline": "Calibrated roofline", "limit": "Roofline TPOT", "wattgpu": "WattGPU, as described"}
    lines = [r"\begin{table}[!htbp]",
             rf"\caption{{\textbf{{Blind test on batch 4.}} Median TPOT error in percent on its check runs, {len(groups['new'])} of four "
             rf"model families absent from all training data and {len(groups['multi'])} of Qwen3-32B and Gemma 4 on two and four "
             r"H100 SXM GPUs. Each method is trained on InferenceX alone (IX) or with batches 1 and 2 (IX+B), as for batch 3. "
             r"One run rescales each method by its error on the 1k/1k run at concurrency 8 for each GPU, GPU count and model. Overestimated is the fraction "
             r"of new-family runs predicted above the measured value.}\label{tab:fourth}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"& \multicolumn{5}{c}{New model families} & \multicolumn{4}{c}{Two and four GPUs} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}",
             r"& \multicolumn{3}{c}{Zero-shot} & \multicolumn{2}{c}{One run} & \multicolumn{2}{c}{Zero-shot} & \multicolumn{2}{c}{One run} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r"Method & IX & Overestimated & IX+B & IX & IX+B & IX & IX+B & IX & IX+B \\", r"\midrule"]
    f = lambda x: "--" if x is None else f"{x[0]:.1f}"
    for a, b in rows:
        n, mu = st["new"], st["multi"]
        one = lambda g, k: g.get(f"{k}_one") if k and k != "wattgpu" else None
        cells = [f(n[a]), f"{n[a][3]:.0f}\\%", f(n[b]) if b else "--", f(one(n, a)), f(one(n, b)),
                 f(mu[a]), f(mu[b]) if b else "--", f(one(mu, a)), f(one(mu, b))]
        lines.append(f"{names[a]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/fourth.tex").write_text("\n".join(lines))

    # H7: share of the bound and the IX-trained hybrid's error over main runs, by GPU count, as the scoring output printed.
    share, herr = {}, {}
    for m in B4_NAMES:
        for tp in (1, 2, 4):
            d = main[(main.model == m) & (main.tp == tp)]
            assert len(d) == 7
            share[m, tp], herr[m, tp] = d.share.median(), err_stats(d.hybrid, d.measured)[0]
        line = re.search(rf"H7 {m}: median share by GPU count 1: ([\d.]+), 2: ([\d.]+), 4: ([\d.]+); hybrid median error "
                         rf"1: ([\d.]+)%, 2: ([\d.]+)%, 4: ([\d.]+)%", report).groups()
        assert [round(share[m, t], 2) for t in (1, 2, 4)] == [float(x) for x in line[:3]]
        assert [round(herr[m, t], 1) for t in (1, 2, 4)] == [float(x) for x in line[3:]]
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{More GPUs, further from the bound.} Median share of the bound and median TPOT error of the "
             r"correction hybrid trained on InferenceX, over the seven main runs of each model on H100 SXM. The one-GPU runs are "
             r"those of batch 2.}\label{tab:gpucount}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{3}{c}{Share of the bound} & \multicolumn{3}{c}{Correction hybrid error} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Model & 1 GPU & 2 GPUs & 4 GPUs & 1 GPU & 2 GPUs & 4 GPUs \\", r"\midrule"]
    for m, name in B4_NAMES.items():
        lines.append(f"{name} & " + " & ".join(f"{100 * share[m, t]:.0f}\\%" for t in (1, 2, 4)) + " & "
                     + " & ".join(f"{herr[m, t]:.1f}\\%" for t in (1, 2, 4)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/gpucount.tex").write_text("\n".join(lines))
    hyp = report.split("Hypotheses")[1]
    h8 = [float(x) for x in re.search(r"H8 .*?: ([+-][\d.]+) \(([+-][\d.]+), ([+-][\d.]+)\), n=(\d+) -> holds", hyp).groups()]
    h1 = float(re.search(r"H1 roofline TPOT with one run: ([\d.]+)% -> holds", hyp)[1])
    fp8 = {k: re.search(rf"  {k}: share ([\d.]+), hybrid ([\d.]+)%, n=7", hyp).groups() for k in ("qwen3_32b", "qwen3_32b_fp8")}
    return st, share, herr, dict(h8=h8, h1=h1, fp8=fp8, h7="H7 -> holds for every arm A model" in hyp)


MI350X_RUNS = {"default": "batch4_mi350x", "aiter": "batch4_mi350x_aiter"}
MI350X_NAMES = {"granite42_8b": "Granite 4.2 8B", "minicpm5_2b": "MiniCPM5 2B", "nemotron3_nano_4b": "Nemotron 3 Nano 4B",
                "olmo3_7b": "OLMo 3 7B"}


def mi350x_test():
    """Batch 4 on the MI350X (score_batch4.py, scored once per setting): main and check runs of vLLM's default setting and of
    the AITER setting, with each scoring output. The default scoring also rescored the NVIDIA runs of batch 4."""
    out = {}
    for key, folder in MI350X_RUNS.items():
        cal = pd.read_csv(RES / f"{folder}/calibration.csv")
        main = cal[(cal.kind == "main") & (cal.gpu == "mi350x")].reset_index(drop=True)
        check = main[main.calibration_run.isna() | (main.calibration_run == "")].reset_index(drop=True)
        out[key] = (cal, main, check, (RES / f"{folder}/batch4.txt").read_text())
    return out


def write_mi350x(runs):
    """Table of every method on the MI350X check runs in both settings, and table of the share of the bound and the AITER
    over default TPOT ratio by model. Returns the scores of each setting."""
    ms = ("hybrid", "re_hybrid", "roofline", "re_roofline", "limit", "wattgpu")
    st, h = {}, {}
    for key, (cal, main, check, report) in runs.items():
        assert len(main) == 28 and len(check) == 20 and set(main.model) == set(MI350X_NAMES) and (main.failed == 0).all()
        st[key] = {m: err_stats(check[m], check.measured) for m in ms + tuple(f"{m}_one" for m in ms[:5])}
        block = report.split("mi350x x1 (n=")[1].split("\n\n")[0]
        found = re.findall(r"^  (\S+), (zero-shot|one run)\s+([\d.]+)%\s+\(.*?\)\s+too slow\s+(\d+)%", block, re.M)
        assert len(found) == 11
        for m, kind, v, slow in found:
            k = m if kind == "zero-shot" else f"{m}_one"
            assert abs(st[key][k][0] - float(v)) < 0.06 and round(st[key][k][3]) == int(slow), (key, k, v)
        hyp = report.split("Hypotheses")[1]
        h8c = re.search(r"H8c \(MI350X\) .*?: ([+-][\d.]+) \(([+-][\d.]+), ([+-][\d.]+)\), n=(\d+) -> (holds|does not hold)", hyp).groups()
        h1c = re.search(r"H1c \(MI350X\) roofline TPOT with one run: ([\d.]+)% -> (holds|does not hold)", hyp).groups()
        assert abs(st[key]["re_hybrid"][0] - st[key]["hybrid"][0] - float(h8c[0])) < 0.6 and abs(st[key]["limit_one"][0] - float(h1c[0])) < 0.06
        h[key] = dict(h8c=float(h8c[0]), h8c_interval=(float(h8c[1]), float(h8c[2])), h8c_holds=h8c[4] == "holds", h1c=float(h1c[0]), h1c_holds=h1c[1] == "holds")
    # Rescoring with the MI350X runs leaves every NVIDIA run of batch 4 unchanged.
    nv = pd.read_csv(RES / "batch4/calibration.csv").sort_values(["run", "file"]).reset_index(drop=True)
    re_nv = runs["default"][0]
    re_nv = re_nv[re_nv.gpu != "mi350x"].sort_values(["run", "file"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(nv, re_nv, check_exact=False, rtol=1e-12)

    names = {"hybrid": "Correction hybrid", "roofline": "Calibrated roofline", "limit": "Roofline TPOT", "wattgpu": "WattGPU, as described"}
    f = lambda x: "--" if x is None else f"{x[0]:.1f}"
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Batch 4 on the MI350X.} Median TPOT error in percent on the 20 check runs of the four new model "
             r"families, served with vLLM's default kernels and with AITER kernels. Methods, training sets and one-run rescaling as in "
             r"Table~\ref{tab:fourth}. Overestimated is the fraction of runs predicted above the measured value.}\label{tab:mi350x}",
             r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r"& \multicolumn{5}{c}{Default} & \multicolumn{5}{c}{AITER} \\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
             r"& \multicolumn{3}{c}{Zero-shot} & \multicolumn{2}{c}{One run} & \multicolumn{3}{c}{Zero-shot} & \multicolumn{2}{c}{One run} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
             r"Method & IX & Overestimated & IX+B & IX & IX+B & IX & Overestimated & IX+B & IX & IX+B \\", r"\midrule"]
    for a, b in (("hybrid", "re_hybrid"), ("roofline", "re_roofline"), ("limit", None), ("wattgpu", None)):
        cells = []
        for key in MI350X_RUNS:
            s = st[key]
            one = lambda k: s.get(f"{k}_one") if k and k != "wattgpu" else None
            cells += [f(s[a]), f"{s[a][3]:.0f}\\%", f(s[b]) if b else "--", f(one(a)), f(one(b))]
        lines.append(f"{names[a]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/mi350x.tex").write_text("\n".join(lines))

    k = ["model", "shape", "conc"]
    dm, am = runs["default"][1], runs["aiter"][1]
    ratio = (am.set_index(k).measured / dm.set_index(k).measured).dropna()
    assert len(ratio) == 28
    share = {key: runs[key][1].groupby("model").share.median() for key in MI350X_RUNS}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{AITER on the MI350X, by model.} Median share of the bound over the seven main runs of each model "
             r"with vLLM's default kernels and with AITER, and the median ratio, over the seven settings, of TPOT with AITER kernels to "
             r"TPOT with the default kernels. OLMo 3 7B ran with AITER on a second GPU of the same type.}\label{tab:mi350xmodels}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{Share of the bound} & TPOT ratio, \\", r"\cmidrule(lr){2-3}",
             r"Model & Default & AITER & AITER to default \\", r"\midrule"]
    for m, name in MI350X_NAMES.items():
        lines.append(f"{name} & {100 * share['default'][m]:.0f}\\% & {100 * share['aiter'][m]:.0f}\\% & {ratio.xs(m).median():.2f} \\\\")
    lines.append(r"\midrule")
    lines.append(f"All & {100 * dm.share.median():.0f}\\% & {100 * am.share.median():.0f}\\% & {ratio.median():.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/mi350xmodels.tex").write_text("\n".join(lines))
    return st, h, ratio, {key: runs[key][1].share.median() for key in MI350X_RUNS}


B5_NAMES = {"qwen3_8b": "Qwen3-8B", "llama31_8b": "Llama 3.1 8B", "qwen3_32b": "Qwen3-32B", "gemma4_26b": "Gemma 4 26B"}
B5_METHODS = ("hybrid", "re_hybrid", "roofline", "re_roofline", "limit", "wattgpu")


def fifth_test():
    """Batch 5 (score_batch5.py, scored once): main runs of both engines, SGLang and vLLM check runs, and the report. Also the
    radix-cache run of Gemma 4 on SGLang, measured after scoring and predicted here as the frozen SGLang run of Gemma 4."""
    cal = pd.read_csv(RES / "batch5/calibration.csv")
    main = cal[(cal.source == "batch5") & (cal.kind == "main")].reset_index(drop=True)
    check = main[main.calibration_run.isna() | (main.calibration_run == "")].reset_index(drop=True)
    runs = pd.read_csv(RES / "batch5/radix_runs.csv", float_precision="round_trip")
    radix = main[(main.engine == "sglang") & (main.model == "gemma4_26b")].copy().reset_index(drop=True)
    radix = radix.merge(runs, on=["shape", "conc"], how="left", validate="one_to_one", suffixes=("_off", ""))
    assert radix.measured.notna().all() and len(radix) == len(runs)
    radix["share"] = radix.limit / radix.measured
    one = radix[(radix["shape"] == "1k1k") & (radix.conc == 8)].iloc[0]
    for m in B5_METHODS[:5]:
        radix[f"{m}_one"] = radix[m] * one.measured / one[m]
    return cal, main, check, radix, {}, (RES / "batch5/batch5.txt").read_text()


def write_fifth(cal, main, check, radix, rinfo, report):
    """Main table of batch 5, the table by engine and model, and the radix-cache table. Returns the scores of each engine."""
    sg, vl = check[check.engine == "sglang"], check[check.engine == "vllm"]
    sx = sg[sg.limit_xeng.notna()]
    assert len(main) == 49 and len(sg) == 20 and len(vl) == 15 and len(sx) == 15 and (main.failed == 0).all()
    assert set(sx.model) == set(vl.model) == {"qwen3_8b", "llama31_8b", "gemma4_26b"}
    st = {"sg": {m: err_stats(sg[m], sg.measured) for m in B5_METHODS},
          "vl": {m: err_stats(vl[m], vl.measured) for m in B5_METHODS}}
    for m in B5_METHODS[:5]:
        st["sg"][f"{m}_one"] = err_stats(sg[f"{m}_one"], sg.measured)
        st["sg"][f"{m}_xeng"] = err_stats(sx[f"{m}_xeng"], sx.measured)
        st["vl"][f"{m}_one"] = err_stats(vl[f"{m}_one"], vl.measured)
    block = report.split("sglang (n=20)")[1].split("\n\n")[0]
    for m, kind, v in re.findall(r"^  (\S+), (zero-shot|one run of the same engine|one vLLM run, same pod)\s+([\d.]+)%", block, re.M):
        k = m if kind == "zero-shot" else f"{m}_one" if kind.startswith("one run") else f"{m}_xeng"
        assert abs(st["sg"][k][0] - float(v)) < 0.06, (k, v)
    hyp = report.split("Hypotheses")[1]
    h9 = re.search(r"H9 .*?: ([\d.]+)%, n=20 -> (holds|does not hold)", hyp).groups()
    h10 = re.search(r"H10 .*?same pod: ([\d.]+)%, n=15.* -> (holds|does not hold)", hyp).groups()
    xpod = re.search(r"qwen3_32b, one vLLM run of batch 2 .*?: ([\d.]+)%, with its own SGLang run ([\d.]+)%", hyp).groups()
    assert abs(st["sg"]["limit_one"][0] - float(h9[0])) < 0.06 and abs(st["sg"]["limit_xeng"][0] - float(h10[0])) < 0.06
    h = dict(h9=float(h9[0]), h9_holds=h9[1] == "holds", h10=float(h10[0]), h10_holds=h10[1] == "holds", xpod=float(xpod[0]))

    f = lambda x: f"{x[0]:.1f}"
    names = {"hybrid": "Correction hybrid", "roofline": "Calibrated roofline", "limit": "Roofline TPOT", "wattgpu": "WattGPU, as described"}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Batch 5 on a second serving engine.} Median TPOT error in percent on the check runs of four models "
             r"served with SGLang (20 runs) and of the three of them served again with vLLM on the same server (15 runs). Each method is "
             r"trained on InferenceX alone (IX) or with batches 1 and 2 (IX+B), as for batch 3; batch 2 holds vLLM runs of "
             r"these models on the H100 SXM. One SGLang run and one vLLM run rescale each method by its error on the 1k/1k run at "
             r"concurrency 8 of the same model, served with SGLang or with vLLM on the same server; under SGLang, the columns rescaled by a vLLM run cover "
             r"the 15 runs of the three models served by both engines. Overestimated is the fraction of runs predicted above the measured "
             r"value. Table~\ref{tab:fifthmodels} gives each model, and Table~\ref{tab:radix} a "
             r"run of Gemma 4 with SGLang's radix cache on.}\label{tab:fifth}",
             r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
             r"& \multicolumn{7}{c}{SGLang} & \multicolumn{3}{c}{vLLM} \\", r"\cmidrule(lr){2-8}\cmidrule(lr){9-11}",
             r"& \multicolumn{3}{c}{Zero-shot} & \multicolumn{2}{c}{One SGLang run} & \multicolumn{2}{c}{One vLLM run} & "
             r"\multicolumn{2}{c}{Zero-shot} & One run \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-11}",
             r"Method & IX & Overestimated & IX+B & IX & IX+B & IX & IX+B & IX & Overestimated & IX \\", r"\midrule"]
    for a, b in (("hybrid", "re_hybrid"), ("roofline", "re_roofline"), ("limit", None), ("wattgpu", None)):
        s, v = st["sg"], st["vl"]
        fit = a != "wattgpu"
        cells = [f(s[a]), f"{s[a][3]:.0f}\\%", f(s[b]) if b else "--",
                 f(s[f"{a}_one"]) if fit else "--", f(s[f"{b}_one"]) if b else "--",
                 f(s[f"{a}_xeng"]) if fit else "--", f(s[f"{b}_xeng"]) if b else "--",
                 f(v[a]), f"{v[a][3]:.0f}\\%", f(v[f"{a}_one"]) if fit else "--"]
        lines.append(f"{names[a]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/fifth.tex").write_text("\n".join(lines))

    # By engine and model, on each model's five check runs.
    per = {}
    for (eng, m), g in main.groupby(["engine", "model"]):
        k = g[g.calibration_run.isna() | (g.calibration_run == "")]
        assert len(g) == 7 and len(k) == 5 and g.kv_tokens.nunique() == 1
        donor = "limit_xeng" if k.limit_xeng.notna().all() else "limit_xpod" if k.limit_xpod.notna().all() else None
        per[eng, m] = dict(kv=int(g.kv_tokens.iloc[0]), share=g.share.median(), hyb=err_stats(k.hybrid_one, k.measured)[0],
                           cal=err_stats(k.roofline_one, k.measured)[0], lim=err_stats(k.limit_one, k.measured)[0],
                           lim0=err_stats(k.limit, k.measured)[0],
                           donor=err_stats(k[donor], k.measured)[0] if eng == "sglang" and donor else None)
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Batch 5 by engine and model.} The KV cache each server allocated, in tokens of the full-attention "
             r"layers, the median share of the bound over the seven main runs, and, for three methods trained on InferenceX and rescaled by one run "
             r"on the same engine, the median TPOT error in percent on the five check runs of each model. The last "
             r"column rescales the roofline TPOT on SGLang by the vLLM run of the same model, which for Qwen3-32B comes from "
             r"batch 2 on another H100 SXM.}\label{tab:fifthmodels}",
             r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"& & & & \multicolumn{3}{c}{One run of the same engine} & One vLLM run \\", r"\cmidrule(lr){5-7}\cmidrule(lr){8-8}",
             r"& & KV & Share of & Correction & Calibrated & Roofline & Roofline \\",
             r"Engine & Model & cache & the bound & hybrid & roofline & TPOT & TPOT \\",
             r"\midrule"]
    for eng, label in (("sglang", "SGLang"), ("vllm", "vLLM")):
        for m, name in B5_NAMES.items():
            if (eng, m) not in per:
                continue
            r = per[eng, m]
            lines.append(f"{label} & {name} & {r['kv']:,} & {100 * r['share']:.0f}\\% & {r['hyb']:.1f} & {r['cal']:.1f} & {r['lim']:.1f} & "
                         + ("--" if r["donor"] is None else f"{r['donor']:.1f}") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/fifthmodels.tex").write_text("\n".join(lines))

    # Gemma 4 on SGLang with and without the radix cache, on the same five check runs.
    fg = check[(check.engine == "sglang") & (check.model == "gemma4_26b")].reset_index(drop=True)
    rg = radix[radix.calibration_run.isna() | (radix.calibration_run == "")].reset_index(drop=True)
    assert len(fg) == len(rg) == 5 and (fg[["shape", "conc"]].values == rg[["shape", "conc"]].values).all()
    rad = {}
    for m in B5_METHODS:
        rad[m] = (err_stats(fg[m], fg.measured)[0], err_stats(rg[m], rg.measured)[0],
                  None if m == "wattgpu" else err_stats(fg[f"{m}_one"], fg.measured)[0],
                  None if m == "wattgpu" else err_stats(rg[f"{m}_one"], rg.measured)[0])
    rnames = {"hybrid": "Correction hybrid, IX", "re_hybrid": "Correction hybrid, IX+B", "roofline": "Calibrated roofline, IX",
              "re_roofline": "Calibrated roofline, IX+B", "limit": "Roofline TPOT", "wattgpu": "WattGPU, as described"}
    g = lambda x: "--" if x is None else f"{x:.1f}"
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Gemma 4 on SGLang, with the radix cache off and on.} Median TPOT error in percent on the five check "
             r"runs of Gemma 4 served with SGLang. The radix cache is off as in batch 5, with a full-attention KV cache of "
             rf"{per['sglang', 'gemma4_26b']['kv']:,} tokens, or on in a run after batch 5 was scored, with {int(radix.kv_tokens.iloc[0]):,} tokens. "
             r"Methods, training sets and one-run rescaling as in Table~\ref{tab:fifth}.}\label{tab:radix}",
             r"\begin{center}", r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{Zero-shot} & \multicolumn{2}{c}{One run} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Method & Off & On & Off & On \\", r"\midrule"]
    for m in B5_METHODS:
        lines.append(f"{rnames[m]} & " + " & ".join(g(x) for x in rad[m]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/radix.tex").write_text("\n".join(lines))
    return st, h, per, rad


LONG_NAMES = {"llama33": "Llama 3.3 70B", "gemma4_26b": "Gemma 4 26B", "qwen35_9b": "Qwen3.5-9B"}


def write_long():
    """The first test's 1k/8k batch, scored once with the frozen estimators and WattGPU."""
    d = pd.read_csv(ROOT / "data/results/bench/scores_1k8k.csv")
    d = d[d.kind == "main"].assign(pro=lambda x: x.gpu == "rtx6000pro")
    out = {}
    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Batch 1 at 1k/8k.} Error of the methods trained on InferenceX and of WattGPU as its paper describes it, on runs with 1k-token "
             r"prompts and 8k-token outputs, at concurrency 1, 8 and 64, measured after the rest of batch 1 was scored. Median TPOT error in percent, "
             r"with the lowest of the four in bold; Overestimated is the fraction of the correction hybrid's predictions above the measured value.}\label{tab:longout}",
             r"\begin{center}", r"\small", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"& & & Correction & Calibrated & & Roofline & \\",
             r"GPU & Model & Runs & hybrid & roofline & WattGPU & TPOT & Overestimated \\", r"\midrule"]
    for pro, label in ((False, "A100, RTX A6000"), (True, "RTX PRO 6000")):
        for j, key in enumerate(LONG_NAMES):
            g = d[(d.pro == pro) & (d.model == key)]
            med = {m: 100 * (g[m] / g.measured - 1).abs().median() for m in ("hybrid", "roofline", "wattgpu", "limit")}
            slow = 100 * (g.hybrid > g.measured).mean()
            out[pro, key] = (med, slow, len(g))
            b = bold_best(list(med.values()), "{:.1f}")
            cell = rf"\multirow{{3}}{{*}}{{{label}}}" if j == 0 else ""
            lines.append(f"{cell} & {LONG_NAMES[key]} & {len(g)} & " + " & ".join(b) + f" & {slow:.0f}\\% " + r"\\")
        if not pro:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/longout.tex").write_text("\n".join(lines))


def write_baselines(watt):
    """Baselines in cross-validation: WattGPU notebook version, bandwidth scaling and GenZ on the runs they cover."""
    ev = RES
    nb = pd.read_csv(ev / "wattgpu_notebook/cv_notebook.csv")
    bw = pd.read_csv(ev / "bandwidth/cv_bandwidth.csv")
    gz = pd.read_csv(ev / "genz/cv_genz.csv")
    med = lambda g, m: 100 * (g[m] / g.measured - 1).abs().median()
    q = lambda g, m, p: 100 * (g[m] / g.measured - 1).abs().quantile(p)
    rows, out = [], {}
    for level, label in zip(LEVELS, LABELS):
        n = nb[nb.level == level]
        b = bw[bw.level == level]
        z = gz[gz.level == level]
        out[level] = dict(nb=med(n, "predicted"), bw=med(b, "bandwidth") if len(b) else None, bw_n=len(b),
                          bw_h=med(b, "correction hybrid") if len(b) else None, bw_r=med(b, "roofline") if len(b) else None,
                          bw_99=q(b, "bandwidth", .99) if len(b) else None,
                          bw_h99=q(b, "correction hybrid", .99) if len(b) else None, bw_r99=q(b, "roofline", .99) if len(b) else None,
                          gz=med(z, "genz"), gz_s=med(z, "genz_calibrated") if z.genz_calibrated.notna().any() else None,
                          gz_h=med(z, "correction hybrid"), gz_r=med(z, "roofline"), gz_n=len(z))
        v = out[level]
        f = lambda x: "--" if x is None else f"{x:.1f}"
        bwcells = [f"{v['bw_n']:,}" if v["bw_n"] else "0"] + ([f(v["bw"]), f(v["bw_h"]), f(v["bw_r"])] if v["bw_n"] else ["--"] * 3)
        rows.append(f"{label} & " + " & ".join(bwcells) + f" & {v['gz_n']:,} & {f(v['gz'])} & {f(v['gz_s'])} & "
                    f"{f(v['gz_h'])} & {f(v['gz_r'])} " + r"\\")
    lines = [r"\begin{table}[!t]",
             r"\caption{\textbf{Baselines on the runs they cover.} Median TPOT error in percent in cross-validation. "
             r"Bandwidth scaling is scored on the runs with a reference of the same setting on another training GPU, and GenZ on the Llama 3.3 70B runs "
             r"it covers. Each is compared with the correction hybrid and the calibrated roofline on the same runs. Scaled GenZ needs training runs of the same model, which the levels "
             r"with an unseen model do not have.}\label{tab:baselines}",
             r"\begin{center}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"& \multicolumn{4}{c}{Bandwidth scaling} & \multicolumn{5}{c}{GenZ} \\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-10}",
             r"Level & Runs & Rule & Correction hybrid & Calibrated roofline & Runs & Default & Scaled & Correction hybrid & Calibrated roofline \\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/baselines.tex").write_text("\n".join(lines))


TRAIN_UNITS = {"a100": "A100", "rtxa6000": "RTX A6000", "rtx6000pro": "RTX PRO 6000", "l40s": "L40S", "h100": "H100 SXM",
               "gemma4_26b": "Gemma 4 26B", "qwen35_9b": "Qwen3.5-9B", "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B",
               "qwen3_14b": "Qwen3-14B", "qwen3_32b": "Qwen3-32B", "llama31_8b": "Llama 3.1 8B",
               "qwen3_4b+qwen3_32b": "Qwen3-4B and 32B"}
TRAIN_GROUPS = {"B": "Our GPU", "C": "New model", "D": "Qwen3 sizes"}


def training_scores(folder):
    """Parse retrain_splits.txt: zero-shot medians and differences, and one-run medians, per split and held-out unit."""
    pat = re.compile(r"\s+(\w+)\s+baseline\s+([\d.]+)% \(\s*(\d+)%\) too slow\s+(\d+)%\s+treatment\s+([\d.]+)% \(\s*(\d+)%\) "
                     r"too slow\s+(\d+)%\s+difference (\S+)% \((\S+)%, (\S+)%\)")
    one = re.compile(r"\s+(\w+)\s+(baseline|treatment)\s+with one run, our runs\s+([\d.]+)%")
    rows, unit = {}, None
    for line in (RES / folder / "retrain_splits.txt").read_text().splitlines():
        m = re.match(r"^([BCD]) (\S+): held-out runs (\d+)", line)
        if m:
            unit = (m.group(1), m.group(2))
            rows[unit] = {"runs": int(m.group(3))}
            continue
        m = pat.match(line)
        if m and unit:
            rows[unit][m.group(1)] = dict(base=float(m.group(2)), treat=float(m.group(5)), base_slow=float(m.group(4)),
                                          treat_slow=float(m.group(7)), diff=float(m.group(8)), low=float(m.group(9)),
                                          high=float(m.group(10)))
            continue
        m = one.match(line)
        if m and unit:
            rows[unit][f"{m.group(1)}_one_{m.group(2)}"] = float(m.group(3))
    return rows


def write_training():
    """Training with ServeRoofline-Bench (retrain_splits.py): table recomputed from the saved predictions."""
    rows = training_scores("retrain_splits")
    pred = pd.read_csv(RES / "retrain_splits/retrain_predictions.csv")
    agree = []
    for (split, unit), r in rows.items():
        g = pred[(pred.split == split) & (pred.held_out == unit)]
        for m in ("hybrid", "roofline", "wattgpu", "wattgpu_notebook"):
            for side, key in (("baseline", "base"), ("treatment", "treat")):
                agree.append(abs(errors_of(g[f"{side}_{m}"], g.measured) - r[m][key]) < 0.06)
        agree.append(len(g) == r["runs"])
    # Top of a page, not a float page of its own.
    lines = [r"\begin{table}[!t]",
             r"\caption{\textbf{Training with ServeRoofline-Bench.} Median TPOT error in percent on held-out GPUs and models, "
             r"for each method trained on InferenceX alone (IX) and on InferenceX with batches 1 and 2 (IX+B). A held-out GPU or model "
             r"leaves training with all its runs, including InferenceX runs on H100 SXM. Zero-shot columns cover every held-out run. One-run columns rescale each method by its error on the 1k/1k run at concurrency 8 "
             r"of each GPU, GPU count and model, and cover the other runs of our batches. The Qwen3 size fold has no "
             r"one-run setting. The GPUs of batch 3 are not held out here, since they form the test split; Table~\ref{tab:third} scores the same "
             r"methods on them blind. Bold marks the lower of each pair.}\label{tab:training}",
             r"\begin{center}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
             r"& & & \multicolumn{4}{c}{Correction hybrid} & \multicolumn{4}{c}{Calibrated roofline} \\",
             r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
             r"& & & \multicolumn{2}{c}{Zero-shot} & \multicolumn{2}{c}{One run} & \multicolumn{2}{c}{Zero-shot} & \multicolumn{2}{c}{One run} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"Held out & & Runs & IX & IX+B & IX & IX+B & IX & IX+B & IX & IX+B \\", r"\midrule"]

    def pair(a, b):
        if a is None:
            return ["--", "--"]
        x, y = f"{a:.1f}", f"{b:.1f}"
        return [rf"\textbf{{{x}}}", y] if a < b else ([x, rf"\textbf{{{y}}}"] if b < a else [x, y])
    last = None
    for (split, unit), r in rows.items():
        if last and split != last:
            lines.append(r"\midrule")
        group = TRAIN_GROUPS[split] if split != last else ""
        last = split
        cells = []
        for m in ("hybrid", "roofline"):
            cells += pair(r[m]["base"], r[m]["treat"])
            cells += pair(r.get(f"{m}_one_baseline"), r.get(f"{m}_one_treatment"))
        lines.append(f"{group} & {TRAIN_UNITS[unit]} & {r['runs']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/training.tex").write_text("\n".join(lines))
    g = pred[(pred.split == "C") & (pred.held_out == "gemma4_26b")]


def errors_of(pred, measured):
    return 100 * float((pred / measured - 1).abs().median())


def bold_cell(cell):
    """Bold one header cell, inside \multicolumn when there is one; empty and already bold cells are left as they are."""
    s = cell.strip()
    if not s or s.startswith("\\textbf{"):
        return cell
    m = re.match(r"(\\multicolumn\{\d+\}\{[^}]*\}\{)(.*)\}$", s)
    if m:
        inner = m.group(2)
        return cell.replace(s, m.group(1) + (inner if not inner.strip() or inner.startswith("\\textbf{") else "\\textbf{" + inner + "}") + "}")
    return cell.replace(s, "\\textbf{" + s + "}")


def bold_headers(folder):
    """Bold the header rows of every table, the rows between \toprule and the first \midrule. Running it twice changes nothing."""
    for f in sorted(folder.glob("*.tex")):
        lines = f.read_text().split("\n")
        inside = False
        for i, line in enumerate(lines):
            if "\\toprule" in line:
                inside = True
                continue
            if "\\midrule" in line and inside:
                break
            if not inside or not line.rstrip().endswith("\\\\") or line.lstrip().startswith(("%", "\\cmidrule")):
                continue
            body = line.rstrip()[:-2]
            cells = re.split(r"(?<!\\)&", body)
            lines[i] = "&".join(bold_cell(c) for c in cells) + "\\\\"
        f.write_text("\n".join(lines))


def write_ixcheck(computed):
    """Table of the correction hybrid trained with and without our runs, scored on held-out InferenceX runs.
    Returns its error with our runs in training, by level."""
    txt = (RES / "retrain_ix_levels/retrain_ix_levels.txt").read_text()
    rowsx = re.findall(r"^(\S[^\n]*?)\s+n=\s*(\d+)\s+baseline\s+([\d.]+)%.*?treatment\s+([\d.]+)%.*difference ([+-][\d.]+)% \(([+-][\d.]+)%, ([+-][\d.]+)%\)", txt, re.M)
    lab = dict(zip(LEVELS, LABELS))
    sg = lambda v: f"{v:+.1f}".replace("-", "$-$")
    tl = [r"\begin{table}[!htbp]",
          r"\caption{\textbf{Our runs in training, scored on InferenceX.} Correction hybrid's median TPOT error on held-out "
          r"InferenceX runs at each hold-out level, trained on InferenceX alone and with batches 1 and 2, and the difference in points with a "
          r"95\% interval resampling whole concurrency curves; a negative difference favours training with our runs.}\label{tab:ixcheck}",
          r"\begin{center}", r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
          r"Level & Runs & InferenceX alone & With batches 1 and 2 & Difference \\", r"\midrule"]
    for name, n, base, treat, d0, lo, hi in rowsx:
        lvl = name.strip()
        assert abs(float(base) - computed[lvl, "correction hybrid"][0]) < 0.06, (lvl, base)
        tl.append(f"{lab[lvl]} & {int(n):,} & {float(base):.1f} & {float(treat):.1f} & {sg(float(d0))} ({sg(float(lo))} to {sg(float(hi))}) \\\\")
    tl += [r"\bottomrule", r"\end{tabular}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/ixcheck.tex").write_text("\n".join(tl))
    return {name.strip(): float(t) for name, _n, _b, t, *_ in rowsx}


def write_main(predictions, computed, treat, smain, sscored, tcheck, tst, fcheck, fst, mi, mst, b5, b5st):
    """Main results table, one row per test, and the package's copy of its rows."""
    b1s = pd.concat([pd.read_csv(ROOT / f"data/results/bench/{f}") for f in ("scores.csv", "scores_rtx6000pro.csv")])
    # Main results: one row per test, one column per method.
    ninety = lambda x: f"{x:.1f}"
    unc = lambda l: errors(predictions[predictions.level == l], "uncalibrated").median()
    b2_one = err_stats(sscored["limit_one"], sscored.measured)[0]
    # One row per test: cross-validation, then every blind test. Each blind-test row repeats cells of its detailed table.
    def cv_row(label, l):
        f = predictions[predictions.level == l]
        return (label, ABSENT[label], len(f), computed[l, "correction hybrid"][0], 100 * (f["correction hybrid"] > f.measured).mean(),
                treat[l], unc(l), None)
    def gpu_label(tps):
        """GPUs per model in a test, as a list or a range."""
        v = sorted({int(t) for t in tps})
        return str(v[0]) if len(v) == 1 else f"{v[0]} to {v[-1]}" if len(v) > 2 else f"{v[0]}, {v[1]}"
    # InferenceX runs use 1, 2, 4 or 8 GPUs (Table share).
    GPUS = {"Cross-validation, one GPU held out": "1 to 8", "Cross-validation, GPU family and design held out": "1 to 8"}

    def bt_row(label, z, st_=None, one=None):
        GPUS[label] = gpu_label(z.tp)
        s = st_ or {m: err_stats(z[m], z.measured) for m in ("hybrid", "re_hybrid", "limit") if m in z}
        return (label, ABSENT[label], len(z), s["hybrid"][0], s["hybrid"][3], s["re_hybrid"][0] if "re_hybrid" in s else None, s["limit"][0],
                one if one is not None else (s["limit_one"][0] if "limit_one" in s else None))
    # What each test holds that no InferenceX training run contains, as in Table batches.
    ABSENT = {"Cross-validation, one GPU held out": "The GPU", "Cross-validation, GPU family and design held out": "GPU family, attention design",
              "Batch 1": "All GPUs; 2 of 3 models", "Batch 2": "L40S; 7 of 8 models", "Batch 3": "All GPUs and models",
              "Batch 4, new model families": "A40, RTX PRO 4500; all models", "Batch 4, two and four H100 SXM": "Both models",
              "Batch 4, MI350X, default kernels": "The GPU and all models", "Batch 4, MI350X, AITER kernels": "The GPU and all models",
              "Batch 5, SGLang": "All models", "Batch 5, vLLM": "All models"}
    b4new, b4multi = fcheck[fcheck.model.isin(B4_NEW)], fcheck[fcheck.tp > 1]
    b5chk = b5[2]
    main_rows = [
        cv_row("Cross-validation, one GPU held out", "near GPU"),
        cv_row("Cross-validation, GPU family and design held out", "both"),
        bt_row("Batch 1", b1s),
        bt_row("Batch 2", smain, one=b2_one),
        bt_row("Batch 3", tcheck, tst),
        bt_row("Batch 4, new model families", b4new, fst["new"]),
        bt_row("Batch 4, two and four H100 SXM", b4multi, fst["multi"]),
        bt_row("Batch 4, MI350X, default kernels", mi["default"][2], mst["default"]),
        bt_row("Batch 4, MI350X, AITER kernels", mi["aiter"][2], mst["aiter"]),
        bt_row("Batch 5, SGLang", b5chk[b5chk.engine == "sglang"], b5st["sg"]),
        bt_row("Batch 5, vLLM", b5chk[b5chk.engine == "vllm"], {m: v for m, v in b5st["vl"].items() if not m.startswith("re_")})]
    ml = [r"\begin{table}[!t]",
          r"\caption{\textbf{Main results.} Median TPOT error in percent in cross-validation on InferenceX and on every blind test. "
          r"The correction hybrid is trained on InferenceX alone (IX) or with batches 1 and 2 of ServeRoofline-Bench (IX+B); overestimated is the fraction of runs "
          r"the IX hybrid predicts above the measured value. GPUs per model is the number of GPUs each model is split across in the scored runs. The roofline TPOT has no fitted parameters. It is shown alone and rescaled by one measured run "
          r"on the target GPU, and the rescaled version is scored on every run except the calibration runs. Dashes mark scores the protocol does not give. "
          r"IX+B is trained on batches 1 and 2, so it is not scored on them. One-run calibration was fixed during batch 2, "
          r"so batch 1 has no blind score with it, and cross-validation applies it to the fitted methods only "
          r"(Table~\ref{tab:fewshot}). Batch 5, an engine-controlled test, repeats batch 2's setups with SGLang "
          r"beside vLLM. Its vLLM runs repeat runs in IX+B's training data, so IX+B is not scored on them. On SGLang, Qwen3-8B and Llama 3.1 8B run within 8\% of their vLLM TPOT, close to IX+B's training runs, and on Qwen3-32B and Gemma 4, IX+B's median error is 5\% (Section~\ref{sec:res-other}). In cross-validation, IX+B comes from refitting with batches 1 and 2 and scoring on held-out InferenceX runs "
          r"(Appendix~\ref{app:ixcheck}). Each blind test's detailed table, with every method, 90th percentiles and the baselines, "
          r"is in Appendix~\ref{app:blind}.}\label{tab:main}",
          r"\begin{center}", r"\small", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcrrrrrr}", r"\toprule",
          r"& Absent from & GPUs per & & \multicolumn{3}{c}{Correction hybrid} & \multicolumn{2}{c}{Roofline TPOT} \\",
          r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
          r"Test & InferenceX training & model & Runs & IX & Overestimated & IX+B & Alone & One run \\", r"\midrule"]
    for n_, (label, absent, runs, h, slow_, rb, lim, one) in enumerate(main_rows):
        if n_ == 2:
            ml.append(r"\midrule")
        cells = [GPUS[label], f"{runs:,}", ninety(h), f"{slow_:.0f}\\%", "--" if rb is None else ninety(rb), ninety(lim), "--" if one is None else ninety(one)]
        ml.append(f"{label} & {absent} & " + " & ".join(cells) + r" \\")
    ml += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (OUT / "tables/main.tex").write_text("\n".join(ml))
    # The package labels each estimate with the blind test nearest to it; its copy of these rows must match the table.
    r1 = lambda v: None if v is None else round(float(v), 1)  # noqa: E731
    reference = {label: dict(absent=absent, runs=int(runs), hybrid_ix=r1(h), too_slow=r1(slow_), hybrid_ixb=r1(rb),
                             roofline=r1(lim), roofline_one_run=r1(one))
                 for label, absent, runs, h, slow_, rb, lim, one in main_rows}
    (OUT / "reference_errors.json").write_text(json.dumps(reference, indent=1) + "\n")
    packaged = json.loads((ROOT / "src/serveroofline/estimators/reference_errors.json").read_text())
    if packaged != reference:
        sys.exit("The package's reference errors differ from the main results table")



THROUGHPUT_TESTS = [("cross-validation, near GPU", "Near GPU"), ("cross-validation, GPU family", "GPU family"),
                    ("cross-validation, newer generation", "Newer generation"), ("cross-validation, model", "Model"),
                    ("cross-validation, architecture", "Attention design"), ("cross-validation, both", "Both"),
                    ("Batch 1", "Batch 1"), ("Batch 2", "Batch 2"), ("Batch 3", "Batch 3"),
                    ("Batch 4, new model families", "Batch 4, new model families"),
                    ("Batch 4, two and four H100 SXM", "Batch 4, two and four H100 SXM"),
                    ("Batch 4, MI350X, default kernels", "Batch 4, MI350X, default kernels"),
                    ("Batch 4, MI350X, AITER kernels", "Batch 4, MI350X, AITER kernels"),
                    ("Batch 5, SGLang", "Batch 5, SGLang"), ("Batch 5, vLLM", "Batch 5, vLLM")]
THROUGHPUT_COLUMNS = [("floor (measured TPOT)",), ("roofline TPOT",), ("calibrated roofline",),
                      ("correction hybrid", "correction hybrid (IX)"), ("correction hybrid (IX+B)",),
                      ("roofline TPOT, one run",)]


def write_throughput(dest):
    """Output throughput per GPU derived from predicted TPOT (eval_throughput.py): median error with the median TPOT
    error on the same runs, on all runs and on the 8k/1k runs at concurrency 64."""
    t = pd.read_csv(RES / "throughput/throughput.csv")
    cell = {(r.test, r.part, r.method): (r.median, r.tpot_median) for r in t.itertuples()}

    def row(test, part, label):
        cells = []
        for names in THROUGHPUT_COLUMNS:
            v = next((cell[test, part, n] for n in names if (test, part, n) in cell), None)
            cells.append("--" if v is None else f"{v[0]:.1f}" if names[0].startswith("floor") else f"{v[0]:.1f} ({v[1]:.1f})")
        return f"{label} & " + " & ".join(cells) + r" \\"

    lines = [r"\begin{table}[!htbp]",
             r"\caption{\textbf{Output throughput derived from TPOT.} Median error in percent of output throughput per GPU, "
             r"derived from each method's predicted TPOT as the smaller of the concurrency and the predicted running batch, over the "
             r"predicted TPOT and the number of GPUs, with the median TPOT error on the same runs in parentheses. The floor applies the "
             r"formula to the measured TPOT. The first six rows are cross-validation on InferenceX by hold-out level, and the others the "
             r"blind tests of Table~\ref{tab:main}. The hybrid is the correction hybrid, trained on InferenceX (IX) or with batches 1 and 2 "
             r"(IX+B). The lower panel holds the 8k/1k runs at concurrency 64, which only cross-validation and batches 1 and 2 include. "
             r"Dashes mark scores the protocol does not give.}\label{tab:throughput}",
             r"\begin{center}", r"\small", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& & Roofline & Calibrated & Hybrid & Hybrid & Roofline TPOT, \\",
             r"Test & Floor & TPOT & roofline & IX & IX+B & one run \\", r"\midrule"]
    for i, (test, label) in enumerate(THROUGHPUT_TESTS):
        if i == 6:
            lines.append(r"\midrule")
        lines.append(row(test, "all", label))
    lines += [r"\midrule", r"\multicolumn{7}{l}{\textit{8k/1k at concurrency 64}} \\"]
    for test, label in THROUGHPUT_TESTS:
        if (test, "8k/1k at 64", "floor (measured TPOT)") in cell:
            lines.append(row(test, "8k/1k at 64", label))
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{center}", r"\end{table}", ""]
    (dest / "tables/throughput.tex").write_text("\n".join(lines))
    return t


def main():
    if OUT is None or OUT.exists():
        sys.exit("Give an output folder that does not exist yet")
    (OUT / "tables").mkdir(parents=True)
    (OUT / "figures").mkdir()
    predictions = pd.read_csv(RES / "eval_predictions.csv")
    computed = summarise(predictions)
    check(computed, saved_results())
    tables = cell_medians(predictions)
    watt = wattgpu_cv("as_released")
    write_table(computed, per_model_means(predictions), watt)
    write_mean(predictions)
    write_rows()
    write_groups(near_gpu_groups(predictions))
    summary, _ = test_summary()
    pro, _ = test_summary("scores_rtx6000pro")
    write_test(summary, pro, wattgpu_test())
    write_comparison(vendor_pairs())
    write_lead()
    write_decisions()
    write_bias(predictions)
    write_wattcounts(wattcounts_rows())
    write_fewshot(fewshot())
    write_calibration_run()
    write_long()
    write_baselines(watt)
    smain, scal = second_test()
    _, sscored, _ = write_second(smain, scal)
    write_training()
    tcheck, treport = third_test()
    tst, _ = write_third(tcheck, treport)
    fmain, fcheck, freport = fourth_test()
    fst = write_fourth(fmain, fcheck, freport)[0]
    mi = mi350x_test()
    mst = write_mi350x(mi)[0]
    b5 = fifth_test()
    b5st = write_fifth(*b5)[0]
    treat = write_ixcheck(computed)
    write_main(predictions, computed, treat, smain, sscored, tcheck, tst, fcheck, fst, mi, mst, b5, b5st)
    write_throughput(OUT)
    plot_levels(computed, predictions)
    plot_main(predictions)
    plot_both(tables)
    bold_headers(OUT / "tables")
    print(f"Checked {len(computed)} level and method pairs; wrote {len(list((OUT / 'tables').iterdir()))} tables "
          f"and {len(list((OUT / 'figures').iterdir()))} figures to {OUT}")


if __name__ == "__main__":
    main()
