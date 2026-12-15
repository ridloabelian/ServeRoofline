"""Stage 2 calibration. Efficiency factors and a fixed overhead on the roofline.

The physics stays fixed. For each run the roofline gives, per GPU and at peak
speed, the compute, memory and communication times of a decode step and of a
prefill. Calibration divides each by an efficiency between 0 and 1 and adds a
fixed per-step overhead,

    TPOT = max(tc / eta_c, tm / eta_m) + tn / eta_n
           + k x (max(pc / eta_c, pm / eta_m) + pn / eta_n) + overhead

where k = batch / output is the number of prefills landing on each decode step,
and the batch is the concurrency capped by the requests that fit in the KV cache.
Each eta is a logistic function of a few features, so it stays in (0, 1).
"""
from dataclasses import dataclass

import math

import numpy as np
from scipy.optimize import least_squares

from . import rules

FACTORS = ("c", "m", "n")
FRAMEWORKS = ("trt", "vllm")
VENDORS = ("nvidia", "amd")

# Settings from the Llama 70B FP8 recipes at InferenceX commit 9596d23
# (data/raw/inferencex_recipes) and the engine sources they ran
# (data/raw/engine_sources). vLLM's gpu-memory-utilization is a fraction of
# total memory; TensorRT-LLM's free_gpu_memory_fraction (default 0.9) is a
# fraction of the memory left after the weights.
# Memory vLLM 0.32.0 sets aside on each GPU for activations and CUDA graphs, beside the weights and the cache: the
# smallest amount in the start-up logs of our runs, which ranges from 2.2 to about 7 GiB with model and GPU. Other
# engines budget it outside their memory fraction.
VLLM_RESERVE = 2.2 * 2 ** 30
def _reserve(st, r) -> float:
    """Memory per GPU the engine keeps beside weights and cache: the settings' own value, else vLLM's default."""
    if st.reserve is not None:
        return st.reserve
    return VLLM_RESERVE if r["framework"] == "vllm" else 0.0


# Mean drawn length over the nominal length. The benchmark clients draw each length between 0.8 and 1 of the nominal.
LENGTH_SCALE = 0.9


def _length_scale(st) -> float:
    """Every run's mean lengths are 0.9 of the nominal ones."""
    return LENGTH_SCALE


RECIPE_MEMORY = {("vllm", "nvidia"): 0.9, ("vllm", "amd"): 0.94, ("trt", "nvidia"): 0.9}
# vLLM max-num-batched-tokens, the tokens per step shared by decodes and
# prefill chunks. TensorRT-LLM runs with chunked prefill off.
PREFILL_BUDGET = {("vllm", "nvidia"): 8192, ("vllm", "amd"): 131072}
# Admission. TensorRT-LLM's default capacity policy, GUARANTEED_NO_EVICT,
# reserves cache for a request's full length before admitting it. vLLM
# allocates cache blocks as tokens are produced and preempts a request when
# they run out, so the requests it runs together are limited by their average
# length, about prompt + output / 2, not their final length.
# TensorRT-LLM batch wait, set only for 1k/1k on fewer than 8 GPUs. The
# scheduler holds new requests for up to 20 iterations or until queued prompt
# tokens reach 0.9 x max_num_tokens (16384).
TRT_WAIT_ITERS, TRT_WAIT_TOKENS = 20, 0.9 * 16384


@dataclass(frozen=True)
class RunTimes:
    """Roofline times of one run at peak speed, in seconds, plus its features."""

    framework: str
    vendor: str
    batch: int
    context: float
    tp: int
    tc: float
    tm: float
    tn: float
    pc: float
    pm: float
    pn: float
    k: float
    measured: float
    ep: int = 1
    dp_attention: bool = False
    layers: int = 0          # decoder layers, for overheads that scale with them
    moe_layers: int = 0      # of which mixture-of-experts layers
    # When set, the prediction is a sum of terms (tc, tm, tn, coefficient), each
    # coefficient x (max(tc / eta_c, tm / eta_m) + tn / eta_n), instead of the
    # TPOT form above. Used for time to first token.
    terms: tuple = ()
    no_native_fp4: bool = False  # FP4 weights on a GPU without native FP4 kernels


def ttft_terms(framework: str, vendor: str, tp: int, isl: int, osl: int, conc: int,
               batch: int, step, pre, nominal: tuple | None = None) -> tuple:
    """Terms of the time to first token of a typical request in steady state.

    A request arrives during a decode step and waits on average half of it,
    plus the TensorRT-LLM batch wait where the recipe sets one. Its prompt is
    then processed in n steps that also carry the running decodes, one step
    with TensorRT-LLM and ceil(prompt / (budget - batch)) chunks with vLLM.
    Every step also carries k = batch / output prefills of other requests on
    average, as in the TPOT model. If more requests are sent than fit in
    memory, the extra ones queue, and by Little's law each waits
    (concurrency / batch - 1) times the time a request holds its slot. The
    batch-wait average and the chunk split are derived here, not quoted. `nominal` gives the nominal lengths that
    select the recipe when `isl` and `osl` are mean lengths.
    """
    k = batch / osl
    wait = 0.5
    if framework == "trt" and (nominal or (isl, osl)) == (1024, 1024) and tp < 8:
        window = min(TRT_WAIT_ITERS, TRT_WAIT_TOKENS / (k * isl))
        arrivals = 1 + k * window  # the request that opens the window, plus later ones
        wait += window * (1 + (arrivals - 1) / 2) / arrivals
    n = 1 if framework == "trt" else math.ceil(isl / max(PREFILL_BUDGET[(framework, vendor)] - batch, 1))
    s = (step.t_compute, step.t_memory, step.t_comm)
    pr = (pre.t_compute, pre.t_memory, pre.t_comm)
    chunk = (step.t_compute + pre.t_compute / n, step.t_memory, step.t_comm + pre.t_comm / n)
    terms = [(*s, wait), (*pr, wait * k), (*chunk, n), (*pr, n * k)]
    if conc > batch:
        q = conc / batch - 1
        terms += [(*t[:3], t[3] * q) for t in terms] + [(*s, q * osl), (*pr, q * osl * k)]
    return tuple(terms)


# Bytes per block weight of the Llama 70B FP4 checkpoints in the benchmark's configs:
# nvidia/Llama-3.3-70B-Instruct-FP4 (NVFP4) and amd/Llama-3.3-70B-Instruct-MXFP4-Preview,
# from their safetensors headers. Head and embedding stay BF16, the cache FP8.
LLAMA_FP4_BYTES = {"nvidia": 0.5625, "amd": 0.53125}


def llama70b_runs(rows: list[dict], splits: dict, wanted: set[str], metric: str = "mean_tpot",
                  recipe: bool = False, fp4: bool = False):
    """RunTimes for the Llama 70B FP8 rows whose split is in `wanted`.

    Keeps rows without speculative decoding, disaggregation or expert
    parallelism, on one node and on a GPU in the hardware table. The batch is
    the concurrency, capped by what fits in memory. `metric` is the measured
    column; a TTFT metric gives runs with `terms`. `recipe` uses each
    recipe's memory fraction and each engine's admission rule, instead of 0.9
    and the full request length for all. `fp4` also keeps the FP4 rows. Returns
    (split, row, run).
    """
    from . import roofline as rf
    from .specs import HARDWARE, LLAMA_3_3_70B as M
    p = rf.Precision()
    out = []
    for r in rows:
        s = splits.get(r["id"])
        if s not in wanted:
            continue
        if (r["precision"] not in (("fp8", "fp4") if fp4 else ("fp8",))
                or r["spec_method"] != "none" or r["disagg"]
                or r["is_multinode"] or r["decode_ep"] != 1
                or r["decode_tp"] != r["prefill_tp"] or r["hardware"] not in HARDWARE):
            continue
        hw, tp = HARDWARE[r["hardware"]], r["decode_tp"]
        p = (rf.Precision(block_weight=LLAMA_FP4_BYTES[hw.vendor], block_dtype="fp4") if r["precision"] == "fp4"
             else rf.Precision())
        nominal = int(r["isl"]), int(r["osl"])
        isl, osl = LENGTH_SCALE * nominal[0], LENGTH_SCALE * nominal[1]
        ctx = rf.mean_decode_context(isl, osl)
        mem = RECIPE_MEMORY[(r["framework"], hw.vendor)] if recipe else 0.9
        held = ctx if recipe and r["framework"] == "vllm" else isl + osl
        cap = rf.max_batch_by_kv(M, hw, p, held, mem_fraction=mem, tp=tp,
                                 fraction_of_free=r["framework"] == "trt", embedding=True,
                                 reserve=VLLM_RESERVE if r["framework"] == "vllm" else 0.0)
        batch = max(1, min(r["conc"], int(cap)))
        d = rf.decode_step(M, hw, p, batch, ctx, tp=tp)
        pre = rf.prefill(M, hw, p, isl, tp=tp)
        out.append((s, r, RunTimes(r["framework"], hw.vendor, batch, ctx, tp,
                                   d.t_compute, d.t_memory, d.t_comm, pre.t_compute,
                                   pre.t_memory, pre.t_comm, batch / osl,
                                   r["metrics"][metric], layers=M.layers,
                                   terms=ttft_terms(r["framework"], hw.vendor, tp, isl, osl,
                                                    r["conc"], batch, d, pre, nominal)
                                   if metric.endswith("ttft") else ())))
    return out


def dsr1_runs(rows: list[dict], splits: dict, wanted: set[str], metric: str = "mean_tpot",
              recipe: bool = False):
    """RunTimes for the DeepSeek-R1 rows whose split is in `wanted`.

    Same filters as `llama70b_runs`, but expert parallelism and data-parallel
    attention are kept. The number of GPUs is the tensor-parallel degree,
    because single-node rows record tp x ep as the GPU count. FP4 rows use
    NVFP4 on NVIDIA and MXFP4 on AMD. `recipe` applies each run's own settings
    (dsr1_recipes.py): memory fraction, cache precision, admission rule,
    running-request cap, the mean of the drawn lengths, and the cache capacity
    from the engine log where one survives. Returns (split, row, run).
    """
    from dataclasses import replace
    from .dsr1_recipes import settings
    from . import moe
    from .roofline import mean_decode_context
    from .specs import DEEPSEEK_R1 as D, HARDWARE
    out = []
    for r in rows:
        s = splits.get(r["id"])
        if s not in wanted:
            continue
        if (r["spec_method"] != "none" or r["disagg"] or r["is_multinode"]
                or r["decode_tp"] != r["prefill_tp"] or r["hardware"] not in HARDWARE):
            continue
        hw, n = HARDWARE[r["hardware"]], r["decode_tp"]
        p = moe.FP8 if r["precision"] == "fp8" else moe.MXFP4 if hw.vendor == "amd" else moe.NVFP4
        dpa = bool(r["decode_dp_attention"])
        isl, osl = int(r["isl"]), int(r["osl"])
        if recipe:
            st = settings(r)
            p = replace(p, kv=st.kv_bytes)
            isl, osl = isl * _length_scale(st), osl * _length_scale(st)
            held = isl + osl if st.full_length else mean_decode_context(isl, osl)
            cap = (st.log_tokens / held if st.log_tokens else
                   moe.max_batch_by_kv(D, hw, p, held, gpus=n, dp_attention=dpa,
                                       mem_fraction=st.mem_fraction, of_free=st.of_free,
                                       reserve=_reserve(st, r), framework=r["framework"]))
            cap = min(cap, st.max_running or cap)
        else:
            cap = moe.max_batch_by_kv(D, hw, p, isl + osl, gpus=n, dp_attention=dpa)
        batch = max(1, min(r["conc"], int(cap)))
        ctx = mean_decode_context(isl, osl)
        d = moe.decode_step(D, hw, p, batch, ctx, gpus=n, dp_attention=dpa)
        pre = moe.prefill(D, hw, p, isl, gpus=n, dp_attention=dpa)
        out.append((s, r, RunTimes(r["framework"], hw.vendor, batch, ctx, n,
                                   d.t_compute, d.t_memory, d.t_comm, pre.t_compute,
                                   pre.t_memory, pre.t_comm, batch / osl,
                                   r["metrics"][metric], r["decode_ep"], dpa,
                                   layers=D.layers, moe_layers=D.moe_layers)))
    return out


# Hopper and gfx942 have no FP4 kernels (vLLM blog; recipes dsv4_fp8_h200 and dsv4_fp8_mi300x).
NO_NATIVE_FP4 = {"h100", "h200", "mi300x", "mi325x"}


def moe_runs(rows: list[dict], splits: dict, wanted: set[str], spec, settings,
             fp4: dict, metric: str = "mean_tpot"):
    """RunTimes for the mixture-of-experts rows whose split is in `wanted`.

    `settings(row)` gives each run's recipe settings. A run of InferenceX takes the
    precision of the checkpoint it loaded (checkpoints.py); any other run takes
    `fp4[precision]`, or `fp4[vendor]` for FP4. Filters, GPU count and
    the use of the settings are those of `dsr1_runs` with `recipe=True`.
    Returns (split, row, run).
    """
    from dataclasses import replace
    from . import checkpoints, moe
    from .roofline import mean_decode_context
    from .specs import HARDWARE
    out = []
    for r in rows:
        s = splits.get(r["id"])
        if s not in wanted:
            continue
        if (r["spec_method"] != "none" or r["disagg"] or r["is_multinode"]
                or r["decode_tp"] != r["prefill_tp"] or r["hardware"] not in HARDWARE):
            continue
        hw, n = HARDWARE[r["hardware"]], r["decode_tp"]
        st = settings(r)
        base = (checkpoints.precision(r) or fp4.get(r["precision"])
                or {"fp8": moe.FP8, "bf16": moe.BF16}.get(r["precision"]) or fp4[hw.vendor])
        p = replace(base, kv=st.kv_bytes, state=st.state_bytes)
        dpa = bool(r["decode_dp_attention"])
        isl, osl = int(r["isl"]) * _length_scale(st), int(r["osl"]) * _length_scale(st)
        held = isl + osl if st.full_length else mean_decode_context(isl, osl)
        cap = (st.log_tokens / held if st.log_tokens else
               moe.max_batch_by_kv(spec, hw, p, held, gpus=n, dp_attention=dpa,
                                   mem_fraction=st.mem_fraction, of_free=st.of_free,
                                   reserve=_reserve(st, r), framework=r["framework"],
                                   vision=checkpoints.vision(r)))
        cap = min(cap, st.max_running or cap)
        batch = max(1, min(r["conc"], int(cap)))
        ctx = mean_decode_context(isl, osl)
        d = moe.decode_step(spec, hw, p, batch, ctx, gpus=n, dp_attention=dpa)
        pre = moe.prefill(spec, hw, p, isl, gpus=n, dp_attention=dpa)
        out.append((s, r, RunTimes(r["framework"], hw.vendor, batch, ctx, n,
                                   d.t_compute, d.t_memory, d.t_comm, pre.t_compute,
                                   pre.t_memory, pre.t_comm, batch / osl,
                                   r["metrics"][metric], r["decode_ep"], dpa,
                                   layers=spec.layers, moe_layers=spec.moe_layers,
                                   no_native_fp4=p.ffn < 1 and r["hardware"] in NO_NATIVE_FP4)))
    return out


def gb_features(pairs) -> np.ndarray:
    """Features for the gradient-boosting baseline, from (row, run) pairs."""
    from .specs import HARDWARE
    return np.array([[np.log2(r.batch), np.log2(row["isl"]), np.log2(row["osl"]), r.tp,
                      r.framework == "trt", r.vendor == "amd",
                      HARDWARE[row["hardware"]].mem_bw, rules.feature_peak(HARDWARE[row["hardware"]]),
                      HARDWARE[row["hardware"]].mem_bytes, HARDWARE[row["hardware"]].link_bw]
                     for row, r in pairs], dtype=float)


def hybrid_features(pairs, spec) -> np.ndarray:
    """Features for the WattGPU-style XGBoost baseline, from (row, run) pairs.

    The gradient-boosting features plus logged roofline times (uncalibrated
    prediction, decode memory and compute, prefill memory and compute) and
    model metadata (log parameters, layers, key-value heads, heads, width).
    """
    runs = [r for _, r in pairs]
    n = len(runs)
    return np.column_stack([
        gb_features(pairs),
        np.log(v0_tpot(runs)), np.log([r.tm for r in runs]), np.log([r.tc for r in runs]),
        np.log([r.pm for r in runs]), np.log([r.pc for r in runs]),
        np.full(n, np.log(spec.total_params)), np.full(n, spec.layers),
        np.full(n, spec.n_kv_heads), np.full(n, spec.n_heads), np.full(n, spec.d_model)])


HYBRID_SETTINGS = dict(max_depth=5, n_estimators=200, reg_lambda=100)  # WattGPU, Section 4.2


def v0_tpot(runs: list[RunTimes]) -> np.ndarray:
    """Uncalibrated prediction, efficiency 1 and no overhead."""
    if runs and runs[0].terms:
        return np.array([sum(c * (max(tc, tm) + tn) for tc, tm, tn, c in r.terms) for r in runs])
    return np.array([max(r.tc, r.tm) + r.tn + r.k * (max(r.pc, r.pm) + r.pn) for r in runs])


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)


class Variant:
    """One calibration variant. Builds features and maps parameters to TPOT."""

    def __init__(self, name: str, batch_context: bool, vendor: bool,
                 vendor_overhead: bool, frameworks: tuple[str, ...] = FRAMEWORKS,
                 layout: bool = False, shared_penalty: float | None = None,
                 overhead_per: str | None = None, no_native_fp4: bool = False):
        self.name = name
        # With `no_native_fp4`, efficiencies gain a term for FP4 weights served
        # on a GPU without native FP4 kernels.
        self.no_native_fp4 = no_native_fp4
        # With `overhead_per` ("layers" or "moe_layers"), the fixed overhead
        # per step gains a second term proportional to that count.
        self.overhead_per = overhead_per
        self.frameworks = frameworks
        # With `shared_penalty`, each efficiency gets one intercept shared by
        # every framework, and each framework a deviation from it, pulled
        # towards zero by a ridge penalty of this strength. A framework absent
        # from the training runs then takes the shared intercept.
        self.shared_penalty = shared_penalty
        self.layout = layout
        self.batch_context = batch_context
        self.vendor = vendor
        self.vendor_overhead = vendor_overhead
        self.scale = None  # mean and std of the continuous features, set by fit

    def features(self, runs: list[RunTimes]) -> np.ndarray:
        cols = [[r.framework == f for r in runs] for f in self.frameworks]
        if self.shared_penalty is not None:
            cols = [[1.0] * len(runs)] + cols
        if self.batch_context:
            cont = np.array([[np.log2(r.batch), np.log2(r.context)] for r in runs])
            cont = (cont - self.scale[0]) / self.scale[1]
            cols += [cont[:, 0], cont[:, 1]]
        if self.vendor:
            cols.append([r.vendor == "amd" for r in runs])
        if self.layout:
            cols += [[r.ep > 1 for r in runs], [r.dp_attention for r in runs]]
        if self.no_native_fp4:
            cols.append([r.no_native_fp4 for r in runs])
        return np.array(cols, dtype=float).T

    @property
    def n_features(self) -> int:
        return (len(self.frameworks) + (self.shared_penalty is not None)
                + 2 * self.batch_context + self.vendor + 2 * self.layout + self.no_native_fp4)

    @property
    def n_params(self) -> int:
        return (len(FACTORS) * self.n_features + (2 if self.vendor_overhead else 1)
                + (self.overhead_per is not None))

    def predict(self, theta: np.ndarray, runs: list[RunTimes]) -> np.ndarray:
        x = self.features(runs)
        nf = self.n_features
        eta = {f: _sigmoid(x @ theta[i * nf:(i + 1) * nf]) for i, f in enumerate(FACTORS)}
        o = theta[len(FACTORS) * nf:]
        if self.vendor_overhead:
            overhead = np.where([r.vendor == "amd" for r in runs], _softplus(o[1]),
                                _softplus(o[0])) * 1e-3
        else:
            overhead = _softplus(o[0]) * 1e-3
        if self.overhead_per is not None:
            # 0.1 ms per unit at the starting value, a scale that keeps the
            # optimiser's steps comparable to those of the constant term.
            overhead = overhead + _softplus(o[-1]) * 1e-4 * np.array(
                [getattr(r, self.overhead_per) for r in runs])
        if runs and runs[0].terms:
            width = max(len(r.terms) for r in runs)
            t = np.zeros((len(runs), width, 4))
            for i, r in enumerate(runs):
                t[i, :len(r.terms)] = r.terms
            ec, em, en = (eta[f][:, None] for f in FACTORS)
            per = np.maximum(t[..., 0] / ec, t[..., 1] / em) + t[..., 2] / en
            return (per * t[..., 3]).sum(axis=1) + overhead
        a = np.array([[r.tc, r.tm, r.tn, r.pc, r.pm, r.pn, r.k] for r in runs]).T
        step = np.maximum(a[0] / eta["c"], a[1] / eta["m"]) + a[2] / eta["n"]
        pre = np.maximum(a[3] / eta["c"], a[4] / eta["m"]) + a[5] / eta["n"]
        return step + a[6] * pre + overhead

    def efficiencies(self, theta: np.ndarray, runs: list[RunTimes]) -> dict:
        x = self.features(runs)
        nf = self.n_features
        return {f: _sigmoid(x @ theta[i * nf:(i + 1) * nf]) for i, f in enumerate(FACTORS)}

    def overheads_ms(self, theta: np.ndarray) -> dict:
        o = theta[len(FACTORS) * self.n_features:]
        if self.vendor_overhead:
            return {"nvidia": float(_softplus(o[0])), "amd": float(_softplus(o[1]))}
        return {"all": float(_softplus(o[0]))}

    def fit(self, runs: list[RunTimes]) -> np.ndarray:
        cont = np.array([[np.log2(r.batch), np.log2(r.context)] for r in runs])
        self.scale = (cont.mean(axis=0), cont.std(axis=0) + 1e-12)
        y = np.log([r.measured for r in runs])
        theta0 = np.zeros(self.n_params)
        nf = self.n_features
        shared = self.shared_penalty is not None
        for i in range(len(FACTORS)):
            if shared:
                theta0[i * nf] = np.log(0.6 / 0.4)  # shared intercept, eta starts at 0.6
            else:
                theta0[i * nf:i * nf + len(self.frameworks)] = np.log(0.6 / 0.4)
        theta0[len(FACTORS) * nf:] = 5.0  # overhead starts near 5 ms
        dev = [i * nf + 1 + j for i in range(len(FACTORS)) for j in range(len(self.frameworks))]

        def residuals(t):
            r = np.log(self.predict(t, runs)) - y
            if shared:
                r = np.concatenate([r, np.sqrt(self.shared_penalty) * t[dev]])
            return r
        res = least_squares(residuals, theta0, method="trf", x_scale="jac")
        return res.x


VARIANTS = (
    Variant("V1", batch_context=False, vendor=False, vendor_overhead=False),
    Variant("V2", batch_context=True, vendor=False, vendor_overhead=False),
    Variant("V3", batch_context=True, vendor=True, vendor_overhead=True),
)


def errors(pred: np.ndarray, measured: np.ndarray) -> dict:
    """Median and 90th percentile absolute relative error, and median bias."""
    rel = np.abs(pred / measured - 1)
    return {"median": float(np.median(rel)), "p90": float(np.percentile(rel, 90)),
            "bias": float(np.exp(np.median(np.log(pred / measured))) - 1)}
