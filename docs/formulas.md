# Formulas of the roofline

## Where the formulas come from

| Formula in `roofline.py` | Source | Status |
|---|---|---|
| time = max(FLOPs / peak, bytes / bandwidth) | Williams, Waterman and Patterson (2008), and Eq. 1 of GenZ and of HeteroPanacea | Taken directly |
| 2 FLOP per weight per token, output head included, embedding lookup excluded | Kaplan et al. (2020), Table 1 and Eq. 2.2 | Taken directly |
| Decode attention, 4 x context x d_attn per layer per token | Hoffmann et al. (2022), Appendix F, which counts 2 x s^2 x d_attn for QK^T and the same for AV over a sequence of length s | Per-token form of their count |
| Prefill attention, 2 x layers x tokens^2 x d_attn | Half of the Hoffmann count, because the causal mask leaves half the pairs. It equals Kaplan's per-token 2 x n_ctx x d_attn summed over the prompt | Halving assumes the attention kernel skips masked pairs |
| Mean decode context, prompt + (output - 1) / 2 | Average of the cache lengths prompt, prompt + 1, ..., prompt + output - 1 over the decode steps. GenZ states that the TPOT of the i-th output token grows with prompt + i | Own derivation. Exact for the memory-bound step, because memory time is linear in context |
| Bytes per decode step, weights once plus the KV cache of every request | Vidur, which models decode attention by the KV cache fetched, and HeteroPanacea, which takes byte counts from the architecture | Standard accounting |

Three details are our own reading rather than a stated rule.

- **Kaplan's attention row.** It gives 2 x n_ctx x d_attn per token, half of the Hoffmann per-token figure. That is what averaging over a causal mask gives, but the paper does not say so.
- **Grouped-query attention.** Both papers predate it. FLOPs use the query heads (64 for Llama 3.3 70B, so d_attn = 8192), and the key-value heads (8 for Llama 3.3 70B) only shrink the KV cache.
- **Omitted terms.** Softmax, norms and activation functions are left out. Hoffmann counts the softmax at 3 x heads x s^2, which is small next to the matmuls.

For Llama 3.3 70B at 1,536 tokens of context, attention adds 4.03 GFLOP per decode token to the 139.0 GFLOP of the weights, about 2.8% of the total. The choice between these conventions barely moves decode and matters mainly for long prompts in prefill.

## Beyond the dense roofline

The table above covers the dense roofline in `roofline.py`, with Llama 3.3 70B as the worked example. The other models go through
`moe.py` and `calibrate.py`, which add the terms below. The paper's Equation 1 combines them.

| Term | Formula and code | Source or reasoning |
|---|---|---|
| Experts read per decode step | E (1 - (1 - k/E)^B) of E routed experts for B tokens, plus shared experts (`moe.experts_touched`) | Expected distinct experts under uniform, independent routing of each token |
| Latent attention (MLA) cache | One compressed latent per token and layer, held whole on every GPU under tensor parallelism (`moe._kv_split`) | SGLang v0.4 notes; data-parallel attention gives each GPU its share of the requests instead |
| Sliding-window layers | Cache and attention read capped at the window per request | Model configs |
| Linear attention and Mamba-2 layers | A fixed-size state per request, read and written each step, instead of a growing cache | Model configs; state in float32 as the engines keep it |
| Communication | Two all-reduces per layer (one with data-parallel attention), each 2 (n - 1) / n x S / B for n GPUs, S bytes and link bandwidth B (`roofline.allreduce_time`) | nccl-tests bus-bandwidth definition; best case |
| Prefill between decode steps | k = running batch / output length prefills land on each decode step, each of a whole prompt (`calibrate.v0_tpot`) | Each running request is prefilled once and then decodes for its output length |
| Running batch | min(concurrency, requests whose cache fits, the engine's cap); cache memory is the memory fraction of total memory less the weights, and with vLLM less a 2.2 GiB reserve for activations (`moe.max_batch_by_kv`) | vLLM and SGLang budget a fraction of total memory; TensorRT-LLM a fraction of what the weights leave |
| Roofline TPOT | max(t_c, t_m) + t_n for the decode step plus k times the same for a prefill, with no fitted term | The bound itself; Equation 1 with every efficiency 1 and no overhead |
| Calibrated roofline | Each time divided by a logistic efficiency in (0, 1), plus an overhead (Equation 1, `calibrate.Variant`) | Fitted by least squares on log TPOT |

Each matrix product with the weights runs at the dense peak the GPU publishes for the precision of the weights, or
for the next wider precision it supports, and products between activations run at the BF16 peak (`rules.peak`). The
learned methods read the BF16 peak as their compute feature (`rules.feature_peak`).
