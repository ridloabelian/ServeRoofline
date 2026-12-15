# Examples

Worked examples of ServeRoofline, each with the command and the output it prints. The commands run from the root of
this repository, which holds the example files in `docs/examples/`. Times are milliseconds per output token (TPOT).
Examples marked "needs the Hugging Face Hub" read a model's `config.json` from the Hub; all others run offline.

## Compare GPUs before renting one

Suppose you want to serve IBM's Granite 4.2 8B and are choosing between an L40S and an A40.

    serveroofline predict ibm-granite/granite-4.2-8b l40s --concurrency 1,8,64

```text
Granite 4.2 8B on 1 x L40S, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          1        1             19.71      24.19
          8        8             21.85      28.22
         64       64             39.04      57.75
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
The correction hybrid was the more accurate there. One benchmark run on the target (--run) did better still.
```

    serveroofline predict ibm-granite/granite-4.2-8b a40 --concurrency 1,8,64

```text
Granite 4.2 8B on 1 x A40, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          1        1             24.51      27.23
          8        8             27.55      34.54
         64       64             51.84      85.75
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
The correction hybrid was the more accurate there. One benchmark run on the target (--run) did better still.
```

At 64 concurrent requests, the hybrid estimates 57.75 ms on the L40S and 85.75 ms on the A40.

## Reading the output

- The first line states the setting: the model, the GPUs, the weight precision, the engine, and the prompt and output
  lengths.
- `concurrency` is the number of requests the clients keep in flight. `running` is how many of them the server
  decodes at once, which the KV cache memory limits. When `running` is lower, the other requests wait.
- `roofline TPOT ms` is the roofline bound, from the GPU's bandwidth and compute, with no fitting. Measured TPOT is
  almost always slower.
- `hybrid ms` is the correction hybrid, which rescales the roofline TPOT by a correction learned from measured runs.
- The "Closest test" line names the test of the paper nearest to your setting, what that test checks, and each
  method's median error there. The next line says which estimate to use.

## When requests wait

With 8k-token prompts on an RTX 5090, the KV cache holds fewer requests.

    serveroofline predict Qwen/Qwen3-8B rtx5090 --isl 8192 --concurrency 8,64

```text
Qwen3-8B on 1 x RTX 5090, bf16, vllm, 8192/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          8        8             18.51      25.57
         64       10             21.03      28.32
Closest test: Batch 3 (45 runs), on GPUs absent from the hybrid's training data, with models in it. Median TPOT error there: correction hybrid 11.5%, roofline TPOT 17.6%, roofline TPOT with one run 5.5%.
The correction hybrid was the more accurate there. One benchmark run on the target (--run) did better still.
Warning: the KV cache holds about 10 of the 64 requests at once; the rest wait
```

TPOT is the time between tokens of a running request, so it stays close to its value at 10 requests, while each
waiting request starts later.

## Models

The models of ServeRoofline-Bench are built in and work offline; the README lists their repo ids. Any other model is
read from its `config.json`, by repo id or from a local file. Only that file is read, never the weights.

<!-- needs the Hugging Face Hub -->

    serveroofline predict Qwen/Qwen3-1.7B a40 --concurrency 1,64

```text
Qwen3-1.7B on 1 x A40, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          1        1              5.19       6.90
         64       64             20.77      29.79
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
The correction hybrid was the more accurate there. One benchmark run on the target (--run) did better still.
```

For a gated or private model, download its `config.json` with your credentials and pass the path, or the folder that
holds it. The repo id alone gives an error.

<!-- needs the Hugging Face Hub -->

    serveroofline predict meta-llama/Llama-3.2-3B-Instruct l4

```text
error: could not read https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/resolve/main/config.json (HTTP 401); check the repo id, or for a gated or private model, pass the path to its config.json instead
```

A model whose `architectures` entry the tool does not read gives an error that lists the supported ones.

<!-- needs the Hugging Face Hub -->

    serveroofline predict mistralai/Mistral-7B-Instruct-v0.3 l4

```text
error: Mistral-7B-Instruct-v0.3: architecture MistralForCausalLM is not modelled; supported architectures are GraniteForCausalLM, LlamaForCausalLM, Olmo3ForCausalLM, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration and NemotronHForCausalLM, without mixture-of-experts layers
```

## GPUs

`serveroofline gpus` lists the built-in GPUs with their figures, and whether each is in the hybrid's training data.
Any other GPU is described in a YAML file with the figures of its data sheet, such as the A10 in
`docs/examples/a10.yaml`.

```yaml
name: A10
memory_gb: 24
bandwidth_gb_s: 600
bf16_tflops: 125
link_gb_s: 64
vendor: nvidia
tflops: dense
```

The A10 has no FP8 units, so `fp8_tflops` is left out, and `link_gb_s` is the PCIe Gen4 x16 total. Check each figure
against the data sheet of your GPU.

<!-- needs the Hugging Face Hub -->

    serveroofline predict Qwen/Qwen3-1.7B docs/examples/a10.yaml --concurrency 1,8,64

```text
Qwen3-1.7B on 1 x A10, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          1        1              6.02       7.94
          8        8              8.04      11.59
         64       64             24.14      35.14
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
The correction hybrid was the more accurate there. One benchmark run on the target (--run) did better still.
```

This example also reads Qwen3-1.7B's `config.json` from the Hub.

## Precision, GPU count, engine and estimator

FP8 weights of a model in the training data, on one H100 SXM.

    serveroofline predict Qwen/Qwen3-32B h100 --precision fp8 --concurrency 8,64

```text
Qwen3-32B on 1 x H100 SXM, fp8, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          8        8             10.90      15.38
         64       64             18.78      26.76
Closest test: Batch 2 (258 runs), where this model and GPU were measured. Median TPOT error there: roofline TPOT 25.6%, roofline TPOT with one run 4.1%. This model and GPU are in the hybrid's training data, so the hybrid has no held-out error here.
The correction hybrid is preferred, since it was trained on this model and GPU.
```

Tensor parallelism across two L40S GPUs.

    serveroofline predict Qwen/Qwen3-32B l40s --gpus 2 --concurrency 16

```text
Qwen3-32B on 2 x L40S, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
         16       16             42.43      64.13
Closest test: Batch 4, two and four H100 SXM (20 runs), with models trained on one GPU, served on two and four. Median TPOT error there: correction hybrid 14.7%, roofline TPOT 40.8%, roofline TPOT with one run 6.2%.
The correction hybrid was the more accurate there. One benchmark run on the target (--run) did better still.
```

SGLang in place of vLLM.

    serveroofline predict Qwen/Qwen3-8B h100 --engine sglang --concurrency 8

```text
Qwen3-8B on 1 x H100 SXM, bf16, sglang, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          8        8              5.12       7.63
Closest test: Batch 5, SGLang (20 runs), an engine-controlled test, setups in the hybrid's training data served with SGLang. Median TPOT error there: correction hybrid 3.1%, roofline TPOT 29.3%, roofline TPOT with one run 4.2%. On two of this test's four models, SGLang runs within 8% of the vLLM runs the hybrid was trained on; on the other two, its median error is 5%.
The correction hybrid was the more accurate there.
Warning: running requests follow SGLang's memory rule, 0.85 of memory for weights and cache with no reserve, as in the paper; the start check tests that the weights and one request fit, but not SGLang's other start-up rules
```

The hybrid trained on InferenceX alone (`--estimator ix`), in place of the default trained with our runs as well.
Its error at the closest test shows why the default is preferred for a setting like this one.

    serveroofline predict ibm-granite/granite-4.2-8b a40 --estimator ix --concurrency 8

```text
Granite 4.2 8B on 1 x A40, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms
          8        8             27.55      51.77
Closest test: Batch 4, new model families (35 runs), where the InferenceX training data lacks A40, RTX PRO 4500; all models. Median TPOT error there: correction hybrid 55.5%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
The roofline TPOT was the more accurate there. One benchmark run on the target (--run) did better still.
```

## Calibrate with one run

One benchmark run on the target GPU rescales the roofline TPOT. The README gives the `vllm serve` and
`vllm bench serve` commands; `--save-result` writes the run's JSON. ServeRoofline reads its model, concurrency,
request counts, token totals and median TPOT. `docs/examples/run.json` holds these fields from our measured run of
Granite 4.2 8B on an A40, at 1k/1k and concurrency 8.

    serveroofline predict ibm-granite/granite-4.2-8b a40 --run docs/examples/run.json --concurrency 1,8,64

```text
Granite 4.2 8B on 1 x A40, bf16, vllm, 1024/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms  calibrated ms
          1        1             24.51      27.23          31.97
          8        8             27.55      34.54          35.92
         64       64             51.84      85.75          67.60
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
Calibrated by one run at concurrency 8: measured 35.92 ms, 1.30 x the roofline TPOT.
```

Our measurements at concurrency 1 and 64 were 31.62 and 75.77 ms. At concurrency 8 the calibrated estimate equals the
run by construction.

The same 1k/1k run calibrates other lengths when its own lengths are given with `--run-isl` and `--run-osl`.

    serveroofline predict ibm-granite/granite-4.2-8b a40 --isl 8192 --run docs/examples/run.json --run-isl 1024 --run-osl 1024 --concurrency 16,64

```text
Granite 4.2 8B on 1 x A40, bf16, vllm, 8192/1024 tokens
concurrency  running  roofline TPOT ms  hybrid ms  calibrated ms
         16       16             69.28      88.20          90.33
         64       18             74.93      95.39          97.70
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
Calibrated by one run at concurrency 8: measured 35.92 ms, 1.30 x the roofline TPOT.
Warning: the KV cache holds about 18 of the 64 requests at once; the rest wait
```

Our 8k/1k measurements were 88.20 ms at concurrency 16 and 100.30 ms at 64. Without the run's lengths, the run is
read at `--isl` and refused.

    serveroofline predict ibm-granite/granite-4.2-8b a40 --run docs/examples/run.json --isl 8192 --concurrency 8

```text
error: the run's mean prompt is 925 tokens, far from 0.9 x 8192; give the run's own lengths (--run-isl and --run-osl, or isl and osl in Python)
```

## Check that the model starts

`check` tests whether the weights and one request fit, and, for models with a fixed-size state per request, whether
vLLM can hold a state block for each sequence of `--max-num-seqs`.

    serveroofline check Qwen/Qwen3.5-9B rtx5090

```text
May not start: about 554 state blocks fit by this estimate, fewer than --max-num-seqs 1,024, and vLLM refuses to start; vLLM's own count can be lower, so set --max-num-seqs well below the estimate, or use more GPUs
Note: the checkpoint includes a vision encoder, which vLLM loads unless started with --language-model-only; its memory is not counted here, so fewer requests may fit.
```

    serveroofline check Qwen/Qwen3.5-9B rtx5090 --max-num-seqs 256

```text
Should start with --max-num-seqs 256 and the other assumed settings.
Note: the checkpoint includes a vision encoder, which vLLM loads unless started with --language-model-only; its memory is not counted here, so fewer requests may fit.
```

    serveroofline check Qwen/Qwen3-32B l4

```text
May not start: the weights need 61.0 GiB per GPU, which leaves no cache memory in the 20.2 GiB the server may use
```

## Errors

An unknown GPU name suggests a close match when there is one.

    serveroofline predict Qwen/Qwen3-8B h10

```text
error: unknown GPU 'h10'; did you mean h100? Run `serveroofline gpus` for the list, or describe the GPU in a YAML file.
```

    serveroofline predict Qwen/Qwen3-8B a10g

```text
error: unknown GPU 'a10g'. Run `serveroofline gpus` for the list, or describe the GPU in a YAML file.
```

    serveroofline predict Qwen/Qwen3-8B missing.yaml

```text
error: GPU file 'missing.yaml' not found; give its path from the current folder or in full
```

Without a connection, a model that is not built in cannot be read from the Hub, and the error says that built-in
models and a local `config.json` still work.

## Python

`predict` returns one `Estimate` per concurrency, with the fields of the table above, the preferred estimate as
`best_ms`, and the closest test as `reference`.

```python
import serveroofline as sr

estimates = sr.predict("ibm-granite/granite-4.2-8b", "l40s", concurrency=[1, 8, 64])
for e in estimates:
    print(e.concurrency, e.running, round(e.roofline_ms, 2), round(e.hybrid_ms, 2), e.preferred, round(e.best_ms, 2))
print(estimates[0].reference.describe())
```

```text
1 1 19.71 24.19 hybrid 24.19
8 8 21.85 28.22 hybrid 28.22
64 64 39.04 57.75 hybrid 57.75
Closest test: Batch 4, new model families (35 runs), with models and GPUs absent from the hybrid's training data. Median TPOT error there: correction hybrid 10.4%, roofline TPOT 25.3%, roofline TPOT with one run 3.8%.
```

A run read with `calibration` rescales every estimate, and the preferred estimate becomes the calibrated one.

```python
import serveroofline as sr

run = sr.calibration("docs/examples/run.json", "ibm-granite/granite-4.2-8b", "a40", isl=1024, osl=1024)
print(round(run.factor, 2))
for e in sr.predict("ibm-granite/granite-4.2-8b", "a40", concurrency=[1, 8, 64], calibration=run):
    print(e.concurrency, round(e.calibrated_ms, 2), e.preferred)
```

```text
1.3
1 31.97 calibrated
8 35.92 calibrated
64 67.6 calibrated
```

A GPU can be a dict with the keys of the YAML file. `as_dict()` gives one flat row per estimate, so
`pandas.DataFrame(rows)` or `polars.DataFrame(rows)` makes a table. `start_check` returns the reasons a server may not
start, and an empty list when it should start.

```python
import serveroofline as sr

a10 = {"name": "A10", "memory_gb": 24, "bandwidth_gb_s": 600, "bf16_tflops": 125, "link_gb_s": 64,
       "vendor": "nvidia", "tflops": "dense"}
rows = [e.as_dict() for e in sr.predict("Qwen/Qwen3-8B", a10, concurrency=[8, 64])]
for r in rows:
    print(r["concurrency"], r["running"], round(r["best_ms"], 2), r["preferred"], r["closest_test"])
print(sr.start_check("Qwen/Qwen3-8B", a10))
```

```text
8 8 36.09 hybrid Batch 3
64 21 45.64 hybrid Batch 3
[]
```

`serveroofline predict ... --json` prints the same fields as JSON, with the closest test as a nested object.
