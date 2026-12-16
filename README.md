# ServeRoofline

ServeRoofline estimates the median time per output token (TPOT) of a language model served with vLLM or SGLang on a
GPU, from the model's `config.json` and the GPU's data sheet. It gives two estimates for each concurrency.

- The roofline TPOT is a bound on the time of a decode step, from the GPU's memory bandwidth and compute, under
  uniform expert routing for mixture-of-experts models. Measured TPOT is almost always slower.
- The correction hybrid rescales the roofline TPOT by a gradient-boosted correction, learned from the public
  InferenceX benchmark runs and from batches 1 and 2 of our own measurements, ServeRoofline-Bench.

With one benchmark run on the target GPU, ServeRoofline rescales the roofline TPOT by that run. Each estimate names the
test of the paper closest to the target, what that test checks, and the median error each method had there.

## Install

Requires Python 3.11 or newer.

    pip install "git+https://github.com/ymoslem/ServeRoofline"

The package pins the exact library versions it was tested with, so install it in its own virtual environment rather
than beside a serving engine.

To reproduce the paper's results, follow [REPRODUCE.md](REPRODUCE.md), which sets up the pinned research
environment.

## Estimate latency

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

The model is a Hugging Face repo id or a local `config.json`, and the GPU a built-in name or a YAML file with its
data-sheet figures. `running` is how many requests the KV cache lets the server run at once. Supported models, GPUs and
options are in [docs/usage.md](docs/usage.md), and more examples in [docs/examples.md](docs/examples.md).

## Calibrate with one run

Serve the model on the target GPU and run one benchmark at 1k/1k tokens and concurrency 8, as in the paper.

    vllm serve MODEL --no-enable-prefix-caching --gpu-memory-utilization 0.9 --max-num-seqs 1024 \
      --max-num-batched-tokens 8192 --tensor-parallel-size 1
    vllm bench serve --model MODEL --dataset-name random --ignore-eos --random-input-len 922 \
      --random-output-len 922 --random-range-ratio 0.111 --max-concurrency 8 --num-prompts 72 \
      --save-result --result-filename run.json

These lengths draw prompts and outputs between 0.8 and 1.0 of 1k tokens, as our runs did, so the run counts as
1k/1k. Then pass the result to `predict`.

    serveroofline predict MODEL GPU --run run.json --concurrency 1,8,64

The run is read at `--isl` and `--osl` unless `--run-isl` and `--run-osl` give its own lengths, so give them when
predicting other lengths, for example `--isl 8192 --run-isl 1024 --run-osl 1024`.

The run may come from an SGLang server measured with `vllm bench serve`, and it may calibrate estimates for the other
engine (`--run-engine`).

## Python

    import serveroofline as sr

    # Estimates for Granite 4.2 8B on one A40
    for e in sr.predict("ibm-granite/granite-4.2-8b", "a40", concurrency=[1, 8, 64]):
        print(e.concurrency, round(e.best_ms, 2), e.preferred)

    # Calibrated by one run on the target GPU
    run = sr.calibration("run.json", "ibm-granite/granite-4.2-8b", "a40", isl=1024, osl=1024)
    estimates = sr.predict("ibm-granite/granite-4.2-8b", "a40", concurrency=[1, 8, 64], calibration=run)

Each estimate holds the roofline TPOT, the hybrid's estimate and, with a run, the calibrated one, in milliseconds,
with the preferred one as `best_ms`. `as_dict()` turns an estimate into one flat row for a table. More in
[docs/usage.md](docs/usage.md).

## Assumptions

Estimates assume the serving settings of the measurements behind the paper. These are vLLM or SGLang with prefix caching
off, 90% of GPU memory for weights and cache, a BF16 KV cache, up to 1,024 running sequences, no speculative decoding,
and tensor parallelism on one node. They also assume `vllm bench serve` with random prompts, whose mean lengths are
about 0.9 times `--isl` and `--osl`. Accuracy depends on how far a target is from the training data, as the closest
blind test shows; the paper's Results give the detail.

## Documentation

- [docs/usage.md](docs/usage.md): supported models and architectures, GPUs and the YAML file, every option, the closest
  test, the start check, the Python interface and the demo.
- [docs/examples.md](docs/examples.md): worked examples with their output.
- [REPRODUCE.md](REPRODUCE.md): reproducing the paper's results, the data sources and the repository layout.
- [The ServeRoofline datasets](https://hf.co/collections/ymoslem/serveroofline) on the Hugging Face Hub: our measured
  runs, the audited InferenceX settings and the predictions of every method.
- [docs/formulas.md](docs/formulas.md) and [docs/hardware_sources.md](docs/hardware_sources.md): where the formulas
  and the GPU figures come from.

## License

ServeRoofline code is released under the Apache License 2.0 (see `LICENSE`), and the ServeRoofline datasets under CC BY
4.0. InferenceX benchmark results as served on 28 October 2026, from SemiAnalysis's InferenceX project, are under the
Apache License 2.0.

## Citation

If you use ServeRoofline or its datasets, please cite the following paper.

```bibtex
@article{moslem2026serveroofline,
  title         = {Estimating {LLM} Serving Latency Near and Beyond the Training Data},
  author        = {Moslem, Yasmin and Kelleher, John D.},
  journal       = {arXiv preprint arXiv:2612.25078},
  year          = {2026},
  eprint        = {2612.25078},
  archivePrefix = {arXiv},
  primaryClass  = {cs.PF},
  url           = {https://arxiv.org/abs/2612.25078}
}
```
