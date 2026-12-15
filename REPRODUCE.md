# Reproducing the paper

This guide rebuilds the results of "Estimating LLM Serving Latency Near and Beyond the Training Data" from this
repository and the released datasets. Using the tool needs none of it; see [README.md](README.md).

## Environment

Install the pinned research environment in a fresh virtual environment, from a clone of this repository. The commands
below assume that environment is active and are run from the repository root.

    pip install -r requirements.lock
    pip install --no-deps -e .

## Where the data comes from

| Source | What it holds | How the code reads it |
|---|---|---|
| `data/` in this repository | Saved results, frozen estimators, splits and recipe audits | Directly, so the tests, the freeze check, the result checks and the tables run offline |
| [InferenceX](https://inferencex.semianalysis.com/) | The benchmark results the methods are trained and cross-validated on | Included as served on 28 October 2026 in `data/raw/2026-10-28/` (see the notice in `LICENSE`); `scripts/fetch_inferencex.py` fetches the current data |
| [ServeRoofline-InferenceX-Audit](https://hf.co/datasets/ymoslem/ServeRoofline-InferenceX-Audit) | Audited settings of those runs, with a hash of each measured value | Downloaded by `scripts/restore_measured.py`, which checks the snapshot's values against the hashes |
| [ServeRoofline-Predictions](https://hf.co/datasets/ymoslem/ServeRoofline-Predictions) | The predictions of every method on every scored run | Downloaded by `scripts/restore_measured.py` |
| [ServeRoofline-Bench](https://hf.co/datasets/ymoslem/ServeRoofline-Bench) | Our 866 measured runs, with the timing of every request | From a local copy, whose folder the scripts that score our runs take as an argument |

Result files that hold InferenceX measured values are included, and so are copies without those values,
`*_without_measured.csv`, which match the released ServeRoofline-Predictions.

## Rebuild the measured values

The result files can be rebuilt from the snapshot and the released datasets, which also checks every measured value
against its hash in ServeRoofline-InferenceX-Audit.

    pip install huggingface_hub==0.36.0
    python -I scripts/restore_measured.py
    python -I scripts/roofline_points.py data/raw/2026-10-28 data/results

`restore_measured.py` stops if any run is missing or differs from the paper's snapshot, and never overwrites an
existing result file. InferenceX is a live service: it keeps the latest run of each setting, so a new fetch with
`scripts/fetch_inferencex.py` can lack runs that were measured again later.

For the scripts that score our runs, download ServeRoofline-Bench.

    python -c "from huggingface_hub import snapshot_download; snapshot_download('ymoslem/ServeRoofline-Bench', repo_type='dataset', local_dir='ServeRoofline-Bench')"

## Check and rebuild the results

| Command | What it does |
|---|---|
| `python -m pytest` | Runs the tests |
| `python -m pytest tests/test_api.py` | Checks that the `serveroofline` command and the Python functions reproduce every scored prediction of batches 2 to 5, and the one-run errors of batch 5 |
| `scripts/verify_freeze.py` | Checks the code, frozen model, splits and snapshot against the hashes saved when the estimator was frozen |
| `scripts/check_results.py` | Re-derives the evaluation numbers from saved predictions, and tests the comparative claims. It fails without the post-hoc predictions from `scripts/eval_posthoc.py`, unless run with `--without-posthoc` |
| `scripts/paper_tables.py <output folder>` | Rebuilds the paper's 30 generated tables and 3 figures from the saved results, once the measured values are restored |
| `scripts/check_bench_dataset.py <ServeRoofline-Bench folder>` | Verifies the dataset's counts, and that each run's median follows from its requests |
| `scripts/score_bench.py`, `scripts/check_bench.py` | Reproduce the score of the frozen estimator on ServeRoofline-Bench, and its stall and capacity checks |
| `serveroofline predict ibm-granite/granite-4.2-8b a40 --concurrency 1,8,64` | Prints the three predictions for Granite 4.2 8B on the A40 that batch 4 scored |

## Rerun the evaluation

| Command | What it does |
|---|---|
| `scripts/eval_run.py` | Reruns the nested cross-validation, and writes to a new folder through `EVAL_OUT` |
| `scripts/eval_posthoc.py` | Adds the hierarchical model and the conformal intervals |
| `scripts/freeze_final.py` | Fits the final estimator on all usable runs |
| `scripts/share_bins.py <new file>` | Counts of runs per 5% band of the share of the bound, for Figure 1 and the demo; it writes counts only |
| `scripts/eval_throughput.py <ServeRoofline-Bench folder> <ServeRoofline-Predictions folder> <ServeRoofline-InferenceX-Audit folder> <new folder>` | Scores output throughput per GPU derived from each method's predicted TPOT, in cross-validation and the blind tests |

Each script states its inputs and usage at its top. Scripts never overwrite an existing results file.

## Notes

- Predictions released for InferenceX runs include some computed from InferenceX measurements, such as bandwidth
  scaling and the estimates rescaled by one measured run.
- `score_bench.py` scores batch 1 from a copy of ServeRoofline-Bench. The other scoring scripts read the raw run
  folders of our measurements, which are not released: `score_new.py` (batch 1 at 1k/8k, and batch 2 before its
  baselines were added), `score_second_test.py` (batch 2), `score_confirmatory.py` (batch 3), `score_batch4.py`,
  `score_batch5.py`, and the scripts that retrain with batches 1 and 2 (`freeze_retrained.py`, `retrain_splits.py`,
  `retrain_ix_levels.py`). ServeRoofline-Bench holds the same runs, and the outputs of these scripts are saved in
  `data/results/`.
- `check_dataset_section.py` checks the paper's dataset section against the released datasets, and takes the
  paper's LaTeX source as its first argument.
- Source comments also name local evidence folders that are not stored here: `data/raw/engine_sources`,
  `data/raw/model_configs`, `data/raw/inferencex_recipes`, `data/raw/gpu_memory`, `data/raw/server_logs_qwen` and
  `data/raw/wattcounts`. They hold third-party files, and `scripts/fetch_recipes.py` restores the recipes.

## Data

The tool needs no data beyond the package: its frozen estimators ship with it, and it reads model configurations from
the Hugging Face Hub. The paper's evaluation draws on four sources.

| Source | Contents |
|---|---|
| [InferenceX](https://inferencex.semianalysis.com/) | The public benchmark runs used for training and cross-validation, as saved on 2026-10-28 |
| [ServeRoofline-InferenceX-Audit](https://hf.co/datasets/ymoslem/ServeRoofline-InferenceX-Audit) | Audited settings for those runs, with a hash of each measured value |
| [ServeRoofline-Bench](https://hf.co/datasets/ymoslem/ServeRoofline-Bench) | Our 866 measured runs on eleven GPUs from two vendors, in five batches, with train and test splits |
| [ServeRoofline-Predictions](https://hf.co/datasets/ymoslem/ServeRoofline-Predictions) | The predictions of every method on every scored run |

The InferenceX snapshot of 28 October 2026 is included, as the notice in `LICENSE` describes. The ServeRoofline
datasets hold no InferenceX measured values; the sections above explain how to rebuild them.

Serving settings in `src/serveroofline/` and recipe lines quoted in `data/audit/` come from the InferenceX recipes, which are
under Apache-2.0. Thanks to its authors for making them public.

The Watt Counts runs scored in `data/results/wattcounts/` are the subset that WattGPU's repository
(github.com/maufadel/wattgpu) releases under Apache-2.0.

## Layout

| Path | Contents |
|---|---|
| `src/serveroofline/api.py`, `cli.py` | The `predict`, `calibration` and `start_check` functions and the `serveroofline` command |
| `src/serveroofline/estimators/` | The two frozen correction hybrids, the blind-test errors the tool reports, and saved model configs |
| `src/serveroofline/` | The roofline, calibration, GPU and model specifications, and serving settings traced from recipes |
| `app/` | The demo |
| `scripts/` | Data fetching, evaluation and checks |
| `data/frozen/final/` | The frozen correction hybrid, its roofline parameters and file hashes |
| `data/splits/` | Assignment of runs to groups |
| `data/audit/` | Recipe audits and the account of every snapshot row |
| `data/raw/server_logs_*/` | Cache capacities reported by engines in InferenceX server logs |
| `data/results/` | Saved results, with copies without InferenceX measured values as `*_without_measured.csv` |
| `data/raw/2026-10-28/` | The InferenceX snapshot the methods were trained on |
| `docs/` | Usage guide, worked examples and their example files, formula sources and hardware sources |
