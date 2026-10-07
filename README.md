# labari

One sub-1B model, four Nigerian languages (Hausa, Igbo, Nigerian Pidgin, Yoruba), two jobs on the
same news article: topic classification (one of seven labels) and headline generation. Built for
the Data Science Nigeria AI Bootcamp LLM Track — **DSN Bootcamp Hackathon 2026, LLM/Agent track**.
Final result: **4th place, 0.65589** on the completed private leaderboard.

The full plan — architecture, component specs, milestones, decision log, and rules — lives in
[`docs/SPEC.md`](docs/SPEC.md). The competition brief is in
[`docs/DSN_LLM_Track_Project_Brief.pdf`](docs/DSN_LLM_Track_Project_Brief.pdf). Kaggle-specific
setup notes are in [`docs/kaggle_bakeoff.md`](docs/kaggle_bakeoff.md).

Do not download MasakhaNEWS directly; use only the `train.csv`, `dev.csv`, `test.csv` files
provided on the competition's Kaggle page (see the rules in `docs/SPEC.md`, section 1.4).

## Architecture

The core design is a seam: **model adapters emit raw signals only** — a topic log-score array
per row, and a ranked list of headline candidates per row — and everything downstream of that is
plain, model-agnostic Python. No part of the data loading, post-processing, metrics, or
submission-writing code ever imports `torch`; a dedicated architecture test (`tests/test_architecture.py`)
enforces this by importing the core package with `torch` blocked.

```
src/labari/
  config.py          layered YAML config + dotted.key=value CLI overrides, strict type coercion
  constants.py        labels, column names, id suffixes, score weights
  text.py              Unicode/whitespace helpers
  data/                load & validate competition CSVs, locate the data dir (local or Kaggle),
                        synthetic data for fast offline tests, the data audit report
  models/               the adapter protocol + registry, seq2seq (AfriTeVa/mT5) and causal LM +
                        LoRA (Qwen family) adapters, language-aware training sampler
  tasks/                 model-input formatting, headline cleanup/filters, topic class-bias
                        tuning, MBR (Minimum Bayes Risk) candidate selection
  metrics/              pooled macro-F1, ROUGE-L (pluggable tokenizers), lazy BERTScore, the
                        merged score report
  submission/            the submission contract (schema, row count, validity) and CSV writer
  signals.py              read/write the per-split signal cache (topic scores + headline candidates)
  postprocess.py          tune/apply orchestration: class-bias tuning, length bounds, sequential
                        headline ablation (raw → cleaned → filtered → MBR → truncated)
  pipeline.py              stage orchestration: run_pipeline chains stages inside one run
                        directory, idempotent (skips a stage if its output already exists under
                        an unchanged config)
  cli/                     the `labari` command-line entry point
```

`notebooks/build_notebook.py` generates the graded Kaggle notebook straight from `src/`: each
module becomes its own `%%writefile` cell, so the notebook runs the exact same code as this repo
— no separate reimplementation to keep in sync. `notebooks/build_bakeoff_notebook.py` generates a
ready-to-import notebook for comparing candidate backbones on Kaggle.

## Pipeline stages

| Stage | What it does |
|---|---|
| `audit` | Reports real data stats (row counts, text/headline lengths, label balance) per language |
| `baseline` | A model-free floor (no adapter): majority-label topic guess, lead-sentence headline |
| `fit` | Trains the configured adapter on `train` (or `train` + `dev`, if configured) |
| `predict` | Scores dev/test topics and generates headline candidates, writes the signal cache |
| `tune` | Fits topic class-bias correction and picks the best headline post-processing recipe on dev |
| `apply` | Applies the tuned post-processing to dev and test predictions |
| `evaluate` | Computes the merged score report (macro-F1, ROUGE-L, BERTScore, GenScore, Final) |
| `submit` | Validates and writes `submission.csv` |

`labari run stages=fit,predict,tune,apply,evaluate,submit <config files> [overrides...]` chains any
subset of these inside one run directory; `resume=<run dir>` re-enters a previous run, skipping
any stage whose output already exists under an unchanged config. Each stage is also runnable
standalone (`labari fit ...`, `labari predict ...`, etc.) by pointing at a prior stage's output
(`model.checkpoint_path`, `signals_dir`, `post_params_path`, `predictions_dir`).

## Configuration

Config is layered YAML (`configs/base.yaml`, then a `configs/models/*.yaml` backbone file) plus
`dotted.key=value` command-line overrides, resolved into a frozen, typed `Config` dataclass tree
(`src/labari/config.py`). Every value is type-coerced on the way in (handling, for example,
PyYAML parsing `3e-4` as a string rather than a float), and `Config.__post_init__` validates
cross-field invariants.

## Setup

```
make setup         # core + dev dependencies
make setup-train   # adds torch, transformers, peft and friends
make test
make lint
make smoke         # a fast, model-free sanity check on synthetic data
```

## Running locally

```
# Model-free baseline, synthetic data (no download needed):
labari baseline configs/base.yaml data.synthetic=true

# A real backbone, smoke mode (fast, tiny subsample) against local data in data/raw/:
labari run stages=fit,predict,tune,apply,evaluate,submit \
  configs/base.yaml configs/models/afriteva_v2_base.yaml \
  data.derive_dev_from_train=true smoke=true smoke_rows=200
```

## Running on Kaggle

- `docs/kaggle_bakeoff.md` walks through comparing candidate backbones on a real T4 GPU.
- `notebooks/build_notebook.py <output.ipynb> <config files> [overrides...]` generates the final
  graded notebook for a specific backbone/config, self-contained (clones nothing — the whole
  package is embedded via `%%writefile` cells) and reproducible end to end on Kaggle.

## Testing

`pytest` (via `make test`) covers pure-function unit tests, a shared adapter conformance suite run
against tiny from-scratch models (no network needed), an architecture test proving the core
package never imports `torch`, integration tests running the whole pipeline on synthetic data, and
a real `nbclient` execution test that actually runs a generated notebook end to end.

## Results

Three backbones were compared (AfriTeVa V2 base, mT5-base, Qwen2.5-0.5B-Instruct + LoRA);
**AfriTeVa V2 base** (428,850,432 parameters, verified) won decisively and was used for the final
submission — held-out dev set: Macro-F1 0.903, ROUGE-L 0.346, BERTScore 0.864, Final score 0.754.
Final private leaderboard score: **0.65589** (4th place). See `docs/SPEC.md` section 15 for the
full decision log behind these choices.
