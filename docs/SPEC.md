# Labari: DSN LLM Track Project Specification

Version 0.1 (draft for review) | 2026-09-20
Author: Dimeji

This document is the single source of truth for the plan. It covers what we are building, why, how the pieces fit, what every component must do, how we test it, and in what order we build it. It contains interfaces and behaviour, not implementation code. Implementation is reviewed against this spec, with each milestone approved before moving to the next.

Contents

1. Goal, scoring and rules
2. Working agreement
3. Environments (MacBook Pro M1 Max and Kaggle)
4. Architecture
5. Repository layout and conventions
6. Configuration
7. Component specifications
8. The post-processing layer in detail
9. Modelling plan
10. Evaluation and reporting
11. The notebook
12. Testing strategy
13. Milestones
14. Risks and open questions
15. Decision log
16. Appendices

## 1. Goal, scoring and rules

### 1.1 The competition in brief

Track: LLM / Agent. Competition: Multilingual Topic Generation for Nigerian Languages (Data Science Nigeria AI Bootcamp, on Kaggle). One sub-1B model does two jobs on the same news article, in Hausa, Igbo, Nigerian Pidgin and Yoruba, all scored together.

* Task A, topic classification: output exactly one of 7 lowercase labels: business, entertainment, health, politics, religion, sports, technology. Metric: macro-F1 pooled over all four languages and all 7 labels.
* Task B, headline generation: output a concise headline in the article's language. Metric: GenScore.
* Two submissions: (1) `submission.csv` to the Kaggle leaderboard, (2) the notebook that produced it, made public or shared with the organisers, graded by re-running it top to bottom.

### 1.2 Score formulas

```
Final    = 0.5 * MacroF1 + 0.5 * GenScore
GenScore = 0.5 * ROUGE_L_F1 + 0.5 * BERTScore_F1
```

Tie-breaks, in order: higher pooled macro-F1, smaller parameter count, shorter total notebook runtime.

A weak attempt at both tasks beats a strong attempt at one, because a missing task scores zero in the merge.

### 1.3 Data

Files (provided on the Kaggle page, do not download MasakhaNEWS yourself): `train.csv` and `dev.csv` have columns `id, language, text, headline, label`; `test.csv` has `id, language, text`.

| Language | Train | Dev | Test |
|---|---|---|---|
| Hausa | 2,219 | 317 | 637 |
| Igbo | 1,356 | 194 | 390 |
| Nigerian Pidgin | 1,060 | 152 | 305 |
| Yoruba | 1,433 | 206 | 411 |
| All four | 6,068 | 869 | 1,743 |

Hausa is about 37 percent of the test set. Pooled scoring means larger languages weigh more, so do not over-rebalance in favour of small languages.

**M2 correction**: the actual Kaggle download (`dsn-bootcamp-hackathon-2026-llm-agent-track.zip`) contains only `train.csv` (6,068 rows, matching the "All four" row above exactly) and `test.csv` (1,743 rows, also matching) — there is no separate `dev.csv`. Real column names also differ from the above: `train.csv` is `category, headline, text, url, id, split, lang` and `test.csv` is `id, lang, text` (`category`↔`label`, `lang`↔`language`; `url` and `split` are unused, `split` is constant `"train"` for every row). We derive our own dev set from `train.csv` via a language+label stratified split (`data.derive_dev_from_train`, `data.dev_fraction`), rather than reading a provided one. See D15-D18 in the decision log.

### 1.4 Rules and what each one forces in the design

| # | Rule (from the brief) | Design consequence |
|---|---|---|
| 1 | Scored model under 1B parameters | Every adapter reports `num_parameters()`. The pipeline asserts the count is below 1,000,000,000 and prints it. |
| 2 | State the parameter count in the notebook | The model card cell is filled programmatically from the adapter, never typed by hand. |
| 3 | Every prediction comes from the sub-1B model run inside the notebook | No ensembles with hosted models. A larger model may appear only in a clearly separate comparison cell that never feeds `submission.csv`. |
| 4 | Free Colab T4 or Kaggle (1x or 2x T4) | Precision policy avoids fp16 for T5-family models, no bf16 assumptions, runtime budget tracked per stage (section 9.7). |
| 5 | All training and inference in one notebook, no external checkpoints | The notebook trains from scratch on every run. Checkpoints trained on the M1 are never uploaded. |
| 6 | Graders re-run the notebook and it must reproduce the submitted CSV | The submitted CSV comes from a full Kaggle run of the final notebook. Seeds fixed, deterministic decoding, reproducibility check (section 9.6). |
| 7 | LoRA expected, full fine-tuning fine if it fits | Adapter config supports both. |
| 8 | One model for all four languages | Language is an input prefix, not a model switch. |
| 9 | Both tasks for every test row, no blanks | Submission validator plus never-blank fallbacks in post-processing. |
| 10 | Do not recover test labels from the original MasakhaNEWS release | Never download or use MasakhaNEWS. Documented in the README. |
| 11 | External unlabelled text allowed if cited | Out of scope for the first pass. Revisit only if time remains. |

### 1.5 Definition of done (mirrors the brief's checklist)

* Notebook runs top to bottom without errors inside the GPU budget.
* `submission.csv` written, exactly 2 rows per test row plus header, no blank predictions.
* Notebook is public or shared and regenerates that exact CSV.
* All four languages and both tasks are predicted for every row of `test.csv`.
* Model under 1B parameters, count stated.
* All training done in this one notebook, no external checkpoints.
* Merged-score table with both components, baseline next to final, per-language breakdown underneath.
* Model card line (backbone, parameters, fine-tuning method, total runtime) and 5 to 8 sentences of discussion.

## 2. Working agreement

* Dimeji sets direction, reviews and approves changes, and makes the calls only a project owner can make (deadlines, external accounts, what to submit). Specs are refined, work is reviewed critically, design and correctness problems are found, and experiments are planned as part of the same process.
* Each milestone follows the same loop: spec (this document, refined) then build then review then adjust the plan from what real data shows.
* At each review checkpoint: the files changed, the test output, and any questions or surprises are reviewed against the contracts in this document -- interface adherence, edge cases, test quality, naming, hidden coupling, and simplicity -- before deciding whether to proceed.
* A milestone is done when its acceptance criteria (section 13) pass, tests are green and lint is clean.
* This spec changes when the plan changes. Every change is logged in the decision log (section 15).

## 3. Environments

### 3.1 Two places, two jobs

| | Local: MacBook Pro M1 Max | Kaggle: 1x or 2x T4 |
|---|---|---|
| Purpose | Development, unit tests, smoke runs, small experiments, notebook build | Real experiments, bake-off, the final graded run |
| Accelerator | Apple GPU via PyTorch MPS, or CPU | CUDA (T4, 16 GB each) |
| Produces the submitted CSV | Never | Always |
| Internet | Yes | Depends on the notebook setting. Confirm for the graders (open question Q4) |

### 3.2 M1 Max specifics

* PyTorch uses the MPS backend on Apple silicon. Check availability at setup with the device check in milestone M0.
* Unified memory is shared between CPU, GPU and the OS. Watch total usage. If a run runs out of memory, lower the batch size first.
* No CUDA-only tooling: no bitsandbytes (so no 4-bit quantisation locally, which is irrelevant for sub-1B models), no flash-attention, no xformers.
* Some operations may be missing on MPS. Setting the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` lets those ops fall back to CPU. Treat any fallback warning as a performance note, not an error.
* Avoid 64-bit float tensors on MPS. Keep model math in float32.
* Data loader workers: use 0 on macOS (process start method differences make more workers slower or flaky).
* Deterministic-algorithm flags are applied only on CUDA. Do not enable them on MPS.
* Results on MPS and CUDA are not bit-identical. This is why the local machine never produces the submitted CSV, and why comparisons between backbones are only trusted when run on the same device with the same settings.
* Full fine-tuning of a 110M-parameter seq2seq model on a small subset is comfortable locally. Full fine-tuning of a 580M model, or any decoder LLM, is slow locally. Do those on Kaggle.

### 3.3 Device and precision policy

One function chooses the device: CUDA if available, else MPS, else CPU, overridable by the `device` config key.

| Model family | Device | Precision |
|---|---|---|
| T5-family (AfriTeVa V2, mT5) | T4 | float32 (T5 models are prone to fp16 overflow and T4 has no bf16) |
| T5-family | M1 | float32 |
| Decoder LLM with LoRA (Qwen) | T4 | float16 with a gradient scaler, after a stability test |
| Decoder LLM with LoRA | M1 | float32 for local smoke runs |

### 3.4 Tooling

* Python 3.10 or newer (Kaggle runs a newer Python, pin nothing tighter than 3.10).
* `uv` for environments and dependency locking (installable on macOS through Homebrew).
* `ruff` for lint and format, `pytest` for tests, `pre-commit` to run ruff before each commit.
* Makefile targets hide the flags: `make setup` (core and dev), `make setup-train` (adds torch, transformers, peft and friends), `make test`, `make lint`, `make smoke`.

## 4. Architecture

### 4.1 Layers and data flow

```
                ┌───────────────────────────┐
                │        Data layer         │   pure Python
                │  validated train/dev/test │
                └─────────────┬─────────────┘
                              │
                              ▼
                ┌───────────────────────────┐
                │     Backbone adapter      │   needs torch (and a GPU for real runs)
                │  label scores, n-best     │
                └─────────────┬─────────────┘
                              │     (the seam: raw signals only)
                              ▼
                ┌───────────────────────────┐
                │      Signal cache         │   files on disk per run
                └─────────────┬─────────────┘
                              │
                              ▼
                ┌───────────────────────────┐
                │      Post-processing      │   pure Python
                │ topic bias, MBR, fallback │
                └──────┬─────────────┬──────┘
                       │             │
                       ▼             ▼
               ┌─────────────┐  ┌──────────────┐
               │ Evaluate on │  │  Submission  │   pure Python
               │     dev     │  │ build+verify │
               └─────────────┘  └──────────────┘
```

### 4.2 The seam

The adapter is the only model-specific component. It emits raw signals, never final answers:

* Topic signal: an array of shape (n, 7) of log-scores, columns in the fixed `LABELS` order.
* Headline signal: for each input, a ranked list (best first) of candidate headlines.

Everything after the seam is model-agnostic. This buys three things: post-processing can be tuned on cached dev signals without retraining; backbones are swapped by config; and everything except the adapter runs and tests on a laptop with no GPU.

### 4.3 Rules that keep the architecture honest

1. Dependency rule: modules outside `models/` never import torch or transformers at import time. Enforced by an architecture test (section 12).
2. Dependencies point one way: `constants` and `text` at the bottom; then `config`; then `data`, `metrics`, `tasks`; then `models`, `submission`; then `pipeline` and `cli` on top. No cycles.
3. The post-processing layer reads only the signal cache and the tuned-parameter file. It never touches a model.
4. Dev labels are used only to tune post-processing parameters and to report metrics. Test has no labels, and the apply step cannot require them.
5. Every stage writes its outputs into the run directory and can be re-run alone from those files.
6. Nothing prints from library code. Only the CLI prints. Library code uses the standard `logging` module.

### 4.4 Stage graph

```
audit
baseline (majority topic + lead headline)
fit            train the adapter (train, optionally train+dev)
predict        adapter to signals for dev and test (writes the signal cache)
tune           dev signals + dev truth to post-processing parameters
apply          any signals + parameters to predictions
evaluate       dev predictions + dev truth to the score report
submit         test predictions to submission.csv, validated
```

`fit` and `predict` are the only GPU stages.

## 5. Repository layout and conventions

```
labari/
  pyproject.toml            uv project, extras: train, eval; dev group
  Makefile                  setup, setup-train, test, lint, smoke
  README.md
  .pre-commit-config.yaml
  .gitignore                data/, runs/, checkpoints, caches
  configs/
    base.yaml               shared defaults
    models/                 one file per backbone
  docs/
    SPEC.md                 this document
  src/labari/
    constants.py            labels, column names, id suffixes, score weights
    text.py                 whitespace and Unicode helpers
    config.py               typed config, layering, overrides
    data/
      loading.py            read and validate CSVs, smoke subsampling
      locate.py             find the data directory (local or Kaggle)
      synthetic.py          generated stand-in dataset
      audit.py              audit report, tokenizer round-trip check
    metrics/
      classification.py     macro-F1, accuracy
      rouge.py              ROUGE-L with pluggable tokenizers
      bertscore.py          lazy BERTScore wrapper
      report.py             merged score report
    tasks/
      formatting.py         model input formatting
      topic.py              topic decision, class-bias tuning
      headline.py           headline cleanup, filters, lead fallback
      mbr.py                MBR selection
    models/
      base.py               adapter protocol
      registry.py           name to factory
      seq2seq.py            AfriTeVa and mT5 adapter
      causal_lora.py        decoder LLM with LoRA adapter
      sampling.py           language-aware training sampler
    signals.py              read and write the signal cache
    postprocess.py          tune/apply orchestration: class-bias, length bounds, headline ablation (D21)
    pipeline.py             stage orchestration
    submission/
      builder.py            build and write the CSV
      validator.py          the submission contract
    utils/
      seed.py, timing.py, runs.py, device.py
    cli/main.py             the `labari` command
  tests/
  notebooks/
    build_notebook.py       generates the graded notebook from src/
```

Conventions:

* Type hints everywhere. Frozen dataclasses for config and value objects. Pure functions in core modules.
* Custom exceptions: `ConfigError`, `DataError`, `SubmissionError`. Error messages state what was expected, what was found, and where.
* No global mutable state. Randomness only through seeded generators or the single seed utility.
* Every public function has a docstring stating its contract (inputs, outputs, edge cases).
* Names in the config, CLI and files use snake_case. Language values are treated as opaque strings from the data (never hard-coded).

## 6. Configuration

Layered YAML: `base.yaml`, then a model file, then command-line overrides written as `dotted.key=value`. Later layers win. Unknown keys, wrong types and invalid combinations raise `ConfigError` with the key path. Every run writes the fully resolved config into its run directory.

Implementation notes: PyYAML reads `3e-4` as a string, so numeric coercion from strings must be supported. Booleans must be real booleans (reject `"yes"`). Constraints are checked when the config object is created.

| Key | Type / default | Notes |
|---|---|---|
| `run_name` | str, "experiment" | Used in the run directory name |
| `seed` | int, 42 | Single seed for everything |
| `smoke` | bool, false | Shrinks all splits (section 7.1) |
| `smoke_rows` | int, 64 | Approximate train rows in smoke mode |
| `runs_dir` | str, "runs" | |
| `device` | auto, cuda, mps, cpu; default auto | |
| `data.data_dir` | str, "data/raw" | Overridden by `locate` on Kaggle |
| `data.train_file`, `dev_file`, `test_file` | str | train.csv, dev.csv, test.csv |
| `data.synthetic` | bool, false | Generate and use the synthetic dataset |
| `data.derive_dev_from_train` | bool, false | The real Kaggle download has no dev.csv; when true, dev is carved out of train via a language+label stratified split (`dev_file` is then ignored) |
| `data.dev_fraction` | float, 0.15 | Fraction of train held out as dev when `derive_dev_from_train` is true |
| `model.adapter` | seq2seq or causal_lora | Registry key |
| `model.hf_id` | str | Hub id of the backbone |
| `model.max_source_tokens` | int, 768 | Article truncation. Raised from an initial guess of 512 after the M2 audit of real data showed median article length of ~300-360 words per language before tokenization |
| `model.max_target_tokens` | int, 48 | Headline truncation |
| `model.precision` | fp32, fp16, bf16; default fp32 | See section 3.3 |
| `model.lora.enabled`, `r`, `alpha`, `dropout`, `target_modules` | bool, int, int, float, list | LoRA settings |
| `train.epochs` | int, 3 | |
| `train.learning_rate` | float, 3e-4 | |
| `train.batch_size`, `grad_accum_steps` | int, 8 and 4 | |
| `train.warmup_ratio`, `weight_decay` | float, 0.05 and 0.01 | |
| `train.optimizer` | adamw or adafactor | |
| `train.language_sampling_alpha` | float, 1.0 | 1.0 keeps the natural mix, below 1 upsamples small languages |
| `train.train_on_dev` | bool, false | Final run only |
| `train.topic_loss_weight` | float, 1.0 | Relative weight of topic examples (tunable) |
| `decode.num_beams` | int, 4 | |
| `decode.max_new_tokens` | int, 32 | |
| `decode.length_penalty` | float, 1.0 | |
| `decode.no_repeat_ngram_size` | int, 3 | |
| `decode.num_return_sequences` | int, 1 | Must not exceed `num_beams` |
| `post.topic.bias_enabled` | bool, true | |
| `post.topic.grid_limit`, `grid_step` | float, 1.5 and 0.25 | Search grid for class bias |
| `post.topic.passes`, `shrink` | int, float: 2 and 1.0 | |
| `post.topic.cv_folds`, `min_fold_wins` | int: 5 and 4 | Overfitting guard (section 8.2) |
| `post.headline.strip_task_prefix` | bool, true | |
| `post.headline.drop_degenerate` | bool, true | |
| `post.headline.length_quantiles` | pair, [0.01, 0.99] | Per-language word bounds from train headlines |
| `post.headline.mbr.enabled` | bool, false | Needs `decode.num_return_sequences` of at least 2 |
| `post.headline.mbr.tokenizer` | str, "unicode_word" | Utility tokenizer |
| `post.headline.truncate_words` | int or null, null | Tuned on dev |
| `post.headline.fallback_max_words`, `fallback_min_words` | int: 12 and 4 | Lead-sentence fallback |
| `post.headline.unicode_form` | NFC, NFD or null; default null | Only set from audit evidence |
| `eval.rouge_tokenizers` | list, [rouge_default, unicode_word] | First one is primary |
| `eval.bertscore_model` | str, "xlm-roberta-base" | Local proxy backbone |
| `eval.bertscore_batch_size` | int, 32 | |

## 7. Component specifications

Each component lists purpose, interface, rules and tests. "Tests" are the acceptance tests Dimeji writes with the component.

### 7.1 Data layer

Purpose: turn the competition CSVs into validated dataframes, and give us a fast smoke mode.

Interface

| Function | Inputs | Returns |
|---|---|---|
| `read_split(path, columns)` | file path, expected column names | validated dataframe, only expected columns, in order |
| `load_splits(data_config)` | data config | container with `train`, `dev`, `test` |
| `locate_data_dir(candidates)` | list of candidate roots | first directory containing all three CSVs |
| `subsample_stratified(df, n, seed)` | dataframe, target size, seed | about n rows, proportional per language, original order kept |
| `apply_smoke(splits, config)` | splits, config | same splits when smoke is off; shrunken when on |
| `write_synthetic_dataset(dir, seed, sizes)` | output dir | writes train, dev, test CSVs, all four languages |

Rules for `read_split`

* Read every column as a string with NA parsing disabled. A headline that is literally "NA" or "None" must stay a string.
* Strip whitespace on `id` and `language`. Strip and lowercase `label`. Do not modify `text` or `headline`.
* Raise `DataError` for: missing file, missing column, any empty required value (list a few offending ids), duplicate ids, labels outside the 7 known labels.
* Return only the expected columns, in the expected order, with a fresh index.

Rules for `locate_data_dir`

* Candidate roots include `data/raw`, `/kaggle/input/*` and the working directory. The Kaggle competition slug is not hard-coded.
* Error message lists every path searched.

Smoke mode

* Shrinks train to about `smoke_rows`, dev and test to about half of that (minimum 8), stratified by language, deterministic per seed.
* Any output produced in smoke mode is marked as partial in its run metadata. A smoke submission must not validate against the full test file, and the CLI prints a warning that it must not be uploaded.

Synthetic data

* Four languages with realistic id prefixes (`hau`, `ibo`, `pcm`, `yor`), texts that include diacritics and hooked letters, a label-specific keyword in each text so a model can learn something, headlines derived from the article opening. Deterministic per seed.

Audit (`audit_splits`, `format_audit`, `tokenizer_roundtrip_report`)

Every number must feed a decision.

| Audit output | Decision it informs |
|---|---|
| Rows and labels per language, per split | Class weights, language sampling alpha, rare-class risk |
| Text length in words (p50, p90, p99, max) per language | `max_source_tokens`, batch sizing |
| Headline length in words per language | `max_new_tokens`, length bounds, lead-baseline length |
| Share of headline tokens found in the first 60 words of the article | How extractive headlines are, value of the lead baseline, value of copy-friendly decoding |
| Duplicate texts within and across splits | Leakage, dev reliability |
| Share of strings already in Unicode NFC (text and headline) | Whether to normalise predictions (`post.headline.unicode_form`) |
| Tokenizer round-trip: share of headlines that change after encode then decode, and the characters lost | Backbone viability per language, the ceiling on ROUGE and BERTScore |

The round-trip check takes `encode` and `decode` callables so it works for any tokenizer, and reports the changed share, the ten most frequently lost characters, and a few examples.

Tests: NA-like strings survive; each `DataError` case; label normalisation; subsample proportionality and determinism; smoke on and off; audit report is JSON-serialisable; round-trip check on a fake ASCII-only tokenizer finds lost characters; `locate_data_dir` with fake directory trees.

### 7.2 Text utilities

* `collapse_whitespace(text)`: any whitespace run (including newlines) becomes one space, trimmed.
* `normalize_text(text, form)`: Unicode-normalise then collapse whitespace.

Tests: idempotence, newlines and tabs, empty string, combining marks preserved.

### 7.3 Metrics

Purpose: reproduce the competition metric as closely as we can, and be explicit about where we cannot.

Classification

* `pooled_macro_f1(y_true, y_pred, labels=LABELS)`: macro-F1 over all 7 labels; a label with no support and no predictions counts as zero (matches "all 7 labels").
* `language_macro_f1(y_true, y_pred)`: macro-F1 over labels present in that subset; informational only.
* `accuracy(y_true, y_pred)`.

ROUGE-L F1 (own implementation, so the tokenizer is pluggable)

* LCS by dynamic programming. Precision is LCS over prediction length, recall is LCS over reference length, F1 is their harmonic mean. Empty prediction or reference gives 0.
* Three tokenizers:

| Name | Behaviour |
|---|---|
| `rouge_default` | Exact replica of the default `rouge-score` tokenizer: lowercase, replace every run of characters outside a to z and 0 to 9 with a space, split. Diacritics and hooked letters act as word breaks. |
| `whitespace` | Normalise to NFC, lowercase, split on whitespace, trim leading and trailing punctuation and symbols (by Unicode category). |
| `unicode_word` | Normalise to NFC, lowercase, find runs of Unicode word characters plus combining marks (U+0300 to U+036F), so tone marks stay inside their word. |

* We do not know which tokenizer the organisers use (open question Q2). We always report at least `rouge_default` and `unicode_word`. Only trust an improvement that holds under both.

BERTScore

* Thin wrapper around the `bert-score` package, imported lazily (optional `eval` extra). Parameters: backbone name, batch size, device. Returns a per-example F1 list. Empty predictions are replaced by a placeholder token before scoring so the library does not fail.
* The organisers' backbone is unknown ("a multilingual backbone", Q3). Compare `xlm-roberta-base` and `bert-base-multilingual-cased` locally before trusting small differences. No baseline rescaling unless we learn the organisers use it.

Report (`evaluate_predictions`)

* Inputs: labelled frame, predicted topics, predicted headlines, ROUGE tokenizer names, optional BERTScore function.
* Output (`ScoreReport`, JSON-serialisable): `n`, `primary_tokenizer`, `macro_f1`, `accuracy`, `rouge_l` (per tokenizer), `bertscore`, `gen_score`, `final_score`, per-tokenizer `gen_score` and `final_score`, and a `per_language` table (n, macro-F1, accuracy, ROUGE-L, BERTScore, GenScore, Final).
* ROUGE-L and BERTScore pooled values are means of per-example F1 (assumption, verify against the leaderboard behaviour).
* Never invent numbers: with no BERTScore function, `bertscore`, `gen_score` and `final_score` are `None`, and the markdown rendering shows "n/a".
* Length mismatch between truth and predictions raises `ValueError`.
* `to_markdown()` renders the pooled row plus one row per language, then the per-tokenizer lines.

Tests: hand-computed ROUGE cases (identical, partial overlap giving 0.8 for "a b" vs "a c b", empty, disjoint); cross-check of `rouge_default` against the `rouge-score` package on English pairs; diacritics test (default tokenizer reduces a Yoruba word with dot-below vowels and tone marks to a single letter, `unicode_word` keeps the word intact); pooled macro-F1 counts absent labels as zero; perfect predictions with a fake BERTScore function give Final 1.0; arithmetic check of the merge (for example BERTScore 0.5 and perfect ROUGE and F1 give Final 0.875); `None` behaviour without BERTScore; length mismatch.

### 7.4 Model input formatting

* `format_source(task, language, text)`: returns `"{task} {language}: {text}"` with whitespace collapsed. `task` is `topic` or `headline`; anything else raises.
* Targets: for `topic`, the target string is the label itself; for `headline`, the reference headline.
* Decoder LLM adapters wrap this in their own prompt template, but always derive it from this function so task and language cues stay consistent.

Tests: prefix format, whitespace collapse, invalid task.

### 7.5 Models

#### Adapter protocol

| Member | Contract |
|---|---|
| `name` | Human-readable name for reports |
| `num_parameters()` | Total parameters of the scored model as loaded (also report trainable parameters when LoRA is used) |
| `fit(train, dev=None)` | Train on both tasks. `dev` is for monitoring only (loss logging), never for gradient updates |
| `score_topics(texts, languages)` | Array (n, 7) of finite log-scores in `LABELS` order |
| `generate_headlines(texts, languages, decode)` | List of n lists, each of 1 to `num_return_sequences` candidates, ranked best first |
| `save(path)`, `load(path)` | Persist and restore (LoRA: adapter weights only) |

Conformance contract (one shared test suite that every adapter must pass, using a tiny model so it runs offline):

* Shapes and column order; scores finite; rows independent of batch composition (same input, same output within a small tolerance regardless of batch size).
* Determinism: two calls with identical inputs and weights return identical outputs.
* Candidates are ranked and non-degenerate lists (length between 1 and k); empty and very long inputs do not raise.
* `fit` followed by `save` and `load` reproduces predictions.

Registry: `register_adapter(name)` decorator, `create_adapter(model_config, seed)`. Duplicate registration raises; unknown name lists the registered names.

#### Seq2seq adapter (AfriTeVa V2 base, mT5-base)

* Training data: each labelled row yields two examples, one per task, formatted with `format_source`. Topic target is the label string. One epoch therefore sees 2N examples.
* Batching: sort by length within buckets to cut padding; truncate to `max_source_tokens` and `max_target_tokens`.
* Language sampling: sampling weight for language l is proportional to the number of rows raised to `language_sampling_alpha`.
* Loss: token-level cross-entropy over target tokens. `topic_loss_weight` scales topic examples relative to headline examples (topic targets are short and would otherwise contribute little).
* Optimisation: AdamW or Adafactor, linear warmup then linear decay, gradient accumulation, gradient clipping at 1.0, float32.
* `score_topics`: run the encoder once per input, then score each of the 7 label strings as decoder targets and return the summed token log-probability. Option to length-normalise (mean) is a config toggle to test; labels tokenize to different lengths, so this matters.
* `generate_headlines`: beam search with the decode config, returning the top `num_return_sequences` beams in rank order. Sort inputs by length for speed and restore order afterwards.
* Tokenizer: check that language-specific characters survive (round-trip audit in 7.1) before committing to a backbone.

#### Causal LM adapter with LoRA (Qwen family)

* Prompt template with an instruction, the language, the article and a task cue; loss only on the target tokens (mask the prompt).
* LoRA on attention projections, optionally MLP projections; base weights frozen; float16 with a gradient scaler on T4 after a stability check.
* `score_topics`: log-likelihood of each label continuation. If all 7 labels differ in their first token under this tokenizer, a first-token shortcut is allowed and must be verified equivalent on dev.
* `generate_headlines`: left padding for batched generation, beam search or n-best from sampling-free decoding (deterministic).
* Watch tokenisation cost: byte-level tokenizers expand Yoruba and Hausa text. Measure tokens per article in the audit before choosing `max_source_tokens`.

Tests: the shared conformance suite, run against a tiny randomly initialised model built in the test (a small T5 configuration with a byte-level tokenizer needs no downloads; verify this when implementing). Real-model tests are marked slow and run manually.

### 7.6 Training orchestration

* Inputs: adapter, train frame, optional dev frame, config. Output: trained adapter plus a training log (loss per epoch, wall time).
* `train_on_dev` true appends dev to the training data and disables any dev-based monitoring. It is only used in the final run, with hyperparameters frozen from the held-out run.
* Seeds set once at the start via the seed utility. Data order derives from the seed.
* Epoch count is fixed, not early-stopped, so the final retrain can repeat it exactly.

### 7.7 Signal cache

After training, the `predict` stage runs the adapter on dev and test and writes:

| File | Content |
|---|---|
| `signals/{split}_ids.json` | Row ids in order |
| `signals/{split}_topic_scores.npy` | float32 array (n, 7) |
| `signals/{split}_headlines.jsonl` | One JSON object per row: `id`, `candidates` (ranked list) |
| `signals/meta.json` | Backbone id, parameter count, config hash, decode config, git commit, seed, timings |

Post-processing reads only these files (plus dev labels when tuning). Reading a cache whose config hash does not match the current config raises with a clear message.

### 7.8 Submission

Contract (from the brief), enforced by the validator:

* Columns exactly `id,prediction`, one CSV, UTF-8, header plus exactly 2 rows per test row.
* Ids are `<test id>_topic` and `<test id>_headline`. No duplicates, none missing, none unexpected.
* Topic values are one of the 7 lowercase labels. Headlines are non-empty free text (quote fields with commas; the CSV writer handles quoting).
* No missing values.

Components

| Function | Behaviour |
|---|---|
| `build_submission(test, topics, headlines)` | Aligns by position with `test`. Emits topic row then headline row per test row. Cleans headlines (no newlines, single spaces) and replaces blanks with the fallback. Validates before returning. |
| `validate_submission(sub, test)` | Returns a list of human-readable problems (empty means valid). Checks columns, row count, duplicates, missing and unexpected ids, missing values, invalid topics, blank headlines. |
| `write_submission(sub, path, test)` | Validates, writes with LF line endings and no index, then re-reads the file from disk as strings and checks it equals the frame, then validates again. |
| `validate_file(submission_path, test_path)` | Validates a file exactly as a grader would read it. |

Tests: interleaved order; round trip with commas, quotes, Unicode and a headline of literally "NA"; blank replaced by the fallback; newline stripping; invalid topic rejected at build; each validator problem detected in isolation; length mismatch.

### 7.9 Utilities

* `set_seed(seed)`: Python, NumPy and (if installed) torch. On CUDA also set deterministic cuDNN flags and, where feasible, deterministic algorithms with warn-only behaviour.
* `pick_device(config)`: policy from section 3.3.
* `timed(label, sink)`: context manager accumulating wall time per stage.
* `RunDir`: creates `runs/<UTC timestamp>_<run_name>/` (unique even within the same second), writes `meta.json` (name, UTC time, git commit) and `config.json`, and offers helpers to write JSON and resolve file paths.

### 7.10 Command line

One entry point `labari`, subcommands take config files as positional arguments and `dotted.key=value` overrides. No flags needed.

| Command | Purpose | Main outputs |
|---|---|---|
| `labari audit` | Print and save the data audit | `audit.json` |
| `labari baseline` | Majority topic plus lead-sentence headline, end to end | metrics, validated `submission.csv` |
| `labari fit` | Train the adapter | checkpoint, training log |
| `labari predict` | Write the signal cache for dev and test | `signals/` |
| `labari tune` | Fit post-processing parameters on dev | `post_params.json`, tuning report |
| `labari apply` | Signals plus parameters to predictions | `predictions_{split}.jsonl` |
| `labari evaluate` | Score dev predictions | `metrics.json`, markdown table |
| `labari submit` | Build, write and validate the submission | `submission.csv` |
| `labari validate` | Check a submission file against `test.csv` | exit code 0 or 1 |

Example: `labari baseline configs/base.yaml data.synthetic=true smoke=true run_name=smoke`.

### 7.11 Pipeline orchestration

* `run_pipeline(config, stages)` runs the named stages in order inside one run directory, timing each and writing each stage's outputs before the next starts.
* Stages are idempotent: if a stage's outputs exist and the config hash matches, it can be skipped (used locally to iterate on post-processing without retraining). The notebook always runs every stage from scratch.
* Failure semantics: a failing stage stops the run and leaves earlier outputs intact and the error in `meta.json`.

## 8. The post-processing layer in detail

Post-processing is where cheap, safe score gains live, and where overfitting to a small dev set can hide. It is split into a tune step (uses dev labels) and an apply step (uses no labels).

### 8.1 Inputs and outputs

| | Contents |
|---|---|
| Tune inputs | Dev signals, dev truth, train headlines (for length statistics), config |
| Tune output | `post_params.json`: class-bias vector, per-language headline length bounds, chosen headline options, and the tuning report |
| Apply inputs | Signals for any split, `post_params.json`, article text (for fallback) |
| Apply output | One topic label and one non-empty headline per row |

### 8.2 Topic path

1. Start from the raw log-scores (n, 7).
2. Prediction is the argmax of scores plus a class-bias vector b. Ties go to the label earlier in `LABELS` order (deterministic).
3. Learning b: coordinate ascent. For each class in turn, try grid values from minus `grid_limit` to plus `grid_limit` in `grid_step` increments, ordered by increasing magnitude; accept a value only on strict improvement of pooled macro-F1 over all 7 labels. Repeat for `passes` passes or until nothing improves. The result is multiplied by `shrink`.
4. Overfitting guard (dev has 869 rows): estimate the honest gain by cross-fitting. Split dev into `cv_folds` folds, learn b on the other folds, measure macro-F1 with and without b on the held-out fold. Enable bias only if it wins in at least `min_fold_wins` folds and the mean gain is positive. Report the with and without numbers either way.
5. Final run caveat: a model retrained on train plus dev has different calibration from the held-out model. Default is to skip the bias for the retrained model unless the cross-fitted gain was clearly large (decide the threshold from the numbers in M4); applying a shrunken bias is the alternative to test.
6. Invariant: every output is one of the 7 labels.

### 8.3 Headline path (in order)

1. Candidates: the ranked list from the signal cache (up to `num_return_sequences`).
2. Clean each candidate: collapse whitespace, remove newlines and control characters. Do not change Unicode form unless `unicode_form` is set from audit evidence (normalising away from the references' form can cost score).
3. Strip an echoed task prefix (for example a leading "headline yoruba:") when `strip_task_prefix` is on.
4. Drop degenerate candidates when `drop_degenerate` is on: empty after cleaning; the same token repeated 4 or more times in a row; word count outside the per-language bounds (quantiles of train headline lengths, default 1st and 99th percentile).
5. If every candidate was dropped, keep the top-ranked cleaned candidate if it is non-empty.
6. Select: with MBR enabled and at least 2 candidates, choose the candidate with the highest mean ROUGE-L F1 against the others (tokenizer from config). Duplicates act as votes. Ties go to the earliest candidate (highest beam rank). Without MBR, take the top-ranked candidate.
7. Optional truncation to `truncate_words` words, tuned on dev.
8. Fallback for anything still empty: the lead sentence(s) of the article (at least `fallback_min_words`, at most `fallback_max_words` words), then a constant word. A headline is never blank.

Length is mostly controlled at decode time (beam count, length penalty, maximum new tokens, no-repeat n-gram size), which needs regeneration, so it is swept during `predict`, not here. Post-processing only truncates.

### 8.4 Tuning protocol

* Work on cached dev signals so each experiment takes seconds, not GPU minutes.
* Sweep headline options (MBR on or off, MBR tokenizer, truncation cap, degenerate filter on or off) using ROUGE-L as a fast proxy. Compute BERTScore only for the few best configurations, since it is the slow part.
* Report an ablation table on dev: raw top-1, then cleaned, then filtered, then MBR, then truncation. Each step is kept only if it helps under both ROUGE tokenizers. If a parameter was tuned on dev, quote a cross-fitted number too.
* Try per-language variants (length bounds, truncation caps) only after the global version is settled.

### 8.5 Invariants (all testable)

* Topic output always in `LABELS`; headline output never empty.
* Deterministic: same inputs and parameters, same outputs.
* Apply step needs no labels and never reads the dev truth.
* Idempotent cleaning: cleaning an already clean headline changes nothing.
* MBR is order-invariant except for tie-breaking, and returns a member of the candidate list.
* With bias equal to zero, topic output equals the plain argmax.

### 8.6 Tests

Decision and tie-breaking; bias tuning fixes a synthetic systematic skew and reaches the hand-computed macro-F1; shrink scales the result; cross-fitting guard refuses bias when the gain is noise (construct a case with no real skew); MBR prefers consensus, ignores blanks, handles a single candidate and an all-blank list; each cleaning rule in isolation; degenerate filter keeps the best candidate when all are dropped; lead fallback boundary cases (short first sentence, no punctuation, empty article); end-to-end apply on synthetic signals.

### 8.7 Diagnostics to look at before trusting the numbers

Confusion matrix per language (label collapse onto one class is the classic failure); per-class F1; headline length distribution against the references; share of candidates dropped as degenerate; share of headlines produced by the fallback (should be near zero); a page of random dev examples with prediction and reference side by side, per language, checking diacritics survive.

## 9. Modelling plan

### 9.1 Candidate backbones

Verify each Hub id, licence and parameter count on the model card before relying on it.

| Candidate | Type | Approx. size | Why consider it | Main risk |
|---|---|---|---|---|
| AfriTeVa V2 base | seq2seq | **428,850,432 (verified)** | Pretrained on African-language data including all four languages; tokenizer built for them; small and fast; wins the parameter tiebreak | Less general knowledge than larger models; the ~110M guess badly undercounted this: its 150K-token multilingual vocabulary makes the embedding matrix alone larger than a whole T5-small |
| mT5-base | seq2seq | around 580M | Broad multilingual pretraining (covers Hausa, Igbo, Yoruba); Pidgin benefits from English | Big embedding matrix; needs float32 on T4 |
| Qwen3-0.6B (or Qwen2.5-0.5B) with LoRA | decoder | around 0.5 to 0.6B | The "LLM" option; strong instruction following | Byte-level tokenization inflates Yoruba and Hausa; fp16 stability on T4 |
| Optional: Gemma 3 270M, SmolLM2-360M | decoder | 270M to 360M | Small; large vocabularies | Limited coverage of these languages |

One model serves both tasks. A separate classifier plus a separate generator would need the organisers' approval first (Q5).

### 9.2 Baselines the notebook must show

| Baseline | Notes |
|---|---|
| Majority topic plus lead-sentence headline | Model-free floor. Also the never-blank fallback |
| Zero-shot Task A and Task B with a sub-1B model | The brief asks for it. If the final backbone is not instruction-tuned, run this with a small instruct model or report honestly that the base model cannot follow the prompt |
| Few-shot prompting | Same model |
| Fine-tuned (LoRA or full) | The system we submit |

Report each with macro-F1, GenScore and Final, plus per-language rows. Report the poor zero-shot numbers honestly; the brief says that is part of the work.

### 9.3 Bake-off protocol

* Same stratified subsample of train, same number of epochs, same seed, same decoding, every candidate evaluated on the full dev set.
* Metrics: macro-F1, ROUGE-L (both tokenizers), BERTScore, Final, plus wall time and peak memory.
* Time-box it. Treat differences smaller than about 0.01 in Final as ties and prefer the smaller model (tiebreak 2).
* The bake-off runs on Kaggle. Locally, only smoke-test that each adapter trains and predicts on synthetic data.

### 9.4 Training recipe (starting point, to be swept)

* Seq2seq: AdamW, learning rate 3e-4 to start, 3 epochs, effective batch size 32, warmup 5 percent, float32.
* Knobs worth sweeping, in priority order: `max_source_tokens`, epochs, learning rate, `topic_loss_weight`, `language_sampling_alpha`, LoRA rank (if used).
* Keep every run's config in its run directory so any number can be traced back.

### 9.5 Decoding sweep

Beam count, length penalty, maximum new tokens and no-repeat n-gram size, with `num_return_sequences` up to the beam count when MBR is being considered. Use ROUGE-L as the fast proxy and BERTScore for the finalists.

### 9.6 Final run protocol and reproducibility

1. Held-out run: train on train only, predict dev and test signals, tune post-processing on dev, produce the reported dev table.
2. Final run: retrain on train plus dev with frozen hyperparameters, predict test, apply frozen post-processing, validate, write `submission.csv`. Include this step only if the total notebook runtime stays comfortably inside the session limit; otherwise the held-out model is the final model (decide after measuring in M3 and M4).
3. Reproducibility: seeds fixed, deterministic decoding, deterministic flags on CUDA. Run the final notebook twice on Kaggle and diff the CSVs. If they are not byte-identical, quantify the disagreement (share of differing rows per task), reduce nondeterminism where possible, and ask the organisers what tolerance they accept (Q8).
4. The CSV uploaded to the leaderboard must be the file written by the notebook version that gets submitted for grading.

### 9.7 Runtime budget worksheet

Fill in measured values as milestones complete. Session limits and weekly GPU quota must be checked on Kaggle (Q7).

| Stage | Expected | Measured on T4 |
|---|---|---|
| Setup and data load | | |
| Baselines (zero-shot, few-shot, lead) | | |
| Fit (held-out run) | | |
| Predict dev and test (with n-best) | | |
| Tune post-processing | | |
| Fit (train plus dev, if included) | | |
| Predict test again | | |
| Evaluate, submit, validate | | |
| Total | | |

## 10. Evaluation and reporting

* Primary numbers come from dev with the held-out model.
* Report the merged-score table: baseline row and final row, columns macro-F1, ROUGE-L, BERTScore, GenScore, Final, with per-language rows underneath. Also show ROUGE-L under both tokenizers and the Final under both.
* Error analysis (goes in the notebook, it is credited): confusion matrices, per-class F1, headline length histograms against references, examples per language, tokenizer round-trip loss, the post-processing ablation table.
* Discussion cell, 5 to 8 sentences, answering: what moved the merged score; which task was harder; which language was hardest; a guess at why (tokenizer coverage, pretraining data, training set size, orthography).
* Public leaderboard is only a subset of test and the private split decides. Use dev as the main signal and use the public score as a sanity probe (which ROUGE tokenizer is real, whether headline changes transfer). Do not tune to the public split. Mind the daily submission limit (Q10).

## 11. The notebook

The graded notebook is a generated build artifact, produced from `src/` by `notebooks/build_notebook.py` so that local and Kaggle run identical, tested code.

### 11.1 Structure

| Section | Content |
|---|---|
| Title and model card line | Backbone, parameter count, fine-tuning method, total runtime, filled programmatically |
| Setup | Pinned installs (only what the environment needs), GPU check, seed, `SMOKE = False` switch |
| Code | The package modules written out in dependency order, one readable cell each, with a short markdown header per module; input cells may be collapsed |
| Run | Short readable cells that call the pipeline stages and print tables |
| Results | Merged-score table, per-language table, error analysis |
| Discussion | 5 to 8 sentences in a markdown cell |
| Submission check | Validate `submission.csv`, print row counts, a checksum and the first rows |

### 11.2 Builder requirements

* Reads modules from `src/` in dependency order, excludes CLI and dev-only code, and emits the notebook with `nbformat`.
* Locates the data with `locate_data_dir`, writes `submission.csv` to the notebook working directory, and never hard-codes the competition slug.
* Embeds the exact config used and the git commit in a build-info cell.
* Everything runs top to bottom without manual steps. No cell depends on state from a previous kernel session.
* No uploaded checkpoints or private datasets. Model weights are downloaded from the Hub inside the notebook (needs internet, Q4).

### 11.3 Verification ladder

1. Builder unit test: generated notebook is valid, cells in order, no missing modules.
2. Local smoke execution: run the notebook with a dummy adapter on synthetic data in smoke mode (needs a notebook execution package in the dev group).
3. Full run on Kaggle from a fresh session with a fixed seed. Record runtime.
4. Second full run, diff the CSVs (section 9.6).
5. Compare the CSV against the one submitted to the leaderboard.

## 12. Testing strategy

| Level | What | Where it runs |
|---|---|---|
| Unit | Pure functions: text, metrics, tasks, config, data loading, validator | Local, seconds |
| Contract | Shared adapter conformance suite with a tiny random model | Local |
| Architecture | Importing every core module works with torch blocked, proving the dependency rule | Local |
| Integration | Whole pipeline on synthetic data with a dummy adapter, every stage, submission validated | Local |
| Cross-check | `rouge_default` versus the `rouge-score` package | Local |
| Notebook smoke | Generated notebook executes in smoke mode | Local |
| Slow, manual | Real backbones train and predict on a small subset | Kaggle (or local when patient) |

Rules: every bug found gets a regression test; a milestone is not done with red tests or lint errors; pre-commit runs ruff on every commit. Coverage numbers are not a goal, contract coverage is.

## 13. Milestones

Each milestone lists what Dimeji builds, acceptance criteria, and what to bring to review.

### M0: Scaffold and tooling

* Build: repository, `pyproject.toml` with extras and dev group, Makefile targets, ruff and pre-commit, `.gitignore`, this spec committed as `docs/SPEC.md`, a small device check script that prints Python, torch and transformers versions, the chosen device, whether MPS is available, and runs a tiny tensor operation on it.
* Accept: fresh clone then `make setup` then `make test` passes on the M1; `make setup-train` installs and the device check reports MPS; ruff clean.
* Review: the device check output and the tree.

### M1: Core (no GPU needed)

* Build, in this order with a review after each group: (a) constants, text, config; (b) data loading, locate, synthetic, audit; (c) metrics; (d) tasks (formatting, headline, topic, MBR) as specified in sections 7.4 and 8; (e) submission builder, validator, writer; (f) utils, CLI (`audit`, `baseline`, `validate`), architecture test.
* Accept: all tests listed in the component sections pass; `labari baseline` on synthetic data produces a validated submission and a metrics table with BERTScore reported as n/a; architecture test proves core imports without torch.
* Review: each group's files and tests.

### M2: Real data baselines

* Build: nothing new beyond small fixes. Put the Kaggle CSVs in `data/raw/`. Run the audit and the baseline.
* Accept: audit output reviewed; lead-baseline length tuned on dev; floor numbers recorded; decisions made on `max_source_tokens`, unicode policy and sampling alpha; open questions Q1 to Q4 resolved or escalated.
* Review: paste the audit output. This is where the plan gets adjusted from real numbers.

### M3: Adapters and bake-off

* Build: `models/base`, `registry`, the shared conformance suite, the seq2seq adapter, then the causal LoRA adapter, then `sampling`, `signals`, and the `fit` and `predict` stages.
* Accept: conformance suite passes for both adapters on the tiny model; bake-off table on Kaggle for at least two backbones; backbone chosen using section 9.3; runtime worksheet started.
* Review: adapter code and bake-off table.

### M4: Training, decoding and post-processing

* Build: `tune` and `apply` stages, MBR wiring, decoding sweep tooling, pipeline orchestration.
* Accept: held-out dev table beats the lead baseline on both tasks; post-processing ablation table complete; cross-fitting guard implemented; decoding and post-processing choices frozen in a config.
* Review: ablation table and error analysis.

### M5: Final run

* Build: nothing new. Run the final protocol from section 9.6 on Kaggle.
* Accept: validated `submission.csv` from the final configuration; runtime measured; determinism check done.
* Review: numbers and the diff between two runs.

### M6: Notebook build and verification

* Build: `build_notebook.py`, notebook smoke test, model card and discussion templates.
* Accept: verification ladder in section 11.3 complete; checklist in section 1.5 fully ticked; notebook public and linked on the competition page as instructed.
* Review: the notebook itself, read end to end as a grader would.

## 14. Risks and open questions

### 14.1 Open questions (owner and how to resolve)

| # | Question | Owner | Resolve by |
|---|---|---|---|
| Q1 | Competition and bootcamp deadlines | Dimeji | Read the competition page. Sets the milestone calendar |
| Q2 | Which ROUGE tokenizer does the official scorer use? | Data | Compare local numbers to the public leaderboard in M4 |
| Q3 | Which multilingual BERTScore backbone? | Data | Same probe; compare candidate backbones locally |
| Q4 | Does the grading environment have internet, and can the notebook install packages? | Organisers | Ask on the competition page before M3 |
| Q5 | Is a two-model design (classifier plus generator) allowed if total parameters stay under 1B? | Organisers | Ask before considering it |
| Q6 | Are reference headlines NFC or NFD? | Audit | **Resolved (M2)**: ~98-99% of train/dev/test text and headlines are already NFC. `post.headline.unicode_form` stays `null` |
| Q7 | Current Kaggle session limit and weekly GPU quota | Dimeji | Check in the Kaggle UI before planning M5 |
| Q8 | What tolerance for non-identical reruns? | Organisers | Ask after the determinism check |
| Q9 | Exact language column values and data path on Kaggle | Data | **Resolved (M2)**: values are `hau`, `ibo`, `pcm`, `yor`. Real column names are `category`/`lang`, not `label`/`language`; renamed on read (`KAGGLE_COLUMN_RENAME`) |
| Q10 | Daily submission limit | Dimeji | Kaggle page |
| Q11 | Verified Hub ids, licences and parameter counts for candidates | Dimeji | Model cards, start of M3. **Partially resolved**: `castorini/afriteva_v2_base` is the real Hub id, verified at 428,850,432 parameters (well under 1B). mT5-base and the Qwen candidates still need the same verification, plus licence checks for all three |

### 14.2 Risks

| Risk | Mitigation |
|---|---|
| Time: milestones overrun the deadline | Deadline (Q1) first; M2 gives a submittable baseline early; every milestone leaves a working state |
| MPS quirks or slowness | Local is for correctness only; anything heavy goes to Kaggle; fallback to CPU for tests |
| fp16 instability (T5-family, some decoder models) | float32 default for T5; stability test before using fp16 for decoders |
| Tokenizer cannot represent Yoruba or Hausa characters | Round-trip audit before choosing a backbone |
| Notebook exceeds the session limit | Runtime worksheet, drop the retrain step, subsample the bake-off |
| Overfitting post-processing to a small dev set | Cross-fitting guard, robustness under both ROUGE tokenizers, no tuning to the public leaderboard |
| Uncertainty about the official metric implementation | Report multiple variants, use leaderboard probes sparingly |
| Non-reproducible rerun | Determinism flags, double run, diff |
| Over-engineering | Keep the framework thin: dataclass config, one adapter interface, no plugin systems |

## 15. Decision log

Status: Agreed means explicitly confirmed by Dimeji; Proposed means put forward in planning and not yet challenged.

| # | Decision | Status |
|---|---|---|
| D1 | Local project is the source of truth; the notebook is generated from it | Agreed |
| D2 | Work is implemented and reviewed against this spec; Dimeji decides and approves each milestone | Agreed |
| D3 | Develop locally on a MacBook Pro M1 Max; heavy runs on Kaggle | Agreed |
| D4 | The adapter is the only model-specific component and emits raw signals (topic log-scores, ranked headline candidates) | Proposed |
| D5 | One shared model for both tasks, with task and language prefixes | Proposed |
| D6 | Topics are chosen by comparing label likelihoods, never by free generation | Proposed |
| D7 | Raw dev and test signals are cached per run so post-processing is tuned without retraining | Proposed |
| D8 | Modules outside `models/` never import torch at import time | Proposed |
| D9 | The submitted CSV always comes from a full Kaggle run of the final notebook | Proposed |
| D10 | Metrics return `None` rather than an invented value when a component is missing | Proposed |
| D11 | Pooled macro-F1 counts absent labels as zero over all 7 labels | Proposed |
| D12 | CSVs are read as strings with NA parsing off | Proposed |
| D13 | Tooling: uv, ruff, pytest, pre-commit; `labari` CLI with positional configs and `key=value` overrides | Proposed |
| D14 | Bias tuning and other dev-tuned post-processing are guarded by cross-fitting | Proposed |
| D15 | The real Kaggle download has no dev.csv; dev is derived from train.csv via a language+label stratified split (`data.derive_dev_from_train`, `data.dev_fraction=0.15`), so every real (language, label) combination is represented in both halves wherever the source data has enough rows for it | Agreed |
| D16 | Real competition CSVs use `category`/`lang` column names; renamed to our canonical `label`/`language` on read (`KAGGLE_COLUMN_RENAME`) so nothing else in the codebase needs to know about the raw naming | Agreed |
| D17 | `model.max_source_tokens` default raised from 512 to 768 after the M2 audit showed median article length of ~300-360 words per language before tokenization; still a knob to sweep in the M3 bake-off, not a final value | Agreed |
| D18 | `model.adapter`/`model.hf_id` have no required default in `Config`; they're only validated when actually set, since `labari baseline` needs no model at all. A real backbone requirement is enforced later, by the adapter registry (M3) | Agreed |
| D19 | `create_adapter(config, seed)` takes the full `Config`, not just `Config.model` as the interface table's parameter name suggests: `fit()` needs `Config.train`'s hyperparameters too. Same pattern as `apply_smoke(splits, config)` in the data layer | Agreed |
| D20 | Added `model.checkpoint_path` (default null): when set, `labari predict` loads that checkpoint instead of training from scratch, letting post-processing be iterated on without retraining ahead of the full idempotent `run_pipeline` orchestrator (M4). Without it, `predict` trains internally before predicting, so `fit` and `predict` both work standalone from just a config | Agreed |
| D21 | The tune/apply orchestration logic (SPEC.md section 8) lives in a new top-level `postprocess.py`, not named in the original repo layout (section 5), since it ties together `tasks/topic.py` and `tasks/headline.py` and needs its own home | Agreed |
| D22 | `tune`, `apply`, `evaluate`, and `submit` each take a config field pointing at the prior stage's output (`signals_dir`, `post_params_path`, `predictions_dir`) rather than a CLI flag, the same pattern as `model.checkpoint_path` (D20). This lets every stage run standalone from just a config, without waiting for the generic `run_pipeline` orchestrator (not yet built) to chain them. `run_pipeline` remains open M4 work | Agreed |
| D23 | The headline tuning ablation (SPEC.md 8.4) is sequential rather than a full grid search: raw top-1 -> cleaned -> filtered -> MBR (using the configured MBR tokenizer, not swept across all three) -> truncated (a single candidate cap, the pooled train p99 length), each kept only if it improves ROUGE-L under every configured tokenizer. Sweeping the MBR tokenizer choice itself is a deferred refinement | Agreed |
| D24 | `run_pipeline(config, stages, run_dir=None)` takes an optional `run_dir` beyond the interface table's literal `(config, stages)`: without it, a fresh run directory is created (matching the notebook's always-from-scratch behaviour); given an existing one, previously-completed stages are skipped if their outputs exist and the run directory's stored config matches exactly. `labari run stages=... resume=<run dir>` exposes this from the CLI | Agreed |
| D25 | Every CLI stage's logic (`stage_audit`, `stage_fit`, etc.) lives once in `pipeline.py` as `(config, run_dir) -> dict`, called both by `run_pipeline` and directly by each single-stage CLI command (which makes its own fresh run directory first) -- one implementation, not duplicated between the CLI and the orchestrator | Agreed |
| D26 | Bug fix: both adapters hardcoded `torch.device("cpu")` instead of calling `pick_device(config)` (built in M1 specifically for this), so the M1 Max's MPS backend was never actually used. Fixed; `pick_device` also now sets `PYTORCH_ENABLE_MPS_FALLBACK=1` when it resolves to `"mps"`, per the section 3.2 policy | Agreed |
| D27 | Added `protobuf` to the `train` extra: converting a raw SentencePiece tokenizer (as `castorini/afriteva_v2_base` ships) needs it, even with `sentencepiece` already installed. Found by actually running a real local fit against that backbone | Agreed |
| D28 | Bug fix: `stage_evaluate` never actually computed BERTScore, so `gen_score`/`final_score` were always `null` regardless of config. Added `eval.compute_bertscore` (default `false`, since it's the slow part of evaluation) and wired it into a `_bertscore_fn` helper passed to the report builder; verified with a real `xlm-roberta-base` call | Agreed |
| D29 | Bug fix: `load_splits` never actually called `locate_data_dir`, so the config table's documented "overridden by locate" promise for `data.data_dir` (section 6) was unimplemented -- `data.data_dir` had to be set by hand even on Kaggle. Fixed via a `_resolve_data_dir` helper (local import, to avoid a circular import with `locate.py`) that falls back to `locate_data_dir`'s defaults (including `/kaggle/input/*`) when the configured directory doesn't have the expected files | Agreed |
| D30 | M6's notebook generator (`notebooks/build_notebook.py`) writes each package module as its own `%%writefile <path>` cell: the cell's visible content is exactly that module's real source (one module per cell, readable), and running it materialises the real package on disk inside the notebook's own working directory, so a later plain `import labari...` resolves every internal `from labari.x import y` exactly as it does in this repo -- no external install of our own code, no flattening of the package into a single namespace. Verified by actually executing a generated notebook end-to-end via `nbclient`; two bugs found this way: `%%writefile` errors on a genuinely-empty cell body (a real empty `__init__.py` needed a fallback single blank line), and `%%writefile` doesn't create parent directories (fixed with an explicit `mkdir` cell before any nested-path module is written) | Agreed |
| D31 | Bug fix: `locate_data_dir`'s default candidates only checked `/kaggle/input/<name>/`, but attaching a competition through Kaggle's current "Add Input" flow (backed by `kagglehub`) mounts it one level deeper, at `/kaggle/input/competitions/<slug>/` -- confirmed on the real bake-off notebook, where `train.csv`/`test.csv` showed up under that nested path. Added `/kaggle/input/*/*` to `DEFAULT_CANDIDATES` so both depths are searched, still without hard-coding a slug | Agreed |
| D32 | Bug fix: `docs/kaggle_bakeoff.md`'s example `labari run` command didn't pass `data.derive_dev_from_train=true`, and `derive_dev_from_train` defaults to `false` (D18's `Config` still requires an explicit opt-in, by design, since synthetic and any locally-provided data already ship their own `dev.csv`). Since the real Kaggle download has no `dev.csv` (section 1.3's M2 correction), running the documented command as written would fail with the same "could not locate a data directory" `DataError` the setup check hit once dev.csv was required -- caught by actually running the setup check on Kaggle before the bake-off proper. Fixed the doc; also made the setup check's `locate_data_dir` call ask only for `train.csv`/`test.csv`, matching what the real run actually needs | Agreed |
| D33 | Bug fix: `docs/kaggle_bakeoff.md`'s setup step did a plain `pip install "labari[train,eval] @ git+https://..."`, which installs only the Python package -- not `configs/base.yaml` or `configs/models/*.yaml`, which live at the repo root, not inside `src/labari/`. Every `labari run configs/base.yaml ...` command in the doc therefore failed with "config file not found" on a real Kaggle run. Fixed by cloning the repo and doing an editable install (`git clone ...` then `pip install -e ".[train,eval]"`) instead, which puts the config files on disk too; verified locally end to end (clone, editable install, `labari run stages=audit` against `configs/base.yaml`) before handing it back for the real Kaggle retry | Agreed |
| D34 | Found on a real Kaggle T4 run: `train.batch_size=8` (the default, tuned against the M1 Max's unified memory) OOMs a T4's 16 GB of dedicated VRAM during full fp32 fine-tuning of `castorini/afriteva_v2_base` (~428M params) at `max_source_tokens=768`. `docs/kaggle_bakeoff.md`'s bake-off command now overrides `train.batch_size=2 train.grad_accum_steps=16` (same effective batch size of 32 as the 9.4 recipe's default `batch_size=8`/`grad_accum_steps=4`), to be applied identically across every candidate; a candidate that still OOMs at `batch_size=2` may drop further (e.g. `batch_size=1 grad_accum_steps=32`) since section 9.3's protocol only requires the same subsample, epochs, seed and decoding across candidates, not the same per-step batch size | Agreed |
| D35 | Found on a real Kaggle run: reusing an existing `/kaggle/working/labari` directory across notebook sessions (the doc's original advice, to avoid a `git clone` "directory not empty" error) silently reused an incomplete checkout left over from an earlier attempt interrupted by a kernel restart -- missing `src/labari/data/` entirely, so `import labari` succeeded but `from labari.data...` failed with a confusing `ModuleNotFoundError: No module named 'labari.data'`. Fixed the doc's setup cell to `rm -rf` that directory before every clone, trading a few seconds of re-downloading for never silently running against a broken checkout | Agreed |
| D36 | Found on a real Kaggle run: D35's `rm -rf /kaggle/working/labari` immediately broke the session when the notebook's current directory was already `/kaggle/working/labari` (from a previous cell's `%cd`) -- deleting the directory a process is standing in leaves every subsequent `!` and `%cd` failing with a `getcwd`/"No such file or directory" error, unrecoverable short of restarting the kernel. Fixed by adding a leading `%cd /kaggle/working` (a directory the cell never deletes) before the `rm -rf`, so the process is never inside the directory being removed | Agreed |
| D37 | Found on a real Kaggle run: cloning the repo into `/kaggle/working/labari` collided with Kaggle's default `sys.path`, which includes `/kaggle/working` (so notebooks can `import` their own saved scripts). Python found the empty clone directory itself as a namespace-package match for `labari` (`labari.__path__` resolved to `/kaggle/working/labari`, `labari.__file__` was `None`) before ever reaching the real code nested inside it at `.../labari/src/labari/`, so `import labari` silently "succeeded" against nothing while any submodule import (e.g. `labari.data`) failed with `ModuleNotFoundError`. Fixed by renaming the clone target to `/kaggle/working/labari_repo` throughout the doc, which cannot collide with the package's own top-level name | Agreed |
| D38 | Bug fix: on a real Kaggle run, `predict` OOM'd immediately after `fit` had already finished cleanly, well under the GPU's capacity on its own -- `run_pipeline` runs every stage in one Python process, and without an explicit collection pass, a stage's model can outlive it on the GPU (e.g. via a reference cycle between an optimizer and the parameters it tracks), starving the next stage that also needs the GPU. Added a `_release_gpu_memory()` call (`gc.collect()`, then `torch.cuda.empty_cache()` via a local, lazy `torch` import so `pipeline.py` stays torch-free at import time) after every stage in `run_pipeline`'s loop, success or failure | Agreed |
| D39 | Added `notebooks/build_bakeoff_notebook.py`, generating `notebooks/bakeoff.ipynb`: a ready-to-upload Kaggle notebook covering the whole M3 bake-off (clone, GPU/data check, one cell per candidate, compare) so Dimeji can import it directly into Kaggle instead of copy-pasting cells one at a time after several rounds of environment troubleshooting. Unlike `build_notebook.py` (M6's graded notebook, which embeds the package's own source so it's self-contained for grading), this one just clones the repo from GitHub -- appropriate since the bake-off is exploratory, not the graded submission, and its output is committed to the repo (unlike the M6 notebook, which is always regenerated fresh from current source rather than kept as a stale snapshot) precisely so it has a stable link to hand over | Agreed |
| D40 | Found on a real Kaggle run: `import labari` failed with `ModuleNotFoundError: No module named 'labari'` right after the setup cell's `pip install -e ".[train,eval]"` had completed with no error. An editable install's import hook is only picked up automatically at kernel *startup*, not mid-session, so a package installed for the first time inside an already-running kernel isn't actually importable yet -- restarting the kernel works (that's what pip's own "you may need to restart the kernel" note is for) but throws away the whole clone+install. Fixed by adding `sys.path.insert(0, "<clone dir>/src")` at the end of the setup cell (both `docs/kaggle_bakeoff.md` and `build_bakeoff_notebook.py`), which makes the package importable in the same session immediately, no restart needed | Agreed |
| D41 | Bug fix, the real cause behind two apparent `predict`-stage OOMs on Kaggle that D38's cross-stage GPU release didn't actually fix: `Seq2SeqAdapter`/`CausalLoRAAdapter`'s `score_topics` and `generate_headlines` tokenized and forward-passed **every row of the whole dev/test split in a single batch**, with no internal chunking at all. This was never caught locally because every prior test used tiny smoke/synthetic splits (tens of rows); the real Kaggle dev+test splits are ~910+1,743 rows, and `generate_headlines`'s beam search (`num_beams=4`) multiplies the effective batch further. Fixed by chunking both methods over `config.train.batch_size` (the same field `_eval_loss` already chunks dev-loss over, so no new config field), reassembling results in original order afterward. Verified with a new shared conformance test (`test_generate_headlines_output_is_independent_of_batch_size`) asserting identical output whether a whole batch is processed in one chunk or one row at a time, on both adapters -- relies on the existing `test_score_topics_independent_of_batch_composition` test already proving each adapter's per-example computation doesn't depend on what else is in its batch, via attention masking | Agreed |
| D42 | Found on real Kaggle runs, both in the bake-off itself: (1) `mt5-base` OOM'd during `fit` even at `train.batch_size=1` -- AdamW's momentum and variance buffers are a *fixed* cost proportional to total parameter count, independent of batch size, and mT5-base's much larger multilingual vocabulary (~250k tokens) pushes that fixed cost close to a T4's capacity on its own; switching to the already-supported `train.optimizer=adafactor` (far lighter optimizer-state memory, and the standard choice for T5-family models at this vocab size) fixed it without touching batch size. (2) `AutoModelForCausalLM.from_pretrained` (loading `Qwen2.5-0.5B-Instruct`) failed with "Found an incompatible version of torchao" -- we never import `torchao` ourselves, but `transformers` checks its version at model-load time, and Kaggle's base image ships an old one (0.10.0). Added `torchao>=0.16.0` to the `train` extra (resolves to `0.18.0` as of this fix) so `pip install -e ".[train,eval]"` pulls a compatible version automatically, and pinned that exact version in `build_notebook.py`'s `PINNED_INSTALLS` too | Agreed |
| D43 | The M3 bake-off is closed: **AfriTeVa V2 base** is the chosen backbone (Final 0.705, macro-F1 0.884, on the full real dataset -- see the bake-off comparison table for the smoke-scale mT5/Qwen numbers, both clearly weaker). Per section 9.6's optional "retrain on train+dev" step, Dimeji chose to use the already-completed held-out run as the final model rather than retrain (saves ~2 hours of GPU time; `train.train_on_dev` stays `false`). `notebooks/graded_submission.ipynb` is the M6 notebook generated for this exact winning config (same overrides used in the bake-off: `derive_dev_from_train=true`, `batch_size=2`, `grad_accum_steps=16`, `epochs=3`, `compute_bertscore=true`), committed to the repo (like `bakeoff.ipynb`, D39) so it has a stable download link for Dimeji to import into Kaggle and run for real. Regenerating it also surfaced two line-length lint failures in the generated notebook itself (a `%pip install` line and a directory-list line, both grown past 100 columns once `torchao` was added to `PINNED_INSTALLS` in D42) -- fixed by having `build_notebook.py` wrap both across multiple lines instead of one, and by running `ruff format` on the committed `.ipynb` (its cell-content quote style doesn't otherwise match ruff's own formatting) | Agreed |
| D44 | Bug fix: the first real Kaggle run of `graded_submission.ipynb` failed at `fit` with `Could not import module 'BloomPreTrainedModel'` -- a totally unrelated model class, since we only ever load a seq2seq AfriTeVa checkpoint. Root cause: `PINNED_INSTALLS`'s exact `torch==2.14.0` pin was captured from the M1 Max dev machine (no CUDA, no torchvision/torchaudio at all), but Kaggle's base image ships CUDA-specific `torchvision`/`torchaudio` builds pinned to its own default torch version; forcing `torch==2.14.0` over them leaves those two mismatched, which can make `transformers`' internal lazy-import system fail on an arbitrary, unrelated model class rather than a clear version-mismatch error. Fixed by uninstalling `torchvision`/`torchaudio` right after the pinned install in `build_notebook.py`'s Setup cell -- safe since `labari` is text-only and never imports either | Agreed |
| D45 | Bug fix: submitting via Kaggle's "Notebook" tab (selecting a committed version, rather than manually uploading a CSV) scored drastically lower (0.229) than the identical pipeline's manually-uploaded CSV had (0.635) -- far more than the training nondeterminism already observed elsewhere (D-adjacent: real dev-set `final_score` varied 0.705 vs 0.752 across two runs of the same config). Root cause: `run_pipeline` writes `submission.csv` inside a timestamped run directory (`runs/<timestamp>_experiment/submission.csv`), by design (so multiple runs, e.g. bake-off candidates, never collide) -- but Kaggle's notebook-based submission mechanism expects the file at the fixed, top-level `/kaggle/working/submission.csv`, not nested under an unpredictable, run-specific path. Without it there, Kaggle likely scored something else entirely (e.g. the competition's own blank `sample_submission.csv`). Fixed by adding a final cell to `build_notebook.py`'s generated notebook that copies the validated `submission_path` to `/kaggle/working/submission.csv` when that directory exists (guarded, so the notebook stays portable off Kaggle too) | Agreed |
| D46 | Simplified the generated notebook's own text: `build_notebook.py` now emits bare, minimal section headers (`## Setup`, `## Code`, `## Run`, etc.) and the code needed to run, dropping per-cell rationale comments and the build-provenance section (source commit, generator name). No functional or logical change: same cells, same stage order, same `%%writefile`-per-module structure, same config. The now-unused `git_commit` parameter and its `_git_commit()` helper were removed as dead code | Agreed |
| D47 | Deadline-day decision, with real GPU quota refreshed but only ~6 hours left: rather than simply rerunning the already-submitted config and hoping training variance lands better (pure luck, no directed lever), the final attempt bundles two low-risk changes into the one remaining full run: `train.epochs` 3 -> 4, and `decode.num_return_sequences=4` with `post.headline.mbr.enabled=true` (previously untried in any real run -- every prior run used a single greedy/beam candidate, so MBR reranking had nothing to rerank among). MBR is asymmetric risk: `tune`'s ablation only keeps it if it improves ROUGE-L under every configured tokenizer, so the floor is "no change," not "worse." Reusing the already-trained checkpoint across a fresh Kaggle commit isn't practical (a new "Save & Run All" gets an empty `/kaggle/working`, nothing persists from the previous committed version), so this still costs a full retrain regardless of which changes are bundled in. Verified locally end to end first (real tiny Hub model, synthetic smoke data) that the num_return_sequences=4 + MBR-enabled combination runs without error and that `tune` actually engages the `mbr` ablation stage, before spending real Kaggle GPU time on it | Agreed |

## 16. Appendices

### A. Run directory layout

```
runs/<UTC timestamp>_<run_name>/
  meta.json            name, created time, git commit, status, errors
  config.json          fully resolved config
  timings.json         seconds per stage
  audit.json           (audit runs)
  checkpoint/          adapter or model weights (local and Kaggle scratch only)
  signals/             see section 7.7
  post_params.json     tuned post-processing parameters
  predictions_dev.jsonl
  predictions_test.jsonl
  metrics.json         ScoreReport
  submission.csv       validated
```

### B. `metrics.json` fields

`n`, `primary_tokenizer`, `macro_f1`, `accuracy`, `rouge_l` (object keyed by tokenizer), `bertscore` (number or null), `gen_score` (number or null), `final_score` (number or null), `gen_score_by_tokenizer`, `final_score_by_tokenizer`, `per_language` (object keyed by language with `n`, `macro_f1`, `accuracy`, `rouge_l`, `bertscore`, `gen_score`, `final_score`).

### C. Glossary

| Term | Meaning |
|---|---|
| Adapter | Model-specific component implementing the protocol in section 7.5 |
| Seam | The boundary where raw model signals become model-agnostic data |
| Signals | The cached topic log-scores and ranked headline candidates |
| MBR | Minimum Bayes Risk selection: pick the candidate most similar to the others |
| GenScore | 0.5 ROUGE-L F1 plus 0.5 BERTScore F1 on headlines |
| Smoke mode | A shrunken run used to prove the pipeline works quickly |
| Held-out run | Training on train only so dev can be used for honest evaluation and tuning |
| Cross-fitting | Tuning on some folds and measuring on the others to estimate real gain |
