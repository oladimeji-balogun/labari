"""Stage orchestration (SPEC.md 7.11, stage graph in 4.4).

`run_pipeline` runs named stages in order inside one run directory, timing each and writing
each stage's outputs before the next starts. A stage is skipped if its outputs already exist
and the run directory's stored config matches exactly (used locally to iterate on
post-processing without retraining; the notebook always runs every stage from scratch by
passing a fresh run directory). A failing stage stops the run, leaves earlier outputs intact,
and records the error in `meta.json`.

Each stage is also its own function here, reused directly by the CLI commands in `cli/main.py`
for standalone, single-stage invocations -- this module is the one place the stage logic
lives. `fit`/`predict` import real adapters lazily, inside their own functions, so this module
itself stays importable without torch (SPEC.md 4.3).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from labari.config import Config, ConfigError
from labari.constants import (
    HEADLINE_COLUMN,
    ID_COLUMN,
    LABEL_COLUMN,
    LANGUAGE_COLUMN,
    TEXT_COLUMN,
)
from labari.data.audit import audit_splits
from labari.data.loading import Splits, apply_smoke, load_splits
from labari.metrics.report import evaluate_predictions
from labari.postprocess import apply_post_params, tune_post_params
from labari.signals import read_signals, write_meta, write_signals
from labari.submission.builder import build_submission, write_submission
from labari.tasks.headline import lead_fallback
from labari.tasks.topic import majority_label
from labari.utils.runs import RunDir
from labari.utils.timing import timed

logger = logging.getLogger(__name__)

STAGES: tuple[str, ...] = (
    "audit",
    "baseline",
    "fit",
    "predict",
    "tune",
    "apply",
    "evaluate",
    "submit",
)


class PipelineError(Exception):
    """Raised when a pipeline stage fails. The underlying error is recorded in the run
    directory's `meta.json`; earlier stages' outputs are left intact.
    """


def _train_and_dev_frames(
    splits: Splits, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per SPEC.md 7.6: `train_on_dev` appends dev to the training data and disables
    dev-based monitoring (only used for the final run, with hyperparameters already frozen).
    """
    if config.train.train_on_dev:
        return pd.concat([splits.train, splits.dev], ignore_index=True), None
    return splits.train, splits.dev


def _load_predictions(predictions_dir: str, split: str) -> dict[str, dict[str, str]]:
    path = Path(predictions_dir) / f"predictions_{split}.jsonl"
    if not path.is_file():
        raise ConfigError(f"predictions file not found: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["id"]: row for row in rows}


def _merge_timings(run_dir: RunDir, timings: dict[str, float]) -> None:
    path = run_dir.path / "timings.json"
    existing = json.loads(path.read_text()) if path.is_file() else {}
    existing.update(timings)
    run_dir.write_json("timings.json", existing)


# -- stages, each (config, run_dir) -> a small dict of results for the caller to report ------


def stage_audit(config: Config, run_dir: RunDir) -> dict[str, Any]:
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    report = audit_splits(splits)
    run_dir.write_json("audit.json", report)
    return {"report": report}


def stage_baseline(config: Config, run_dir: RunDir) -> dict[str, Any]:
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    majority = majority_label(list(splits.train[LABEL_COLUMN]))
    fallback_min = config.post.headline.fallback_min_words
    fallback_max = config.post.headline.fallback_max_words

    def lead_headlines(texts: Sequence[str]) -> list[str]:
        return [lead_fallback(text, fallback_min, fallback_max) for text in texts]

    dev_topics = [majority] * len(splits.dev)
    dev_headlines = lead_headlines(list(splits.dev[TEXT_COLUMN]))
    report = evaluate_predictions(
        splits.dev, dev_topics, dev_headlines, rouge_tokenizers=config.eval.rouge_tokenizers
    )

    test_topics = [majority] * len(splits.test)
    test_headlines = lead_headlines(list(splits.test[TEXT_COLUMN]))
    submission = build_submission(splits.test, test_topics, test_headlines)

    run_dir.write_json("metrics.json", report.to_dict())
    submission_path = run_dir.resolve("submission.csv")
    write_submission(submission, submission_path, splits.test)
    return {"report": report, "submission_path": submission_path}


def stage_fit(config: Config, run_dir: RunDir) -> dict[str, Any]:
    from labari.models import causal_lora, seq2seq  # noqa: F401  (registers the adapters)
    from labari.models.registry import create_adapter

    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    adapter = create_adapter(config, config.seed)
    train_frame, dev_frame = _train_and_dev_frames(splits, config)

    timings: dict[str, float] = {}
    with timed("fit", timings):
        adapter.fit(train_frame, dev=dev_frame)

    checkpoint_path = run_dir.resolve("checkpoint")
    adapter.save(checkpoint_path)
    run_dir.write_json("training_log.json", adapter.training_log)
    _merge_timings(run_dir, timings)
    return {
        "adapter_name": adapter.name,
        "num_parameters": adapter.num_parameters(),
        "checkpoint_path": checkpoint_path,
    }


def stage_predict(config: Config, run_dir: RunDir) -> dict[str, Any]:
    from labari.models import causal_lora, seq2seq  # noqa: F401  (registers the adapters)
    from labari.models.registry import create_adapter

    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    adapter = create_adapter(config, config.seed)

    timings: dict[str, float] = {}
    own_checkpoint = run_dir.path / "checkpoint"
    if config.model.checkpoint_path:
        adapter.load(config.model.checkpoint_path)
    elif own_checkpoint.exists():
        # A `fit` stage already ran in this same run directory; reuse it instead of
        # retraining, whether that happened earlier in this call or in a previous one.
        adapter.load(own_checkpoint)
    else:
        train_frame, dev_frame = _train_and_dev_frames(splits, config)
        with timed("fit", timings):
            adapter.fit(train_frame, dev=dev_frame)

    signals_dir = run_dir.resolve("signals")
    for split_name, frame in (("dev", splits.dev), ("test", splits.test)):
        with timed(f"predict_{split_name}", timings):
            texts = list(frame[TEXT_COLUMN])
            languages = list(frame[LANGUAGE_COLUMN])
            topic_scores = adapter.score_topics(texts, languages)
            headline_candidates = adapter.generate_headlines(texts, languages, config.decode)
        ids = list(frame[ID_COLUMN])
        write_signals(signals_dir, split_name, ids, topic_scores, headline_candidates)

    write_meta(
        signals_dir,
        backbone_id=config.model.hf_id,
        num_parameters=adapter.num_parameters(),
        config=config,
        decode=config.decode,
        seed=config.seed,
        timings=timings,
    )
    _merge_timings(run_dir, timings)
    return {"signals_dir": signals_dir}


def stage_tune(config: Config, run_dir: RunDir) -> dict[str, Any]:
    signals_dir = config.signals_dir or str(run_dir.path / "signals")
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    dev_ids, dev_topic_scores, dev_headline_candidates = read_signals(signals_dir, "dev")
    dev_truth = splits.dev.set_index(ID_COLUMN).loc[dev_ids].reset_index()

    post_params = tune_post_params(
        dev_languages=list(dev_truth[LANGUAGE_COLUMN]),
        dev_topic_scores=dev_topic_scores,
        dev_headline_candidates=dev_headline_candidates,
        dev_true_labels=list(dev_truth[LABEL_COLUMN]),
        dev_true_headlines=list(dev_truth[HEADLINE_COLUMN]),
        train=splits.train,
        config=config,
    )
    post_params_path = run_dir.write_json("post_params.json", post_params)
    return {"post_params": post_params, "post_params_path": post_params_path}


def stage_apply(config: Config, run_dir: RunDir) -> dict[str, Any]:
    signals_dir = config.signals_dir or str(run_dir.path / "signals")
    post_params_path = config.post_params_path or str(run_dir.path / "post_params.json")
    if not Path(post_params_path).is_file():
        raise ConfigError(f"post_params file not found: {post_params_path}")
    post_params = json.loads(Path(post_params_path).read_text())
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)

    predictions_paths: dict[str, Path] = {}
    for split_name, frame in (("dev", splits.dev), ("test", splits.test)):
        ids, topic_scores, headline_candidates = read_signals(signals_dir, split_name)
        aligned = frame.set_index(ID_COLUMN).loc[ids].reset_index()
        topics, headlines = apply_post_params(
            languages=list(aligned[LANGUAGE_COLUMN]),
            texts=list(aligned[TEXT_COLUMN]),
            topic_scores=topic_scores,
            headline_candidates=headline_candidates,
            post_params=post_params,
            post_config=config.post,
        )
        predictions_path = run_dir.resolve(f"predictions_{split_name}.jsonl")
        with predictions_path.open("w") as handle:
            for row_id, topic, headline in zip(ids, topics, headlines, strict=True):
                row = {"id": row_id, "topic": topic, "headline": headline}
                handle.write(json.dumps(row) + "\n")
        predictions_paths[split_name] = predictions_path
    return {"predictions_paths": predictions_paths}


def _bertscore_fn(config: Config) -> Callable[[Sequence[str], Sequence[str]], list[float]]:
    """A `bertscore_fn` for `evaluate_predictions`, bound to `config.eval`'s backbone/batch
    size and the resolved device. Imports `bert_score` (via `metrics.bertscore`) lazily, since
    it's optional and the slow part of evaluation (SPEC.md 8.4).
    """
    from labari.metrics.bertscore import bertscore_f1
    from labari.utils.device import pick_device

    device = pick_device(config)

    def scorer(predictions: Sequence[str], references: Sequence[str]) -> list[float]:
        return bertscore_f1(
            predictions,
            references,
            model_type=config.eval.bertscore_model,
            batch_size=config.eval.bertscore_batch_size,
            device=device,
        )

    return scorer


def stage_evaluate(config: Config, run_dir: RunDir) -> dict[str, Any]:
    predictions_dir = config.predictions_dir or str(run_dir.path)
    predictions_by_id = _load_predictions(predictions_dir, "dev")
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    dev = splits.dev
    missing = [row_id for row_id in dev[ID_COLUMN] if row_id not in predictions_by_id]
    if missing:
        raise ConfigError(f"missing prediction(s) for id(s): {missing[:5]}")

    dev_topics = [predictions_by_id[row_id]["topic"] for row_id in dev[ID_COLUMN]]
    dev_headlines = [predictions_by_id[row_id]["headline"] for row_id in dev[ID_COLUMN]]
    bertscore_fn = _bertscore_fn(config) if config.eval.compute_bertscore else None
    report = evaluate_predictions(
        dev,
        dev_topics,
        dev_headlines,
        rouge_tokenizers=config.eval.rouge_tokenizers,
        bertscore_fn=bertscore_fn,
    )
    metrics_path = run_dir.write_json("metrics.json", report.to_dict())
    return {"report": report, "metrics_path": metrics_path}


def stage_submit(config: Config, run_dir: RunDir) -> dict[str, Any]:
    predictions_dir = config.predictions_dir or str(run_dir.path)
    predictions_by_id = _load_predictions(predictions_dir, "test")
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    test = splits.test
    missing = [row_id for row_id in test[ID_COLUMN] if row_id not in predictions_by_id]
    if missing:
        raise ConfigError(f"missing prediction(s) for id(s): {missing[:5]}")

    test_topics = [predictions_by_id[row_id]["topic"] for row_id in test[ID_COLUMN]]
    test_headlines = [predictions_by_id[row_id]["headline"] for row_id in test[ID_COLUMN]]
    submission = build_submission(test, test_topics, test_headlines)
    submission_path = run_dir.resolve("submission.csv")
    write_submission(submission, submission_path, test)
    return {"submission_path": submission_path}


_STAGE_FUNCTIONS: dict[str, Callable[[Config, RunDir], dict[str, Any]]] = {
    "audit": stage_audit,
    "baseline": stage_baseline,
    "fit": stage_fit,
    "predict": stage_predict,
    "tune": stage_tune,
    "apply": stage_apply,
    "evaluate": stage_evaluate,
    "submit": stage_submit,
}

# Relative paths (inside a run directory) whose presence marks a stage complete.
_STAGE_OUTPUTS: dict[str, tuple[str, ...]] = {
    "audit": ("audit.json",),
    "baseline": ("metrics.json", "submission.csv"),
    "fit": ("checkpoint",),
    "predict": ("signals/meta.json",),
    "tune": ("post_params.json",),
    "apply": ("predictions_dev.jsonl", "predictions_test.jsonl"),
    "evaluate": ("metrics.json",),
    "submit": ("submission.csv",),
}


def run_pipeline(config: Config, stages: Sequence[str], run_dir: RunDir | None = None) -> RunDir:
    """Run `stages` in order inside one run directory (created fresh unless `run_dir` is
    given, to resume or iterate on an existing one). A stage is skipped if its output files
    already exist under a run directory whose stored config matches `config` exactly. Raises
    `PipelineError` on the first failing stage, having already recorded the error in that run
    directory's `meta.json` and left every earlier stage's outputs intact.
    """
    unknown = [s for s in stages if s not in _STAGE_FUNCTIONS]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; known stages: {list(_STAGE_FUNCTIONS)}")

    if run_dir is None:
        run_dir = RunDir.create(config.runs_dir, config.run_name, config.to_dict())

    stored_config = json.loads((run_dir.path / "config.json").read_text())
    # Round-trip the current config through JSON too before comparing: `Config.to_dict()`
    # keeps tuple-typed fields as tuples, but `stored_config` (read back from disk) has them
    # as lists, so comparing the two directly would never match.
    current_config = json.loads(json.dumps(config.to_dict(), default=str))
    config_matches = stored_config == current_config

    timings: dict[str, float] = {}
    for stage_name in stages:
        outputs = _STAGE_OUTPUTS[stage_name]
        already_done = config_matches and all((run_dir.path / p).exists() for p in outputs)
        if already_done:
            logger.info(
                "skipping stage %r: outputs already exist under an unchanged config",
                stage_name,
            )
            continue

        try:
            with timed(stage_name, timings):
                _STAGE_FUNCTIONS[stage_name](config, run_dir)
        except Exception as exc:
            meta_path = run_dir.path / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            meta["error"] = {"stage": stage_name, "message": str(exc)}
            run_dir.write_json("meta.json", meta)
            _merge_timings(run_dir, timings)
            raise PipelineError(f"stage {stage_name!r} failed: {exc}") from exc
        finally:
            _release_gpu_memory()

    _merge_timings(run_dir, timings)
    return run_dir


def _release_gpu_memory() -> None:
    """Each of `fit`/`predict`/`evaluate` builds and drops its own model in this same
    process; without an explicit collection pass, a model's GPU memory can outlive its stage
    (e.g. via a reference cycle between an optimizer and the parameters it tracks), starving
    the next stage. Found on a real Kaggle run: `predict` OOM'd immediately after a `fit` that
    had otherwise finished cleanly, well under the GPU's capacity on its own.
    """
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
