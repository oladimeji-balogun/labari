"""The `labari` command-line entry point (SPEC.md 7.10).

Subcommands take config files as positional arguments and `dotted.key=value` overrides; no
flags are needed. This is the only module allowed to print — everything below it uses
`logging`. M1 implements `audit`, `baseline`, and `validate`; M3 adds `fit` and `predict`; the
remaining stages (`tune`, `apply`, `evaluate`, `submit`) land in M4.

`fit` and `predict` need real backbones registered, which need torch -- but only when those
specific commands run: they import `labari.models.seq2seq`/`causal_lora` lazily, inside their
own functions, so this module itself (and `audit`/`baseline`/`validate`) stay importable
without torch (SPEC.md 4.3).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import pandas as pd

from labari.config import Config, ConfigError, load_config
from labari.constants import ID_COLUMN, LANGUAGE_COLUMN, TEXT_COLUMN
from labari.data.audit import audit_splits, format_audit
from labari.data.loading import DataError, Splits, apply_smoke, load_splits
from labari.metrics.report import evaluate_predictions
from labari.models.registry import AdapterRegistryError, create_adapter
from labari.signals import write_meta, write_signals
from labari.submission.builder import build_submission, write_submission
from labari.submission.validator import SubmissionError, validate_file
from labari.tasks.headline import lead_fallback
from labari.tasks.topic import majority_label
from labari.utils.runs import RunDir
from labari.utils.timing import timed

logger = logging.getLogger(__name__)


def _split_args(args: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI positional args into config file paths and `dotted.key=value` overrides."""
    paths = [a for a in args if "=" not in a]
    overrides = [a for a in args if "=" in a]
    return paths, overrides


def _load_config(args: Sequence[str]) -> Config:
    paths, overrides = _split_args(args)
    return load_config(paths, overrides)


def _run_audit(args: Sequence[str]) -> int:
    config = _load_config(args)
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    report = audit_splits(splits)

    run_dir = RunDir.create(config.runs_dir, config.run_name, config.to_dict())
    run_dir.write_json("audit.json", report)

    print(format_audit(report))
    print(f"\naudit written to {run_dir.resolve('audit.json')}")
    return 0


def _run_baseline(args: Sequence[str]) -> int:
    config = _load_config(args)
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)

    majority = majority_label(list(splits.train["label"]))
    fallback_min = config.post.headline.fallback_min_words
    fallback_max = config.post.headline.fallback_max_words

    def lead_headlines(texts: Sequence[str]) -> list[str]:
        return [lead_fallback(text, fallback_min, fallback_max) for text in texts]

    dev_topics = [majority] * len(splits.dev)
    dev_headlines = lead_headlines(list(splits.dev["text"]))
    report = evaluate_predictions(
        splits.dev, dev_topics, dev_headlines, rouge_tokenizers=config.eval.rouge_tokenizers
    )

    test_topics = [majority] * len(splits.test)
    test_headlines = lead_headlines(list(splits.test["text"]))
    submission = build_submission(splits.test, test_topics, test_headlines)

    run_dir = RunDir.create(config.runs_dir, config.run_name, config.to_dict())
    run_dir.write_json("metrics.json", report.to_dict())
    submission_path = run_dir.resolve("submission.csv")
    write_submission(submission, submission_path, splits.test)

    print(report.to_markdown())
    print(f"\nsubmission written to {submission_path}")
    if config.smoke:
        print(
            "WARNING: smoke mode ran on a shrunken dataset. "
            "This submission.csv must not be uploaded to the leaderboard."
        )
    return 0


def _train_and_dev_frames(
    splits: Splits, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per SPEC.md 7.6: `train_on_dev` appends dev to the training data and disables
    dev-based monitoring (only used for the final run, with hyperparameters already frozen).
    """
    if config.train.train_on_dev:
        return pd.concat([splits.train, splits.dev], ignore_index=True), None
    return splits.train, splits.dev


def _run_fit(args: Sequence[str]) -> int:
    from labari.models import causal_lora, seq2seq  # noqa: F401  (registers the adapters)

    config = _load_config(args)
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    adapter = create_adapter(config, config.seed)
    train_frame, dev_frame = _train_and_dev_frames(splits, config)

    timings: dict[str, float] = {}
    with timed("fit", timings):
        adapter.fit(train_frame, dev=dev_frame)

    run_dir = RunDir.create(config.runs_dir, config.run_name, config.to_dict())
    checkpoint_path = run_dir.resolve("checkpoint")
    adapter.save(checkpoint_path)
    run_dir.write_json("training_log.json", adapter.training_log)
    run_dir.write_json("timings.json", timings)

    print(f"trained {adapter.name} ({adapter.num_parameters()} parameters)")
    print(f"checkpoint written to {checkpoint_path}")
    return 0


def _run_predict(args: Sequence[str]) -> int:
    from labari.models import causal_lora, seq2seq  # noqa: F401  (registers the adapters)

    config = _load_config(args)
    splits = apply_smoke(load_splits(config.data, seed=config.seed), config)
    adapter = create_adapter(config, config.seed)

    timings: dict[str, float] = {}
    if config.model.checkpoint_path:
        adapter.load(config.model.checkpoint_path)
    else:
        train_frame, dev_frame = _train_and_dev_frames(splits, config)
        with timed("fit", timings):
            adapter.fit(train_frame, dev=dev_frame)

    run_dir = RunDir.create(config.runs_dir, config.run_name, config.to_dict())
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

    print(f"signals written to {signals_dir}")
    return 0


def _run_validate(args: Sequence[str]) -> int:
    if len(args) != 2:
        print("usage: labari validate <submission.csv> <test.csv>", file=sys.stderr)
        return 1
    submission_path, test_path = args
    problems = validate_file(submission_path, test_path)
    if problems:
        for problem in problems:
            print(f"INVALID: {problem}")
        return 1
    print("OK: submission is valid")
    return 0


_COMMANDS = {
    "audit": _run_audit,
    "baseline": _run_baseline,
    "fit": _run_fit,
    "predict": _run_predict,
    "validate": _run_validate,
}


def main(argv: Sequence[str] | None = None) -> int:
    """The `labari` entry point. Returns a process exit code rather than calling `sys.exit`
    itself, so it stays testable.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="labari")
    parser.add_argument("command", choices=sorted(_COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parsed = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        return _COMMANDS[parsed.command](parsed.args)
    except (ConfigError, DataError, SubmissionError, AdapterRegistryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
