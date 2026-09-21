"""The `labari` command-line entry point (SPEC.md 7.10).

Subcommands take config files as positional arguments and `dotted.key=value` overrides; no
flags are needed. This is the only module allowed to print — everything below it uses
`logging`. M1 implements `audit`, `baseline`, and `validate`; M3 adds `fit` and `predict`; M4
adds `tune`, `apply`, `evaluate`, `submit`, and `run` (the generic pipeline).

Every stage's actual logic lives in `labari.pipeline` as a `stage_<name>(config, run_dir)`
function, shared between this module's single-stage commands (each makes its own fresh run
directory) and `run_pipeline` (which chains several stages inside one run directory, skipping
ones already done). `fit`/`predict` need real backbones registered, which need torch -- but
only when those specific commands run: `stage_fit`/`stage_predict` import
`labari.models.seq2seq`/`causal_lora` lazily, inside themselves, so this module (and every
other command) stay importable without torch (SPEC.md 4.3).

`tune`, `apply`, `evaluate`, and `submit`, run standalone, read the prior stage's output from
a config field (`signals_dir`, `post_params_path`, `predictions_dir`) if set, or else from
this command's own fresh run directory (which will be empty, so this only actually works
standalone when the field is set) -- see `labari.pipeline` for the fallback rule each stage
uses, which is what also lets `run` chain stages without repeating that config.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from labari.config import Config, ConfigError, load_config
from labari.data.audit import format_audit
from labari.data.loading import DataError
from labari.models.registry import AdapterRegistryError
from labari.pipeline import (
    STAGES,
    PipelineError,
    run_pipeline,
    stage_apply,
    stage_audit,
    stage_baseline,
    stage_evaluate,
    stage_fit,
    stage_predict,
    stage_submit,
    stage_tune,
)
from labari.signals import SignalCacheError
from labari.submission.validator import SubmissionError, validate_file
from labari.utils.runs import RunDir

logger = logging.getLogger(__name__)


def _split_args(args: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI positional args into config file paths and `dotted.key=value` overrides."""
    paths = [a for a in args if "=" not in a]
    overrides = [a for a in args if "=" in a]
    return paths, overrides


def _load_config(args: Sequence[str]) -> Config:
    paths, overrides = _split_args(args)
    return load_config(paths, overrides)


def _new_run_dir(config: Config) -> RunDir:
    return RunDir.create(config.runs_dir, config.run_name, config.to_dict())


def _smoke_warning(config: Config) -> None:
    if config.smoke:
        print(
            "WARNING: smoke mode ran on a shrunken dataset. "
            "This submission.csv must not be uploaded to the leaderboard."
        )


def _run_audit(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_audit(config, run_dir)
    print(format_audit(result["report"]))
    print(f"\naudit written to {run_dir.resolve('audit.json')}")
    return 0


def _run_baseline(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_baseline(config, run_dir)
    print(result["report"].to_markdown())
    print(f"\nsubmission written to {result['submission_path']}")
    _smoke_warning(config)
    return 0


def _run_fit(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_fit(config, run_dir)
    print(f"trained {result['adapter_name']} ({result['num_parameters']} parameters)")
    print(f"checkpoint written to {result['checkpoint_path']}")
    return 0


def _run_predict(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_predict(config, run_dir)
    print(f"signals written to {result['signals_dir']}")
    return 0


def _run_tune(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_tune(config, run_dir)
    for entry in result["post_params"]["ablation"]:
        print(entry)
    print(f"\nheadline options chosen: {result['post_params']['headline_options']}")
    print(f"post_params written to {result['post_params_path']}")
    return 0


def _run_apply(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    stage_apply(config, run_dir)
    print(f"predictions written to {run_dir.path}")
    return 0


def _run_evaluate(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_evaluate(config, run_dir)
    print(result["report"].to_markdown())
    print(f"\nmetrics written to {result['metrics_path']}")
    return 0


def _run_submit(args: Sequence[str]) -> int:
    config = _load_config(args)
    run_dir = _new_run_dir(config)
    result = stage_submit(config, run_dir)
    print(f"submission written to {result['submission_path']}")
    _smoke_warning(config)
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


def _run_run(args: Sequence[str]) -> int:
    """`labari run stages=<comma,separated,list> [resume=<run dir>] <config...>`: chains
    stages inside one run directory via `run_pipeline`, skipping any whose outputs already
    exist under an unchanged config. `resume=<run dir>` re-enters a previous `run`'s output
    directory instead of starting a fresh one, which is what makes that skipping meaningful
    from the CLI (SPEC.md 7.11).
    """
    stage_tokens = [a for a in args if a.startswith("stages=")]
    if not stage_tokens:
        print(
            f"usage: labari run stages=<comma,separated,list from {list(STAGES)}> <config...>",
            file=sys.stderr,
        )
        return 1
    stages = [s for s in stage_tokens[-1].split("=", 1)[1].split(",") if s]
    resume_tokens = [a for a in args if a.startswith("resume=")]
    remaining = [a for a in args if not a.startswith("stages=") and not a.startswith("resume=")]

    config = _load_config(remaining)
    resume_dir = RunDir(Path(resume_tokens[-1].split("=", 1)[1])) if resume_tokens else None
    run_dir = run_pipeline(config, stages, run_dir=resume_dir)
    print(f"pipeline finished ({', '.join(stages)}); outputs in {run_dir.path}")
    return 0


_COMMANDS = {
    "audit": _run_audit,
    "baseline": _run_baseline,
    "fit": _run_fit,
    "predict": _run_predict,
    "tune": _run_tune,
    "apply": _run_apply,
    "evaluate": _run_evaluate,
    "submit": _run_submit,
    "run": _run_run,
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
    except (
        ConfigError,
        DataError,
        SubmissionError,
        AdapterRegistryError,
        SignalCacheError,
        PipelineError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
