"""run_pipeline (SPEC.md 7.11): chaining stages inside one run directory, idempotent
skipping, and failure semantics. Uses only the audit/baseline stages (torch-free) here;
`test_cli_postprocess_stages.py` covers the full fit->predict->tune->apply->evaluate->submit
chain through the CLI's `run` command against a tiny offline model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import labari.pipeline as pipeline_module
from labari.config import Config, DataConfig, ModelConfig
from labari.data.synthetic import write_synthetic_dataset
from labari.pipeline import PipelineError, run_pipeline
from labari.utils.runs import RunDir


def _config(data_dir: Path, runs_dir: Path, run_name: str = "test", seed: int = 42) -> Config:
    return Config(
        data=DataConfig(data_dir=str(data_dir)),
        model=ModelConfig(adapter="seq2seq", hf_id="tiny/test"),
        runs_dir=str(runs_dir),
        run_name=run_name,
        seed=seed,
    )


def test_run_pipeline_chains_audit_then_baseline_in_one_run_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    runs_dir = tmp_path / "runs"
    config = _config(data_dir, runs_dir)

    run_dir = run_pipeline(config, ["audit", "baseline"])

    assert (run_dir.path / "audit.json").is_file()
    assert (run_dir.path / "metrics.json").is_file()
    assert (run_dir.path / "submission.csv").is_file()
    assert (run_dir.path / "timings.json").is_file()
    timings = json.loads((run_dir.path / "timings.json").read_text())
    assert "audit" in timings
    assert "baseline" in timings


def test_run_pipeline_skips_a_stage_already_done_under_the_same_config(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    runs_dir = tmp_path / "runs"
    config = _config(data_dir, runs_dir)

    run_dir = run_pipeline(config, ["audit"])
    audit_mtime = (run_dir.path / "audit.json").stat().st_mtime_ns

    # Re-running the same stage against the same run dir + config should skip it (file
    # untouched), not redo the work.
    run_pipeline(config, ["audit"], run_dir=run_dir)
    assert (run_dir.path / "audit.json").stat().st_mtime_ns == audit_mtime


def test_run_pipeline_reruns_a_stage_when_the_config_changed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    runs_dir = tmp_path / "runs"
    config = _config(data_dir, runs_dir)

    run_dir = run_pipeline(config, ["audit"])
    audit_mtime = (run_dir.path / "audit.json").stat().st_mtime_ns

    changed_config = _config(data_dir, runs_dir, seed=config.seed + 1)
    run_pipeline(changed_config, ["audit"], run_dir=run_dir)
    assert (run_dir.path / "audit.json").stat().st_mtime_ns != audit_mtime


def test_run_pipeline_stops_and_records_the_error_on_failure(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    runs_dir = tmp_path / "runs"
    # tune's own default signals_dir (this run's signals/) won't exist since predict never
    # ran, so it must fail with a clear error, leaving audit's output intact.
    config = _config(data_dir, runs_dir)

    with pytest.raises(PipelineError):
        run_pipeline(config, ["audit", "tune"])

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "audit.json").is_file()
    assert not (run_dir / "post_params.json").exists()
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["error"]["stage"] == "tune"


def test_run_pipeline_rejects_an_unknown_stage(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    config = _config(data_dir, tmp_path / "runs")
    with pytest.raises(ValueError, match="unknown stage"):
        run_pipeline(config, ["not_a_real_stage"])


def test_run_pipeline_releases_gpu_memory_after_every_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each stage builds and drops its own model in this same process; without releasing GPU
    # memory between them, a model's memory can outlive its stage (e.g. via a reference cycle
    # between an optimizer and the parameters it tracks) and starve the next one -- found on a
    # real Kaggle run where `predict` OOM'd right after a `fit` that had otherwise finished
    # cleanly. This doesn't need a real GPU: it just confirms the release hook runs once per
    # stage, including on failure.
    calls: list[None] = []
    monkeypatch.setattr(pipeline_module, "_release_gpu_memory", lambda: calls.append(None))

    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    config = _config(data_dir, tmp_path / "runs")

    run_pipeline(config, ["audit", "baseline"])
    assert len(calls) == 2

    fresh_run_dir = RunDir.create(config.runs_dir, "fresh", {})
    with pytest.raises(PipelineError):
        run_pipeline(config, ["audit", "tune"], run_dir=fresh_run_dir)
    assert len(calls) == 4  # audit succeeds, then tune fails -- both still release


def test_run_pipeline_can_resume_an_existing_run_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    runs_dir = tmp_path / "runs"
    config = _config(data_dir, runs_dir)

    run_dir = RunDir.create(config.runs_dir, config.run_name, config.to_dict())
    returned = run_pipeline(config, ["audit"], run_dir=run_dir)
    assert returned.path == run_dir.path
    assert (run_dir.path / "audit.json").is_file()
