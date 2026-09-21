"""`labari tune`/`apply`/`evaluate`/`submit`, and the full predict -> tune -> apply ->
evaluate -> submit -> validate pipeline chained by hand through the actual CLI, using the same
tiny offline T5 model as the fit/predict CLI tests (SPEC.md section 8, 7.10, 7.11).
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from labari.cli.main import main  # noqa: E402
from labari.data.synthetic import write_synthetic_dataset  # noqa: E402
from labari.submission.validator import validate_file  # noqa: E402


def _tiny_model():
    from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

    tokenizer = ByT5Tokenizer()
    config = T5Config(
        vocab_size=len(tokenizer),
        d_model=16,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        d_kv=8,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    return T5ForConditionalGeneration(config)


@pytest.fixture(autouse=True)
def _patch_tiny_seq2seq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: transformers.ByT5Tokenizer()
    )
    monkeypatch.setattr(
        transformers.AutoModelForSeq2SeqLM, "from_pretrained", lambda *a, **k: _tiny_model()
    )


def _base_args(data_dir: Path, runs_dir: Path, run_name: str) -> list[str]:
    return [
        "configs/base.yaml",
        f"data.data_dir={data_dir}",
        "model.adapter=seq2seq",
        "model.hf_id=tiny/test-backbone",
        "train.epochs=1",
        "train.batch_size=4",
        f"runs_dir={runs_dir}",
        f"run_name={run_name}",
    ]


def _one_run_dir(runs_dir: Path, suffix: str) -> Path:
    matches = [d for d in runs_dir.iterdir() if d.name.endswith(suffix)]
    assert len(matches) == 1, f"expected exactly one run dir ending in {suffix!r}, got {matches}"
    return matches[0]


def test_full_pipeline_predict_tune_apply_evaluate_submit_validate(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=7, sizes={"train": 20, "dev": 20, "test": 20})
    runs_dir = tmp_path / "runs"

    assert main(["predict", *_base_args(data_dir, runs_dir, "predict")]) == 0
    signals_dir = _one_run_dir(runs_dir, "predict") / "signals"

    assert (
        main(
            [
                "tune",
                *_base_args(data_dir, runs_dir, "tune"),
                f"signals_dir={signals_dir}",
            ]
        )
        == 0
    )
    post_params_path = _one_run_dir(runs_dir, "tune") / "post_params.json"
    assert post_params_path.is_file()

    assert (
        main(
            [
                "apply",
                *_base_args(data_dir, runs_dir, "apply"),
                f"signals_dir={signals_dir}",
                f"post_params_path={post_params_path}",
            ]
        )
        == 0
    )
    apply_dir = _one_run_dir(runs_dir, "apply")
    assert (apply_dir / "predictions_dev.jsonl").is_file()
    assert (apply_dir / "predictions_test.jsonl").is_file()

    assert (
        main(
            [
                "evaluate",
                *_base_args(data_dir, runs_dir, "evaluate"),
                f"predictions_dir={apply_dir}",
            ]
        )
        == 0
    )
    metrics_path = _one_run_dir(runs_dir, "evaluate") / "metrics.json"
    assert metrics_path.is_file()

    assert (
        main(
            [
                "submit",
                *_base_args(data_dir, runs_dir, "submit"),
                f"predictions_dir={apply_dir}",
            ]
        )
        == 0
    )
    submission_path = _one_run_dir(runs_dir, "submit") / "submission.csv"
    assert submission_path.is_file()

    assert validate_file(submission_path, data_dir / "test.csv") == []
    assert main(["validate", str(submission_path), str(data_dir / "test.csv")]) == 0


def test_labari_run_chains_the_full_pipeline_in_one_run_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=3, sizes={"train": 20, "dev": 20, "test": 20})
    runs_dir = tmp_path / "runs"
    stages = "fit,predict,tune,apply,evaluate,submit"

    exit_code = main(["run", f"stages={stages}", *_base_args(data_dir, runs_dir, "full_pipeline")])
    assert exit_code == 0

    run_dir = _one_run_dir(runs_dir, "full_pipeline")
    assert (run_dir / "checkpoint" / "model.pt").is_file()
    assert (run_dir / "signals" / "meta.json").is_file()
    assert (run_dir / "post_params.json").is_file()
    assert (run_dir / "predictions_dev.jsonl").is_file()
    assert (run_dir / "predictions_test.jsonl").is_file()
    assert (run_dir / "metrics.json").is_file()
    submission_path = run_dir / "submission.csv"
    assert submission_path.is_file()
    assert validate_file(submission_path, data_dir / "test.csv") == []

    # Resuming the same run dir with the same config should skip every stage (nothing to
    # redo) rather than retraining/repredicting from scratch.
    submission_mtime = submission_path.stat().st_mtime_ns
    exit_code_again = main(
        [
            "run",
            f"stages={stages}",
            f"resume={run_dir}",
            *_base_args(data_dir, runs_dir, "full_pipeline"),
        ]
    )
    assert exit_code_again == 0
    assert submission_path.stat().st_mtime_ns == submission_mtime


def test_tune_requires_signals_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    exit_code = main(["tune", *_base_args(data_dir, tmp_path / "runs", "tune_missing_signals")])
    assert exit_code == 1


def test_apply_requires_post_params_path(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    runs_dir = tmp_path / "runs"
    assert main(["predict", *_base_args(data_dir, runs_dir, "predict")]) == 0
    signals_dir = _one_run_dir(runs_dir, "predict") / "signals"
    exit_code = main(
        [
            "apply",
            *_base_args(data_dir, runs_dir, "apply_missing_params"),
            f"signals_dir={signals_dir}",
        ]
    )
    assert exit_code == 1


def test_evaluate_requires_predictions_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    exit_code = main(
        ["evaluate", *_base_args(data_dir, tmp_path / "runs", "evaluate_missing_predictions")]
    )
    assert exit_code == 1


def test_submit_requires_predictions_dir(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=0)
    exit_code = main(
        ["submit", *_base_args(data_dir, tmp_path / "runs", "submit_missing_predictions")]
    )
    assert exit_code == 1
