import json
from pathlib import Path

import pandas as pd
import pytest

from labari.cli.main import main
from labari.data.synthetic import write_synthetic_dataset


def test_audit_writes_report_and_prints_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    runs_dir = tmp_path / "runs"
    exit_code = main(
        [
            "audit",
            "configs/base.yaml",
            "data.synthetic=true",
            "smoke=true",
            f"runs_dir={runs_dir}",
            "run_name=test_audit",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "== train" in captured.out

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "audit.json").is_file()
    report = json.loads((run_dirs[0] / "audit.json").read_text())
    assert "splits" in report


def test_baseline_writes_metrics_and_valid_submission(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    runs_dir = tmp_path / "runs"
    exit_code = main(
        [
            "baseline",
            "configs/base.yaml",
            "data.synthetic=true",
            "smoke=true",
            f"runs_dir={runs_dir}",
            "run_name=test_baseline",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Macro-F1" in captured.out
    assert "must not be uploaded" in captured.out

    run_dir = next(runs_dir.iterdir())
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "submission.csv").is_file()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["bertscore"] is None


def test_baseline_without_smoke_does_not_print_the_smoke_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    runs_dir = tmp_path / "runs"
    exit_code = main(
        [
            "baseline",
            "configs/base.yaml",
            "data.synthetic=true",
            f"runs_dir={runs_dir}",
            "run_name=test_baseline_full",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "must not be uploaded" not in captured.out


def test_validate_valid_submission_returns_zero(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=1)
    runs_dir = tmp_path / "runs"
    main(
        [
            "baseline",
            "configs/base.yaml",
            f"data.data_dir={data_dir}",
            f"runs_dir={runs_dir}",
            "run_name=for_validate",
        ]
    )
    run_dir = next(runs_dir.iterdir())
    exit_code = main(["validate", str(run_dir / "submission.csv"), str(data_dir / "test.csv")])
    assert exit_code == 0


def test_validate_invalid_submission_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    data_dir = tmp_path / "data"
    write_synthetic_dataset(data_dir, seed=1)
    bad_submission = tmp_path / "bad.csv"
    pd.DataFrame({"id": ["nope"], "prediction": ["x"]}).to_csv(bad_submission, index=False)
    exit_code = main(["validate", str(bad_submission), str(data_dir / "test.csv")])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "INVALID" in captured.out


def test_config_error_is_caught_and_returns_one(capsys: pytest.CaptureFixture) -> None:
    exit_code = main(["baseline", "nonexistent_config.yaml"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "error:" in captured.err
