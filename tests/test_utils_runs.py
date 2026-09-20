import json
from pathlib import Path

from labari.utils.runs import RunDir


def test_create_makes_a_stamped_directory_with_meta_and_config(tmp_path: Path) -> None:
    run_dir = RunDir.create(tmp_path, "my_run", {"seed": 42})
    assert run_dir.path.parent == tmp_path
    assert run_dir.path.name.endswith("_my_run")
    assert (run_dir.path / "meta.json").is_file()
    assert (run_dir.path / "config.json").is_file()


def test_meta_json_has_name_time_and_commit(tmp_path: Path) -> None:
    run_dir = RunDir.create(tmp_path, "my_run", {})
    meta = json.loads((run_dir.path / "meta.json").read_text())
    assert meta["name"] == "my_run"
    assert "created_utc" in meta
    assert "git_commit" in meta


def test_config_json_matches_given_config(tmp_path: Path) -> None:
    config = {"seed": 42, "smoke": True}
    run_dir = RunDir.create(tmp_path, "my_run", config)
    written = json.loads((run_dir.path / "config.json").read_text())
    assert written == config


def test_resolve_creates_parent_directories_but_not_the_file(tmp_path: Path) -> None:
    run_dir = RunDir.create(tmp_path, "my_run", {})
    target = run_dir.resolve("signals", "dev_ids.json")
    assert target.parent.is_dir()
    assert not target.exists()


def test_write_json_writes_and_returns_path(tmp_path: Path) -> None:
    run_dir = RunDir.create(tmp_path, "my_run", {})
    path = run_dir.write_json("post_params.json", {"bias": [0.1, 0.2]})
    assert json.loads(path.read_text()) == {"bias": [0.1, 0.2]}


def test_two_runs_with_the_same_name_get_unique_directories(tmp_path: Path) -> None:
    run_a = RunDir.create(tmp_path, "same_name", {})
    run_b = RunDir.create(tmp_path, "same_name", {})
    assert run_a.path != run_b.path
