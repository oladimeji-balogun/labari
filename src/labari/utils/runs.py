"""`RunDir`: the on-disk home for one run's outputs (SPEC.md appendix A)."""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


@dataclass(frozen=True)
class RunDir:
    """A handle to one run's directory. Use `RunDir.create(...)` to stamp out a fresh one;
    construct `RunDir(path)` directly to reference an existing one (e.g. to read a previous
    stage's outputs).
    """

    path: Path

    @classmethod
    def create(cls, runs_dir: str | Path, run_name: str, config: dict[str, Any]) -> RunDir:
        """Create `<runs_dir>/<UTC timestamp>_<run_name>/` (unique even within the same
        second) and write its `meta.json` (name, UTC time, git commit) and `config.json`
        (the fully resolved config, as a plain dict).
        """
        base = Path(runs_dir)
        base.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y%m%dT%H%M%S%f")
        directory = base / f"{timestamp}_{run_name}"
        while directory.exists():
            directory = base / f"{timestamp}_{run_name}_{uuid.uuid4().hex[:6]}"
        directory.mkdir(parents=True)

        run_dir = cls(path=directory)
        run_dir.write_json(
            "meta.json",
            {"name": run_name, "created_utc": now.isoformat(), "git_commit": _git_commit()},
        )
        run_dir.write_json("config.json", config)
        return run_dir

    def resolve(self, *parts: str) -> Path:
        """Return a path inside this run directory for `parts`, creating parent directories
        as needed. Does not create the file itself.
        """
        target = self.path.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, name: str, data: Any) -> Path:
        """Write `data` as JSON to `name` inside this run directory and return the path."""
        target = self.resolve(name)
        target.write_text(json.dumps(data, indent=2, sort_keys=True, default=str))
        return target
