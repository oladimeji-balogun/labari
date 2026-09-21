"""Read and write the signal cache (SPEC.md 7.7): the seam's raw outputs -- topic log-scores
and ranked headline candidates -- cached per run so post-processing can be tuned without
retraining. Post-processing reads only these files (plus dev labels when tuning); this module
never imports torch, matching the dependency rule (SPEC.md 4.3).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from labari.config import Config, DecodeConfig


class SignalCacheError(Exception):
    """Raised when a signal cache is missing, malformed, or built from a different config."""


def config_hash(config: Config) -> str:
    """A stable hash of the fully resolved config, used to detect a stale signal cache."""
    payload = json.dumps(config.to_dict(), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    return result.stdout.strip() or None


def write_signals(
    signals_dir: str | Path,
    split: str,
    ids: Sequence[str],
    topic_scores: np.ndarray,
    headline_candidates: Sequence[Sequence[str]],
) -> None:
    """Write `{split}_ids.json`, `{split}_topic_scores.npy`, and `{split}_headlines.jsonl`
    into `signals_dir` for one split. Raises `ValueError` if the row counts disagree.
    """
    n = len(ids)
    if not (n == topic_scores.shape[0] == len(headline_candidates)):
        raise ValueError(
            f"length mismatch: {n} ids, {topic_scores.shape[0]} topic score rows, "
            f"{len(headline_candidates)} headline rows"
        )
    resolved = Path(signals_dir)
    resolved.mkdir(parents=True, exist_ok=True)

    (resolved / f"{split}_ids.json").write_text(json.dumps(list(ids)))
    np.save(resolved / f"{split}_topic_scores.npy", topic_scores.astype(np.float32))
    with (resolved / f"{split}_headlines.jsonl").open("w") as handle:
        for row_id, candidates in zip(ids, headline_candidates, strict=True):
            handle.write(json.dumps({"id": row_id, "candidates": list(candidates)}) + "\n")


def write_meta(
    signals_dir: str | Path,
    *,
    backbone_id: str,
    num_parameters: int,
    config: Config,
    decode: DecodeConfig,
    seed: int,
    timings: dict[str, float],
) -> None:
    """Write `meta.json`: backbone id, parameter count, config hash, decode config, git
    commit, seed, and stage timings.
    """
    resolved = Path(signals_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone_id": backbone_id,
        "num_parameters": num_parameters,
        "config_hash": config_hash(config),
        "decode": asdict(decode),
        "git_commit": _git_commit(),
        "seed": seed,
        "timings": timings,
    }
    (resolved / "meta.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def read_meta(signals_dir: str | Path) -> dict[str, Any]:
    """Read `meta.json`. Raises `SignalCacheError` if it's missing."""
    path = Path(signals_dir) / "meta.json"
    if not path.is_file():
        raise SignalCacheError(f"signal cache meta not found: {path}")
    return json.loads(path.read_text())


def check_config_hash(signals_dir: str | Path, config: Config) -> None:
    """Raise `SignalCacheError` if the cache at `signals_dir` was built from a config other
    than `config`.
    """
    meta = read_meta(signals_dir)
    expected = config_hash(config)
    actual = meta.get("config_hash")
    if actual != expected:
        raise SignalCacheError(
            f"{signals_dir}: signal cache config hash {actual!r} does not match the current "
            f"config hash {expected!r}; rerun predict"
        )


def read_signals(
    signals_dir: str | Path, split: str
) -> tuple[list[str], np.ndarray, list[list[str]]]:
    """Read `{split}_ids.json`, `{split}_topic_scores.npy`, and `{split}_headlines.jsonl` back,
    as `(ids, topic_scores, headline_candidates)`, aligned by position with `ids`. Raises
    `SignalCacheError` if a file is missing or the ids disagree across files.
    """
    resolved = Path(signals_dir)
    ids_path = resolved / f"{split}_ids.json"
    scores_path = resolved / f"{split}_topic_scores.npy"
    headlines_path = resolved / f"{split}_headlines.jsonl"
    for path in (ids_path, scores_path, headlines_path):
        if not path.is_file():
            raise SignalCacheError(f"signal cache file not found: {path}")

    ids: list[str] = json.loads(ids_path.read_text())
    topic_scores = np.load(scores_path)
    headline_rows = [
        json.loads(line) for line in headlines_path.read_text().splitlines() if line.strip()
    ]
    candidates_by_id = {row["id"]: row["candidates"] for row in headline_rows}
    if set(candidates_by_id) != set(ids):
        raise SignalCacheError(f"{headlines_path}: ids do not match {ids_path}")
    headline_candidates = [candidates_by_id[row_id] for row_id in ids]

    if not (len(ids) == topic_scores.shape[0] == len(headline_candidates)):
        raise SignalCacheError(
            f"{resolved}: row count mismatch across signal cache files for split {split!r}"
        )
    return ids, topic_scores, headline_candidates
