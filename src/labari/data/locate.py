"""Find the data directory, locally or on Kaggle, without hard-coding a competition slug."""

from __future__ import annotations

import glob
from collections.abc import Sequence
from pathlib import Path

from labari.data.loading import DataError

# A competition attached via Kaggle's newer kagglehub-backed "Add Input" flow mounts one
# level deeper than a plain dataset: /kaggle/input/competitions/<slug>/, not
# /kaggle/input/<slug>/ -- so both depths are searched, still without hard-coding a slug.
DEFAULT_CANDIDATES: tuple[str, ...] = (
    "data/raw",
    "/kaggle/input/*",
    "/kaggle/input/*/*",
    ".",
)


def locate_data_dir(
    candidates: Sequence[str] = DEFAULT_CANDIDATES,
    filenames: Sequence[str] = ("train.csv", "dev.csv", "test.csv"),
) -> Path:
    """Return the first candidate root that contains every file in `filenames`. Candidates
    containing glob characters (e.g. `/kaggle/input/*`) are expanded and tried in sorted
    order. Raises `DataError` listing every path searched.
    """
    searched: list[str] = []
    for candidate in candidates:
        is_glob = any(ch in candidate for ch in "*?[")
        roots = sorted(glob.glob(candidate)) if is_glob else [candidate]
        for root in roots:
            searched.append(root)
            root_path = Path(root)
            if root_path.is_dir() and all((root_path / name).is_file() for name in filenames):
                return root_path
    raise DataError(
        f"could not locate a data directory containing {list(filenames)}; searched: {searched}"
    )
