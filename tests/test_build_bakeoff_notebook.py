"""notebooks/build_bakeoff_notebook.py: the generated bake-off notebook is valid and contains
one cell per candidate. This is a structural check only -- unlike `build_notebook.py` (M6), this
notebook just clones the repo from GitHub rather than embedding source, so there's no
`%%writefile`-style risk to catch with a real execution test, and it needs a real Kaggle GPU
and dataset to run at all.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "notebooks" / "build_bakeoff_notebook.py"

_spec = importlib.util.spec_from_file_location("build_bakeoff_notebook", MODULE_PATH)
assert _spec is not None and _spec.loader is not None
build_bakeoff_notebook_module = importlib.util.module_from_spec(_spec)
sys.modules["build_bakeoff_notebook"] = build_bakeoff_notebook_module
_spec.loader.exec_module(build_bakeoff_notebook_module)


def test_build_bakeoff_notebook_is_valid_and_has_one_cell_per_candidate() -> None:
    nb = build_bakeoff_notebook_module.build_bakeoff_notebook()
    nbf.validate(nb)

    code_sources = [c.source for c in nb.cells if c.cell_type == "code"]
    assert any("git clone" in s for s in code_sources)
    assert any("locate_data_dir" in s for s in code_sources)

    for config_file, run_name, _label in build_bakeoff_notebook_module.CANDIDATES:
        matching = [s for s in code_sources if config_file in s and f"run_name={run_name}" in s]
        assert len(matching) == 1, f"expected exactly one run cell for {run_name}"

    assert any("sort_values" in s for s in code_sources)


def test_main_writes_a_valid_notebook_file(tmp_path: Path) -> None:
    output = tmp_path / "bakeoff.ipynb"
    exit_code = build_bakeoff_notebook_module.main([str(output)])

    assert exit_code == 0
    nb = nbf.read(output, as_version=4)
    nbf.validate(nb)
