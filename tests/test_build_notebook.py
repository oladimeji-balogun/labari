"""notebooks/build_notebook.py (SPEC.md 11): the generated notebook's structure, and (as a
slower, real end-to-end check) that it actually executes top to bottom via nbclient.
`notebooks/` isn't a package under `src/`, so the module is loaded from its file path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import nbformat as nbf
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "notebooks" / "build_notebook.py"

_spec = importlib.util.spec_from_file_location("build_notebook", MODULE_PATH)
assert _spec is not None and _spec.loader is not None
build_notebook_module = importlib.util.module_from_spec(_spec)
sys.modules["build_notebook"] = build_notebook_module
_spec.loader.exec_module(build_notebook_module)

from labari.config import Config, ModelConfig  # noqa: E402


def _all_writefile_targets(nb: nbf.NotebookNode) -> list[str]:
    targets = []
    for cell in nb.cells:
        if cell.cell_type == "code" and cell.source.startswith("%%writefile "):
            first_line = cell.source.splitlines()[0]
            targets.append(first_line.removeprefix("%%writefile "))
    return targets


def test_build_notebook_writes_every_module_in_order_and_excludes_cli() -> None:
    config = Config(model=ModelConfig(adapter="seq2seq", hf_id="tiny/test"))
    nb = build_notebook_module.build_notebook(config, git_commit="deadbeef")

    nbf.validate(nb)

    targets = _all_writefile_targets(nb)
    expected = [
        f"src/labari/{rel_path}"
        for rel_path in [
            *build_notebook_module.INIT_FILES,
            *(rel_path for rel_path, _ in build_notebook_module.MODULE_ORDER),
        ]
    ]
    # Every module is written, and the init files (needed for the sub-packages to import)
    # come before the modules that live under them.
    for path in expected:
        assert path in targets
    assert targets.index("src/labari/data/__init__.py") < targets.index(
        "src/labari/data/loading.py"
    )
    assert not any("/cli/" in path or path.endswith("/cli") for path in targets)


def test_build_notebook_main_writes_a_valid_notebook_file(tmp_path: Path) -> None:
    output = tmp_path / "generated.ipynb"
    exit_code = build_notebook_module.main(
        [
            str(output),
            str(REPO_ROOT / "configs" / "base.yaml"),
            "model.adapter=seq2seq",
            "model.hf_id=tiny/test",
            "data.synthetic=true",
        ]
    )

    assert exit_code == 0
    nb = nbf.read(output, as_version=4)
    nbf.validate(nb)


@pytest.mark.slow
def test_generated_notebook_executes_end_to_end(tmp_path: Path) -> None:
    """The real M6 verification (SPEC.md 11.3): runs the generated notebook, unmodified, in a
    fresh kernel against a genuinely tiny public seq2seq checkpoint (~120K params) so this
    stays fast while still exercising the real Hub-download and `%%writefile`-then-import path
    -- not a monkeypatched model, since nbclient's kernel is a separate process the test can't
    patch into.
    """
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")

    output = tmp_path / "generated.ipynb"
    exit_code = build_notebook_module.main(
        [
            str(output),
            str(REPO_ROOT / "configs" / "base.yaml"),
            "model.adapter=seq2seq",
            "model.hf_id=hf-internal-testing/tiny-random-t5",
            "data.synthetic=true",
            "smoke=true",
            "smoke_rows=20",
        ]
    )
    assert exit_code == 0

    exec_dir = tmp_path / "exec"
    exec_dir.mkdir()
    nb = nbf.read(output, as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(exec_dir)}}
    )
    client.execute()

    outputs = [
        out.get("text", "")
        for cell in nb.cells
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
    ]
    assert any("valid: True" in text for text in outputs)
