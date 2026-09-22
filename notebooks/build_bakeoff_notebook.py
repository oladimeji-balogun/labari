"""Generate a ready-to-upload Kaggle notebook for the M3 bake-off (SPEC.md section 9.3):
clone the repo, verify the GPU and data path, run each candidate backbone, then compare.

Unlike `build_notebook.py` (the M6 graded notebook, which embeds the package's own source so
it's fully self-contained and reproducible for grading), this notebook just clones the repo
from GitHub -- appropriate here since the bake-off is exploratory, not the graded submission.

Usage: `python notebooks/build_bakeoff_notebook.py <output.ipynb>`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_URL = "https://github.com/oladimeji-balogun/labari.git"
CLONE_DIR = "/kaggle/working/labari_repo"

# (model config file, run name, one-line label) -- SPEC.md section 9.1's bake-off candidates.
CANDIDATES: list[tuple[str, str, str]] = [
    ("configs/models/afriteva_v2_base.yaml", "bakeoff_afriteva", "AfriTeVa V2 base"),
    ("configs/models/mt5_base.yaml", "bakeoff_mt5", "mT5-base"),
    ("configs/models/qwen2_5_0_5b_instruct.yaml", "bakeoff_qwen", "Qwen2.5-0.5B-Instruct"),
]

# Same effective batch size (32) as the 9.4 recipe's batch_size=8/grad_accum_steps=4, but
# spread over smaller per-step batches -- a T4's 16 GB is too tight for the M1 Max-tuned
# defaults at max_source_tokens=768 (D34). If a candidate still OOMs at batch_size=2, drop to
# batch_size=1 grad_accum_steps=32 for that cell specifically (effective batch size unchanged).
BATCH_OVERRIDES = "train.batch_size=2 train.grad_accum_steps=16"


def _candidate_cell(config_file: str, run_name: str) -> nbf.NotebookNode:
    return new_code_cell(
        f"!labari run stages=fit,predict,tune,apply,evaluate \\\n"
        f"  configs/base.yaml {config_file} \\\n"
        f"  data.derive_dev_from_train=true \\\n"
        f"  train.epochs=3 \\\n"
        f"  {BATCH_OVERRIDES} \\\n"
        f"  eval.compute_bertscore=true \\\n"
        f"  runs_dir=/kaggle/working/runs run_name={run_name}"
    )


def build_bakeoff_notebook() -> nbf.NotebookNode:
    nb = new_notebook()
    cells = nb.cells

    cells.append(
        new_markdown_cell(
            "# Labari: M3 backbone bake-off\n\n"
            "Compares candidate backbones on a real T4 GPU (SPEC.md section 9.3). Before "
            "running: attach this competition's dataset under **Add Input**, and set "
            "**Accelerator = GPU T4** and **Internet = On** in notebook settings."
        )
    )

    cells.append(new_markdown_cell("## 1. Setup: clone the repo and install"))
    cells.append(
        new_code_cell(
            "%cd /kaggle/working\n"
            f"!rm -rf {CLONE_DIR}\n"
            f"!git clone {REPO_URL} {CLONE_DIR}\n"
            f"%cd {CLONE_DIR}\n"
            '%pip install -q -e ".[train,eval]"\n\n'
            "# An editable install's import hook is only picked up automatically at kernel\n"
            "# startup, not mid-session -- add the source directory directly so `import labari`\n"
            "# works right away in this same session, with no kernel restart needed.\n"
            "import sys\n\n"
            f'sys.path.insert(0, "{CLONE_DIR}/src")'
        )
    )

    cells.append(new_markdown_cell("## 2. Verify the GPU and data path"))
    cells.append(
        new_code_cell(
            "import torch\n\n"
            "from labari.data.locate import locate_data_dir\n\n"
            'print("CUDA available:", torch.cuda.is_available())\n'
            "if torch.cuda.is_available():\n"
            '    print("GPU:", torch.cuda.get_device_name(0))\n'
            'print("data dir:", locate_data_dir(filenames=["train.csv", "test.csv"]))'
        )
    )

    cells.append(new_markdown_cell("## 3. Run each candidate"))
    for config_file, run_name, label in CANDIDATES:
        cells.append(new_markdown_cell(f"### {label}"))
        cells.append(_candidate_cell(config_file, run_name))

    cells.append(new_markdown_cell("## 4. Compare results"))
    cells.append(
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n\n"
            "import pandas as pd\n\n"
            "rows = []\n"
            'for run_dir in sorted(Path("/kaggle/working/runs").glob("*bakeoff_*")):\n'
            '    meta = json.loads((run_dir / "signals" / "meta.json").read_text())\n'
            '    metrics = json.loads((run_dir / "metrics.json").read_text())\n'
            '    timings = json.loads((run_dir / "timings.json").read_text())\n'
            "    rows.append(\n"
            "        {\n"
            '            "run": run_dir.name,\n'
            '            "backbone": meta["backbone_id"],\n'
            '            "params": meta["num_parameters"],\n'
            '            "macro_f1": metrics["macro_f1"],\n'
            '            "rouge_l": metrics["rouge_l"],\n'
            '            "bertscore": metrics["bertscore"],\n'
            '            "final_score": metrics["final_score"],\n'
            '            "fit_seconds": timings.get("fit"),\n'
            "        }\n"
            "    )\n\n"
            'pd.DataFrame(rows).sort_values("final_score", ascending=False)'
        )
    )

    cells.append(
        new_markdown_cell(
            "Pick the backbone with the highest `final_score`; on a near-tie (within ~0.01, "
            "section 9.3), prefer the smaller `params` count, then the shorter `fit_seconds`."
        )
    )

    return nb


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="path to write the generated .ipynb to")
    args = parser.parse_args(argv)

    notebook = build_bakeoff_notebook()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)
    print(f"notebook written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
