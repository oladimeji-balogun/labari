"""Generate the graded notebook from src/ (SPEC.md section 11).

Each package module becomes its own `%%writefile` cell: the cell's visible content is exactly
that module's real source (fully readable, one module per cell, per section 11.1), and running
it materialises the real package on disk inside the notebook's own working directory. A later
cell then does a normal `import labari...` against that freshly-written package, so every
internal `from labari.x import y` in the source resolves exactly as it does in this repo --
no external install of our own code, no cell depending on state from a previous session
(section 11.2). Only third-party dependencies are pip-installed, and at run time the chosen
backbone's weights are downloaded from the Hub (needs internet, open question Q4).

Excludes `cli/` (the command-line layer has no place inside a notebook that calls the pipeline
stages directly) and everything under `scripts/`/`tests/` (dev-only), per section 11.2.

Usage: `python notebooks/build_notebook.py <output.ipynb> <config file>... [dotted.key=value]...`
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf
import yaml
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "labari"

sys.path.insert(0, str(REPO_ROOT / "src"))
from labari.config import Config, load_config  # noqa: E402

# (relative path under src/labari/, one-line description) in dependency order (SPEC.md 4.3).
MODULE_ORDER: list[tuple[str, str]] = [
    ("constants.py", "Labels, column names, id suffixes, score weights."),
    ("text.py", "Whitespace and Unicode helpers."),
    ("config.py", "Typed, layered configuration."),
    ("utils/seed.py", "Seed every source of randomness."),
    ("utils/timing.py", "Accumulate wall time per stage."),
    ("utils/runs.py", "RunDir: one run's output directory."),
    ("utils/device.py", "Device selection policy: CUDA, else MPS, else CPU."),
    ("data/synthetic.py", "A small synthetic stand-in dataset, for smoke mode."),
    ("data/loading.py", "Read/validate the competition CSVs; smoke subsampling."),
    ("data/locate.py", "Find the data directory, locally or on Kaggle."),
    ("data/audit.py", "The data audit report."),
    ("metrics/classification.py", "Pooled macro-F1 and accuracy."),
    ("metrics/rouge.py", "ROUGE-L with pluggable tokenizers."),
    ("metrics/bertscore.py", "Lazy BERTScore wrapper."),
    ("metrics/report.py", "The merged score report."),
    ("tasks/formatting.py", "Model input formatting."),
    ("tasks/mbr.py", "Minimum Bayes Risk candidate selection."),
    ("tasks/topic.py", "Topic decision and class-bias tuning."),
    ("tasks/headline.py", "Headline cleanup, filters, lead-sentence fallback."),
    ("models/base.py", "The adapter protocol."),
    ("models/registry.py", "Adapter registry: name to factory."),
    ("models/sampling.py", "Language-aware training sampler."),
    ("models/seq2seq.py", "AfriTeVa V2 / mT5 seq2seq adapter."),
    ("models/causal_lora.py", "Causal LM adapter with LoRA (Qwen family)."),
    ("submission/validator.py", "The submission contract."),
    ("submission/builder.py", "Build and write the submission CSV."),
    ("signals.py", "Read and write the signal cache."),
    ("postprocess.py", "Post-processing: class-bias, length bounds, headline ablation."),
    ("pipeline.py", "Stage orchestration: run_pipeline and each stage's logic."),
]

INIT_FILES: list[str] = [
    "__init__.py",
    "data/__init__.py",
    "metrics/__init__.py",
    "tasks/__init__.py",
    "models/__init__.py",
    "submission/__init__.py",
    "utils/__init__.py",
]

# Pinned to what this repo has actually been developed and tested against (uv.lock). Refresh
# by re-running `uv pip list --format=freeze` and updating this list when dependencies change.
PINNED_INSTALLS: list[str] = [
    "torch==2.14.0",
    "transformers==5.17.0",
    "peft==0.21.0",
    "accelerate==1.15.0",
    "sentencepiece==0.2.2",
    "safetensors==0.8.0",
    "protobuf==7.36.2",
    "torchao==0.18.0",
    "rouge-score==0.1.2",
    "bert-score==0.3.13",
]

STAGES: tuple[str, ...] = ("fit", "predict", "tune", "apply", "evaluate", "submit")


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _writefile_cell(rel_path: str, source: str) -> nbf.NotebookNode:
    return new_code_cell(f"%%writefile {rel_path}\n{source}")


def build_notebook(config: Config, git_commit: str | None) -> nbf.NotebookNode:
    """Build the graded notebook for `config`. `git_commit` (from the repo this was generated
    from) is embedded in the build-info cell.
    """
    nb = new_notebook()
    cells = nb.cells

    cells.append(
        new_markdown_cell(
            "# Labari: Multilingual Topic Generation for Nigerian Languages\n\n"
            f"Backbone: `{config.model.hf_id}` (`{config.model.adapter}` adapter). "
            "Parameter count and total runtime are filled in programmatically below, from "
            "the adapter and the stage timings -- never typed by hand.\n\n"
            "Generated by `notebooks/build_notebook.py`; do not hand-edit this file."
        )
    )

    cells.append(new_markdown_cell("## Setup"))
    installs = " \\\n    ".join(PINNED_INSTALLS)
    cells.append(
        new_code_cell(
            f"%pip install -q \\\n    {installs}\n\n"
            "# labari is text-only (no vision or audio models). Kaggle's base image ships\n"
            "# torchvision/torchaudio built against its own default torch version, which\n"
            "# conflicts with the exact torch version pinned above -- left in place, that\n"
            "# conflict can make transformers' lazy-import system fail with a confusing\n"
            '# "Could not import module" error for a totally unrelated model class.\n'
            "%pip uninstall -y -q torchvision torchaudio"
        )
    )
    cells.append(
        new_code_cell(
            "import torch\n\n"
            'print("torch:", torch.__version__)\n'
            'print("CUDA available:", torch.cuda.is_available())\n'
            "if torch.cuda.is_available():\n"
            '    print("device:", torch.cuda.get_device_name(0))\n'
        )
    )
    cells.append(
        new_code_cell(
            "# Flip to True for a fast, correctness-only run on a shrunken dataset. The\n"
            "# submitted run always uses False.\n"
            "SMOKE = False\n"
        )
    )

    cells.append(new_markdown_cell("## Build info"))
    cells.append(
        new_markdown_cell(
            f"Generated from commit `{git_commit or 'unknown'}`. "
            "The exact resolved config used to generate this notebook follows, written to "
            "disk and reloaded below so the run uses precisely these values (with only "
            "`smoke` overridden by the `SMOKE` switch above)."
        )
    )
    cells.append(_writefile_cell("build_config.yaml", yaml.safe_dump(config.to_dict())))

    cells.append(
        new_markdown_cell("## Code\n\nThe package, one module per cell, in dependency order.")
    )
    package_dirs = sorted(
        {
            str(Path("src/labari") / Path(rel_path).parent)
            for rel_path in [*INIT_FILES, *(m for m, _ in MODULE_ORDER)]
        }
    )
    package_dirs_literal = "[\n" + "".join(f'    "{d}",\n' for d in package_dirs) + "]"
    cells.append(
        new_code_cell(
            "# `%%writefile` doesn't create parent directories, so make them first.\n"
            "from pathlib import Path\n\n"
            f"for _dir in {package_dirs_literal}:\n"
            "    Path(_dir).mkdir(parents=True, exist_ok=True)\n"
        )
    )
    for rel_path in INIT_FILES:
        # `%%writefile` errors on a genuinely empty cell body, so a truly-empty __init__.py
        # gets a single blank line instead of zero bytes -- semantically identical to Python.
        source = (SRC_ROOT / rel_path).read_text() or "\n"
        cells.append(_writefile_cell(f"src/labari/{rel_path}", source))
    for rel_path, description in MODULE_ORDER:
        source = (SRC_ROOT / rel_path).read_text()
        cells.append(new_markdown_cell(f"### `{rel_path}`\n\n{description}"))
        cells.append(_writefile_cell(f"src/labari/{rel_path}", source))

    cells.append(new_markdown_cell("## Run"))
    cells.append(
        new_code_cell(
            "import sys\n\n"
            'sys.path.insert(0, "src")\n\n'
            "from labari.config import load_config\n"
            "from labari.pipeline import run_pipeline, stage_baseline\n"
            "from labari.utils.runs import RunDir\n\n"
            'config = load_config(["build_config.yaml"], overrides=[f"smoke={SMOKE}"])\n'
            "print(config.to_dict())\n"
        )
    )
    cells.append(
        new_code_cell(
            "# The model-free floor, for the merged-score table's baseline row.\n"
            'baseline_run = RunDir.create(config.runs_dir, "baseline", config.to_dict())\n'
            "baseline_result = stage_baseline(config, baseline_run)\n"
            'print(baseline_result["report"].to_markdown())\n'
        )
    )
    cells.append(
        new_code_cell(
            "# The real system: fit, predict, tune, apply, evaluate, submit, chained inside\n"
            "# one run directory.\n"
            f"final_run = run_pipeline(config, {STAGES!r})\n"
            'print(f"outputs in {final_run.path}")\n'
        )
    )

    cells.append(new_markdown_cell("## Results"))
    cells.append(
        new_code_cell(
            "import json\n\n"
            'final_report = json.loads((final_run.path / "metrics.json").read_text())\n'
            'baseline_report = baseline_result["report"].to_dict()\n\n'
            "def _row(name, report):\n"
            "    return (\n"
            "        f\"| {name} | {report['n']} | {report['macro_f1']:.3f} | \"\n"
            "        f\"{report['rouge_l'].get(report['primary_tokenizer']):.3f} | \"\n"
            "        f\"{report['bertscore'] if report['bertscore'] is not None else 'n/a'} | \"\n"
            "        f\"{report['gen_score'] if report['gen_score'] is not None else 'n/a'} | \"\n"
            "        f\"{report['final_score'] if report['final_score'] is not None "
            "else 'n/a'} |\"\n"
            "    )\n\n"
            'print("| | n | Macro-F1 | ROUGE-L | BERTScore | GenScore | Final |")\n'
            'print("|---|---|---|---|---|---|---|")\n'
            'print(_row("baseline", baseline_report))\n'
            'print(_row("final", final_report))\n'
            "print()\n"
            'tokenizer = final_report["primary_tokenizer"]\n'
            'for language, stats in final_report["per_language"].items():\n'
            '    row = {**stats, "primary_tokenizer": tokenizer, '
            '"rouge_l": {tokenizer: stats["rouge_l"]}}\n'
            "    print(_row(language, row))\n"
        )
    )
    cells.append(
        new_code_cell(
            "# A few dev examples per language: prediction next to truth.\n"
            "import pandas as pd\n\n"
            "from labari.data.loading import apply_smoke, load_splits\n\n"
            "splits = apply_smoke(load_splits(config.data, seed=config.seed), config)\n"
            'predictions_path = final_run.path / "predictions_dev.jsonl"\n'
            "prediction_lines = predictions_path.read_text().splitlines()\n"
            'predictions_by_id = {row["id"]: row for row in '
            "(json.loads(line) for line in prediction_lines)}\n"
            'for language, group in splits.dev.groupby("language"):\n'
            '    print(f"--- {language} ---")\n'
            "    for _, row in group.head(2).iterrows():\n"
            '        pred = predictions_by_id[row["id"]]\n'
            "        print(f\"  true:      {row['label']!r} / {row['headline']!r}\")\n"
            "        print(f\"  predicted: {pred['topic']!r} / {pred['headline']!r}\")\n"
        )
    )

    cells.append(new_markdown_cell("## Model card"))
    cells.append(
        new_code_cell(
            'signals_meta = json.loads((final_run.path / "signals" / "meta.json").read_text())\n'
            'timings = json.loads((final_run.path / "timings.json").read_text())\n'
            "total_runtime = sum(timings.values())\n"
            'is_lora = config.model.adapter == "causal_lora"\n'
            'fine_tuning = "LoRA" if is_lora else "full fine-tuning"\n'
            "print(\n"
            "    f\"Backbone: {signals_meta['backbone_id']} | \"\n"
            "    f\"Parameters: {signals_meta['num_parameters']:,} | \"\n"
            '    f"Fine-tuning: {fine_tuning} | "\n'
            '    f"Total runtime: {total_runtime:.1f}s"\n'
            ")\n"
        )
    )

    cells.append(
        new_markdown_cell(
            "## Discussion\n\n"
            "_(Fill in by hand after reviewing the real results above -- 5 to 8 sentences: "
            "what moved the merged score, which task was harder, which language was hardest, "
            "and a guess at why -- tokenizer coverage, pretraining data, training set size, "
            "orthography.)_"
        )
    )

    cells.append(new_markdown_cell("## Submission check"))
    cells.append(
        new_code_cell(
            "import hashlib\n\n"
            "from labari.submission.validator import validate_file\n\n"
            'submission_path = final_run.path / "submission.csv"\n'
            "# Validate against the exact test split the pipeline predicted on (loaded above),\n"
            "# rather than re-locating the raw file -- this also works when config.data.synthetic\n"
            "# is set, where there is no persistent raw test.csv to re-locate.\n"
            'test_path = final_run.path / "submission_check_test.csv"\n'
            "splits.test.to_csv(test_path, index=False)\n"
            "problems = validate_file(submission_path, test_path)\n"
            'print("valid:", not problems, problems)\n\n'
            "content = submission_path.read_bytes()\n"
            'print("rows (incl. header):", content.count(b"\\n"))\n'
            'print("sha256:", hashlib.sha256(content).hexdigest())\n\n'
            "pd.read_csv(submission_path).head()\n"
        )
    )
    cells.append(
        new_code_cell(
            "import shutil\n\n"
            "# Kaggle's own submission mechanisms expect the file at this exact, fixed\n"
            "# top-level path -- not nested under runs/<timestamp>/, which is ambiguous\n"
            "# once more than one run directory exists (e.g. after a re-run).\n"
            'kaggle_working = Path("/kaggle/working")\n'
            "if kaggle_working.is_dir():\n"
            '    shutil.copy(submission_path, kaggle_working / "submission.csv")\n'
            '    print("copied to", kaggle_working / "submission.csv")\n'
        )
    )

    return nb


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="path to write the generated .ipynb to")
    parser.add_argument("configs_and_overrides", nargs="+")
    args = parser.parse_args(argv)

    paths = [a for a in args.configs_and_overrides if "=" not in a]
    overrides = [a for a in args.configs_and_overrides if "=" in a]
    config = load_config(paths, overrides)

    notebook = build_notebook(config, git_commit=_git_commit())
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output_path)
    print(f"notebook written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
