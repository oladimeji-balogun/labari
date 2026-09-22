# Running the backbone bake-off on Kaggle

This is the M3 bake-off (SPEC.md section 9.3): compare candidate backbones on a real T4 GPU and
pick one, using the tie-break rule in section 1.2 (higher pooled macro-F1, then smaller
parameter count, then shorter runtime).

## 1. One-time setup

1. Create a new Kaggle notebook.
2. **Add data**: attach this competition's dataset as a notebook input (search for it under
   "Add Input"). Don't hard-code its path — `locate_data_dir` finds it automatically under
   `/kaggle/input/*` or `/kaggle/input/*/*` (a competition attached through Kaggle's current,
   kagglehub-backed "Add Input" flow mounts one level deeper, at
   `/kaggle/input/competitions/<slug>/`, than a plain dataset).
3. **Settings**: Accelerator = GPU T4 x2 (or x1), Internet = On (needed to install the package
   and download backbone weights from the Hub; this is separate from whether the *final graded*
   notebook needs internet, which is still open question Q4).
4. First cell:

   ```python
   %cd /kaggle/working
   !rm -rf /kaggle/working/labari_repo
   !git clone https://github.com/oladimeji-balogun/labari.git /kaggle/working/labari_repo
   %cd /kaggle/working/labari_repo
   %pip install -q -e ".[train,eval]"

   import sys
   sys.path.insert(0, "/kaggle/working/labari_repo/src")
   ```

   (Requires the repo to be pushed to GitHub first — ask if it isn't yet. Cloning the repo,
   rather than `pip install`ing straight from a git URL, is what gets you `configs/base.yaml`
   and `configs/models/*.yaml` as real files on disk — a plain `pip install git+...` only
   installs the Python package, not the config files sitting at the repo root, which is why
   `labari run configs/base.yaml ...` would otherwise fail with "config file not found".
   `%cd` changes the working directory for the rest of this notebook session, so every command
   below assumes it's still `/kaggle/working/labari_repo`.

   The clone directory is named `labari_repo`, not `labari`, deliberately: Kaggle notebooks
   put `/kaggle/working` on `sys.path` by default (so you can `import` your own saved
   scripts), and a clone directory literally named `labari` sitting directly under
   `/kaggle/working` is then indistinguishable, to Python's import system, from an (empty,
   broken) top-level `labari` package -- `import labari` resolves to that empty directory
   instead of the real code nested inside it at `src/labari/`, and fails confusingly on any
   submodule with `ModuleNotFoundError: No module named 'labari.data'` even though the bare
   `import labari` line itself doesn't error.

   The `rm -rf` first is deliberate and always safe to re-run: if a previous attempt was
   interrupted partway (e.g. by a kernel restart), the clone directory can be left with an
   incomplete checkout. The leading `%cd /kaggle/working` matters too: if a previous cell
   already `%cd`'d into the directory about to be removed, `rm -rf`ing it while still standing
   inside it breaks the whole session's notion of "current directory" (every subsequent `!`
   and `%cd` then fails with a `getcwd`/"No such file or directory" error, recoverable only by
   restarting the kernel) -- moving out to a directory that is never deleted, before deleting
   anything, avoids that.

   The trailing `sys.path.insert(...)` matters too: an editable install's import hook is only
   picked up automatically at kernel *startup*, not mid-session, so without it `import labari`
   in a later cell fails with `ModuleNotFoundError: No module named 'labari'` even though this
   cell's `pip install` completed with no error -- the fix isn't to restart the kernel (that
   works, but wastes the whole clone+install), it's to put the source directory on `sys.path`
   directly, in the same cell, so nothing later in this session depends on a restart.)

   To pick up a code change pushed after this cell already ran, in a **fresh kernel that
   hasn't imported `labari` yet** (e.g. right after a restart), run this instead of re-cloning:

   ```python
   !git -C /kaggle/working/labari_repo pull
   %pip install -q -e "/kaggle/working/labari_repo[train,eval]"

   import sys
   sys.path.insert(0, "/kaggle/working/labari_repo/src")
   ```

   If `labari` was already imported earlier in this same session, this won't pick up the
   change: Python caches an already-imported module in memory and won't re-read it from disk
   just because the file changed underneath it, regardless of `sys.path`. Restart the kernel
   first in that case.

5. Verify the GPU and data path are found:

   ```python
   import torch
   from labari.data.locate import locate_data_dir

   print("CUDA available:", torch.cuda.is_available())
   if torch.cuda.is_available():
       print("GPU:", torch.cuda.get_device_name(0))
   # The real download has no dev.csv (section 1.3's M2 correction), so only train/test are
   # required here -- dev is derived from train at run time via derive_dev_from_train below.
   print("data dir:", locate_data_dir(filenames=["train.csv", "test.csv"]))
   ```

## 2. Run each candidate

Same stratified sample, epochs, seed, and decoding across candidates (section 9.3). Repeat
this cell per candidate, changing only the model config file and `run_name`:

```python
!labari run stages=fit,predict,tune,apply,evaluate \
  configs/base.yaml configs/models/afriteva_v2_base.yaml \
  data.derive_dev_from_train=true \
  train.epochs=3 \
  train.batch_size=2 train.grad_accum_steps=16 \
  eval.compute_bertscore=true \
  runs_dir=/kaggle/working/runs run_name=bakeoff_afriteva
```

(No need to pass `data.data_dir` — `load_splits` now falls back to `locate_data_dir`'s
defaults, including `/kaggle/input/*` and `/kaggle/input/*/*`, automatically when the
configured one isn't there. `data.derive_dev_from_train=true` is required, though: the real
download has no `dev.csv`, so without it every stage that needs a dev split fails with the
same `DataError` the setup check above would hit if it asked for `dev.csv` too.)

`train.batch_size=2 train.grad_accum_steps=16` (same effective batch size of 32 as the
defaults `batch_size=8`/`grad_accum_steps=4`) is required on a T4: its 16 GB of dedicated VRAM
is much tighter than the M1 Max's unified memory the defaults were tuned against, and full
fp32 fine-tuning of a ~428M-parameter model at `batch_size=8`/`max_source_tokens=768` OOMs on
a single T4. Keep this override identical across every candidate for a fair comparison; if a
larger candidate (e.g. Qwen2.5-0.5B) still OOMs at `batch_size=2`, drop to `batch_size=1
train.grad_accum_steps=32` for that candidate specifically (effective batch size unchanged),
which SPEC.md section 9.3's protocol allows since only epochs, seed, and decoding need to
match exactly.

Candidate config files already in the repo (`configs/models/`):

| File | Backbone | Verified Hub id | Parameters |
|---|---|---|---|
| `afriteva_v2_base.yaml` | AfriTeVa V2 base | `castorini/afriteva_v2_base` | 428,850,432 (verified) |
| `mt5_base.yaml` | mT5-base | `google/mt5-base` | ~580M (not yet verified locally) |
| `qwen2_5_0_5b_instruct.yaml` | Qwen2.5-0.5B-Instruct + LoRA | `Qwen/Qwen2.5-0.5B-Instruct` | not yet verified locally |

Swap the second config file and `run_name` for each candidate. If time is tight, add
`smoke=true smoke_rows=<n>` consistently across *all* candidates to subsample — the comparison
stays fair as long as every candidate uses the same subsample size and seed, even though it's
a smaller sample than the full dev set section 9.3 describes.

## 3. Compare results

```python
import json
from pathlib import Path

rows = []
for run_dir in sorted(Path("/kaggle/working/runs").glob("*bakeoff_*")):
    meta = json.loads((run_dir / "signals" / "meta.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    timings = json.loads((run_dir / "timings.json").read_text())
    rows.append(
        {
            "run": run_dir.name,
            "backbone": meta["backbone_id"],
            "params": meta["num_parameters"],
            "macro_f1": metrics["macro_f1"],
            "rouge_l": metrics["rouge_l"],
            "bertscore": metrics["bertscore"],
            "final_score": metrics["final_score"],
            "fit_seconds": timings.get("fit"),
        }
    )

import pandas as pd

pd.DataFrame(rows).sort_values("final_score", ascending=False)
```

Pick the backbone with the highest `final_score`; on a near-tie (within ~0.01, section 9.3),
prefer the smaller `params` count, then the shorter `fit_seconds`.

## 4. Notes

- `eval.compute_bertscore=true` is off by default (it's the slow part of evaluation, section
  8.4) — turn it on for the bake-off since section 9.3 wants it in the comparison.
- Gemma 3 270M (an "optional" candidate per section 9.1) is gate-locked on the Hub and needs a
  Hugging Face token plus accepting its license before it can be downloaded; not set up here.
- mT5-base and Qwen2.5-0.5B-Instruct's exact parameter counts aren't verified yet (only that
  their Hub ids exist and load) — `signals/meta.json`'s `num_parameters` from each bake-off run
  is the real, authoritative number once you've actually run them.
