# `arc_agi2_pipeline_walkthrough.ipynb`

Educational, single-notebook walkthrough of every layer in the pipeline
(data -> serialization -> prompting -> baseline inference -> scoring ->
TTT augmentation -> per-task LoRA fine-tuning), using Hugging Face
`transformers`/`peft` directly instead of the NRP-hosted endpoint the main
repo uses. Two real tasks are embedded directly in the notebook so it's
self-contained -- no need to attach the vendored `data/` directory as a
Kaggle Dataset.

## Running on Kaggle

1. Upload `arc_agi2_pipeline_walkthrough.ipynb` as a new Kaggle Notebook.
2. **Settings -> Accelerator -> GPU** (T4 x2 or P100 -- either is enough
   for the default small model).
3. **Settings -> Internet -> On** (the notebook downloads model weights
   from the Hugging Face Hub). This is the opposite of the real Kaggle
   *competition* submission environment, which must run fully offline --
   don't confuse the two.
4. Run all cells top to bottom.

## What's actually validated vs. just syntax-checked

Built and checked locally (`_build_walkthrough_notebook.py` is the
generator script, kept so edits are reviewable as a diff instead of raw
`.ipynb` JSON surgery):

- **Validated by direct execution** (pure Python, no GPU needed): data
  loading, grid serialization round-trip, prompt construction, scoring
  logic, and the full leave-n-out + augmentation pipeline (confirmed it
  produces 48 synthetic training tasks from `TASK_SMALL`'s 3 real train
  pairs).
- **Syntax-checked only** (this machine has no CUDA/torch): model loading,
  generation, LoRA setup, and the training loop. These mirror
  `src/harness/` and `src/ttt/train_single_task.py`, which *were* validated
  end-to-end on the real NRP cluster (see `jobs/README.md`) -- but the
  notebook's HF-direct versions haven't been run for real yet. First time
  you run this on Kaggle, watch for the same class of bug we hit on NRP
  (OOM from generating too many tokens on a large grid) -- the notebook's
  small default model/task are specifically chosen to avoid that, but if
  you swap in `Qwen2.5-7B-Instruct` or a bigger task, budget GPU memory
  accordingly.

## Reference pattern for a future real competition submission notebook

Inspected a competitor's actual Kaggle submission notebook (Tufa Labs'
"TAAF" deployment harness, kept locally for reference only --
`arc2-demo-duck-xkbl4-final.ipynb`, gitignored, not ours to redistribute).
It contains no solving logic at all (that's packaged privately in a
separate attached dataset) -- it's purely a deployment shim. Two patterns
from it are worth re-deriving ourselves (not copying) if we ever build a
real ARC Prize submission notebook, since this walkthrough notebook
deliberately doesn't need either of them:

- **Graceful wall-clock shutdown**: stop the solver and write
  `submission.json` some buffer before Kaggle's hard runtime limit, rather
  than risk a hard kill -- an ERROR'd run isn't scored at all, so letting
  the kernel get killed can only ever destroy a run that would have
  finished in time.
- **Robust dataset-mount-path probing**: Kaggle mounts attached datasets at
  slightly different paths depending on owner/slug collisions and whether
  it's a dataset vs. a utility-script attachment -- probe multiple
  candidate paths rather than hardcoding one.
