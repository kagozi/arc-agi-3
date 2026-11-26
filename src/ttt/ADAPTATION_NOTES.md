# What we're borrowing from ekinakyurek/marc, and what we're reimplementing

Reference clone: `src/_marc_reference/_upstream` (MIT license, gitignored,
re-vendor with `git clone --depth 1 https://github.com/ekinakyurek/marc.git`).

## Not reusable as-is

`marc`'s actual training code (`test_time_train.py`, `ttt/preprocess.py`) is
built on a **custom fork of torchtune** plus **Llama-3-specific** checkpoint
handling (`third_party/torchtune/recipes/lora_finetune_single_device.py`, and
hardcoded weight-name remapping like `w1`→`gate_proj`, `.attn`→`.self_attn`
in `test_time_train.py:364-375` that assumes Llama's naming scheme). This
does not transfer to Qwen2.5 and depends on an unmaintained fork
("still in progress making this repo clean" per their README). **Decision:
do not depend on torchtune/this fork.** Reimplement per-task LoRA TTT
natively with plain `transformers` + `peft` + `accelerate` + `bitsandbytes`
— the exact stack already proven working on our NRP namespace in
`agent-failure-rft/jobs/*.yaml` (pinned versions documented in this repo's
`CLAUDE.md`).

## Reusable concepts (reimplement in `src/harness/` and `src/ttt/`, don't copy code)

From `arclib/representers.py` + `arclib/messagers.py`:
- Grid serialization as a Python-list-literal string (`PythonListGridRepresenter`)
  — e.g. `[[1, 0], [0, 0]]` — is their best-performing format (`--new_format`
  in their CLI). Use this as our default serialization in `src/harness/`.
- Constants worth keeping conceptually: train/test sections separated by
  clear headers, consistent I/O separators.

From `ttt/preprocess.py` (`get_test_time_train_data`, `process_task`):
- **Leave-one-out / leave-two-out construction**: for a task with N train
  pairs, build N synthetic "fine-tune tasks" where one (or a combination of
  two) pair is held out as the synthetic test target and the rest are the
  synthetic train pairs. This is the core trick that turns 3-5 demonstration
  pairs into enough fine-tuning signal.
- **Geometric augmenters**: rotate (90/180/270), flip, reflect, transpose,
  translate, resolution/height/width scaling — applied to both input and
  output grids together (never breaking the input→output mapping).
- **Color permutation** + **example-order permutation** as additional
  augmentation passes, applied on top of the geometric ones.
- **Cap at `Nmax=250`** augmented instances per task (leave-1 data first,
  top up with leave-2 data if short, truncate+shuffle if over).
- Reimplement this exact recipe (leave-n-out + geometric augmenters + color/
  order permutation + Nmax cap) in `src/ttt/augment.py`, parameterized so our
  depth-ladder / context-shuffle perturbed tasks (built on RE-ARC) can flow
  through the same TTT pipeline as plain ARC-AGI-2 eval tasks.

## Hyperparameters to start from (their paper's defaults, re-tune for Qwen2.5-7B)

`lora_rank=128, lora_alpha=16.0, epochs=2, batch_size=2, learning_rate=5e-5`,
attention modules `[q_proj, v_proj]` + MLP (`gate_proj, down_proj, up_proj`).
These were tuned for Llama-3-8B; treat as a starting point, not a given, for
Qwen2.5-7B — budget a small LR/rank sweep on a handful of tasks before
committing to the full experiment grid.
