"""Generates notebooks/arc_agi2_pipeline_walkthrough.ipynb. Run this script
to regenerate the notebook after editing CELLS below -- easier to review as
a diff than hand-editing raw ipynb JSON. Not itself part of the pipeline.
"""
import json
import uuid
from pathlib import Path

TASK_FRACTAL = {"train": [{"input": [[6, 6, 0], [6, 0, 0], [0, 6, 6]], "output": [[6, 6, 0, 6, 6, 0, 0, 0, 0], [6, 0, 0, 6, 0, 0, 0, 0, 0], [0, 6, 6, 0, 6, 6, 0, 0, 0], [6, 6, 0, 0, 0, 0, 0, 0, 0], [6, 0, 0, 0, 0, 0, 0, 0, 0], [0, 6, 6, 0, 0, 0, 0, 0, 0], [0, 0, 0, 6, 6, 0, 6, 6, 0], [0, 0, 0, 6, 0, 0, 6, 0, 0], [0, 0, 0, 0, 6, 6, 0, 6, 6]]}, {"input": [[4, 0, 4], [0, 0, 0], [0, 4, 0]], "output": [[4, 0, 4, 0, 0, 0, 4, 0, 4], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 4, 0, 0, 0, 0, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 4, 0, 4, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 4, 0, 0, 0, 0]]}, {"input": [[0, 0, 0], [0, 0, 2], [2, 0, 2]], "output": [[0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 2], [0, 0, 0, 0, 0, 0, 2, 0, 2], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0, 0, 0, 2], [2, 0, 2, 0, 0, 0, 2, 0, 2]]}, {"input": [[2, 2, 2], [0, 0, 0], [0, 2, 2]], "output": [[2, 2, 2, 2, 2, 2, 2, 2, 2], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 2, 2, 0, 2, 2, 0, 2, 2], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 2, 2, 2, 2, 2, 2], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 2, 0, 2, 2]]}, {"input": [[0, 7, 7], [7, 7, 7], [0, 7, 7]], "output": [[0, 0, 0, 0, 7, 7, 0, 7, 7], [0, 0, 0, 7, 7, 7, 7, 7, 7], [0, 0, 0, 0, 7, 7, 0, 7, 7], [0, 7, 7, 0, 7, 7, 0, 7, 7], [7, 7, 7, 7, 7, 7, 7, 7, 7], [0, 7, 7, 0, 7, 7, 0, 7, 7], [0, 0, 0, 0, 7, 7, 0, 7, 7], [0, 0, 0, 7, 7, 7, 7, 7, 7], [0, 0, 0, 0, 7, 7, 0, 7, 7]]}], "test": [{"input": [[7, 0, 7], [7, 0, 7], [7, 7, 0]], "output": [[7, 0, 7, 0, 0, 0, 7, 0, 7], [7, 0, 7, 0, 0, 0, 7, 0, 7], [7, 7, 0, 0, 0, 0, 7, 7, 0], [7, 0, 7, 0, 0, 0, 7, 0, 7], [7, 0, 7, 0, 0, 0, 7, 0, 7], [7, 7, 0, 0, 0, 0, 7, 7, 0], [7, 0, 7, 7, 0, 7, 0, 0, 0], [7, 0, 7, 7, 0, 7, 0, 0, 0], [7, 7, 0, 7, 7, 0, 0, 0, 0]]}]}

TASK_SMALL = {"train": [{"input": [[7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 3, 7], [7, 7, 7, 3, 3, 3], [7, 7, 7, 7, 3, 7]], "output": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [0, 7, 7, 0, 7, 7, 9, 7, 7, 9, 7, 7, 0, 7, 7, 0], [0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0], [0, 7, 7, 0, 7, 7, 9, 7, 7, 9, 7, 7, 0, 7, 7, 0], [0, 7, 7, 0, 7, 7, 9, 7, 7, 9, 7, 7, 0, 7, 7, 0], [0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0], [0, 7, 7, 0, 7, 7, 9, 7, 7, 9, 7, 7, 0, 7, 7, 0], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}, {"input": [[7, 7, 7, 7, 7, 7], [7, 1, 7, 1, 7, 7], [7, 1, 1, 1, 7, 7], [7, 1, 7, 1, 7, 7], [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]], "output": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]}, {"input": [[7, 7, 7, 7, 7, 7], [7, 6, 7, 6, 7, 7], [7, 7, 6, 7, 7, 7], [7, 6, 7, 6, 7, 7], [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]], "output": [[0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [0, 7, 7, 0, 7, 7, 9, 7, 7, 9, 7, 7, 0, 7, 7, 0], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [0, 7, 7, 0, 7, 7, 9, 7, 7, 9, 7, 7, 0, 7, 7, 0], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0, 7, 7, 0]]}], "test": [{"input": [[7, 7, 2, 7, 2, 7], [7, 7, 7, 7, 7, 7], [7, 7, 2, 7, 2, 7], [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]], "output": [[7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7], [7, 0, 0, 7, 0, 9, 7, 9, 9, 7, 9, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7, 0, 0, 7], [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]]}]}

def _cell_id():
    return uuid.uuid4().hex[:16]

def md(text):
    return {"id": _cell_id(), "cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {"id": _cell_id(), "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}

CELLS = []

CELLS.append(md(
"""# ARC-AGI-2 Pipeline Walkthrough: Compositional Rule-Binding & Test-Time Training

This is the **educational, single-notebook companion** to the
[`arc-agi`](.) research repo (COLM 2027 project: *why do LLMs fail at
compositional, context-dependent rule-binding on ARC-AGI-2, and does
per-task test-time training fix it?*). It walks through every layer of the
pipeline end to end on ONE task at a time, so you can see exactly what each
piece does before trusting the full-scale version running on NRP.

**What this notebook is NOT**: it is not the Kaggle *competition submission*
notebook (that one must run fully offline, 2 attempts/task, under the
competition's efficiency limits). This notebook uses **Hugging Face
`transformers`/`peft` directly** and needs internet access (to download
model weights) -- turn Internet **ON** in this notebook's Settings. If you
later adapt this into a real competition submission, you'd need to vendor
the model weights as a Kaggle Dataset and turn internet back OFF.

**Layers covered, in order** (each maps 1:1 to a module in the repo):

| Layer | Repo module | What it does |
|---|---|---|
| 1 | `data/` | ARC task JSON format |
| 2 | `src/harness/serialize.py` | grid <-> text |
| 3 | `src/harness/prompt.py` | prompt construction |
| 4 | `src/harness/nrp_client.py` (here: HF instead) | baseline zero-shot inference |
| 5 | `src/harness/score.py` | scoring |
| 6 | `src/ttt/augment.py` | leave-n-out + augmentation for TTT |
| 7 | `src/ttt/train_single_task.py` | per-task LoRA test-time training |
| 8 | `annotations/rubric.md` | composition-depth / context-dependence labels (discussion only) |

**Kaggle GPU note, learned the hard way on the real NRP cluster**: a single
30x30-grid task's prompt + `max_new_tokens=2048` generation can OOM even a
20GB+ GPU in 4-bit. This notebook defaults to a **small model**
(`Qwen2.5-1.5B-Instruct`) and **small tasks** so every cell runs fast on a
free Kaggle GPU (T4/P100). Swap `MODEL_NAME` to `Qwen/Qwen2.5-7B-Instruct`
(the model the real research project uses) once you want to reproduce
actual results -- expect it to need a bigger GPU and more time."""
))

CELLS.append(md("## Layer 0: Setup"))

CELLS.append(code(
"""!pip install -q -U transformers peft accelerate bitsandbytes

import json
import re
import itertools
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)"""
))

CELLS.append(md(
"""## Layer 1: Data -- what an ARC task looks like

An ARC task is a dict with `"train"` (a handful of input/output grid pairs
that demonstrate a rule) and `"test"` (one or more inputs you must solve).
Each grid is a list of rows; each cell is a color 0-9.

Two real tasks, embedded directly so this notebook is self-contained:

- **`TASK_FRACTAL`** (`007bbfb7`, classic ARC-AGI-1): a simple 3x3 -> 9x9
  fractal-tiling rule -- good for a first, easy-to-verify-by-eye pass
  through every layer.
- **`TASK_SMALL`** (`eee78d87`, ARC-AGI-2 public eval set): the exact task
  used for the real single-task LoRA TTT smoke test on NRP
  (`jobs/ttt-single-task-smoke.yaml`) -- small enough (6x6 in, 16x16 out)
  to run the TTT layer below in a reasonable time on a free GPU."""
))

CELLS.append(code(f"""TASK_FRACTAL = {json.dumps(TASK_FRACTAL)}

TASK_SMALL = {json.dumps(TASK_SMALL)}

print("TASK_FRACTAL:", len(TASK_FRACTAL["train"]), "train pairs,", len(TASK_FRACTAL["test"]), "test pair(s)")
print("TASK_SMALL:  ", len(TASK_SMALL["train"]), "train pairs,", len(TASK_SMALL["test"]), "test pair(s)")"""))

CELLS.append(code(
'''# Standard ARC color palette (0-9), used by most ARC visualizers.
ARC_COLORS = [
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00", "#AAAAAA",
    "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
]
ARC_CMAP = ListedColormap(ARC_COLORS)

def plot_grid(ax, grid, title=""):
    ax.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)

def plot_task(task, title=""):
    n = len(task["train"]) + len(task["test"])
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))
    fig.suptitle(title)
    for i, pair in enumerate(task["train"]):
        plot_grid(axes[0, i], pair["input"], f"train {i} in")
        plot_grid(axes[1, i], pair["output"], f"train {i} out")
    for j, pair in enumerate(task["test"]):
        i = len(task["train"]) + j
        plot_grid(axes[0, i], pair["input"], f"test {j} in")
        plot_grid(axes[1, i], pair["output"], f"test {j} out (ground truth)")
    plt.tight_layout()
    plt.show()

plot_task(TASK_FRACTAL, "TASK_FRACTAL (007bbfb7)")'''
))

CELLS.append(md(
"""## Layer 2: Grid serialization (`src/harness/serialize.py`)

LLMs see text, not pixels. We serialize each grid as a Python-list-literal
string, e.g. `[[1, 0], [0, 2]]` -- this is the format
[`ekinakyurek/marc`](https://github.com/ekinakyurek/marc) (the TTT paper
this project builds on) found works best, out of several formats they
tried. `text_to_grid` is the inverse: scan free-form model output for the
first well-formed rectangular grid."""
))

CELLS.append(code(
'''Grid = list  # list[list[int]], kept loose for notebook simplicity

def grid_to_text(grid: Grid) -> str:
    return json.dumps(grid, separators=(", ", ": "))

_GRID_RE = re.compile(r"\\[\\s*\\[.*?\\]\\s*\\]", re.DOTALL)

def _is_valid_grid(candidate) -> bool:
    if not isinstance(candidate, list) or not candidate:
        return False
    row_len = None
    for row in candidate:
        if not isinstance(row, list) or not row:
            return False
        if row_len is None:
            row_len = len(row)
        elif len(row) != row_len:
            return False
        if not all(isinstance(c, int) and 0 <= c <= 9 for c in row):
            return False
    return True

def text_to_grid(text: str):
    for match in _GRID_RE.findall(text):
        try:
            candidate = json.loads(match)
        except json.JSONDecodeError:
            continue
        if _is_valid_grid(candidate):
            return candidate
    return None

# round-trip check
example = TASK_FRACTAL["train"][0]["input"]
assert text_to_grid(grid_to_text(example)) == example
print(grid_to_text(example))'''
))

CELLS.append(md(
"""## Layer 3: Prompt construction (`src/harness/prompt.py`)

Lay out every train pair, then the test input, and ask for just the output
grid as JSON -- nothing else. Keeping the system prompt terse and the
output format constrained matters a lot for how easy the response is to
parse back into a grid."""
))

CELLS.append(code(
'''SYSTEM_PROMPT = (
    "You are solving an ARC-AGI puzzle. You will see pairs of input/output "
    "grids that demonstrate a transformation rule, then a new input grid. "
    "Each grid is a list of rows; each cell is an integer color 0-9. Infer "
    "the rule from the training pairs and apply it to the test input. "
    "Respond with ONLY the output grid as a JSON list of lists of ints, "
    "nothing else."
)

def build_task_prompt(train_pairs, test_input) -> str:
    parts = []
    for i, pair in enumerate(train_pairs, 1):
        parts.append(
            f"Example {i}:\\nInput: {grid_to_text(pair[\'input\'])}\\n"
            f"Output: {grid_to_text(pair[\'output\'])}"
        )
    parts.append(f"Test:\\nInput: {grid_to_text(test_input)}\\nOutput:")
    return "\\n\\n".join(parts)

print(build_task_prompt(TASK_FRACTAL["train"][:2], TASK_FRACTAL["test"][0]["input"]))'''
))

CELLS.append(md(
"""## Layer 4: Baseline inference with a Hugging Face model (zero-shot)

The real project uses NRP's hosted endpoint for fast baseline iteration and
a locally-loaded model for test-time training. On Kaggle (no NRP access)
we load the model directly with `transformers` for **both** -- this cell is
the HF-native version of `src/harness/nrp_client.py`.

`MODEL_NAME` defaults to a small model so this notebook runs fast on a free
GPU. Swap it to `Qwen/Qwen2.5-7B-Instruct` (what the real experiment uses)
once you want results that mean something beyond "does the pipeline run.\""""
))

CELLS.append(code(
'''MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # swap to "Qwen/Qwen2.5-7B-Instruct" for real results
USE_4BIT = False  # set True (and keep MODEL_NAME at 7B) if you're tight on GPU memory

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16) if USE_4BIT else None
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=quant_config, dtype=torch.bfloat16, device_map="auto",
)
print(f"Loaded {MODEL_NAME}, {model.num_parameters() / 1e9:.2f}B params")'''
))

CELLS.append(code(
'''def generate_completion(prompt: str, *, max_new_tokens: int = 512) -> str:
    full_prompt = f"{SYSTEM_PROMPT}\\n\\n{prompt} "
    input_ids = tokenizer(full_prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        generated = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)

baseline_prompt = build_task_prompt(TASK_FRACTAL["train"], TASK_FRACTAL["test"][0]["input"])
baseline_completion = generate_completion(baseline_prompt)
baseline_prediction = text_to_grid(baseline_completion)
print("raw completion (first 300 chars):", baseline_completion[:300])
print("parsed grid?", baseline_prediction is not None)'''
))

CELLS.append(md("## Layer 5: Scoring (`src/harness/score.py`)\n\nExact grid match, up to 2 attempts/task -- matches the Kaggle competition's own convention (useful to keep even though we aren't submitting to Kaggle, since it's the field's standard)."))

CELLS.append(code(
'''def score_task(predictions, ground_truth) -> bool:
    return any(p is not None and p == ground_truth for p in predictions)

fractal_correct = score_task([baseline_prediction], TASK_FRACTAL["test"][0]["output"])
print("Baseline correct on TASK_FRACTAL?", fractal_correct)

if baseline_prediction is not None:
    fig, axes = plt.subplots(1, 2, figsize=(5, 3))
    plot_grid(axes[0], TASK_FRACTAL["test"][0]["output"], "ground truth")
    plot_grid(axes[1], baseline_prediction, "model prediction")
    plt.tight_layout()
    plt.show()'''
))

CELLS.append(md(
"""## Layer 6: Perturbation & augmentation for TTT (`src/ttt/augment.py`)

Test-time training needs more than 3-5 demonstration pairs to fine-tune on.
The trick (from
[Akyürek et al., "The Surprising Effectiveness of Test-Time Training for
Abstract Reasoning"](http://www.mit.edu/~akyurek/papers/ttt.pdf)):

1. **Leave-n-out**: for a task with N train pairs, build N synthetic tasks,
   each holding out one pair as the "test" target and using the rest as
   synthetic train pairs.
2. **Geometric augmentation**: apply the same rotation/flip/transpose to
   every input AND output in a synthetic task (preserves the demonstrated
   rule).
3. **Color + example-order permutation** on top, for more diversity.

This project reimplements the recipe natively (not marc's torchtune fork --
see `src/ttt/ADAPTATION_NOTES.md` for why) so it works with any Hugging
Face model, including Qwen2.5."""
))

CELLS.append(code(
'''def _transpose(g): return [list(row) for row in zip(*g)]
def _flip_h(g): return [list(reversed(row)) for row in g]
def _flip_v(g): return [list(row) for row in reversed(g)]
def _rotate90(g): return _transpose(_flip_v(g))
def _rotate180(g): return _flip_h(_flip_v(g))
def _rotate270(g): return _transpose(_flip_h(g))

GEOMETRIC_AUGMENTERS = {
    "identity": lambda g: g, "rotate90": _rotate90, "rotate180": _rotate180,
    "rotate270": _rotate270, "flip_h": _flip_h, "flip_v": _flip_v, "transpose": _transpose,
}
MAX_GRID_SIDE = 30

def _fits(g): return len(g) <= MAX_GRID_SIDE and len(g[0]) <= MAX_GRID_SIDE

def apply_geometric(pair, name):
    fn = GEOMETRIC_AUGMENTERS[name]
    return {"input": fn(pair["input"]), "output": fn(pair["output"])}

def permute_colors(pair, rng):
    colors = list(range(10)); shuffled = colors[:]; rng.shuffle(shuffled)
    mapping = dict(zip(colors, shuffled))
    remap = lambda g: [[mapping[c] for c in row] for row in g]
    return {"input": remap(pair["input"]), "output": remap(pair["output"])}

def leave_n_out_tasks(train_pairs, n):
    indices = list(range(len(train_pairs)))
    synthetic_tasks = []
    for held_out in itertools.combinations(indices, n):
        held_out_set = set(held_out)
        remaining = [train_pairs[i] for i in indices if i not in held_out_set]
        if not remaining:
            continue
        for held_idx in held_out:
            synthetic_tasks.append({"train": remaining, "test": train_pairs[held_idx]})
    return synthetic_tasks

def build_ttt_training_set(train_pairs, *, seed=0, n_max=250, permute_n=1):
    rng = random.Random(seed)
    leave_1 = leave_n_out_tasks(train_pairs, n=1)
    leave_2 = leave_n_out_tasks(train_pairs, n=2) if len(train_pairs) > 2 else []
    base = leave_1 if leave_1 else leave_2

    augmented = []
    for task in base:
        for aug_name in GEOMETRIC_AUGMENTERS:
            new_train = [apply_geometric(p, aug_name) for p in task["train"]]
            new_test = apply_geometric(task["test"], aug_name)
            if not all(_fits(p["input"]) and _fits(p["output"]) for p in new_train):
                continue
            if not (_fits(new_test["input"]) and _fits(new_test["output"])):
                continue
            augmented.append({"train": new_train, "test": new_test})

    for _ in range(permute_n):
        for task in list(augmented):
            colored = {
                "train": [permute_colors(p, rng) for p in task["train"]],
                "test": permute_colors(task["test"], rng),
            }
            order = list(range(len(colored["train"]))); rng.shuffle(order)
            colored["train"] = [colored["train"][i] for i in order]
            augmented.append(colored)

    if len(augmented) < n_max and leave_2:
        augmented += leave_2[: n_max - len(augmented)]
    if len(augmented) > n_max:
        rng.shuffle(augmented); augmented = augmented[:n_max]
    return augmented

synthetic_tasks = build_ttt_training_set(TASK_SMALL["train"], seed=0, n_max=60)
print(f"Built {len(synthetic_tasks)} synthetic fine-tuning tasks from {len(TASK_SMALL[\'train\'])} real train pairs")
plot_task({"train": synthetic_tasks[0]["train"], "test": [synthetic_tasks[0]["test"]]}, "one synthetic TTT task (augmented)")'''
))

CELLS.append(md(
"""## Layer 7: Test-Time Training -- per-task LoRA (`src/ttt/train_single_task.py`)

For each real task, we fine-tune a **fresh LoRA adapter from scratch**
*only* on that task's synthetic training set from Layer 6, then throw the
adapter away (or keep it, but it's task-specific). This is the central
experimental manipulation this COLM project studies: **does this close the
compositional / context-dependent rule-binding gap, or only help on
shallow/simple tasks?**

We mask the loss on the prompt tokens -- the model is only trained to
predict the *output* grid, matching marc's `train_on_input=False`."""
))

CELLS.append(code(
'''lora_config = LoraConfig(
    r=128, lora_alpha=16.0, lora_dropout=0.0,
    target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
ttt_model = get_peft_model(model, lora_config)
ttt_model.print_trainable_parameters()'''
))

CELLS.append(code(
'''def build_training_examples(tokenizer, synthetic_tasks):
    examples = []
    for task in synthetic_tasks:
        prompt = build_task_prompt(task["train"], task["test"]["input"])
        target = grid_to_text(task["test"]["output"])
        full_text = f"{SYSTEM_PROMPT}\\n\\n{prompt} {target}{tokenizer.eos_token}"
        prompt_ids = tokenizer(f"{SYSTEM_PROMPT}\\n\\n{prompt} ", add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        examples.append({"input_ids": full_ids, "labels": labels})
    return examples

def train_one_task(task, model, tokenizer, *, epochs=2, learning_rate=5e-5, seed=0):
    synthetic = build_ttt_training_set(task["train"], seed=seed, n_max=60)
    examples = build_training_examples(tokenizer, synthetic)
    print(f"Training on {len(examples)} synthetic examples for {epochs} epoch(s)")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    model.train()
    device = next(model.parameters()).device
    for epoch in range(epochs):
        total_loss = 0.0
        for example in examples:
            input_ids = torch.tensor([example["input_ids"]], device=device)
            labels = torch.tensor([example["labels"]], device=device)
            outputs = model(input_ids=input_ids, labels=labels)
            outputs.loss.backward()
            optimizer.step(); optimizer.zero_grad()
            total_loss += outputs.loss.item()
        print(f"  epoch {epoch}: mean loss {total_loss / len(examples):.4f}")

def evaluate_task(task, model, tokenizer, *, max_new_tokens=512):
    model.eval()
    results = []
    for test_pair in task["test"]:
        completion = generate_completion(build_task_prompt(task["train"], test_pair["input"]), max_new_tokens=max_new_tokens)
        predicted = text_to_grid(completion)
        correct = score_task([predicted], test_pair["output"])
        results.append({"correct": correct, "predicted": predicted, "raw": completion})
    return results'''
))

CELLS.append(code(
'''print("=== Baseline (pre-TTT) ===")
baseline_results = evaluate_task(TASK_SMALL, ttt_model, tokenizer)
for r in baseline_results:
    print("correct:", r["correct"])

train_one_task(TASK_SMALL, ttt_model, tokenizer, epochs=2, learning_rate=5e-5)

print("\\n=== After TTT ===")
after_ttt_results = evaluate_task(TASK_SMALL, ttt_model, tokenizer)
for r in after_ttt_results:
    print("correct:", r["correct"])

if after_ttt_results[0]["predicted"] is not None:
    fig, axes = plt.subplots(1, 2, figsize=(6, 4))
    plot_grid(axes[0], TASK_SMALL["test"][0]["output"], "ground truth")
    plot_grid(axes[1], after_ttt_results[0]["predicted"], "prediction after TTT")
    plt.tight_layout(); plt.show()'''
))

CELLS.append(md(
"""## Layer 8: Composition-depth / context-dependence annotation (discussion)

The layers above operate on ONE task. The actual research question needs
many tasks labeled along two independent axes (full rubric in
`annotations/rubric.md`):

- **Composition depth (1-4)**: how many chained sub-transformations the
  solution needs. `TASK_FRACTAL` above is depth 1 (one fixed tiling rule).
  `TASK_SMALL` is closer to depth 4 (detect symmetry type, locate an
  occluded/noise region, map through the symmetry, crop to the patch).
- **Context-dependent rule (yes/no)**: whether *which* rule/parameter
  applies must be re-inferred per instance from in-context cues, rather
  than being fixed. `TASK_SMALL` is context-dependent: the noise color and
  symmetry axis differ per instance and must be detected fresh each time.
  `TASK_FRACTAL` is not: the tiling rule is identical across all train
  pairs, only the colors change.

The real study runs Layers 1-7 above at scale across:
1. A controlled set of ~40-60 RE-ARC tasks (ground-truth programs let us
   build depth-ladder + context-shuffle perturbations precisely), and
2. The 120-task ARC-AGI-2 public eval set (hand-annotated, see
   `annotations/arc_agi2_eval_annotations.csv` -- 12/120 done so far),

then asks: **does TTT's accuracy gain shrink as composition depth or
context-dependence increases?** That's the paper's central question -- this
notebook gives you the mechanics to go verify it yourself, one task at a
time, before trusting the full NRP sweep's aggregate numbers."""
))

CELLS.append(md(
"""## Where to go from here

- Swap `MODEL_NAME` to `Qwen/Qwen2.5-7B-Instruct` (+ `USE_4BIT = True` if
  memory-constrained) to match the real experiment's model.
- Try `TASK_FRACTAL` through Layer 7 (TTT) too, and compare how much TTT
  helps a depth-1/context-independent task vs. `TASK_SMALL`'s depth-4/
  context-dependent task -- that comparison, run across many tasks, *is*
  the paper.
- See `src/perturb/` (depth-ladder + context-shuffle generators, built on
  RE-ARC) for how the controlled layer scales this up systematically.
- See `jobs/` for how this same pipeline runs as an NRP Kubernetes job
  instead of a notebook cell, and `jobs/README.md` for lessons learned from
  the first real run (including the OOM bug this notebook's small
  defaults are specifically designed to avoid)."""
))

nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path(__file__).resolve().parent / "arc_agi2_pipeline_walkthrough.ipynb"
out_path.write_text(json.dumps(nb, indent=1))
print(f"Wrote {out_path}")
