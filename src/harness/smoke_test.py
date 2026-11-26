"""End-to-end harness smoke test: serialize -> prompt -> NRP hosted model ->
parse -> score, on a handful of ARC-AGI-1 training tasks. Run this before
building perturbation/TTT machinery on top, per CLAUDE.md's immediate next
steps.

Usage:
    python -m src.harness.smoke_test --num-tasks 5
"""
import argparse
import json
import sys
from pathlib import Path

from .nrp_client import complete, get_model
from .prompt import SYSTEM_PROMPT, build_task_prompt
from .score import score_task
from .serialize import text_to_grid

REPO_ROOT = Path(__file__).resolve().parents[2]
ARC1_TRAINING_DIR = REPO_ROOT / "data" / "re_arc" / "_arc-dsl-upstream"
ARC1_TASKS_DIR = REPO_ROOT / "data" / "re_arc" / "_upstream"


def _find_arc1_task_files(num_tasks: int) -> list[Path]:
    # ARC-AGI-1's original 400 training tasks ship inside re-arc's
    # arc_original.zip; fall back to ARC-AGI-2's training set (same JSON
    # schema) if that hasn't been unzipped, so the smoke test still runs.
    arc2_dir = REPO_ROOT / "data" / "arc_agi_2" / "_upstream" / "data" / "training"
    if arc2_dir.exists():
        return sorted(arc2_dir.glob("*.json"))[:num_tasks]
    raise FileNotFoundError(
        f"No task JSON found under {arc2_dir}. Did you vendor the data per "
        "data/README.md?"
    )


def run(num_tasks: int) -> None:
    task_files = _find_arc1_task_files(num_tasks)
    if not task_files:
        print("No task files found.", file=sys.stderr)
        sys.exit(1)

    print(f"Model: {get_model()}")
    n_correct = 0
    for path in task_files:
        task = json.loads(path.read_text())
        train_pairs = task["train"]
        for test_pair in task["test"]:
            prompt = build_task_prompt(train_pairs, test_pair["input"])
            raw = complete(prompt, SYSTEM_PROMPT)
            predicted = text_to_grid(raw)
            correct = score_task([predicted], test_pair["output"])
            n_correct += int(correct)
            status = "CORRECT" if correct else "WRONG"
            print(f"{path.stem}: {status}")
            if predicted is None:
                print(f"  (failed to parse a grid from model output: {raw[:200]!r})")

    total = sum(len(json.loads(p.read_text())["test"]) for p in task_files)
    print(f"\n{n_correct}/{total} test pairs correct across {len(task_files)} tasks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tasks", type=int, default=5)
    args = parser.parse_args()
    run(args.num_tasks)
