"""Scans the 120 ARC-AGI-2 public eval tasks and emits an annotation CSV
template (task_id + grid/pair stats auto-filled, depth_bucket/
context_dependent/notes left empty for the rubric.md procedure).

Usage: python3 annotations/build_template.py
"""
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "data" / "arc_agi_2" / "_upstream" / "data" / "evaluation"
OUT_CSV = Path(__file__).resolve().parent / "arc_agi2_eval_annotations.csv"

FIELDS = [
    "task_id",
    "n_train_pairs",
    "max_input_cells",
    "depth_bucket",
    "context_dependent",
    "notes",
    "annotator",
]


def main() -> None:
    rows = []
    for path in sorted(EVAL_DIR.glob("*.json")):
        task = json.loads(path.read_text())
        max_cells = max(len(p["input"]) * len(p["input"][0]) for p in task["train"])
        rows.append(
            {
                "task_id": path.stem,
                "n_train_pairs": len(task["train"]),
                "max_input_cells": max_cells,
                "depth_bucket": "",
                "context_dependent": "",
                "notes": "",
                "annotator": "",
            }
        )

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
