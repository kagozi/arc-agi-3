"""Baseline (no-TTT) zero-shot sweep over the annotated ARC-AGI-2 eval
tasks, via the NRP-hosted endpoint (src/harness/nrp_client.py) -- no GPU
job needed. First real signal correlating accuracy with the depth/context
annotations in annotations/arc_agi2_eval_annotations.csv.

Usage: python -m experiments.baseline_sweep
"""
import csv
import json
import time
from datetime import date
from pathlib import Path

from src.harness.nrp_client import complete, get_model
from src.harness.prompt import SYSTEM_PROMPT, build_task_prompt
from src.harness.score import score_task
from src.harness.serialize import text_to_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "data" / "arc_agi_2" / "_upstream" / "data" / "evaluation"
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "arc_agi2_eval_annotations.csv"
RESULTS_PATH = REPO_ROOT / "results" / f"baseline_sweep_{date.today().isoformat()}.json"


def load_annotated_tasks() -> list[dict]:
    with ANNOTATIONS_CSV.open() as f:
        rows = [r for r in csv.DictReader(f) if r["depth_bucket"]]
    return rows


def run() -> None:
    annotated = load_annotated_tasks()
    print(f"Model: {get_model()}", flush=True)
    print(f"Running baseline on {len(annotated)} annotated tasks", flush=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for row in annotated:
        task_id = row["task_id"]
        task = json.loads((EVAL_DIR / f"{task_id}.json").read_text())
        for test_idx, test_pair in enumerate(task["test"]):
            prompt = build_task_prompt(task["train"], test_pair["input"])
            start = time.monotonic()
            error = None
            try:
                raw = complete(prompt, SYSTEM_PROMPT)
            except Exception as e:  # noqa: BLE001 -- a stuck/huge-prompt call must not kill the sweep
                raw = ""
                error = f"{type(e).__name__}: {e}"
            elapsed = time.monotonic() - start
            predicted = None if error else text_to_grid(raw)
            correct = False if error else score_task([predicted], test_pair["output"])
            results.append(
                {
                    "task_id": task_id,
                    "test_idx": test_idx,
                    "depth_bucket": row["depth_bucket"],
                    "context_dependent": row["context_dependent"],
                    "correct": correct,
                    "parsed_grid": predicted is not None,
                    "elapsed_s": round(elapsed, 1),
                    "error": error,
                    "raw_completion_excerpt": raw[:300],
                }
            )
            status = f"ERROR ({error})" if error else ("CORRECT" if correct else "WRONG")
            print(f"{task_id} (depth={row['depth_bucket']}, ctx={row['context_dependent']}): {status} ({elapsed:.1f}s)", flush=True)
            # Write after every task, not just at the end -- a slow/killed run shouldn't lose progress.
            RESULTS_PATH.write_text(json.dumps(results, indent=2))

    print(f"\nWrote {len(results)} results to {RESULTS_PATH}", flush=True)
    summarize(results)


def summarize(results: list[dict]) -> None:
    def acc(subset):
        return sum(r["correct"] for r in subset) / len(subset) if subset else float("nan")

    print("\n=== Summary ===")
    print(f"Overall: {sum(r['correct'] for r in results)}/{len(results)} ({acc(results):.1%})")

    for depth in sorted({r["depth_bucket"] for r in results}):
        subset = [r for r in results if r["depth_bucket"] == depth]
        print(f"  depth={depth}: {sum(r['correct'] for r in subset)}/{len(subset)} ({acc(subset):.1%})")

    for ctx in sorted({r["context_dependent"] for r in results}):
        subset = [r for r in results if r["context_dependent"] == ctx]
        print(f"  context_dependent={ctx}: {sum(r['correct'] for r in subset)}/{len(subset)} ({acc(subset):.1%})")


if __name__ == "__main__":
    run()
