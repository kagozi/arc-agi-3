"""Baseline (no-TTT) zero-shot eval of a directly-loaded HF model, across
all annotated ARC-AGI-2 eval tasks, run as a single NRP k8s job (loads the
model ONCE, loops over tasks -- unlike the single-task smoke test).

Replaces the NRP-hosted-qwen3 sweep (experiments/baseline_sweep.py):
that used a different model than the TTT pipeline trains (a Qwen3
reasoning variant, not Qwen2.5-7B-Instruct) and that reasoning model
burned 250-600s per task while getting 0/6 valid completions correct.
Loading the SAME model here that train_single_task.py trains fixes the
baseline/TTT model-consistency mismatch and avoids the reasoning-token-
exhaustion problem entirely (Qwen2.5-Instruct has no hidden CoT mode).

Usage (inside the NRP job container):
    python -m src.ttt.baseline_eval_nrp \
        --annotations_csv /code/annotations/arc_agi2_eval_annotations.csv \
        --eval_dir /code/data/arc_agi_2/evaluation \
        --output_dir /results/baseline-eval-qwen25
"""
import argparse
import csv
import json
import time
from pathlib import Path

from src.harness.score import score_task
from src.harness.serialize import text_to_grid
from src.ttt.train_single_task import load_model_and_tokenizer, select_eval_fn


def load_annotated_tasks(annotations_csv: Path) -> list[dict]:
    with annotations_csv.open() as f:
        return [r for r in csv.DictReader(f) if r["depth_bucket"]]


def run(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"

    annotated = load_annotated_tasks(Path(args.annotations_csv))
    print(f"Loaded {len(annotated)} annotated tasks", flush=True)

    model, tokenizer = load_model_and_tokenizer(
        args.base_model, use_4bit=args.use_4bit, primer_adapter_path=args.primer_adapter_path,
    )
    print(f"Loaded {args.base_model} (4bit={args.use_4bit}, primer={args.primer_adapter_path})", flush=True)

    results = []
    for row in annotated:
        task_id = row["task_id"]
        task_path = Path(args.eval_dir) / f"{task_id}.json"
        task = json.loads(task_path.read_text())

        start = time.monotonic()
        try:
            eval_fn = select_eval_fn(args.selection)
            eval_result = eval_fn(task, model, tokenizer, max_new_tokens=args.max_new_tokens)
            error = None
        except Exception as e:  # noqa: BLE001 -- one bad task must not kill the whole run
            eval_result = None
            error = f"{type(e).__name__}: {e}"
        elapsed = time.monotonic() - start

        if eval_result is None:
            results.append({
                "task_id": task_id,
                "depth_bucket": row["depth_bucket"],
                "context_dependent": row["context_dependent"],
                "n_correct": 0,
                "n_test": len(task["test"]),
                "error": error,
                "elapsed_s": round(elapsed, 1),
            })
            status = f"ERROR ({error})"
        else:
            results.append({
                "task_id": task_id,
                "depth_bucket": row["depth_bucket"],
                "context_dependent": row["context_dependent"],
                "n_correct": eval_result["n_correct"],
                "n_test": eval_result["n_test"],
                "error": None,
                "elapsed_s": round(elapsed, 1),
                "details": eval_result["details"],
            })
            status = f"{eval_result['n_correct']}/{eval_result['n_test']}"

        print(f"{task_id} (depth={row['depth_bucket']}, ctx={row['context_dependent']}): {status} ({elapsed:.1f}s)", flush=True)
        results_path.write_text(json.dumps(results, indent=2))

    print(f"\nWrote {len(results)} results to {results_path}", flush=True)
    summarize(results)


def summarize(results: list[dict]) -> None:
    def acc(subset):
        total = sum(r["n_test"] for r in subset)
        correct = sum(r["n_correct"] for r in subset)
        return correct / total if total else float("nan")

    print("\n=== Summary ===", flush=True)
    print(f"Overall: {sum(r['n_correct'] for r in results)}/{sum(r['n_test'] for r in results)} ({acc(results):.1%})", flush=True)
    for depth in sorted({r["depth_bucket"] for r in results}):
        subset = [r for r in results if r["depth_bucket"] == depth]
        print(f"  depth={depth}: {acc(subset):.1%} (n={sum(r['n_test'] for r in subset)})", flush=True)
    for ctx in sorted({r["context_dependent"] for r in results}):
        subset = [r for r in results if r["context_dependent"] == ctx]
        print(f"  context_dependent={ctx}: {acc(subset):.1%} (n={sum(r['n_test'] for r in subset)})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations_csv", required=True)
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument(
        "--primer_adapter_path", default=None,
        help="Path to a LoRA adapter saved by src/ttt/prime_finetune.py, "
        "merged into the base model before evaluation. See CLAUDE.md's "
        "2026-12-01 scope update.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=3000)
    parser.add_argument(
        "--selection", choices=["greedy", "vote", "poe"], default="greedy",
        help="greedy: single-sample decoding. vote: evaluate_task_tta's "
        "majority vote across 7 geometric views. poe: evaluate_task_poe's "
        "Product-of-Experts log-probability rescoring (arXiv:2505.07859) -- "
        "see CLAUDE.md's 2026-12-01 scope update.",
    )
    run(parser.parse_args())
