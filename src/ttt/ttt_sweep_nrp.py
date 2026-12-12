"""Per-task LoRA TTT across all annotated ARC-AGI-2 eval tasks, run as a
single NRP job: loads the BASE model once, and for each task wraps a
FRESH LoRA adapter (get_peft_model), trains, evaluates, then unloads the
adapter back to the clean base model before moving to the next task --
avoids both the ~20min reload cost per task AND cross-task adapter
contamination.

Baseline (pre-TTT) numbers are NOT recomputed here -- they're already in
results/baseline-eval-qwen25/results.json from the same base model
(Qwen2.5-7B-Instruct, bf16). This script only adds the after-TTT arm, so
the two can be diffed directly.

Usage (inside the NRP job container):
    python -m src.ttt.ttt_sweep_nrp \
        --annotations_csv /code/annotations/arc_agi2_eval_annotations.csv \
        --eval_dir /code/data/arc_agi_2/evaluation \
        --output_dir /results/ttt-sweep-qwen25
"""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from src.ttt.train_single_task import (
    TaskTooLargeError,
    is_fatal_cuda_error,
    load_model_and_tokenizer,
    select_eval_fn,
    train_one_task,
)

LORA_CONFIG = LoraConfig(
    r=128,
    lora_alpha=16.0,
    lora_dropout=0.0,
    target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)


def load_annotated_tasks(annotations_csv: Path) -> list[dict]:
    with annotations_csv.open() as f:
        return [r for r in csv.DictReader(f) if r["depth_bucket"]]


def run(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"

    annotated = load_annotated_tasks(Path(args.annotations_csv))
    print(f"Loaded {len(annotated)} annotated tasks", flush=True)

    # load_model_and_tokenizer always wraps with LoRA -- unload it immediately
    # so we start from a clean base model and attach a fresh adapter per task.
    model, tokenizer = load_model_and_tokenizer(
        args.base_model, use_4bit=args.use_4bit, primer_adapter_path=args.primer_adapter_path,
    )
    base_model = model.unload()
    print(f"Loaded {args.base_model} (4bit={args.use_4bit}, primer={args.primer_adapter_path})", flush=True)

    results = []
    for row in annotated:
        task_id = row["task_id"]
        task_path = Path(args.eval_dir) / f"{task_id}.json"
        task = json.loads(task_path.read_text())

        start = time.monotonic()
        error = None
        too_large = False
        after_ttt = None
        loss_history = None
        try:
            lora_model = get_peft_model(base_model, LORA_CONFIG)
            loss_history = train_one_task(task, lora_model, tokenizer, epochs=args.epochs, learning_rate=args.learning_rate)
            eval_fn = select_eval_fn(args.selection)
            after_ttt = eval_fn(
                task, lora_model, tokenizer,
                max_new_tokens=args.max_new_tokens, max_seconds_per_call=args.max_seconds_per_call,
            )
            base_model = lora_model.unload()
        except TaskTooLargeError as e:
            # A real compute-budget constraint, not a bug -- record distinctly
            # from a genuine error so the analysis doesn't conflate the two.
            too_large = True
            error = str(e)
            try:
                base_model = lora_model.unload()
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001 -- one bad task must not kill the whole run
            if is_fatal_cuda_error(e):
                # Flush what we have before dying -- the job's own retry
                # (backoffLimit) picks up remaining tasks in a fresh
                # container with a clean CUDA context, which continuing
                # here cannot do.
                results_path.write_text(json.dumps(results, indent=2))
                raise
            error = f"{type(e).__name__}: {e}"
            # Best-effort recovery: try to get back to a clean base model so
            # the next task isn't contaminated by a half-trained adapter.
            try:
                base_model = lora_model.unload()
            except Exception:  # noqa: BLE001
                pass
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        elapsed = time.monotonic() - start

        if after_ttt is None:
            results.append({
                "task_id": task_id, "depth_bucket": row["depth_bucket"],
                "context_dependent": row["context_dependent"],
                "n_correct": 0, "n_test": len(task["test"]), "error": error,
                "too_large_for_budget": too_large,
                "elapsed_s": round(elapsed, 1),
            })
            status = f"TOO_LARGE ({error})" if too_large else f"ERROR ({error})"
        else:
            results.append({
                "task_id": task_id, "depth_bucket": row["depth_bucket"],
                "context_dependent": row["context_dependent"],
                "n_correct": after_ttt["n_correct"], "n_test": after_ttt["n_test"],
                "error": None, "too_large_for_budget": False, "elapsed_s": round(elapsed, 1),
                "details": after_ttt["details"], "loss_history": loss_history,
            })
            status = f"{after_ttt['n_correct']}/{after_ttt['n_test']}"

        print(f"{task_id} (depth={row['depth_bucket']}, ctx={row['context_dependent']}): after_ttt={status} ({elapsed:.1f}s)", flush=True)
        results_path.write_text(json.dumps(results, indent=2))

    print(f"\nWrote {len(results)} results to {results_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations_csv", required=True)
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--primer_adapter_path", default=None, help="See baseline_eval_nrp.py --primer_adapter_path.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--max_new_tokens", type=int, default=3000)
    parser.add_argument("--max_seconds_per_call", type=float, default=180.0)
    parser.add_argument(
        "--selection", choices=["greedy", "vote", "poe"], default="greedy",
        help="See baseline_eval_nrp.py --selection.",
    )
    run(parser.parse_args())
