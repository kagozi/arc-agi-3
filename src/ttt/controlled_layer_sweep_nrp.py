"""Baseline + per-task LoRA TTT across the RE-ARC controlled layer
(src/perturb/selected_tasks.json, 46 tasks with verified, correctness-
validated depth-ladder checkpoints), run as a single NRP job.

For each task, builds a synthetic ARC-style task (src.perturb.ladder.
build_depth_task) at the SHALLOWEST and DEEPEST usable depth available
(not every depth -- 46 tasks x up to 13 depths each = 230 combos is not
tractable in one job; min+max = ~92 combos gives a first real depth
contrast per task without an intractable runtime). Loads the model
ONCE, reuses the same unload()/fresh-adapter pattern as ttt_sweep_nrp.py.

This is the piece the ARC-AGI-2-eval-only results couldn't answer: all
24 annotated eval tasks so far are depth 3-4, so there was no shallow
comparison point. Here every task has an explicit shallow depth (its
grid_checkpoint_steps[0]) and deep depth (its grid_checkpoint_steps[-1])
by construction.

Usage (inside the NRP job container):
    python -m src.ttt.controlled_layer_sweep_nrp \
        --selected_tasks /code/src/perturb/selected_tasks.json \
        --output_dir /results/controlled-layer-qwen25-4bit
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from src.perturb.ladder import build_depth_task
from src.ttt.train_single_task import (
    TaskTooLargeError,
    is_fatal_cuda_error,
    load_model_and_tokenizer,
    select_eval_fn,
    train_one_task,
)

LORA_CONFIG = LoraConfig(
    r=128, lora_alpha=16.0, lora_dropout=0.0,
    target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)


def depths_to_run(grid_checkpoint_steps: list[int]) -> list[int]:
    shallow, deep = grid_checkpoint_steps[0], grid_checkpoint_steps[-1]
    return [shallow] if shallow == deep else [shallow, deep]


def run(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"

    selected = json.loads(Path(args.selected_tasks).read_text())
    combos = [(tid, d) for tid, m in selected.items() for d in depths_to_run(m["grid_checkpoint_steps"])]
    print(f"Loaded {len(selected)} tasks -> {len(combos)} (task, depth) combos", flush=True)

    model, tokenizer = load_model_and_tokenizer(
        args.base_model, use_4bit=args.use_4bit, primer_adapter_path=args.primer_adapter_path,
    )
    base_model = model.unload()
    print(f"Loaded {args.base_model} (4bit={args.use_4bit}, primer={args.primer_adapter_path})", flush=True)

    results = []
    for task_id, depth in combos:
        start = time.monotonic()
        error = None
        too_large = False
        baseline = None
        after_ttt = None
        loss_history = None
        try:
            task = build_depth_task(task_id, depth, n_demo=args.n_demo, seed=args.seed)
            eval_fn = select_eval_fn(args.selection)
            baseline = eval_fn(
                task, base_model, tokenizer,
                max_new_tokens=args.max_new_tokens, max_seconds_per_call=args.max_seconds_per_call,
            )
            lora_model = get_peft_model(base_model, LORA_CONFIG)
            loss_history = train_one_task(task, lora_model, tokenizer, epochs=args.epochs, learning_rate=args.learning_rate)
            after_ttt = eval_fn(
                task, lora_model, tokenizer,
                max_new_tokens=args.max_new_tokens, max_seconds_per_call=args.max_seconds_per_call,
            )
            base_model = lora_model.unload()
        except TaskTooLargeError as e:
            too_large = True
            error = str(e)
            try:
                base_model = lora_model.unload()
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001 -- one bad combo must not kill the whole run
            if is_fatal_cuda_error(e):
                results_path.write_text(json.dumps(results, indent=2))
                raise
            error = f"{type(e).__name__}: {e}"
            try:
                base_model = lora_model.unload()
            except Exception:  # noqa: BLE001
                pass
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        elapsed = time.monotonic() - start

        depth_meta = selected[task_id]
        row = {
            "task_id": task_id, "depth": depth,
            "program_depth": depth_meta["program_depth"],
            "context_dependent_heuristic": depth_meta["context_dependent_heuristic"],
            "error": error, "too_large_for_budget": too_large,
            "elapsed_s": round(elapsed, 1),
        }
        if baseline is not None:
            row["baseline_n_correct"] = baseline["n_correct"]
            row["baseline_n_test"] = baseline["n_test"]
        if after_ttt is not None:
            row["after_ttt_n_correct"] = after_ttt["n_correct"]
            row["after_ttt_n_test"] = after_ttt["n_test"]
            row["loss_history"] = loss_history
        results.append(row)

        if too_large:
            status = f"TOO_LARGE ({error})"
        elif after_ttt is None:
            status = f"ERROR ({error})"
        else:
            status = f"baseline={baseline['n_correct']}/{baseline['n_test']} after_ttt={after_ttt['n_correct']}/{after_ttt['n_test']}"
        print(f"{task_id} depth={depth}: {status} ({elapsed:.1f}s)", flush=True)
        results_path.write_text(json.dumps(results, indent=2))

    print(f"\nWrote {len(results)} results to {results_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected_tasks", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--primer_adapter_path", default=None, help="See baseline_eval_nrp.py --primer_adapter_path.")
    parser.add_argument("--n_demo", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--max_new_tokens", type=int, default=3000)
    parser.add_argument("--max_seconds_per_call", type=float, default=180.0)
    parser.add_argument(
        "--selection", choices=["greedy", "vote", "poe"], default="greedy",
        help="See baseline_eval_nrp.py --selection.",
    )
    run(parser.parse_args())
