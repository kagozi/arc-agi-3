"""Scaled-down RE-ARC priming fine-tune (added 2026-12-01, see CLAUDE.md's
scope update). A single LoRA pass over MANY distinct RE-ARC task families
(not one task's specific rule, unlike per-task TTT) meant to teach the base
model the ARC grid-serialization I/O format before per-task TTT ever begins.

Why this exists: a clean, infra-validated 24-task TTT sweep on vanilla
Qwen2.5-7B-Instruct returned 0/12 genuine attempts correct. Root-caused
against `da-fr/Product-of-Experts-ARC-Paper` (arXiv:2505.07859, the ARC
Prize 2024 winning approach) -- their own pre-TTT baseline is already a
model fine-tuned on RE-ARC for 98 GPU-hours (LoRA rank 256, 8B model, full
H100). Ours skipped that stage entirely, so per-task TTT was being applied
to a model with zero exposure to the task format -- a confounded
experiment, not necessarily a real finding about depth/context-dependence.

This is deliberately NOT a reproduction of their 98 GPU-hour run: it fits
the existing 1x>20GB-GPU/Qwen2.5-7B/4-bit NRP profile, uses far fewer
families and steps, and is meant to be validated small before any larger
commitment (see jobs/priming-pilot-qwen25-4bit.yaml) -- same
validate-before-scale discipline used throughout this project.

Priming pool EXCLUDES the 46 task_ids in src/perturb/selected_tasks.json:
those are the controlled-layer depth-ladder's task families, and priming on
their FULL (non-truncated) solved instances would leak exactly the content
whose depth-truncated difficulty we're trying to measure. ARC-AGI-2 eval
tasks need no such exclusion -- they're a disjoint benchmark from RE-ARC's
400 ARC-AGI-1 training-task families entirely.

Usage (inside the NRP job container):
    python -m src.ttt.prime_finetune \
        --selected_tasks /code/src/perturb/selected_tasks.json \
        --n_families 40 --n_instances_per_family 1 \
        --output_dir /results/priming-pilot \
        --base_model Qwen/Qwen2.5-7B-Instruct --use_4bit \
        --epochs 1 --learning_rate 5e-5
"""
import argparse
import json
import random
import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from src.perturb.ladder import (
    VERIFIERS_PATH,
    _dsl_namespace,
    _looks_like_grid,
    _parse_solver_body,
    _to_list,
    build_truncated_fn,
    generate_fresh_input,
)
from src.ttt.train_single_task import MAX_TRAIN_SEQ_LEN, build_training_examples, load_model_and_tokenizer


def list_all_task_ids() -> list[str]:
    text = VERIFIERS_PATH.read_text()
    return re.findall(r"^def verify_(\w+)\(", text, re.MULTILINE)


def priming_pool(exclude_ids: set[str]) -> list[str]:
    return [t for t in list_all_task_ids() if t not in exclude_ids]


def build_priming_task(task_id: str, *, n_demo: int = 3) -> dict | None:
    """One synthetic priming task from task_id's FULL (non-truncated)
    verify_<id> program -- a genuine, correctly-solved ARC-style instance,
    same convention build_ttt_training_set's leave_n_out_tasks uses (a
    single "test" pair dict, not a list) so build_training_examples can
    consume it directly without modification. Returns None if the task's
    full-depth output isn't grid-shaped (rare; some RE-ARC programs'
    final value can be a non-grid in edge cases -- skip rather than guess)."""
    assigns = _parse_solver_body(task_id)
    depth = len(assigns)
    dsl_ns = _dsl_namespace()
    fn = build_truncated_fn(assigns, depth, dsl_ns)

    pairs = []
    for _ in range(n_demo + 1):
        grid = generate_fresh_input(task_id)["input"]
        output = fn(grid)
        if not _looks_like_grid(output):
            return None
        pairs.append({"input": _to_list(grid), "output": _to_list(output)})
    return {"train": pairs[:n_demo], "test": pairs[n_demo]}


def build_priming_set(task_ids: list[str], *, n_instances_per_family: int) -> list[dict]:
    tasks = []
    for task_id in task_ids:
        for _ in range(n_instances_per_family):
            try:
                task = build_priming_task(task_id)
            except Exception as e:  # noqa: BLE001 -- one bad family must not kill the whole priming run
                print(f"  skip {task_id}: {type(e).__name__}: {e}", flush=True)
                continue
            if task is not None:
                tasks.append(task)
    return tasks


def run(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excluded = set(json.loads(Path(args.selected_tasks).read_text()).keys()) if args.selected_tasks else set()
    pool = priming_pool(excluded)
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    task_ids = pool[: args.n_families]
    print(f"Priming pool: {len(pool)} families available (excluded {len(excluded)}), using {len(task_ids)}", flush=True)

    synthetic_tasks = build_priming_set(task_ids, n_instances_per_family=args.n_instances_per_family)
    print(f"Built {len(synthetic_tasks)} priming examples from {len(task_ids)} families", flush=True)

    model, tokenizer = load_model_and_tokenizer(args.base_model, use_4bit=args.use_4bit)
    # load_model_and_tokenizer wraps the base in a LoRA sized for per-task
    # TTT (r=128) by default -- unload and re-wrap with the priming run's
    # own (independent) rank, same unload/re-wrap lifecycle already proven
    # by ttt_sweep_nrp.py's per-task loop.
    base_model = model.unload()
    lora_config = LoraConfig(
        r=args.lora_rank, lora_alpha=16.0, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    print(f"Loaded {args.base_model} (4bit={args.use_4bit}, lora_rank={args.lora_rank})", flush=True)

    examples = build_training_examples(tokenizer, synthetic_tasks, max_seq_len=MAX_TRAIN_SEQ_LEN)
    print(f"{len(examples)}/{len(synthetic_tasks)} examples fit within MAX_TRAIN_SEQ_LEN={MAX_TRAIN_SEQ_LEN}", flush=True)
    if not examples:
        raise RuntimeError("No priming examples fit the sequence-length budget -- nothing to train on.")

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    model.train()
    device = next(model.parameters()).device

    loss_history = []
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        for example in examples:
            input_ids = torch.tensor([example["input_ids"]], device=device)
            labels = torch.tensor([example["labels"]], device=device)
            outputs = model(input_ids=input_ids, labels=labels)
            outputs.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss_history.append(outputs.loss.item())
        epoch_losses = loss_history[-len(examples):]
        print(f"epoch {epoch}: mean loss {sum(epoch_losses) / len(epoch_losses):.4f}", flush=True)

    adapter_dir = output_dir / "primed_adapter"
    model.save_pretrained(adapter_dir)
    (output_dir / "loss_history.json").write_text(json.dumps(loss_history))
    (output_dir / "priming_task_ids.json").write_text(json.dumps(task_ids))
    print(f"Saved primed adapter to {adapter_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selected_tasks", default=None,
        help="src/perturb/selected_tasks.json -- its task_ids are excluded "
        "from the priming pool to avoid leaking controlled-layer "
        "depth-ladder content. Omit only if not planning to run the "
        "controlled-layer sweep with this primed model.",
    )
    parser.add_argument("--n_families", type=int, default=40)
    parser.add_argument("--n_instances_per_family", type=int, default=1)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())
