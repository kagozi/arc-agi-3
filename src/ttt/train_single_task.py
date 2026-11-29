"""Per-task LoRA test-time training on Qwen2.5, using the stack already
proven on NRP (transformers/peft/accelerate/bitsandbytes -- see this
project's CLAUDE.md for pinned versions). Reimplements marc's TTT recipe
natively (see src/ttt/ADAPTATION_NOTES.md for why) on top of this repo's
own harness (src/harness) and augmentation (src/ttt/augment.py).

Trains ONE task's adapter, evaluates on its held-out test pair, and writes
a result JSON. Intended first for the single-task smoke test
(jobs/ttt-single-task-smoke.yaml) that validates the infra path before any
full sweep -- see CLAUDE.md's "validate-before-scale" principle.

Usage (inside the NRP job container):
    python -m src.ttt.train_single_task \
        --task_file /data/arc_agi_2/evaluation/0934a4d8.json \
        --output_dir /results/ttt-smoke/0934a4d8 \
        --base_model Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

from src.harness.prompt import SYSTEM_PROMPT, build_task_prompt
from src.harness.score import score_task
from src.harness.serialize import grid_to_text, text_to_grid
from src.ttt.augment import build_ttt_training_set


def load_model_and_tokenizer(base_model: str, *, use_4bit: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    quant_config = (
        BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        if use_4bit
        else None
    )
    # device_map="auto" installs accelerate's dispatch hooks (AlignDevicesHook
    # etc.), meant for multi-GPU/CPU-offload splitting -- not needed on our
    # single->20GB-GPU profile. Found empirically: those hooks deadlock
    # (futex_wait, confirmed via /proc/<pid>/wchan) when a PeftModel built on
    # top of them is .unload()'d, which ttt_sweep_nrp.py does once per task.
    # bitsandbytes 4-bit loading still needs device_map for the quantized
    # load path, so this fix only applies to the bf16 (use_4bit=False) case
    # -- which is what every run so far has actually used.
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        dtype=torch.bfloat16,
        device_map="auto" if use_4bit else None,
    )
    if not use_4bit:
        model = model.to("cuda")
    lora_config = LoraConfig(
        r=128,
        lora_alpha=16.0,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


def build_training_examples(tokenizer, synthetic_tasks: list[dict]) -> list[dict]:
    """Each synthetic task -> one training example: prompt (train pairs +
    held-out test input, masked from the loss) + target completion (the
    held-out test output, trained on), matching marc's train_on_input=False.
    """
    examples = []
    for task in synthetic_tasks:
        prompt = build_task_prompt(task["train"], task["test"]["input"])
        target = grid_to_text(task["test"]["output"])
        full_text = f"{SYSTEM_PROMPT}\n\n{prompt} {target}{tokenizer.eos_token}"

        prompt_ids = tokenizer(f"{SYSTEM_PROMPT}\n\n{prompt} ", add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        examples.append({"input_ids": full_ids, "labels": labels})
    return examples


def train_one_task(
    task: dict,
    model,
    tokenizer,
    *,
    epochs: int = 2,
    learning_rate: float = 5e-5,
    seed: int = 0,
) -> None:
    # Found empirically on the real multi-task NRP sweep: bf16 (no
    # quantization) OOM'd a 22GB GPU on EVERY task, including small-grid
    # ones -- not because the weights don't fit (~15GB), but because
    # backward-pass activation memory for a 7B model without gradient
    # checkpointing pushed total usage to ~21.5GB before training even
    # got past example 1. Enabling checkpointing trades compute for
    # memory and keeps bf16 precision (avoiding a 4bit-vs-bf16 confound
    # between this TTT arm and the baseline arm, which is bf16).
    # enable_input_require_grads() is needed alongside it for LoRA: the
    # base embeddings are frozen, and without this, checkpointing can
    # break gradient flow back to the LoRA adapter layers.
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    synthetic_tasks = build_ttt_training_set(task["train"], seed=seed)
    examples = build_training_examples(tokenizer, synthetic_tasks)
    if not examples:
        raise RuntimeError("No training examples constructed -- check augment.py / task format.")

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=learning_rate
    )
    model.train()
    device = next(model.parameters()).device

    for epoch in range(epochs):
        for example in examples:
            input_ids = torch.tensor([example["input_ids"]], device=device)
            labels = torch.tensor([example["labels"]], device=device)
            outputs = model(input_ids=input_ids, labels=labels)
            outputs.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"epoch {epoch}: last-batch loss {outputs.loss.item():.4f}")


class _WallClockStop(StoppingCriteria):
    """Forces generation to stop after `max_seconds` wall-clock time, in
    addition to max_new_tokens. Found empirically on a multi-task NRP eval
    run: with no per-call bound, one task's generation ran for 35+ minutes
    (GPU at 99% the whole time -- genuinely computing, not hung, but still
    an unacceptable amount of wall clock for one task in a sweep). A plain
    Python-level timeout can't safely interrupt an in-flight CUDA op, so
    this checks wall clock between generation steps instead."""

    def __init__(self, max_seconds: float):
        self.deadline = time.monotonic() + max_seconds

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return time.monotonic() > self.deadline


def evaluate_task(
    task: dict, model, tokenizer, *, max_new_tokens: int = 2048, max_seconds_per_call: float = 180.0
) -> dict:
    model.eval()
    device = next(model.parameters()).device
    results = []
    for test_pair in task["test"]:
        prompt = f"{SYSTEM_PROMPT}\n\n{build_task_prompt(task['train'], test_pair['input'])} "
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        stopping_criteria = StoppingCriteriaList([_WallClockStop(max_seconds_per_call)])
        with torch.no_grad():
            generated = model.generate(
                input_ids, max_new_tokens=max_new_tokens, do_sample=False,
                stopping_criteria=stopping_criteria,
            )
        completion = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
        predicted = text_to_grid(completion)
        correct = score_task([predicted], test_pair["output"])
        results.append({"correct": correct, "raw_completion": completion[:500]})
    return {"n_correct": sum(r["correct"] for r in results), "n_test": len(results), "details": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max_new_tokens", type=int, default=2048,
        help="Generation budget for eval. Keep small for the smoke test -- "
        "large ARC-AGI-2 grids (e.g. 30x30) can OOM a >20GB GPU at 2048 "
        "combined with a long serialized prompt; this needs real tuning "
        "(or a smaller/quantized footprint) before running the full sweep "
        "on the hardest tasks.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    task = json.loads(Path(args.task_file).read_text())

    model, tokenizer = load_model_and_tokenizer(args.base_model, use_4bit=args.use_4bit)

    baseline = evaluate_task(task, model, tokenizer, max_new_tokens=args.max_new_tokens)
    print(f"Baseline (pre-TTT): {baseline['n_correct']}/{baseline['n_test']}")

    train_one_task(task, model, tokenizer, epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed)

    after_ttt = evaluate_task(task, model, tokenizer, max_new_tokens=args.max_new_tokens)
    print(f"After TTT: {after_ttt['n_correct']}/{after_ttt['n_test']}")

    model.save_pretrained(output_dir / "adapter")

    (output_dir / "result.json").write_text(
        json.dumps({"baseline": baseline, "after_ttt": after_ttt}, indent=2)
    )


if __name__ == "__main__":
    main()
