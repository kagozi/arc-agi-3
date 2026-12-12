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


class TaskTooLargeError(Exception):
    """Raised when a task's grids produce sequences too long for the
    current compute budget -- a real constraint to report, not a bug."""


# Found empirically 2026-12-03: a real NRP sweep hit "CUDA driver error:
# unknown error" on one task, after which every single subsequent task in
# the same process failed with "RuntimeError: !handles_.at(i) INTERNAL
# ASSERT FAILED ... CUDACachingAllocator.cpp" -- the CUDA context/allocator
# was left corrupted for the remainder of the process (8/8 subsequent tasks
# failed identically, 100%). The per-task try/except in ttt_sweep_nrp.py and
# controlled_layer_sweep_nrp.py is correct for recoverable per-task failures
# (a bad synthetic example, an OOM scoped to one task) but actively harmful
# here: continuing just burns wall-clock on guaranteed failures while
# recording them as ordinary errors indistinguishable from a real 0-score
# result unless each row's `error` field is inspected individually. Detect
# this class of error and re-raise (abort the whole sweep) instead of
# catching it, so k8s's backoffLimit retry gets a FRESH container and CUDA
# context rather than limping through the remaining tasks with a dead one.
_FATAL_CUDA_ERROR_MARKERS = (
    "CUDA driver error",
    "CUDACachingAllocator",
    "INTERNAL ASSERT FAILED",
    "illegal memory access",
    "CUDA error",
)


def is_fatal_cuda_error(exc: Exception) -> bool:
    message = str(exc)
    return any(marker in message for marker in _FATAL_CUDA_ERROR_MARKERS)


def load_model_and_tokenizer(base_model: str, *, use_4bit: bool, primer_adapter_path: str = None):
    """primer_adapter_path (new 2026-12-01): a LoRA adapter saved by
    src/ttt/prime_finetune.py -- a scaled-down RE-ARC fine-tune meant to
    teach the model the ARC grid-serialization I/O format before any
    per-task TTT begins (see CLAUDE.md's 2026-12-01 scope update for why
    this was added: per-task TTT applied to a vanilla instruct model with
    zero exposure to the task format is a confounded experiment). Loaded
    via PeftModel.from_pretrained + merge_and_unload() so the primed
    weights become the new "base" before get_peft_model wraps a fresh
    per-task adapter on top -- same load/unload PEFT lifecycle already
    proven by ttt_sweep_nrp.py's per-task loop, just merging instead of
    discarding. merge_and_unload() on a 4-bit-quantized base is supported
    by peft>=0.21 but UNVERIFIED in this exact pinned-version combination --
    watch the first real run closely rather than trusting it blindly."""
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
    # bitsandbytes 4-bit loading still needs SOME device_map, but {"": 0}
    # (explicit single-device, no multi-device balancing) is used instead of
    # "auto" -- the goal is avoiding the specific hook installation that
    # "auto"'s balancing logic triggers, not avoiding device_map entirely.
    # Unverified whether this fully avoids the same deadlock class; confirm
    # on the next real 4-bit run before trusting it blindly.
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        dtype=torch.bfloat16,
        device_map={"": 0} if use_4bit else None,
    )
    if not use_4bit:
        model = model.to("cuda")
    if primer_adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, primer_adapter_path)
        model = model.merge_and_unload()
    lora_config = LoraConfig(
        r=128,
        lora_alpha=16.0,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


#  Found empirically on the real NRP sweep: 0934a4d8 (four 30x30-grid train
#  pairs) OOM'd a 32GB GPU asking for a single 6.34GB allocation, 5.9s in --
#  before training even logged its first epoch, so this isn't activation
#  creep gradient checkpointing can fix. It's sequence-length-bound: the
#  lm_head logits tensor is (seq_len x vocab_size) regardless of
#  checkpointing, and Qwen2.5's vocab is ~152k. Filter out synthetic
#  examples whose tokenized length exceeds a safe budget instead of letting
#  one oversized task crash the whole sweep.
MAX_TRAIN_SEQ_LEN = 4096


def build_training_examples(
    tokenizer, synthetic_tasks: list[dict], *, max_seq_len: int = MAX_TRAIN_SEQ_LEN
) -> list[dict]:
    """Each synthetic task -> one training example: prompt (train pairs +
    held-out test input, masked from the loss) + target completion (the
    held-out test output, trained on), matching marc's train_on_input=False.
    Examples longer than max_seq_len are dropped (see MAX_TRAIN_SEQ_LEN).
    """
    examples = []
    for task in synthetic_tasks:
        prompt = build_task_prompt(task["train"], task["test"]["input"])
        target = grid_to_text(task["test"]["output"])
        full_text = f"{SYSTEM_PROMPT}\n\n{prompt} {target}{tokenizer.eos_token}"

        prompt_ids = tokenizer(f"{SYSTEM_PROMPT}\n\n{prompt} ", add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if len(full_ids) > max_seq_len:
            continue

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
) -> list[float]:
    """Returns the per-step training loss history. Previously this was only
    printed (one value per epoch, the last batch's loss) and never saved --
    found when trying to plot a real training curve for the paper that we
    had no structured loss data from any completed run. Now returns every
    step's loss so callers can save/plot the actual curve, not just the
    final value."""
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
        raise TaskTooLargeError(
            f"All {len(synthetic_tasks)} synthetic examples exceeded "
            f"MAX_TRAIN_SEQ_LEN={MAX_TRAIN_SEQ_LEN} tokens -- task's grids are "
            "too large for this compute budget, not a code bug."
        )

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=learning_rate
    )
    model.train()
    device = next(model.parameters()).device

    loss_history = []
    for epoch in range(epochs):
        for example in examples:
            input_ids = torch.tensor([example["input_ids"]], device=device)
            labels = torch.tensor([example["labels"]], device=device)
            outputs = model(input_ids=input_ids, labels=labels)
            outputs.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss_history.append(outputs.loss.item())
        print(f"epoch {epoch}: last-batch loss {outputs.loss.item():.4f}")
    return loss_history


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


# Same sequence-length-bound OOM risk as training (see MAX_TRAIN_SEQ_LEN):
# prompt length drives prefill memory and KV-cache size. Skip generation
# on a too-long prompt (recorded as wrong + flagged) rather than risk OOM.
# Found empirically (see git history): this was set to 4096 -- the same
# value as MAX_TRAIN_SEQ_LEN -- by analogy with the *training* OOM fix,
# without ever separately validating it for *evaluation*. Evaluation has no
# backward pass, so its memory profile is fundamentally different: the
# baseline run (no TTT, no optimizer/adapter state at all) completed real
# generate() calls on prompts up to ~8300 tokens in bf16 with zero errors.
# Re-checked the already-reported TTT (4-bit) results against this: 9/22
# (41%) of that run's "0/22" test-pair evaluations were SILENT SKIPS, not
# genuine attempts -- an integrity bug in the headline result, not a model
# finding. Raised well above the max length observed so far (8393) rather
# than re-guessing a tight bound; let a real OOM (if any) be the signal
# instead of an unvalidated proactive cutoff.
MAX_EVAL_PROMPT_LEN = 12000


def _generate_grid(
    train_pairs: list, test_input, model, tokenizer, *, max_new_tokens: float, max_seconds_per_call: float,
    max_prompt_len: int,
) -> tuple:
    """Shared generate-and-parse step used by both plain and TTA
    evaluation. Returns (predicted_grid_or_None, raw_completion,
    skipped_reason_or_None)."""
    device = next(model.parameters()).device
    prompt = f"{SYSTEM_PROMPT}\n\n{build_task_prompt(train_pairs, test_input)} "
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    if input_ids.shape[1] > max_prompt_len:
        return None, "", f"prompt_len={input_ids.shape[1]} exceeds max_prompt_len={max_prompt_len}"
    stopping_criteria = StoppingCriteriaList([_WallClockStop(max_seconds_per_call)])
    with torch.no_grad():
        generated = model.generate(
            input_ids, max_new_tokens=max_new_tokens, do_sample=False,
            stopping_criteria=stopping_criteria,
        )
    completion = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
    return text_to_grid(completion), completion, None


def evaluate_task(
    task: dict, model, tokenizer, *, max_new_tokens: int = 2048, max_seconds_per_call: float = 180.0,
    max_prompt_len: int = MAX_EVAL_PROMPT_LEN,
) -> dict:
    model.eval()
    results = []
    for test_pair in task["test"]:
        predicted, completion, skipped = _generate_grid(
            task["train"], test_pair["input"], model, tokenizer,
            max_new_tokens=max_new_tokens, max_seconds_per_call=max_seconds_per_call,
            max_prompt_len=max_prompt_len,
        )
        if skipped:
            results.append({"correct": False, "raw_completion": "", "skipped": skipped})
            continue
        correct = score_task([predicted], test_pair["output"])
        results.append({"correct": correct, "raw_completion": completion[:500]})
    return {"n_correct": sum(r["correct"] for r in results), "n_test": len(results), "details": results}


def evaluate_task_tta(
    task: dict, model, tokenizer, *, max_new_tokens: int = 2048, max_seconds_per_call: float = 180.0,
    max_prompt_len: int = MAX_EVAL_PROMPT_LEN, augmenter_names: list = None,
) -> dict:
    """Test-time augmentation + voting: apply each geometric transform to
    the whole task (preserving the demonstrated rule), predict under each
    view, map the prediction back to the original orientation, and use the
    2 most-voted distinct grids as our 2 allowed attempts (matching the
    benchmark's own 2-attempt convention exactly, rather than bolting voting
    on separately). Literature on ARC-AGI-1 reports TTA+voting alone adds
    ~11pp over single-pass greedy decoding -- our baseline (plain
    evaluate_task) never had this, so the 0% result it produced is a
    single-sample greedy floor, not necessarily this model's actual ceiling
    without any weight updates."""
    from collections import Counter

    from src.ttt.augment import GEOMETRIC_AUGMENTERS, INVERSE_AUGMENTERS, apply_geometric

    names = augmenter_names or list(GEOMETRIC_AUGMENTERS.keys())
    model.eval()
    results = []
    for test_pair in task["test"]:
        votes = Counter()
        n_views_used = 0
        view_debug = []  # found empirically: a first real run got 0/7 views
        # on every single test pair across 3 different tasks -- silent
        # failure, no exception. Capturing why each view failed so the next
        # run actually explains itself instead of guessing again.
        for name in names:
            aug_fn = GEOMETRIC_AUGMENTERS[name]
            transformed_train = [apply_geometric(p, name) for p in task["train"]]
            transformed_test_input = aug_fn(test_pair["input"])
            predicted, completion, skipped = _generate_grid(
                transformed_train, transformed_test_input, model, tokenizer,
                max_new_tokens=max_new_tokens, max_seconds_per_call=max_seconds_per_call,
                max_prompt_len=max_prompt_len,
            )
            if skipped:
                view_debug.append({"view": name, "outcome": "skipped", "reason": skipped})
                continue
            if predicted is None:
                view_debug.append({"view": name, "outcome": "unparseable", "completion_head": completion[:200]})
                continue
            inverse_fn = GEOMETRIC_AUGMENTERS[INVERSE_AUGMENTERS[name]]
            try:
                inverted = inverse_fn(predicted)
            except Exception as e:  # noqa: BLE001 -- a ragged/malformed predicted grid can't be transformed back
                view_debug.append({"view": name, "outcome": "invert_failed", "error": f"{type(e).__name__}: {e}"})
                continue
            votes[tuple(tuple(row) for row in inverted)] += 1
            n_views_used += 1
            view_debug.append({"view": name, "outcome": "voted"})
        ranked = [[list(row) for row in grid] for grid, _ in votes.most_common(2)]
        correct = score_task(ranked, test_pair["output"])
        results.append({
            "correct": correct, "n_views_used": n_views_used,
            "vote_counts": [c for _, c in votes.most_common(3)],
            "view_debug": view_debug,
        })
    return {"n_correct": sum(r["correct"] for r in results), "n_test": len(results), "details": results}


def _sequence_logprob(
    train_pairs: list, test_input, candidate_grid, model, tokenizer,
    *, max_prompt_len: int = MAX_EVAL_PROMPT_LEN,
) -> float | None:
    """Teacher-forced sum log-probability of candidate_grid as the answer
    to (train_pairs, test_input) under the current model -- one forward
    pass, no generation. Returns None if the sequence exceeds
    max_prompt_len (same safety bound as generation, cheaper to hit here
    since there's no autoregressive loop)."""
    device = next(model.parameters()).device
    prompt = f"{SYSTEM_PROMPT}\n\n{build_task_prompt(train_pairs, test_input)} "
    target = grid_to_text(candidate_grid)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prompt + target, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_prompt_len:
        return None
    input_ids = torch.tensor([full_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    target_start = len(prompt_ids)
    # Causal LM: logits at position t-1 predict the token at position t.
    log_probs = torch.log_softmax(logits[0, target_start - 1:-1].float(), dim=-1)
    target_ids = input_ids[0, target_start:]
    token_logprobs = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)
    return token_logprobs.sum().item()


def evaluate_task_poe(
    task: dict, model, tokenizer, *, max_new_tokens: int = 2048, max_seconds_per_call: float = 180.0,
    max_prompt_len: int = MAX_EVAL_PROMPT_LEN, augmenter_names: list = None,
) -> dict:
    """Product-of-Experts candidate selection (Franzen, Disselhoff &
    Hartmann 2025, arXiv:2505.07859, the ARC Prize 2024 winning approach):
    generate one candidate per augmented view (same generation step as
    evaluate_task_tta), then re-score every DISTINCT candidate by
    teacher-forcing it through EVERY view and summing log-probabilities
    (geometric mean of per-view likelihood, in log-space) -- not just
    counting which view's generation agrees most often.

    Added 2026-12-01 after evaluate_task_tta's majority voting hit exactly
    the failure mode PoE is designed for: a real validation run produced
    3-way vote ties (vote_counts=[1,1,1]) with no way to tell which guess
    the model actually favored. Voting only sees whether views agree;
    this sees how confident the model is in each candidate under every
    view, which is what Theorem 4.1 in the paper shows is a provably
    better estimator than any single-view prediction. See CLAUDE.md's
    2026-12-01 scope update for the full context."""
    from src.ttt.augment import GEOMETRIC_AUGMENTERS, INVERSE_AUGMENTERS, apply_geometric

    names = augmenter_names or list(GEOMETRIC_AUGMENTERS.keys())
    model.eval()
    results = []
    for test_pair in task["test"]:
        candidates: dict = {}
        view_debug = []
        for name in names:
            aug_fn = GEOMETRIC_AUGMENTERS[name]
            transformed_train = [apply_geometric(p, name) for p in task["train"]]
            transformed_test_input = aug_fn(test_pair["input"])
            predicted, completion, skipped = _generate_grid(
                transformed_train, transformed_test_input, model, tokenizer,
                max_new_tokens=max_new_tokens, max_seconds_per_call=max_seconds_per_call,
                max_prompt_len=max_prompt_len,
            )
            if skipped:
                view_debug.append({"view": name, "outcome": "skipped", "reason": skipped})
                continue
            if predicted is None:
                view_debug.append({"view": name, "outcome": "unparseable", "completion_head": completion[:200]})
                continue
            inverse_fn = GEOMETRIC_AUGMENTERS[INVERSE_AUGMENTERS[name]]
            try:
                inverted = inverse_fn(predicted)
            except Exception as e:  # noqa: BLE001 -- a ragged/malformed predicted grid can't be transformed back
                view_debug.append({"view": name, "outcome": "invert_failed", "error": f"{type(e).__name__}: {e}"})
                continue
            key = tuple(tuple(row) for row in inverted)
            candidates.setdefault(key, [list(row) for row in inverted])
            view_debug.append({"view": name, "outcome": "generated"})

        scored = []
        for grid in candidates.values():
            total_logprob = 0.0
            n_scored = 0
            for name in names:
                aug_fn = GEOMETRIC_AUGMENTERS[name]
                transformed_train = [apply_geometric(p, name) for p in task["train"]]
                transformed_test_input = aug_fn(test_pair["input"])
                transformed_candidate = aug_fn(grid)
                lp = _sequence_logprob(
                    transformed_train, transformed_test_input, transformed_candidate,
                    model, tokenizer, max_prompt_len=max_prompt_len,
                )
                if lp is not None:
                    total_logprob += lp
                    n_scored += 1
            if n_scored > 0:
                scored.append((total_logprob, grid))
        scored.sort(key=lambda x: x[0], reverse=True)
        ranked = [grid for _, grid in scored[:2]]
        correct = score_task(ranked, test_pair["output"])
        results.append({
            "correct": correct,
            "n_candidates": len(candidates),
            "scores": [round(s, 2) for s, _ in scored[:5]],
            "view_debug": view_debug,
        })
    return {"n_correct": sum(r["correct"] for r in results), "n_test": len(results), "details": results}


def select_eval_fn(selection: str):
    """Shared by all three sweep scripts (baseline/ttt/controlled-layer) so
    `--selection` means the same thing everywhere. "greedy": single-sample
    decoding, no augmentation. "vote": evaluate_task_tta's majority vote
    across geometric views. "poe": evaluate_task_poe's Product-of-Experts
    rescoring (see its docstring) -- the default for any new sweep after
    the 2026-12-01 scope update, kept alongside "vote" so the paper can
    report both as a real ablation, matching Table 2/3 in
    arXiv:2505.07859."""
    return {"greedy": evaluate_task, "vote": evaluate_task_tta, "poe": evaluate_task_poe}[selection]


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
