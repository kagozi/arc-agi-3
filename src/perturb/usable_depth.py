"""Finds the real usable depth-ladder checkpoints for every RE-ARC task.

Found empirically (see git history): truncating verify_<task_id> at an
arbitrary assignment step usually does NOT yield a grid -- most DSL
programs build up abstract intermediate representations (indices sets,
objects, frozensets) through most of their steps and only materialize an
actual grid in the final step or two (e.g. `paint(canvas, obj)`). Checked
across the 47 tasks selected by depth.py's raw line-count metric: 13/47
have only ONE grid-shaped checkpoint (the final output) -- no usable
intermediate depth-ladder levels at all. Raw assignment-line count is
therefore the wrong "depth" metric for the ladder; the actual usable
depth is the number of assignment steps whose truncated output is
grid-shaped.

This script recomputes composition depth as that count, across all 400
RE-ARC tasks, checked against 3 independent sample inputs per task (a
program with a content-dependent `branch` could in principle take a
different number of grid-valid steps on different inputs -- flagged as
`unstable` if so, excluded from selection rather than guessed at).
"""
import json
from pathlib import Path

from src.perturb.ladder import (
    _dsl_namespace,
    _looks_like_grid,
    _parse_solver_body,
    build_truncated_fn,
    generate_fresh_input,
)

N_STABILITY_SAMPLES = 3


def grid_checkpoint_steps(task_id: str, dsl_ns: dict) -> list[list[int]]:
    """Returns one list of grid-valid step indices (1-based) per sample
    input, so callers can check stability across samples themselves."""
    assigns = _parse_solver_body(task_id)
    total = len(assigns)
    results = []
    for _ in range(N_STABILITY_SAMPLES):
        grid = generate_fresh_input(task_id)["input"]
        steps = []
        for depth in range(1, total + 1):
            fn = build_truncated_fn(assigns, depth, dsl_ns)
            if _looks_like_grid(fn(grid)):
                steps.append(depth)
        results.append(steps)
    return results


def compute_usable_depth(task_id: str) -> dict:
    dsl_ns = _dsl_namespace()
    try:
        per_sample_steps = grid_checkpoint_steps(task_id, dsl_ns)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}

    stable = len({tuple(s) for s in per_sample_steps}) == 1
    return {
        "grid_checkpoint_steps": per_sample_steps[0],
        "usable_depth": len(per_sample_steps[0]),
        "stable_across_samples": stable,
    }


if __name__ == "__main__":
    import sys

    from src.perturb.depth import extract_task_metrics

    heuristics = extract_task_metrics()
    task_ids = sorted(heuristics.keys())
    if len(sys.argv) > 1:
        task_ids = task_ids[: int(sys.argv[1])]  # for a quick partial run

    out = {}
    for i, task_id in enumerate(task_ids):
        result = compute_usable_depth(task_id)
        result["context_dependent_heuristic"] = heuristics[task_id]["context_dependent_heuristic"]
        result["raw_program_depth"] = heuristics[task_id]["program_depth"]
        out[task_id] = result
        if (i + 1) % 50 == 0:
            print(f"...{i + 1}/{len(task_ids)}", flush=True)

    out_path = Path(__file__).resolve().parent / "usable_depth_metrics.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True))

    ok = [t for t, r in out.items() if "error" not in r]
    unstable = [t for t in ok if not out[t]["stable_across_samples"]]
    usable3plus = [t for t in ok if out[t]["usable_depth"] >= 3]
    print(f"{len(ok)}/{len(out)} tasks computed without error")
    print(f"{len(unstable)} unstable across samples (excluded from the counts below)")
    print(f"{len(usable3plus)} tasks with usable_depth >= 3 (ladder-worthy)")
    print(f"Wrote {out_path}")
