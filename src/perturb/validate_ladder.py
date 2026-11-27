"""Correctness gate for the depth ladder: for every selected task, checks
that running the FULL truncated verify_<id> program on fresh generator
inputs reproduces the generator's own ground-truth output. Must pass
before any depth-ladder data is trusted for the real sweep -- this is
the same class of bug that silently broke arc-dsl's solve_<id> on
resized inputs (see ladder.py's docstring), so don't skip it.

Usage: python -m src.perturb.validate_ladder
"""
import json
import sys
from pathlib import Path

from src.perturb.ladder import (
    _dsl_namespace,
    _parse_solver_body,
    _to_list,
    build_truncated_fn,
    full_program_depth,
    generate_fresh_input,
)

N_SAMPLES_PER_TASK = 5


def validate_task(task_id: str, *, n_samples: int = N_SAMPLES_PER_TASK) -> tuple[int, int, str | None]:
    try:
        depth = full_program_depth(task_id)
        assigns = _parse_solver_body(task_id)
        dsl_ns = _dsl_namespace()
        fn = build_truncated_fn(assigns, depth, dsl_ns)
    except Exception as e:  # noqa: BLE001 -- want to record and keep going
        return 0, n_samples, f"{type(e).__name__}: {e}"

    n_match = 0
    error = None
    for _ in range(n_samples):
        try:
            pair = generate_fresh_input(task_id)
            predicted = _to_list(fn(pair["input"]))
            actual = [list(row) for row in pair["output"]]
            n_match += predicted == actual
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
    return n_match, n_samples, error


def run() -> None:
    selected_path = Path(__file__).resolve().parent / "selected_tasks.json"
    task_ids = sorted(json.loads(selected_path.read_text()).keys())

    results = {}
    for task_id in task_ids:
        n_match, n_total, error = validate_task(task_id)
        results[task_id] = {"n_match": n_match, "n_total": n_total, "error": error}
        status = "OK" if n_match == n_total and error is None else "FAIL"
        print(f"{task_id}: {n_match}/{n_total} {status}" + (f"  ({error})" if error else ""))

    n_ok = sum(1 for r in results.values() if r["n_match"] == r["n_total"] and r["error"] is None)
    print(f"\n{n_ok}/{len(results)} tasks fully validated")

    out_path = Path(__file__).resolve().parent / "ladder_validation.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"Wrote {out_path}")

    if n_ok < len(results):
        print("\nFAILING/PARTIAL tasks -- exclude these from the real sweep until investigated:")
        for task_id, r in results.items():
            if r["n_match"] != r["n_total"] or r["error"]:
                print(f"  {task_id}: {r}")


if __name__ == "__main__":
    run()
