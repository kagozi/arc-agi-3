"""Selects the ~40-60 RE-ARC tasks for the controlled study, per the plan:
stratified across the composition-depth range (not just the deepest tail --
we need variation along the whole range for a depth-vs-accuracy curve) and
balanced between context_dependent True/False within each stratum where
possible, so the controlled layer can isolate each axis.

Depth metric: `usable_depth` from usable_depth_metrics.json (number of
assignment steps whose truncated output is grid-shaped), NOT the raw
assignment-line count from depth.py. Found empirically: most DSL programs
spend most of their steps building up non-grid intermediate values
(indices sets, objects) and only materialize a grid in the final step or
two, so raw line count wildly overstates how many usable depth-ladder
levels actually exist -- 13/47 of the original line-count-based selection
turned out to have only ONE usable checkpoint (just the final output, no
ladder at all). Requires usable_depth_metrics.json to exist first:
`python -m src.perturb.usable_depth`.

Usage: python -m src.perturb.select_tasks
"""
import json
import random
from pathlib import Path

MIN_USABLE_DEPTH = 3
TARGET_N = 50
N_STRATA = 5
SEED = 0


def load_usable_depth_metrics() -> dict[str, dict]:
    path = Path(__file__).resolve().parent / "usable_depth_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing -- run `python -m src.perturb.usable_depth` first.")
    all_metrics = json.loads(path.read_text())
    return {
        tid: {
            "program_depth": m["usable_depth"],
            "context_dependent_heuristic": m["context_dependent_heuristic"],
            "grid_checkpoint_steps": m["grid_checkpoint_steps"],
        }
        for tid, m in all_metrics.items()
        if "error" not in m and m["stable_across_samples"] and m["usable_depth"] >= MIN_USABLE_DEPTH
    }


def select(metrics: dict[str, dict], *, target_n: int = TARGET_N, n_strata: int = N_STRATA, seed: int = SEED) -> list[str]:
    rng = random.Random(seed)
    items = sorted(metrics.items(), key=lambda kv: kv[1]["program_depth"])
    n = len(items)
    strata = [items[i * n // n_strata: (i + 1) * n // n_strata] for i in range(n_strata)]

    per_stratum = target_n // n_strata
    selected: list[str] = []
    for stratum in strata:
        context_true = [tid for tid, m in stratum if m["context_dependent_heuristic"]]
        context_false = [tid for tid, m in stratum if not m["context_dependent_heuristic"]]
        rng.shuffle(context_true)
        rng.shuffle(context_false)
        half = per_stratum // 2
        picked = context_true[:half] + context_false[:half]
        # top up from whichever pool has more left, if the stratum is imbalanced
        remaining = per_stratum - len(picked)
        leftover = context_true[half:] + context_false[half:]
        rng.shuffle(leftover)
        picked += leftover[:remaining]
        selected.extend(picked)

    return selected


if __name__ == "__main__":
    metrics = load_usable_depth_metrics()
    selected = select(metrics)

    print(f"Selected {len(selected)} tasks out of {len(metrics)} eligible (usable_depth >= {MIN_USABLE_DEPTH})")
    depths = [metrics[tid]["program_depth"] for tid in selected]
    n_context = sum(metrics[tid]["context_dependent_heuristic"] for tid in selected)
    print(f"depth range: {min(depths)}-{max(depths)}, mean {sum(depths)/len(depths):.1f}")
    print(f"context_dependent_heuristic=True: {n_context}/{len(selected)}")

    out_path = Path(__file__).resolve().parent / "selected_tasks.json"
    out_path.write_text(json.dumps(
        {tid: metrics[tid] for tid in selected}, indent=2, sort_keys=True
    ))
    print(f"Wrote {out_path}")
