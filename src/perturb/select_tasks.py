"""Selects the ~40-60 RE-ARC tasks for the controlled study, per the plan:
stratified across the composition-depth range (not just the deepest tail --
we need variation along the whole range for a depth-vs-accuracy curve) and
balanced between context_dependent True/False within each stratum where
possible, so the controlled layer can isolate each axis.

Usage: python -m src.perturb.select_tasks
"""
import json
import random
from pathlib import Path

from src.perturb.depth import extract_task_metrics

TARGET_N = 50
N_STRATA = 5
SEED = 0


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
    metrics = extract_task_metrics()
    selected = select(metrics)

    print(f"Selected {len(selected)} tasks out of {len(metrics)}")
    depths = [metrics[tid]["program_depth"] for tid in selected]
    n_context = sum(metrics[tid]["context_dependent_heuristic"] for tid in selected)
    print(f"depth range: {min(depths)}-{max(depths)}, mean {sum(depths)/len(depths):.1f}")
    print(f"context_dependent_heuristic=True: {n_context}/{len(selected)}")

    out_path = Path(__file__).resolve().parent / "selected_tasks.json"
    out_path.write_text(json.dumps(
        {tid: metrics[tid] for tid in selected}, indent=2, sort_keys=True
    ))
    print(f"Wrote {out_path}")
