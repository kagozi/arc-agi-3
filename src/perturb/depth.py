"""Extracts an objective composition-depth proxy and a context-dependence
heuristic flag for each of RE-ARC's 400 ARC-AGI-1 tasks, from RE-ARC's own
verifiers.py.

IMPORTANT, found empirically (see git history): we use verifiers.py, NOT
arc-dsl's solvers.py. arc-dsl's solve_<id> programs are hand-written
solutions to the ORIGINAL fixed-size ARC-AGI-1 instance and some hardcode
that size (e.g. solve_007bbfb7 hardcodes upscale factor THREE, assuming a
3x3 input) -- they silently produce wrong-shaped output on RE-ARC's
size-randomized generated instances (confirmed: 0/10 match on two tested
tasks). verify_<id> programs are RE-ARC's own general implementations,
validated by construction against their generators' randomized output
(that's literally their job -- filtering out bad generated examples), so
they're the correct source for anything that must run on fresh generated
inputs, which the depth-ladder (ladder.py) does.

This is the controlled layer's ground truth: unlike the ARC-AGI-2 eval set
(annotations/rubric.md, human judgment), here we have an actual verified
program per task, so "how many steps does the solution need" and "does it
select/branch on grid content" are measurable facts, not estimates.

depth proxy: number of assignment statements in verify_<task_id>(I) --
each is one DSL primitive call chained into the next. Not the same 1-4
scale as the ARC-AGI-2 rubric (that's a coarse human-judgment bucket;
this is a raw integer) -- see select_tasks.py for how the two get put on
a comparable footing for cross-layer analysis.

context-dependent heuristic: flags a task if its verifier calls any DSL
primitive from CONTEXT_DEPENDENT_PRIMITIVES below (selection/search/
filtering over the grid's actual content -- "which object/color" varies
per instance, as opposed to a fixed geometric/structural transform).
This is a heuristic, not a replacement for human annotation -- flagged
honestly in README.md, with a recommended spot-check against a sample of
rubric.md-style manual labels before trusting it in the paper.
"""
import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIERS_PATH = REPO_ROOT / "data" / "re_arc" / "_upstream" / "verifiers.py"

# DSL primitives (see data/arc_dsl/_upstream/dsl.py) that select, search, or
# filter based on the grid's actual content at runtime -- "which thing"
# varies per instance rather than being a fixed parameter. Judgment call,
# documented here so it can be revised: combinators (compose/chain/fork/
# apply/lbind/rbind/papply/rapply/mapply/mpapply/prapply) are deliberately
# EXCLUDED -- they indicate functional composition depth, not
# context-dependence, and are already captured by the line-count metric.
CONTEXT_DEPENDENT_PRIMITIVES = {
    "argmax", "argmin", "extract", "mostcolor", "mostcommon", "leastcolor",
    "leastcommon", "valmax", "valmin", "order", "position", "gravitate",
    "bordering", "adjacent", "manhattan", "occurrences", "ofcolor", "delta",
    "backdrop", "inbox", "outbox", "fgpartition", "partition", "first",
    "last", "other", "branch", "matcher", "sfilter", "mfilter", "colorfilter",
    "sizefilter", "colorcount", "numcolors", "palette", "normalize",
    "centerofmass", "center",
}


def _parse_solver_functions(source: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(source)
    return {
        node.name.removeprefix("verify_"): node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("verify_")
    }


def _called_names(node: ast.AST) -> set[str]:
    return {
        call.func.id
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    }


def _program_depth(func: ast.FunctionDef) -> int:
    # Count assignment statements (each one DSL call feeding the next),
    # excluding the final `return`.
    return sum(1 for stmt in func.body if isinstance(stmt, ast.Assign))


def extract_task_metrics() -> dict[str, dict]:
    source = VERIFIERS_PATH.read_text()
    functions = _parse_solver_functions(source)
    metrics = {}
    for task_id, func in functions.items():
        called = _called_names(func)
        context_hits = sorted(called & CONTEXT_DEPENDENT_PRIMITIVES)
        metrics[task_id] = {
            "program_depth": _program_depth(func),
            "context_dependent_heuristic": bool(context_hits),
            "context_primitives_used": context_hits,
        }
    return metrics


if __name__ == "__main__":
    metrics = extract_task_metrics()
    out_path = Path(__file__).resolve().parent / "re_arc_task_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))

    depths = [m["program_depth"] for m in metrics.values()]
    n_context = sum(m["context_dependent_heuristic"] for m in metrics.values())
    print(f"{len(metrics)} tasks. depth: min={min(depths)} max={max(depths)} "
          f"mean={sum(depths)/len(depths):.1f}")
    print(f"context_dependent_heuristic=True: {n_context}/{len(metrics)}")
    print(f"Wrote {out_path}")
