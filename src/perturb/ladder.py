"""Depth-ladder generator: for a selected RE-ARC task, builds a family of
synthetic tasks at controlled composition depth 1..N by truncating
RE-ARC's own verify_<task_id> program at each step and executing the
truncated program against freshly-generated inputs (RE-ARC's
generate_<task_id>). Ground truth is exact by construction (we compute
it, not approximate it) -- the only question is whether an LLM can
recover it.

Uses verify_<id> (re-arc/verifiers.py), NOT arc-dsl's solve_<id> -- found
empirically that solve_<id> hardcodes the ORIGINAL ARC-AGI-1 instance's
fixed dimensions in some tasks (e.g. solve_007bbfb7 assumes a 3x3 input)
and silently produces wrong-shaped output on RE-ARC's size-randomized
generated instances. verify_<id> is RE-ARC's own general implementation,
validated by construction against its generator's randomized output.
See depth.py's docstring for the full story.

Runtime note: generate_<id> and verify_<id> both run against RE-ARC's own
bundled dsl.py/utils.py (sys.path points at data/re_arc/_upstream), one
consistent DSL environment. See data/README.md.
"""
import ast
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RE_ARC_DIR = REPO_ROOT / "data" / "re_arc" / "_upstream"
VERIFIERS_PATH = REPO_ROOT / "data" / "re_arc" / "_upstream" / "verifiers.py"

if str(RE_ARC_DIR) not in sys.path:
    sys.path.insert(0, str(RE_ARC_DIR))


def _dsl_namespace() -> dict[str, Any]:
    """A fresh globals dict with RE-ARC's dsl primitives loaded, shared by
    every truncated solver function so they all see the same primitives."""
    ns: dict[str, Any] = {}
    exec("from dsl import *", ns)
    return ns


def _parse_solver_body(task_id: str) -> list[ast.Assign]:
    tree = ast.parse(VERIFIERS_PATH.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == f"verify_{task_id}":
            return [stmt for stmt in node.body if isinstance(stmt, ast.Assign)]
    raise KeyError(f"No verify_{task_id} found in {VERIFIERS_PATH}")


def build_truncated_fn(assigns: list[ast.Assign], depth: int, dsl_ns: dict[str, Any]):
    """Returns a callable I -> intermediate_value using only the first
    `depth` assignment statements, returning whatever the last of those
    statements assigned (not necessarily the real O, unless depth is the
    task's full program_depth)."""
    truncated = assigns[:depth]
    last_target = truncated[-1].targets[0].id
    func_def = ast.FunctionDef(
        name="_truncated",
        args=ast.arguments(
            posonlyargs=[], args=[ast.arg(arg="I")], vararg=None,
            kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[],
        ),
        body=[*truncated, ast.Return(value=ast.Name(id=last_target, ctx=ast.Load()))],
        decorator_list=[],
    )
    module = ast.Module(body=[func_def], type_ignores=[])
    ast.fix_missing_locations(module)
    local_ns = dict(dsl_ns)
    exec(compile(module, f"<truncated_depth_{depth}>", "exec"), local_ns)
    return local_ns["_truncated"]


def full_program_depth(task_id: str) -> int:
    return len(_parse_solver_body(task_id))


def generate_fresh_input(task_id: str, *, diff_lb: float = 0.0, diff_ub: float = 1.0) -> dict:
    import generators  # re-arc's generators.py, importable via sys.path above
    gen_fn = getattr(generators, f"generate_{task_id}")
    return gen_fn(diff_lb, diff_ub)


def build_depth_task(
    task_id: str, depth: int, *, n_demo: int = 3, seed: int = 0
) -> dict:
    """Builds one ARC-style task dict ({"train": [...n_demo pairs...],
    "test": [...1 pair...]}) at a fixed composition depth, by truncating
    verify_<task_id> to `depth` steps and running it on n_demo+1 freshly
    generated inputs. This -- not build_depth_ladder's per-instance lists
    -- is what experiments/depth_sweep.py feeds into the harness/TTT code,
    since those expect a single task with train demonstrations + a held-
    out test, not a flat list of (input, output) pairs at one depth."""
    assigns = _parse_solver_body(task_id)
    if not (1 <= depth <= len(assigns)):
        raise ValueError(f"depth {depth} out of range for {task_id} (1..{len(assigns)})")
    dsl_ns = _dsl_namespace()
    fn = build_truncated_fn(assigns, depth, dsl_ns)

    pairs = []
    for i in range(n_demo + 1):
        grid = generate_fresh_input(task_id)["input"]
        output = _to_list(fn(grid))
        pairs.append({"input": _to_list(grid), "output": output})

    return {"train": pairs[:n_demo], "test": [pairs[n_demo]]}


def build_depth_ladder(task_id: str, *, n_instances: int = 5, seed: int = 0) -> dict[int, list[dict]]:
    """Returns {depth: [{"input": Grid, "output": Grid}, ...]} for every
    depth 1..full_depth, using the SAME n_instances fresh inputs at every
    depth (so depth is the only thing varying across the ladder for a
    given instance)."""
    assigns = _parse_solver_body(task_id)
    total_depth = len(assigns)
    dsl_ns = _dsl_namespace()

    inputs = [generate_fresh_input(task_id)["input"] for _ in range(n_instances)]

    ladder: dict[int, list[dict]] = {}
    for depth in range(1, total_depth + 1):
        fn = build_truncated_fn(assigns, depth, dsl_ns)
        pairs = []
        for grid in inputs:
            output = fn(grid)
            pairs.append({"input": _to_list(grid), "output": _to_list(output)})
        ladder[depth] = pairs
    return ladder


def _to_list(grid) -> list[list[int]]:
    """DSL grids are tuples-of-tuples; convert to our list-of-lists Grid
    type. Non-grid intermediate values (e.g. a bare int or object set from
    an early truncation) are passed through -- callers should check
    `_looks_like_grid` before trusting a depth's output is a real grid."""
    if _looks_like_grid(grid):
        return [list(row) for row in grid]
    return grid


def _looks_like_grid(value) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) > 0
        and all(isinstance(row, tuple) and all(isinstance(c, int) for c in row) for row in value)
    )


if __name__ == "__main__":
    import json

    task_id = sys.argv[1] if len(sys.argv) > 1 else "007bbfb7"
    ladder = build_depth_ladder(task_id, n_instances=3)
    full_depth = max(ladder)
    print(f"{task_id}: full program_depth={full_depth}")
    for depth, pairs in ladder.items():
        n_valid_grids = sum(1 for p in pairs if isinstance(p["output"], list))
        print(f"  depth {depth}: {n_valid_grids}/{len(pairs)} instances produced a grid-shaped output")
    print()
    print("Depth-1 example pair:", json.dumps(ladder[1][0]))
    print("Full-depth example pair:", json.dumps(ladder[full_depth][0]))
