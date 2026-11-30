"""Per-task TTT data construction: leave-n-out + geometric/color/order
augmentation, reimplemented natively (no torchtune dependency) per
ADAPTATION_NOTES.md. Operates on plain ARC task dicts
({"train": [{"input": Grid, "output": Grid}, ...]}) using this repo's own
Grid type from src.harness.serialize.
"""
import itertools
import random
from typing import TypedDict

from src.harness.serialize import Grid


class Pair(TypedDict):
    input: Grid
    output: Grid


MAX_GRID_SIDE = 30


def _transpose(g: Grid) -> Grid:
    return [list(row) for row in zip(*g)]


def _flip_h(g: Grid) -> Grid:
    return [list(reversed(row)) for row in g]


def _flip_v(g: Grid) -> Grid:
    return [list(row) for row in reversed(g)]


def _rotate90(g: Grid) -> Grid:
    return _transpose(_flip_v(g))


def _rotate180(g: Grid) -> Grid:
    return _flip_h(_flip_v(g))


def _rotate270(g: Grid) -> Grid:
    return _transpose(_flip_h(g))


# Geometric augmenters applied identically to input and output of every pair
# in a task, so the transformation they demonstrate is preserved. Mirrors
# marc's basic augmenter set (rotate/flip/reflect/transpose), minus the
# resolution-scaling augmenters (IncreaseResolution/Height/Width) -- those
# change grid size in a way that would also require rescaling our
# depth-ladder/context-shuffle perturbations consistently, out of scope for
# this first pass.
GEOMETRIC_AUGMENTERS = {
    "identity": lambda g: g,
    "rotate90": _rotate90,
    "rotate180": _rotate180,
    "rotate270": _rotate270,
    "flip_h": _flip_h,
    "flip_v": _flip_v,
    "transpose": _transpose,
}

# For test-time augmentation + voting (apply a transform to the input,
# predict, then map the prediction back to the original orientation before
# voting across views). Each entry is self-inverse except the two 90-degree
# rotations, which invert into each other.
INVERSE_AUGMENTERS = {
    "identity": "identity",
    "rotate90": "rotate270",
    "rotate180": "rotate180",
    "rotate270": "rotate90",
    "flip_h": "flip_h",
    "flip_v": "flip_v",
    "transpose": "transpose",
}


def _fits(g: Grid) -> bool:
    return len(g) <= MAX_GRID_SIDE and len(g[0]) <= MAX_GRID_SIDE


def apply_geometric(pair: Pair, name: str) -> Pair:
    fn = GEOMETRIC_AUGMENTERS[name]
    return {"input": fn(pair["input"]), "output": fn(pair["output"])}


def permute_colors(pair: Pair, rng: random.Random) -> Pair:
    """Random bijection on colors 0-9, applied identically to input+output
    (color 0 is background by ARC convention and is often, but not always,
    held fixed -- we permute it too for maximum augmentation diversity,
    matching marc's PermuteColors)."""
    colors = list(range(10))
    shuffled = colors[:]
    rng.shuffle(shuffled)
    mapping = dict(zip(colors, shuffled))

    def remap(g: Grid) -> Grid:
        return [[mapping[c] for c in row] for row in g]

    return {"input": remap(pair["input"]), "output": remap(pair["output"])}


def leave_n_out_tasks(train_pairs: list[Pair], n: int) -> list[dict]:
    """For a task with N train pairs, hold out combinations of n pairs as
    the synthetic "test" target, using the rest as synthetic train pairs.
    Mirrors marc's get_test_time_train_data's leave_n construction."""
    indices = list(range(len(train_pairs)))
    synthetic_tasks = []
    for held_out in itertools.combinations(indices, n):
        held_out_set = set(held_out)
        remaining = [train_pairs[i] for i in indices if i not in held_out_set]
        if not remaining:
            continue
        for held_idx in held_out:
            synthetic_tasks.append(
                {"train": remaining, "test": train_pairs[held_idx]}
            )
    return synthetic_tasks


def build_ttt_training_set(
    train_pairs: list[Pair],
    *,
    seed: int = 0,
    n_max: int = 250,
    permute_n: int = 1,
) -> list[dict]:
    """Full recipe: leave-1-out (fall back to leave-2-out if too few pairs
    result), geometric augmentation, then color + example-order permutation
    on top, capped at n_max. Each returned dict is a synthetic task
    {"train": [...], "test": {...}} ready to be formatted into a prompt via
    src.harness.prompt.build_task_prompt + the held-out "test" pair's output
    as the training target.
    """
    rng = random.Random(seed)

    leave_1 = leave_n_out_tasks(train_pairs, n=1)
    leave_2 = leave_n_out_tasks(train_pairs, n=2) if len(train_pairs) > 2 else []

    base = leave_1 if leave_1 else leave_2

    augmented: list[dict] = []
    for task in base:
        for aug_name in GEOMETRIC_AUGMENTERS:
            new_train = [apply_geometric(p, aug_name) for p in task["train"]]
            new_test = apply_geometric(task["test"], aug_name)
            if not all(_fits(p["input"]) and _fits(p["output"]) for p in new_train):
                continue
            if not (_fits(new_test["input"]) and _fits(new_test["output"])):
                continue
            augmented.append({"train": new_train, "test": new_test})

    for _ in range(permute_n):
        for task in list(augmented):
            colored = {
                "train": [permute_colors(p, rng) for p in task["train"]],
                "test": permute_colors(task["test"], rng),
            }
            order = list(range(len(colored["train"])))
            rng.shuffle(order)
            colored["train"] = [colored["train"][i] for i in order]
            augmented.append(colored)

    if len(augmented) < n_max and leave_2:
        augmented += leave_2[: n_max - len(augmented)]
    if len(augmented) > n_max:
        rng.shuffle(augmented)
        augmented = augmented[:n_max]

    return augmented
