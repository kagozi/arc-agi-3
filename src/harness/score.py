"""ARC scoring: exact grid match, 2-attempts-per-task convention (matches the
Kaggle competition's own rule, even though we aren't submitting to Kaggle)."""
from .serialize import Grid


def grids_equal(a: Grid, b: Grid) -> bool:
    return a == b


def score_task(predictions: list[Grid], ground_truth: Grid) -> bool:
    """predictions: up to 2 candidate grids (None entries count as misses)."""
    return any(p is not None and grids_equal(p, ground_truth) for p in predictions)
