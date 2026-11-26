"""Grid <-> text serialization for prompting LLMs on ARC tasks.

Python-list-literal format (marc's best-performing "new_format"):
a grid is a list of rows, each row a list of 0-9 color ints, e.g.
[[1, 0], [0, 0]]. See src/ttt/ADAPTATION_NOTES.md for why we picked this
over marc's other representers.
"""
import json
import re
from typing import Optional

Grid = list[list[int]]


def grid_to_text(grid: Grid) -> str:
    return json.dumps(grid, separators=(", ", ": "))


_GRID_RE = re.compile(r"\[\s*\[.*?\]\s*\]", re.DOTALL)


def text_to_grid(text: str) -> Optional[Grid]:
    """Extract the first JSON-parseable nested-list grid from free text.

    Models wrap answers in prose/code fences; we scan for the first
    bracketed block that parses as a rectangular list of lists of ints.
    Returns None if nothing valid is found (counted as a wrong answer,
    not a crash, by the scorer).
    """
    for match in _GRID_RE.findall(text):
        try:
            candidate = json.loads(match)
        except json.JSONDecodeError:
            continue
        if _is_valid_grid(candidate):
            return candidate
    return None


def _is_valid_grid(candidate) -> bool:
    if not isinstance(candidate, list) or not candidate:
        return False
    row_len = None
    for row in candidate:
        if not isinstance(row, list) or not row:
            return False
        if row_len is None:
            row_len = len(row)
        elif len(row) != row_len:
            return False
        if not all(isinstance(c, int) and 0 <= c <= 9 for c in row):
            return False
    return True
