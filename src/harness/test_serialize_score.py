"""No-network unit tests for the serialization/scoring half of the harness.
Run with: python -m pytest src/harness/test_serialize_score.py -q
"""
from .score import score_task
from .serialize import grid_to_text, text_to_grid


def test_roundtrip():
    grid = [[1, 0], [0, 2]]
    assert text_to_grid(grid_to_text(grid)) == grid


def test_extracts_grid_from_prose():
    text = "Sure, here is the output:\n\n[[1, 0], [0, 2]]\n\nLet me know if that helps."
    assert text_to_grid(text) == [[1, 0], [0, 2]]


def test_rejects_ragged_rows():
    assert text_to_grid("[[1, 0], [0]]") is None


def test_rejects_out_of_range_colors():
    assert text_to_grid("[[1, 10], [0, 0]]") is None


def test_no_grid_found():
    assert text_to_grid("I don't know the answer.") is None


def test_score_task_matches_second_attempt():
    gt = [[1, 0], [0, 2]]
    assert score_task([None, gt], gt) is True


def test_score_task_no_match():
    gt = [[1, 0], [0, 2]]
    assert score_task([[[0, 0], [0, 0]]], gt) is False
