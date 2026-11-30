from .augment import (
    GEOMETRIC_AUGMENTERS,
    INVERSE_AUGMENTERS,
    build_ttt_training_set,
    leave_n_out_tasks,
    _rotate90,
    _rotate180,
)


def test_rotate90_then_four_times_is_identity():
    g = [[1, 2], [3, 4]]
    r = g
    for _ in range(4):
        r = _rotate90(r)
    assert r == g


def test_rotate180_matches_two_rotate90s():
    g = [[1, 2, 3], [4, 5, 6]]
    assert _rotate180(g) == [[6, 5, 4], [3, 2, 1]]


def test_leave_one_out_count():
    pairs = [{"input": [[1]], "output": [[2]]} for _ in range(3)]
    out = leave_n_out_tasks(pairs, n=1)
    assert len(out) == 3
    for task in out:
        assert len(task["train"]) == 2


def test_leave_two_out_requires_more_than_two_pairs():
    pairs = [{"input": [[1]], "output": [[2]]} for _ in range(2)]
    out = leave_n_out_tasks(pairs, n=2)
    # only 2 pairs total -> holding out 2 leaves 0 remaining -> no valid synthetic tasks
    assert out == []


def test_every_augmenter_inverts_correctly_for_tta():
    # A rectangular (non-square) grid so dimension-swapping bugs (e.g. in
    # rotate90/270) would actually show up, not just get masked by symmetry.
    g = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 0, 1, 2]]
    for name, fn in GEOMETRIC_AUGMENTERS.items():
        inverse_fn = GEOMETRIC_AUGMENTERS[INVERSE_AUGMENTERS[name]]
        assert inverse_fn(fn(g)) == g, f"{name} -> {INVERSE_AUGMENTERS[name]} did not round-trip"


def test_build_ttt_training_set_nonempty_and_capped():
    pairs = [
        {"input": [[1, 0], [0, 2]], "output": [[2, 0], [0, 1]]},
        {"input": [[3, 0], [0, 4]], "output": [[4, 0], [0, 3]]},
        {"input": [[5, 0], [0, 6]], "output": [[6, 0], [0, 5]]},
    ]
    result = build_ttt_training_set(pairs, seed=0, n_max=20, permute_n=1)
    assert 0 < len(result) <= 20
    for task in result:
        assert "train" in task and "test" in task
        assert len(task["train"]) >= 1
