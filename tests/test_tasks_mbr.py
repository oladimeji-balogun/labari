import pytest

from labari.tasks.mbr import select_mbr


def test_prefers_consensus_candidate() -> None:
    candidates = ["the cat sat", "the cat sat", "a dog ran"]
    assert select_mbr(candidates) == "the cat sat"


def test_ignores_blank_candidates() -> None:
    candidates = ["", "market news today", "market news update"]
    result = select_mbr(candidates)
    assert result != ""
    assert result in candidates[1:]


def test_handles_single_candidate() -> None:
    assert select_mbr(["only one"]) == "only one"


def test_handles_all_blank_list() -> None:
    assert select_mbr(["", "", ""]) == ""


def test_empty_candidates_raises() -> None:
    with pytest.raises(ValueError):
        select_mbr([])


def test_order_invariant_except_tie_break() -> None:
    candidates = ["the cat sat", "a dog ran", "the cat sat"]
    assert select_mbr(candidates) == "the cat sat"
    assert select_mbr(list(reversed(candidates))) == "the cat sat"


def test_returns_a_member_of_the_candidate_list() -> None:
    candidates = ["one two three", "four five six", "seven eight nine"]
    assert select_mbr(candidates) in candidates
