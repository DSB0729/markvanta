"""Tests for the answer-matching helpers in app/services/evaluation.py (no database needed)."""

from app.services.evaluation import answer_rank, contains_answer, normalize


def test_normalize_collapses_whitespace_and_case():
    assert normalize("  Step\n10 > 16,   NO ") == "step 10 > 16, no"


def test_table_cells_on_separate_lines_still_match():
    text = "3\n12, 6\n6, 3\n6 + 3 = 9\n6\n3"
    assert contains_answer(text, ["6 + 3 = 9 6 3"])


def test_every_required_item_must_be_present():
    text = "x ← 1.4, y ← 5.6"
    assert contains_answer(text, ["x ← 1.4", "y ← 5.6"])
    assert not contains_answer(text, ["x ← 1.4", "y ← 9.9"])


def test_a_list_item_means_any_one_alternative_is_enough():
    required = [["is deterministic", "Deterministic"]]
    assert contains_answer("so the system is deterministic.", required)
    assert contains_answer("Enzymatic ... Deterministic", required)
    assert not contains_answer("nothing relevant here", required)


def test_answer_rank_counts_chunks_together():
    chunks = ["unrelated", "x ← 1.4,", "y ← 5.6"]
    assert answer_rank(chunks, ["x ← 1.4", "y ← 5.6"]) == 3   # only both chunks together
    assert answer_rank(chunks, ["x ← 1.4"]) == 2
    assert answer_rank(chunks, ["missing text"]) is None


def test_answer_rank_with_no_chunks():
    assert answer_rank([], ["anything"]) is None
