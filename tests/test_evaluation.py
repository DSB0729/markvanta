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


def test_regex_items_match_flexible_wording_but_respect_word_boundaries():
    required = [{"regex": r"\ba\s*,?\s*d\b"}]
    assert contains_answer("Membrane 4 (elementary) contains a d", required)
    assert contains_answer("objects: a, d", required)
    assert not contains_answer("a distributed computing device", required)


def test_regex_can_sit_inside_an_any_of_list():
    required = [["exact phrase", {"regex": r"e\W{0,4}=\s*5\b"}]]
    assert contains_answer("enzyme e = 5", required)
    assert contains_answer("the exact phrase", required)
    assert not contains_answer("e = 7", required)


def test_regexes_in_the_question_file_are_sane():
    """Guards against double-escaped backslashes in tests/eval_questions.json."""
    import json
    import re
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "eval_questions.json").read_text(encoding="utf-8"))
    samples = {
        18: "Membrane 3 contains b c and inside it elementary membrane 4 contains a d. Region 1 holds c c d.",
        24: "Membrane 1 (skin): x1,1 = 2, x2,1 = 0, e1,1 = 5. Membrane 2: x1,2 = 0.",
    }
    for question in data["questions"]:
        for item in question.get("answer_contains", []):
            for option in (item if isinstance(item, list) else [item]):
                if isinstance(option, dict):
                    re.compile(option["regex"])                       # must compile
                    assert "\\\\" not in option["regex"], f"double backslash in question {question['id']}"
        if question["id"] in samples:
            assert contains_answer(samples[question["id"]], question["answer_contains"]), question["id"]


# ---- format tolerance: the same content in different spellings must match ----
def test_markdown_table_rows_match_the_flattened_text_layer():
    markdown = "| Step | x | y | z |\n|---|---|---|---|\n| 3 | 12, 6 | 6, 3 | 6 + 3 = 9 | 6 | 3 |"
    assert contains_answer(markdown, ["6 + 3 = 9 6 3"])


def test_latex_and_unicode_subscripts_are_equivalent():
    assert contains_answer("After 4 steps: $x_{1,2} = 20$", ["x₁,₂ = 20"])
    assert contains_answer("e_{1,1} = 5", ["e₁,₁ = 5"])


def test_ascii_and_unicode_arrows_are_equivalent():
    assert contains_answer("Membranes -> compartments", ["Membranes → compartments"])
    assert contains_answer(r"x \rightarrow y", ["x → y"])


def test_bold_markers_are_ignored():
    assert contains_answer("**After 3 steps:** x₁,₁ = 3, x₂,₁ = 6", ["After 3 steps: x₁,₁ = 3"])


def test_tolerance_does_not_create_false_matches():
    assert not contains_answer("| 6 + 3 = 9 | 7 | 3 |", ["6 + 3 = 9 6 3"])   # a different number
    assert not contains_answer("x₁,₂ = 21", ["x₁,₂ = 20"])
