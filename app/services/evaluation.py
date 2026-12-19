"""
evaluation.py - small, pure functions for scoring retrieval.
"""

import re
from typing import Iterable, Sequence


def rank_of_first_hit(retrieved_pages: Sequence[int], expected_pages: Iterable[int]) -> int | None:
    """1-based position of the first retrieved page that is acceptable, else None."""
    expected = set(expected_pages)
    for position, page in enumerate(retrieved_pages, start=1):
        if page in expected:
            return position
    return None


def summarize(ranks: Sequence[int | None], ks: Sequence[int] = (1, 3, 5)) -> dict:
    """ranks: one entry per question (None = not found).
    Returns hit@k for each k, plus MRR (mean reciprocal rank)."""
    n = len(ranks)
    if n == 0:
        return {"questions": 0, **{f"hit@{k}": 0.0 for k in ks}, "mrr": 0.0}
    summary: dict = {"questions": n}
    for k in ks:
        summary[f"hit@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n
    summary["mrr"] = sum((1 / r) if r else 0.0 for r in ranks) / n
    return summary


_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_LATEX_WORDS = {
    "\\rightarrow": "→", "\\to": "→", "\\leftarrow": "←", "\\div": "÷",
    "\\times": "×", "\\cdot": "·", "\\ldots": "…", "\\dots": "…",
}
_TABLE_RULE = re.compile(r"(?<!\S)[:\-]{3,}(?!\S)")  # the |---|---| line under a markdown header


def normalize(text: str) -> str:
    """Make two spellings of the same content comparable.

    A page can reach us as a PDF text layer ("x₁,₂ = 20", table cells on separate lines)
    or as vision-model output ("$x_{1,2} = 20$", "| 6 + 3 = 9 | 6 | 3 |", "->").
    The answer check must judge the CONTENT, not the formatting, so we lower-case,
    unify subscripts, arrows and LaTeX, drop markdown decoration, and collapse whitespace.
    """
    text = text.lower().translate(_SUBSCRIPTS)
    for latex, symbol in _LATEX_WORDS.items():
        text = text.replace(latex, symbol)
    text = text.replace("->", "→").replace("<-", "←")
    text = text.replace("|", " ")                      # table cell borders become spaces
    text = _TABLE_RULE.sub(" ", text)
    for decoration in "*`$_{}\\":                      # bold, code, LaTeX braces: removed, not spaced
        text = text.replace(decoration, "")
    return " ".join(text.split())


def _option_matches(option, haystack: str) -> bool:
    """option is a plain string, or {"regex": "..."} for wording that can vary
    (for example a vision model describing a diagram in its own words)."""
    if isinstance(option, dict):
        return re.search(option["regex"], haystack, re.IGNORECASE) is not None
    return normalize(option) in haystack


def contains_answer(text: str, required: Sequence) -> bool:
    """True if `text` contains every item of `required`.
    An item is a string, a {"regex": ...} dict, or a list of those meaning 'any one of these'."""
    haystack = normalize(text)
    for item in required:
        options = item if isinstance(item, list) else [item]
        if not any(_option_matches(option, haystack) for option in options):
            return False
    return True


def answer_rank(chunk_texts: Sequence[str], required: Sequence) -> int | None:
    """Smallest k such that the top-k chunks TOGETHER contain the answer, else None.
    Together, because the LLM will read all retrieved chunks at once."""
    for k in range(1, len(chunk_texts) + 1):
        if contains_answer("\n".join(chunk_texts[:k]), required):
            return k
    return None
