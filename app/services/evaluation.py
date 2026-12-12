"""
evaluation.py - small, pure functions for scoring retrieval.
"""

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
