"""
Tests for retrieval and the evaluation helpers.
The retriever tests need the Docker database (skipped if it is not running) and
roll back everything they insert.
"""

import pytest

from app.db import repository
from app.db.database import get_connection
from app.services import retriever
from app.services.chunker import Chunk
from app.services.evaluation import rank_of_first_hit, summarize

DIM = 384


def one_hot(position: int) -> list[float]:
    vector = [0.0] * DIM
    vector[position] = 1.0
    return vector


@pytest.fixture()
def conn():
    try:
        connection = get_connection()
    except Exception as e:
        pytest.skip(f"database not available: {e}")
    yield connection
    connection.rollback()
    connection.close()


def add_document(conn, name, positions):
    """One chunk per position; chunk i sits on page i+1 with a one-hot vector."""
    doc_id = repository.create_document(conn, name, "pdf", "text", len(positions))
    chunks = [Chunk(i + 1, i, f"{name} chunk {i}", 3) for i in range(len(positions))]
    repository.add_chunks(conn, doc_id, chunks, [one_hot(p) for p in positions])
    return doc_id


def test_best_match_comes_first_with_score_near_one(conn):
    doc_id = add_document(conn, "a.pdf", [0, 1, 2])
    results = retriever.search(conn, one_hot(1), top_k=3, document_id=doc_id)

    assert results[0].page_number == 2
    assert results[0].score == pytest.approx(1.0, abs=1e-4)
    assert results[1].score == pytest.approx(0.0, abs=1e-4)  # orthogonal vectors


def test_top_k_limits_the_number_of_results(conn):
    doc_id = add_document(conn, "a.pdf", [0, 1, 2, 3])
    assert len(retriever.search(conn, one_hot(0), top_k=2, document_id=doc_id)) == 2


def test_document_filter_keeps_other_documents_out(conn):
    doc_a = add_document(conn, "a.pdf", [0, 1])
    doc_b = add_document(conn, "b.pdf", [0, 1])  # identical vectors on purpose

    results = retriever.search(conn, one_hot(0), top_k=10, document_id=doc_a)
    assert {r.document_id for r in results} == {doc_a}
    assert doc_b not in {r.document_id for r in results}


def test_find_documents_by_name_is_case_insensitive(conn):
    doc_id = add_document(conn, "Membrane Computing Slides.pdf", [0])
    found = repository.find_documents_by_name(conn, "membrane computing")
    assert doc_id in [d[0] for d in found]


def test_rank_of_first_hit():
    assert rank_of_first_hit([4, 9, 2], [9]) == 2
    assert rank_of_first_hit([4, 9, 2], [2, 9]) == 2
    assert rank_of_first_hit([4, 9, 2], [7]) is None


def test_summarize_hit_rates_and_mrr():
    summary = summarize([1, 3, None, 2], ks=(1, 3))
    assert summary["questions"] == 4
    assert summary["hit@1"] == 0.25
    assert summary["hit@3"] == 0.75
    assert summary["mrr"] == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def test_summarize_with_no_questions():
    assert summarize([])["mrr"] == 0.0
