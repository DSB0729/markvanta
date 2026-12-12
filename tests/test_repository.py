"""
Tests for app/db/repository.py. They need the Docker database to be running;
if it is not reachable they are skipped. Every test runs inside a transaction
that is rolled back, so nothing is left in your database.

Run:  python -m pytest -q
"""

import pytest

from app.db import repository
from app.db.database import get_connection
from app.services.chunker import Chunk

DIM = 384


def one_hot(position: int) -> list[float]:
    """A 384-number vector with a single 1.0 at `position`."""
    vector = [0.0] * DIM
    vector[position] = 1.0
    return vector


@pytest.fixture()
def conn():
    try:
        connection = get_connection()
    except Exception as e:  # database not running / not configured
        pytest.skip(f"database not available: {e}")
    yield connection
    connection.rollback()  # undo everything the test did
    connection.close()


def make_chunks():
    return [
        Chunk(1, 0, "Membrane computing models computation on the living cell.", 8),
        Chunk(2, 1, "Numerical P systems use real valued variables and programs.", 9),
        Chunk(3, 2, "Enzymatic programs run only when the enzyme exceeds a variable.", 10),
    ]


def test_to_pgvector_format():
    assert repository.to_pgvector([0.5, 1, 0]) == "[0.50000000,1.00000000,0.00000000]"


def test_add_chunks_stores_everything(conn):
    doc_id = repository.create_document(conn, "test.pdf", "pdf", "text", 3)
    repository.add_chunks(conn, doc_id, make_chunks(), [one_hot(0), one_hot(1), one_hot(2)])
    repository.set_document_status(conn, doc_id, "ready")

    doc = next(d for d in repository.list_documents(conn) if d["id"] == doc_id)
    assert doc["chunks"] == 3
    assert doc["with_vectors"] == 3
    assert doc["status"] == "ready"


def test_nearest_vector_search_returns_the_right_chunk(conn):
    """Preview of Day 5: cosine search with the <=> operator."""
    doc_id = repository.create_document(conn, "test.pdf", "pdf", "text", 3)
    repository.add_chunks(conn, doc_id, make_chunks(), [one_hot(0), one_hot(1), one_hot(2)])

    query = repository.to_pgvector(one_hot(1))
    row = conn.execute(
        """
        SELECT page_number, content FROM chunks
        WHERE document_id = %s
        ORDER BY embedding <=> %s::vector
        LIMIT 1;
        """,
        (doc_id, query),
    ).fetchone()
    assert row[0] == 2
    assert "Numerical" in row[1]


def test_tsv_column_is_filled_for_keyword_search(conn):
    doc_id = repository.create_document(conn, "test.pdf", "pdf", "text", 3)
    repository.add_chunks(conn, doc_id, make_chunks(), [one_hot(0), one_hot(1), one_hot(2)])

    rows = conn.execute(
        """
        SELECT page_number FROM chunks
        WHERE document_id = %s AND tsv @@ plainto_tsquery('english', 'enzyme');
        """,
        (doc_id,),
    ).fetchall()
    assert [r[0] for r in rows] == [3]


def test_deleting_a_document_removes_its_chunks(conn):
    doc_id = repository.create_document(conn, "test.pdf", "pdf", "text", 3)
    repository.add_chunks(conn, doc_id, make_chunks(), [one_hot(0), one_hot(1), one_hot(2)])
    repository.delete_document(conn, doc_id)

    count = conn.execute("SELECT COUNT(*) FROM chunks WHERE document_id = %s;", (doc_id,)).fetchone()[0]
    assert count == 0


def test_mismatched_chunks_and_embeddings_raise(conn):
    doc_id = repository.create_document(conn, "test.pdf", "pdf", "text", 3)
    with pytest.raises(ValueError):
        repository.add_chunks(conn, doc_id, make_chunks(), [one_hot(0)])
