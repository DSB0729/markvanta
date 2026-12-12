"""
retriever.py - find the chunks most similar to a question.

Similarity is cosine similarity: 1.0 means the same direction, 0.0 unrelated.
pgvector's <=> operator returns cosine DISTANCE, so score = 1 - distance.
"""

from dataclasses import dataclass
from typing import Sequence

import psycopg

from app.db.repository import to_pgvector


@dataclass
class SearchResult:
    chunk_id: int
    document_id: int
    page_number: int
    chunk_index: int
    content: str
    score: float


def search(
    conn: psycopg.Connection,
    query_vector: Sequence[float],
    top_k: int = 5,
    document_id: int | None = None,
) -> list[SearchResult]:
    """Return the top_k most similar chunks, best first.
    Pass document_id to search inside one document only."""
    vector = to_pgvector(query_vector)
    where = "WHERE document_id = %s" if document_id is not None else ""
    params: list = [vector]
    if document_id is not None:
        params.append(document_id)
    params += [vector, top_k]

    rows = conn.execute(
        f"""
        SELECT id, document_id, page_number, chunk_index, content,
               1 - (embedding <=> %s::vector) AS score
        FROM chunks
        {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """,
        params,
    ).fetchall()
    return [SearchResult(*row) for row in rows]


def ask(
    conn: psycopg.Connection,
    question: str,
    top_k: int = 5,
    document_id: int | None = None,
) -> list[SearchResult]:
    """Embed a question with the real model, then search."""
    from app.services import embedder  # imported here so tests need no model

    return search(conn, embedder.embed_query(question), top_k, document_id)
