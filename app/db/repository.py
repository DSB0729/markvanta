"""
repository.py - all SQL for documents and chunks lives here.

Vectors are sent to PostgreSQL as text like '[0.1,0.2,...]' and cast with
::vector, so no extra Python package is needed for pgvector.
"""

from typing import Sequence

import psycopg

from app.services.chunker import Chunk


def to_pgvector(vector: Sequence[float]) -> str:
    """[0.1, 0.2] -> '[0.1,0.2]' (the text format pgvector accepts)."""
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


def find_document_by_filename(conn: psycopg.Connection, filename: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM documents WHERE filename = %s ORDER BY id DESC LIMIT 1;",
        (filename,),
    ).fetchone()
    return row[0] if row else None


def create_document(
    conn: psycopg.Connection,
    filename: str,
    file_type: str,
    source_method: str | None,
    page_count: int,
    user_id: int | None = None,
) -> int:
    row = conn.execute(
        """
        INSERT INTO documents (user_id, filename, file_type, source_method, page_count, status)
        VALUES (%s, %s, %s, %s, %s, 'processing')
        RETURNING id;
        """,
        (user_id, filename, file_type, source_method, page_count),
    ).fetchone()
    return row[0]


def add_chunks(
    conn: psycopg.Connection,
    document_id: int,
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Insert chunks with their vectors. Also fills the tsv column used for
    keyword (hybrid) search later."""
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")

    rows = [
        (
            document_id,
            c.page_number,
            c.chunk_index,
            c.content,
            to_pgvector(vec),
            c.content,
        )
        for c, vec in zip(chunks, embeddings)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks
                (document_id, page_number, chunk_index, content, embedding, tsv)
            VALUES (%s, %s, %s, %s, %s::vector, to_tsvector('english', %s));
            """,
            rows,
        )
    return len(rows)


def set_document_status(conn: psycopg.Connection, document_id: int, status: str) -> None:
    conn.execute("UPDATE documents SET status = %s WHERE id = %s;", (status, document_id))


def delete_document(conn: psycopg.Connection, document_id: int) -> None:
    """Chunks are removed automatically (ON DELETE CASCADE)."""
    conn.execute("DELETE FROM documents WHERE id = %s;", (document_id,))


def list_documents(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT d.id, d.filename, d.file_type, d.page_count, d.status,
               COUNT(c.id) AS chunks,
               COUNT(c.embedding) AS with_vectors
        FROM documents d
        LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id
        ORDER BY d.id;
        """
    ).fetchall()
    keys = ["id", "filename", "file_type", "page_count", "status", "chunks", "with_vectors"]
    return [dict(zip(keys, r)) for r in rows]


def find_documents_by_name(conn: psycopg.Connection, fragment: str) -> list[tuple[int, str]]:
    """Documents whose filename contains `fragment` (case-insensitive), newest first."""
    rows = conn.execute(
        "SELECT id, filename FROM documents WHERE filename ILIKE %s ORDER BY id DESC;",
        (f"%{fragment}%",),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]
