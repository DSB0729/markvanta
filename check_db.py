"""
check_db.py - Day 1 goal: connect to Postgres, insert one test row, read it back.

Setup:
    python -m pip install "psycopg[binary]" python-dotenv
    Add this line to your .env file:
        DATABASE_URL=postgresql://postgres:postgres@localhost:5432/pdfquiz
"""

import os

import psycopg
from dotenv import load_dotenv

load_dotenv(override=True)

DATABASE_URL = os.getenv("DATABASE_URL")


def main() -> None:
    if not DATABASE_URL:
        raise SystemExit("DATABASE_URL not found. Add it to your .env file.")

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            # 1. Is pgvector enabled?
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            print("pgvector enabled:", cur.fetchone() is not None)

            # 2. Insert a test document
            cur.execute(
                """
                INSERT INTO documents (filename, file_type, source_method, page_count, status)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                ("test.pdf", "pdf", "text", 1, "ready"),
            )
            doc_id = cur.fetchone()[0]
            print("Inserted document id:", doc_id)

            # 3. Read it back
            cur.execute("SELECT id, filename, file_type, status FROM documents WHERE id = %s;", (doc_id,))
            print("Read back:", cur.fetchone())

            # 4. Clean up the test row
            cur.execute("DELETE FROM documents WHERE id = %s;", (doc_id,))
        conn.commit()

    print("\nDay 1 database check passed.")


if __name__ == "__main__":
    main()
