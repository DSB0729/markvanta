"""
ingest_pdfs.py - Day 4: put your PDFs into the database as searchable vectors.

Usage (project root, venv active, Docker database running):
    python scripts\\ingest_pdfs.py                 # ingest every PDF in pdfs\\
    python scripts\\ingest_pdfs.py --replace       # re-ingest PDFs already stored
    python scripts\\ingest_pdfs.py --max-words 100 # smaller chunks

What it does for each PDF:
    extract text -> chunk -> count REAL tokens -> embed -> store in PostgreSQL
Scanned PDFs (no text) are skipped; Day 6 handles those.
"""

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import repository  # noqa: E402
from app.db.database import get_connection  # noqa: E402
from app.services import embedder  # noqa: E402
from app.services.chunker import chunk_document  # noqa: E402
from app.services.pdf_parser import extract_pdf, pages_as_tuples  # noqa: E402

PDF_DIR = ROOT / "pdfs"


def ingest_one(conn, pdf_path: Path, max_words: int, overlap: int, replace: bool) -> None:
    print("=" * 72)
    print(pdf_path.name)

    existing_id = repository.find_document_by_filename(conn, pdf_path.name)
    if existing_id and not replace:
        print(f"Already in the database (id {existing_id}). Use --replace to redo it.")
        return

    pages = extract_pdf(pdf_path)
    skipped = sum(1 for p in pages if p.needs_vision)
    if skipped == len(pages):
        print("No text found on any page (scanned PDF). Skipping; Day 6 handles these.")
        return

    chunks = chunk_document(pages_as_tuples(pages), max_words, overlap)
    contents = [c.content for c in chunks]

    # --- token check: does each chunk fit in what the model actually reads? ---
    tokens = embedder.count_tokens(contents)
    limit = embedder.max_tokens()
    too_long = [(c, t) for c, t in zip(chunks, tokens) if t > limit]
    print(f"Pages: {len(pages)} ({skipped} need vision) | Chunks: {len(chunks)}")
    print(f"Tokens per chunk: min {min(tokens)}, avg {statistics.mean(tokens):.0f}, "
          f"max {max(tokens)} | model reads {limit}")
    if too_long:
        print(f"WARNING: {len(too_long)} chunk(s) exceed {limit} tokens, so their ends "
              f"are NOT searchable:")
        for c, t in sorted(too_long, key=lambda x: -x[1])[:5]:
            print(f"   chunk {c.chunk_index} (page {c.page_number}): {t} tokens")
        print("   Fix: rerun with --replace --max-words <smaller>, or set "
              "EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 in .env (reads 512 tokens).")

    print("Embedding...", end=" ", flush=True)
    vectors = embedder.embed_texts(contents)
    print("done")

    with conn.transaction():  # all-or-nothing: no half-saved documents
        if existing_id and replace:
            repository.delete_document(conn, existing_id)
        doc_id = repository.create_document(
            conn,
            filename=pdf_path.name,
            file_type="pdf",
            source_method="text",
            page_count=len(pages),
        )
        repository.add_chunks(conn, doc_id, chunks, vectors)
        repository.set_document_status(conn, doc_id, "partial" if skipped else "ready")
    print(f"Stored as document {doc_id} with {len(chunks)} chunks.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into MarkVanta's database.")
    parser.add_argument("--replace", action="store_true", help="re-ingest existing PDFs")
    parser.add_argument("--max-words", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    args = parser.parse_args()

    pdfs = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
    if not pdfs:
        raise SystemExit("No PDFs found in 'pdfs'. Add some and run again.")

    with get_connection() as conn:
        for pdf in pdfs:
            try:
                ingest_one(conn, pdf, args.max_words, args.overlap, args.replace)
            except Exception as e:  # keep going if one PDF fails
                print(f"{pdf.name}: FAILED ({type(e).__name__}: {e})")

        print("\n" + "=" * 72)
        print("In the database now:")
        print(f"{'id':>3}  {'filename':<42}{'pages':>6}{'chunks':>7}{'vectors':>8}  status")
        for d in repository.list_documents(conn):
            print(f"{d['id']:>3}  {d['filename'][:40]:<42}{d['page_count']:>6}"
                  f"{d['chunks']:>7}{d['with_vectors']:>8}  {d['status']}")


if __name__ == "__main__":
    main()
