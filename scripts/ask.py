"""
ask.py - Day 5: ask your stored documents a question and see what comes back.

Usage (project root, venv active, Docker database running):
    python scripts\\ask.py "Who introduced membrane computing?"
    python scripts\\ask.py                      # interactive: type questions, blank line quits
    python scripts\\ask.py "..." --top-k 3 --document-contains "Membrane"

No AI answer yet. This only shows the retrieved chunks, their page numbers and
similarity scores (1.0 = identical meaning direction, 0.0 = unrelated).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.db import repository  # noqa: E402
from app.db.database import get_connection  # noqa: E402
from app.services import retriever  # noqa: E402

PREVIEW = 260


def show(results: list) -> None:
    if not results:
        print("  (no chunks found; is a document ingested?)")
    for rank, r in enumerate(results, start=1):
        preview = " / ".join(r.content.split("\n"))[:PREVIEW]
        print(f"  {rank}. page {r.page_number:<3} score {r.score:.3f}  {preview}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--document-contains", default=None,
                        help="only search documents whose filename contains this text")
    args = parser.parse_args()

    with get_connection() as conn:
        document_id = None
        if args.document_contains:
            matches = repository.find_documents_by_name(conn, args.document_contains)
            if not matches:
                raise SystemExit(f"No document with '{args.document_contains}' in its name.")
            document_id, name = matches[0]
            print(f"Searching document {document_id}: {name}")

        if args.question:
            show(retriever.ask(conn, args.question, args.top_k, document_id))
            return

        print("Type a question (blank line to quit).")
        while True:
            question = input("\n? ").strip()
            if not question:
                break
            show(retriever.ask(conn, question, args.top_k, document_id))


if __name__ == "__main__":
    main()
