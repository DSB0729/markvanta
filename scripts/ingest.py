"""
ingest.py - put PDFs and images into the database as searchable vectors.
(Replaces ingest_pdfs.py; the old script can be deleted.)

Usage (project root, venv active, Docker database running):

  PDFs from the pdfs\\ folder
    python scripts\\ingest.py                     # scanned pages go to the vision model
    python scripts\\ingest.py --vision diagrams   # every page is checked for diagrams; text layer kept
    python scripts\\ingest.py --vision all        # every page is transcribed by the vision model
    python scripts\\ingest.py --replace           # redo PDFs that are already stored

  Images (photos of notes, screenshots, scans): PNG, JPG, WEBP
    python scripts\\ingest.py --images photo1.jpg photo2.jpg --name "Lecture 3 notes"
    python scripts\\ingest.py --images images\\*.jpg --name "Chapter 2 photos"
    (several images become ONE document, one page per image, in the order given)

  Other options
    --max-words 150 --overlap 30      chunk size
    --no-cache                        ask the vision model again even for pages already read

Vision results are cached in outputs\\vision_cache, so re-ingesting with different chunk
settings does not use the Gemini API again.
"""

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.db import repository  # noqa: E402
from app.db.database import get_connection  # noqa: E402
from app.services import ingestion  # noqa: E402

PDF_DIR = ROOT / "pdfs"


def say(message: str) -> None:
    print(message, flush=True)


def report(result: ingestion.IngestResult) -> None:
    say(f"  Pages: {result.pages} | sent to vision model: {result.vision_calls} | chunks: {result.chunks}")
    say(f"  Pages whose text came from vision: {result.vision_pages or 'none'}")
    say(f"  Longest chunk: {result.max_tokens} tokens (model reads {result.token_limit})")
    if result.over_limit:
        say(f"  WARNING: {result.over_limit} chunk(s) exceed {result.token_limit} tokens, so their "
            f"ends are NOT searchable. Rerun with --replace --max-words <smaller>.")
    if result.empty_pages:
        say(f"  WARNING: no text for page(s) {result.empty_pages}")
    say(f"  Stored as document {result.document_id} (status: {result.status}).")


def expand(patterns: list[str]) -> list[str]:
    """PowerShell does not expand wildcards for Python, so do it here."""
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs and images into MarkVanta.")
    parser.add_argument("--vision", choices=ingestion.VISION_MODES, default="scanned")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--max-words", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--images", nargs="+", metavar="FILE")
    parser.add_argument("--name", help="document name for --images")
    args = parser.parse_args()

    common = dict(max_words=args.max_words, overlap_words=args.overlap,
                  replace=args.replace, use_cache=not args.no_cache, progress=say)

    with get_connection() as conn:
        if args.images:
            say("=" * 72)
            say(f"Images: {len(args.images)} file(s)")
            try:
                result = ingestion.ingest_images(conn, expand(args.images), args.name, **common)
                report(result)
            except ingestion.AlreadyIngested as e:
                say(f"  Already in the database (id {e.document_id}). Use --replace to redo it.")
            except Exception as e:
                say(f"  FAILED ({type(e).__name__}: {e})")
        else:
            pdfs = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
            if not pdfs:
                raise SystemExit("No PDFs found in 'pdfs'. Add some, or use --images.")
            for pdf in pdfs:
                say("=" * 72)
                say(f"{pdf.name}  (vision mode: {args.vision})")
                try:
                    report(ingestion.ingest_pdf(conn, pdf, vision=args.vision, **common))
                except ingestion.AlreadyIngested as e:
                    say(f"  Already in the database (id {e.document_id}). Use --replace to redo it.")
                except ingestion.NoTextError as e:
                    say(f"  {e}")
                except Exception as e:  # keep going if one file fails
                    say(f"  FAILED ({type(e).__name__}: {e})")

        say("\n" + "=" * 72)
        say("In the database now:")
        say(f"{'id':>3}  {'filename':<42}{'pages':>6}{'chunks':>7}{'vectors':>8}  status")
        for d in repository.list_documents(conn):
            say(f"{d['id']:>3}  {d['filename'][:40]:<42}{d['page_count']:>6}"
                f"{d['chunks']:>7}{d['with_vectors']:>8}  {d['status']}")


if __name__ == "__main__":
    main()
