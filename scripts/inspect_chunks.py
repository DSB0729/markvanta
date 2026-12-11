"""
inspect_chunks.py - Day 3: see how chunking behaves on your real PDFs.

Usage (from the project root, venv active):
    python scripts\\inspect_chunks.py

For each PDF it runs two chunk-size settings, prints statistics, and saves the
chunks to outputs/chunks/<pdf name>__<setting>.txt so you can read them.
Pages with no text (scans) are skipped; Day 6 handles those.
"""

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.chunker import chunk_document  # noqa: E402
from app.services.pdf_parser import extract_pdf, pages_as_tuples  # noqa: E402

PDF_DIR = ROOT / "pdfs"
OUT_DIR = ROOT / "outputs" / "chunks"

# (label, max_words, overlap_words)
SETTINGS = [
    ("small_100_20", 100, 20),
    ("medium_150_30", 150, 30),
]


def report(pdf_path: Path) -> None:
    pages = extract_pdf(pdf_path)
    text_pages = [p for p in pages if not p.needs_vision]

    print("=" * 72)
    print(pdf_path.name)
    print(f"Pages: {len(pages)} | with text: {len(text_pages)} | "
          f"need vision (skipped): {len(pages) - len(text_pages)}")

    if not text_pages:
        print("No text pages, nothing to chunk. (Scanned PDF: handled on Day 6.)")
        return

    page_tuples = pages_as_tuples(pages)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'Setting':<16}{'Chunks':>7}{'Min':>6}{'Avg':>7}{'Max':>6}   Pages split")
    for label, max_words, overlap in SETTINGS:
        chunks = chunk_document(page_tuples, max_words, overlap)
        sizes = [c.word_count for c in chunks]
        per_page: dict[int, int] = {}
        for c in chunks:
            per_page[c.page_number] = per_page.get(c.page_number, 0) + 1
        split_pages = sum(1 for n in per_page.values() if n > 1)
        print(f"{label:<16}{len(chunks):>7}{min(sizes):>6}"
              f"{statistics.mean(sizes):>7.0f}{max(sizes):>6}   {split_pages}")

        out_file = OUT_DIR / f"{pdf_path.stem}__{label}.txt"
        with out_file.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(f"\n----- chunk {c.chunk_index} | page {c.page_number} "
                        f"| {c.word_count} words -----\n{c.content}\n")

    print(f"\nChunks saved in: {OUT_DIR}")


def main() -> None:
    pdfs = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
    if not pdfs:
        raise SystemExit("No PDFs found in 'pdfs'. Add some and run again.")
    for pdf in pdfs:
        try:
            report(pdf)
        except Exception as e:
            print("=" * 72)
            print(f"{pdf.name}: FAILED ({e})")


if __name__ == "__main__":
    main()
