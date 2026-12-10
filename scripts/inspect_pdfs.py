"""
inspect_pdfs.py - Day 2: see how the parser behaves on your real PDFs.

Usage (from the project root, with the venv active):
    python scripts\\inspect_pdfs.py

Put 2-3 PDFs in the "pdfs" folder first. For each PDF this prints a per-page
table and saves the extracted text to outputs/pdf_text/<name>.txt so you can
compare it with the original PDF.
"""

import sys
from pathlib import Path

# Make "app" importable when running this file directly from scripts/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.pdf_parser import extract_pdf  # noqa: E402

PDF_DIR = ROOT / "pdfs"
OUT_DIR = ROOT / "outputs" / "pdf_text"
PREVIEW_CHARS = 300


def inspect(pdf_path: Path) -> None:
    pages = extract_pdf(pdf_path)
    total_words = sum(p.word_count for p in pages)
    flagged = [p for p in pages if p.needs_vision]

    print("=" * 72)
    print(f"{pdf_path.name}")
    print(f"Pages: {len(pages)} | Total words: {total_words} | "
          f"Pages needing vision: {len(flagged)}")
    print("-" * 72)
    print(f"{'Page':>5} {'Words':>7} {'Images':>7}  Status")
    for p in pages:
        status = "NEEDS VISION" if p.needs_vision else "ok"
        print(f"{p.page_number:>5} {p.word_count:>7} {p.image_count:>7}  {status}")

    # Save full text with page markers
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{pdf_path.stem}.txt"
    with out_file.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(f"\n===== Page {p.page_number} =====\n{p.text}\n")
    print(f"\nFull text saved to: {out_file}")

    # Preview the first page that has real text
    first_text = next((p for p in pages if not p.needs_vision), None)
    if first_text:
        preview = first_text.text[:PREVIEW_CHARS].replace("\n", " / ")
        print(f"\nPreview of page {first_text.page_number}:\n{preview}...")
    else:
        print("\nNo page has real text. This looks like a scanned PDF.")


def main() -> None:
    if not PDF_DIR.exists():
        PDF_DIR.mkdir()
        raise SystemExit("Created 'pdfs' folder. Add some PDFs and run again.")

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDFs found in 'pdfs'. Add some and run again.")

    for pdf in pdfs:
        try:
            inspect(pdf)
        except Exception as e:  # keep going if one PDF is broken
            print("=" * 72)
            print(f"{pdf.name}: FAILED ({e})")
    print("\nDone. Compare the saved text files with the original PDFs.")


if __name__ == "__main__":
    main()
