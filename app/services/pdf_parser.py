"""
pdf_parser.py - Extract text from a PDF, page by page, keeping page numbers.

Pages with almost no extractable text (scanned pages, photos, slides that are
just images) are flagged with needs_vision=True so the ingestion step can send
them to the vision model later (Day 6).
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # PyMuPDF (older code uses "import fitz", same library)

# A page with fewer words than this is treated as "no real text".
MIN_WORDS_FOR_TEXT_PAGE = 20


@dataclass
class PageText:
    page_number: int       # 1-based, matches what the user sees in a PDF viewer
    text: str              # cleaned text ("" if nothing extractable)
    word_count: int
    image_count: int       # embedded images on the page
    needs_vision: bool     # True if text is too short to be a real text page


def clean_text(raw: str) -> str:
    """Light cleanup only. We avoid aggressive reflowing because it can
    damage code, tables and bullet lists."""
    text = raw.replace("\x00", "")                  # stray null bytes
    text = text.replace("\u00a0", " ")              # non-breaking spaces
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)    # join words hyphenated at a line break
    text = re.sub(r"[ \t]+\n", "\n", text)          # trailing spaces before newline
    text = re.sub(r"[ \t]{2,}", " ", text)          # runs of spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)          # max one blank line
    return text.strip()


def extract_page_text(page: "pymupdf.Page", sort_blocks: bool = False) -> str:
    """Extract a page as text blocks (paragraphs / text boxes) kept intact.

    Why blocks and not plain text with sort=True: sorting at line level mixes
    lines from side-by-side columns or cards that sit at the same height
    (e.g. "Membranes split the cell into Each region holds a multiset of ...").
    Blocks keep each text box together. By default we keep the PDF's own block
    order, which usually follows reading order. Set sort_blocks=True to force
    top-to-bottom, left-to-right ordering of the blocks instead.
    """
    blocks = page.get_text("blocks", sort=sort_blocks)
    texts = [b[4].strip() for b in blocks if b[6] == 0 and b[4].strip()]  # b[6]==0: text block
    return "\n\n".join(texts)


def extract_pdf(
    path: str | Path,
    min_words: int = MIN_WORDS_FOR_TEXT_PAGE,
    sort_blocks: bool = False,
) -> list[PageText]:
    """Return one PageText per page, in order."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages: list[PageText] = []
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError(f"PDF is password protected: {path.name}")

        for index, page in enumerate(doc):
            text = clean_text(extract_page_text(page, sort_blocks=sort_blocks))
            words = len(text.split())
            pages.append(
                PageText(
                    page_number=index + 1,
                    text=text,
                    word_count=words,
                    image_count=len(page.get_images(full=True)),
                    needs_vision=words < min_words,
                )
            )
    return pages


def pages_as_tuples(pages: list[PageText]) -> list[tuple[int, str]]:
    """Convenience: [(page_number, text), ...] for the chunker (Day 3)."""
    return [(p.page_number, p.text) for p in pages]
