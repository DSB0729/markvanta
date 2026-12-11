"""
chunker.py - Split page text into chunks for embedding and retrieval.

Rules:
  1. A chunk never crosses a page boundary, so every chunk has one correct
     page number for citations.
  2. We pack whole paragraphs (text blocks) into a chunk until it is full,
     so chunks follow the structure of the document.
  3. A paragraph that is too long is split by sentences, then by words.
  4. When a page needs several chunks, each new chunk starts with the last
     few words of the previous one (overlap) so an idea cut at the boundary
     can still be found.

Size is measured in WORDS for now. The embedding model all-MiniLM-L6-v2 only
reads the first 256 tokens, and ~1.3 tokens per word is typical for English,
so 150 words is a safe target. Maths-heavy text uses more tokens per word;
Day 4 checks this with the real tokenizer.
"""

import re
from dataclasses import dataclass
from typing import Iterable

DEFAULT_MAX_WORDS = 150
DEFAULT_OVERLAP_WORDS = 30


@dataclass
class Chunk:
    page_number: int
    chunk_index: int   # running index across the whole document, starting at 0
    content: str
    word_count: int


def _words(text: str) -> int:
    return len(text.split())


def _split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Break an oversized paragraph into pieces of at most max_words words.
    Tries sentence boundaries first, then falls back to plain word windows."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    pieces: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        n = _words(sentence)
        if n > max_words:  # one giant sentence: cut by words
            if current:
                pieces.append(" ".join(current))
                current, current_words = [], 0
            words = sentence.split()
            for i in range(0, len(words), max_words):
                pieces.append(" ".join(words[i:i + max_words]))
            continue
        if current and current_words + n > max_words:
            pieces.append(" ".join(current))
            current, current_words = [], 0
        current.append(sentence)
        current_words += n

    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_page_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Split ONE page's text into chunk strings."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    units: list[str] = []
    for paragraph in paragraphs:
        if _words(paragraph) <= max_words:
            units.append(paragraph)
        else:
            units.extend(_split_long_paragraph(paragraph, max_words))

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for unit in units:
        n = _words(unit)
        if current and current_words + n > max_words:
            finished = "\n\n".join(current)
            chunks.append(finished)
            tail = " ".join(finished.split()[-overlap_words:]) if overlap_words else ""
            current = [tail] if tail else []
            current_words = _words(tail)
        current.append(unit)
        current_words += n

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_document(
    pages: Iterable[tuple[int, str]],
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """pages: [(page_number, text), ...]  ->  list of Chunk, in document order.
    Pages with no text (e.g. scanned pages not yet processed) produce no chunks."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be >= 0 and smaller than max_words")

    result: list[Chunk] = []
    for page_number, text in pages:
        if not text or not text.strip():
            continue
        for content in chunk_page_text(text, max_words, overlap_words):
            result.append(
                Chunk(
                    page_number=page_number,
                    chunk_index=len(result),
                    content=content,
                    word_count=_words(content),
                )
            )
    return result
