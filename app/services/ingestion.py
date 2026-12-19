"""
ingestion.py - the router: decides how each page or image becomes text,
then chunk -> embed -> store.

PDF vision modes
  scanned   (default) only pages with (almost) no text go to the vision model.
  diagrams  every page goes to the vision model, but the exact text layer is KEPT and
            only the diagram descriptions are added. Best for slides whose pictures
            carry facts that are missing from the text layer.
  all       every page is transcribed by the vision model and replaces the text layer.

Images (PNG/JPG/WEBP): each image is one page; several images can form one document.

Functions take their helpers (transcribe, embed, ...) as optional arguments so tests
can pass fakes. By default they use the real vision model and embedding model.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import pymupdf

from app.db import repository
from app.services import image_processor
from app.services.chunker import chunk_document
from app.services.pdf_parser import extract_pdf

VISION_MODES = ("scanned", "diagrams", "all")


class AlreadyIngested(Exception):
    def __init__(self, document_id: int, filename: str):
        super().__init__(f"{filename} is already in the database (id {document_id})")
        self.document_id = document_id


class NoTextError(Exception):
    """Nothing readable was found in the file."""


@dataclass
class IngestResult:
    document_id: int
    filename: str
    pages: int
    chunks: int
    status: str
    vision_pages: list[int] = field(default_factory=list)   # pages whose text came (partly) from vision
    vision_calls: int = 0                                    # pages sent to the vision model
    empty_pages: list[int] = field(default_factory=list)
    max_tokens: int | None = None
    token_limit: int | None = None
    over_limit: int = 0


def _noop(message: str) -> None:
    pass


def _page_title(text: str, max_words: int = 12) -> str:
    """First non-empty line of a page (its title on slides), shortened."""
    for line in text.splitlines():
        if line.strip():
            return " ".join(line.split()[:max_words])
    return ""


def _store(
    conn,
    *,
    filename: str,
    file_type: str,
    source_method: str,
    page_count: int,
    page_texts: Sequence[tuple[int, str]],
    vision_pages: list[int],
    vision_calls: int,
    existing_id: int | None,
    max_words: int,
    overlap_words: int,
    embed: Callable | None,
    count_tokens: Callable | None,
    token_limit: int | None,
) -> IngestResult:
    """Chunk, check token lengths, embed, and save everything in one transaction."""
    chunks = chunk_document(page_texts, max_words, overlap_words)
    if not chunks:
        raise NoTextError(f"No readable text found in {filename}")
    contents = [c.content for c in chunks]

    if embed is None or count_tokens is None or token_limit is None:
        from app.services import embedder  # loads the model only when really needed

        embed = embed or embedder.embed_texts
        count_tokens = count_tokens or embedder.count_tokens
        token_limit = token_limit or embedder.max_tokens()

    tokens = count_tokens(contents)
    vectors = embed(contents)

    with conn.transaction():  # all-or-nothing
        if existing_id is not None:
            repository.delete_document(conn, existing_id)
        doc_id = repository.create_document(
            conn, filename=filename, file_type=file_type,
            source_method=source_method, page_count=page_count,
        )
        repository.add_chunks(conn, doc_id, chunks, vectors)
        pages_with_text = {c.page_number for c in chunks}
        empty = [n for n in range(1, page_count + 1) if n not in pages_with_text]
        status = "partial" if empty else "ready"
        repository.set_document_status(conn, doc_id, status)

    return IngestResult(
        document_id=doc_id, filename=filename, pages=page_count, chunks=len(chunks),
        status=status, vision_pages=vision_pages, vision_calls=vision_calls, empty_pages=empty,
        max_tokens=max(tokens), token_limit=token_limit,
        over_limit=sum(1 for t in tokens if t > token_limit),
    )


def ingest_pdf(
    conn,
    path: str | Path,
    *,
    vision: str = "scanned",
    max_words: int = 150,
    overlap_words: int = 30,
    replace: bool = False,
    use_cache: bool = True,
    progress: Callable[[str], None] = _noop,
    transcribe: Callable | None = None,
    embed: Callable | None = None,
    count_tokens: Callable | None = None,
    token_limit: int | None = None,
) -> IngestResult:
    if vision not in VISION_MODES:
        raise ValueError(f"vision must be one of {VISION_MODES}")
    path = Path(path)
    existing_id = repository.find_document_by_filename(conn, path.name)
    if existing_id is not None and not replace:
        raise AlreadyIngested(existing_id, path.name)

    transcribe = transcribe or image_processor.transcribe_image
    layer = extract_pdf(path)
    page_texts: list[tuple[int, str]] = []
    vision_pages: list[int] = []
    vision_calls = 0

    with pymupdf.open(path) as doc:
        for page in layer:
            wants_vision = vision in ("diagrams", "all") or page.needs_vision
            if not wants_vision:
                page_texts.append((page.page_number, page.text))
                continue

            progress(f"  page {page.page_number}/{len(layer)}: reading with vision model...")
            image = image_processor.render_page(doc[page.page_number - 1])
            vision_text = transcribe(image, use_cache=use_cache)
            vision_calls += 1
            if not vision_text.strip():
                progress(f"  page {page.page_number}: vision returned nothing; "
                         f"{'keeping the text layer' if page.text else 'page left empty'}")
                page_texts.append((page.page_number, page.text))
                continue

            if page.needs_vision or vision == "all":
                text = image_processor.clean_vision_text(vision_text)
                vision_pages.append(page.page_number)
            else:  # diagrams mode on a page that has a text layer: keep it, add the diagrams
                diagrams = image_processor.extract_diagrams(vision_text)
                # Name the slide in the label: if the page splits into several chunks, the
                # diagram chunk still carries the words a question about this slide uses.
                title = _page_title(page.text)
                label = f"Diagram ({title})" if title else "Diagram"
                extra = "\n\n".join(f"{label}: {d}" for d in diagrams)
                text = f"{page.text}\n\n{extra}".strip() if extra else page.text
                if extra:
                    vision_pages.append(page.page_number)
            page_texts.append((page.page_number, text))

    return _store(
        conn, filename=path.name, file_type="pdf",
        source_method="vision" if vision_pages else "text",
        page_count=len(layer), page_texts=page_texts, vision_pages=vision_pages,
        vision_calls=vision_calls, existing_id=existing_id, max_words=max_words, overlap_words=overlap_words,
        embed=embed, count_tokens=count_tokens, token_limit=token_limit,
    )


def ingest_images(
    conn,
    paths: Sequence[str | Path],
    name: str | None = None,
    *,
    max_words: int = 150,
    overlap_words: int = 30,
    replace: bool = False,
    use_cache: bool = True,
    progress: Callable[[str], None] = _noop,
    transcribe: Callable | None = None,
    embed: Callable | None = None,
    count_tokens: Callable | None = None,
    token_limit: int | None = None,
) -> IngestResult:
    """Several images become ONE document: one page per image, in the order given."""
    if not paths:
        raise ValueError("No images given")
    paths = [Path(p) for p in paths]
    name = name or (paths[0].name if len(paths) == 1 else "Image notes")

    existing_id = repository.find_document_by_filename(conn, name)
    if existing_id is not None and not replace:
        raise AlreadyIngested(existing_id, name)

    transcribe = transcribe or image_processor.transcribe_image
    images = [image_processor.load_image_file(p) for p in paths]  # validate everything first

    page_texts: list[tuple[int, str]] = []
    vision_pages: list[int] = []
    for number, image in enumerate(images, start=1):
        progress(f"  image {number}/{len(images)}: {paths[number - 1].name}")
        text = image_processor.clean_vision_text(transcribe(image, use_cache=use_cache))
        if text:
            vision_pages.append(number)
            page_texts.append((number, text))
        else:
            progress(f"  image {number}: nothing could be read")

    return _store(
        conn, filename=name, file_type="image", source_method="vision",
        page_count=len(images), page_texts=page_texts, vision_pages=vision_pages,
        vision_calls=len(images), existing_id=existing_id, max_words=max_words, overlap_words=overlap_words,
        embed=embed, count_tokens=count_tokens, token_limit=token_limit,
    )
