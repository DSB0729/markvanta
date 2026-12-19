"""
Tests for app/services/ingestion.py. They use a fake vision model and fake embeddings, so no
API key or model download is needed, but they DO need the Docker database (skipped if it is
not running). Everything is rolled back afterwards.
"""

import hashlib
import random

import pymupdf
import pytest
from PIL import Image

from app.db import repository
from app.db.database import get_connection
from app.services import ingestion

TEXT_PAGE = " ".join(["Finite state machines have states and transitions."] * 6)


@pytest.fixture()
def conn():
    try:
        connection = get_connection()
    except Exception as e:
        pytest.skip(f"database not available: {e}")
    yield connection
    connection.rollback()
    connection.close()


def fake_embed(texts):
    vectors = []
    for text in texts:
        rnd = random.Random(int(hashlib.md5(text.encode()).hexdigest(), 16))
        v = [rnd.uniform(-1, 1) for _ in range(384)]
        norm = sum(x * x for x in v) ** 0.5
        vectors.append([x / norm for x in v])
    return vectors


def fake_tokens(texts):
    return [len(t.split()) + 2 for t in texts]


COMMON = dict(embed=fake_embed, count_tokens=fake_tokens, token_limit=256)


def make_pdf(path, kinds):
    """kinds: 'text' pages hold words; 'scan' pages hold only an image."""
    doc = pymupdf.open()
    for kind in kinds:
        page = doc.new_page()
        if kind == "text":
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), TEXT_PAGE, fontsize=11)
        else:
            tmp = pymupdf.open()
            tmp_page = tmp.new_page()
            tmp_page.insert_text((72, 100), "scanned words", fontsize=30)
            page.insert_image(page.rect, pixmap=tmp_page.get_pixmap(dpi=40))
    doc.save(path)
    doc.close()


def stored_text(conn, doc_id):
    rows = conn.execute("SELECT page_number, content FROM chunks WHERE document_id = %s ORDER BY chunk_index;",
                        (doc_id,)).fetchall()
    return {page: content for page, content in rows}


class Vision:
    """Fake vision model; records how many pages it was asked to read."""

    def __init__(self, reply="Scanned page text <diagram>box A contains a d</diagram>"):
        self.reply, self.calls = reply, 0

    def __call__(self, image, use_cache=True):
        self.calls += 1
        return self.reply


def test_text_pdf_in_default_mode_never_calls_vision(conn, tmp_path):
    pdf = tmp_path / "text_only_test.pdf"
    make_pdf(pdf, ["text", "text"])
    vision = Vision()
    result = ingestion.ingest_pdf(conn, pdf, transcribe=vision, **COMMON)

    assert vision.calls == 0
    assert result.vision_pages == [] and result.status == "ready"
    doc = next(d for d in repository.list_documents(conn) if d["id"] == result.document_id)
    assert doc["file_type"] == "pdf" and doc["with_vectors"] == doc["chunks"] == result.chunks


def test_scanned_mode_sends_only_the_image_page_to_vision(conn, tmp_path):
    pdf = tmp_path / "mixed_scanned_test.pdf"
    make_pdf(pdf, ["text", "scan"])
    vision = Vision()
    result = ingestion.ingest_pdf(conn, pdf, transcribe=vision, **COMMON)

    assert vision.calls == 1 and result.vision_pages == [2]
    text = stored_text(conn, result.document_id)
    assert "Finite state machines" in text[1]
    assert "Diagram: box A contains a d" in text[2]          # vision text replaced the empty page
    source = conn.execute("SELECT source_method FROM documents WHERE id = %s;", (result.document_id,)).fetchone()[0]
    assert source == "vision"


def test_diagrams_mode_keeps_the_text_layer_and_appends_diagrams(conn, tmp_path):
    pdf = tmp_path / "diagrams_mode_test.pdf"
    make_pdf(pdf, ["text", "scan"])
    vision = Vision()
    result = ingestion.ingest_pdf(conn, pdf, vision="diagrams", transcribe=vision, **COMMON)

    assert vision.calls == 2 and result.vision_calls == 2     # every page is looked at
    assert result.vision_pages == [1, 2]                      # both replies contained a diagram
    text = stored_text(conn, result.document_id)
    assert "Finite state machines" in text[1]                 # exact text layer kept
    assert "box A contains a d" in text[1]                    # diagram added ...
    assert "Diagram (Finite state machines" in text[1]        # ... and labelled with the page title
    assert "Scanned page text" in text[2]                     # empty page: full vision text


def test_all_mode_replaces_the_text_layer(conn, tmp_path):
    pdf = tmp_path / "all_mode_test.pdf"
    make_pdf(pdf, ["text"])
    result = ingestion.ingest_pdf(conn, pdf, vision="all", transcribe=Vision("Vision version"), **COMMON)
    text = stored_text(conn, result.document_id)
    assert text[1] == "Vision version"


def test_vision_failure_keeps_the_text_layer_and_flags_empty_scans(conn, tmp_path):
    pdf = tmp_path / "failing_vision_test.pdf"
    make_pdf(pdf, ["text", "scan"])
    result = ingestion.ingest_pdf(conn, pdf, vision="all", transcribe=Vision(""), **COMMON)

    assert "Finite state machines" in stored_text(conn, result.document_id)[1]   # fell back to text layer
    assert result.empty_pages == [2] and result.status == "partial"


def test_everything_unreadable_raises(conn, tmp_path):
    pdf = tmp_path / "unreadable_test.pdf"
    make_pdf(pdf, ["scan"])
    with pytest.raises(ingestion.NoTextError):
        ingestion.ingest_pdf(conn, pdf, transcribe=Vision(""), **COMMON)


def test_second_ingest_is_refused_unless_replace(conn, tmp_path):
    pdf = tmp_path / "twice_test.pdf"
    make_pdf(pdf, ["text"])
    first = ingestion.ingest_pdf(conn, pdf, **COMMON)
    with pytest.raises(ingestion.AlreadyIngested):
        ingestion.ingest_pdf(conn, pdf, **COMMON)

    second = ingestion.ingest_pdf(conn, pdf, replace=True, **COMMON)
    assert second.document_id != first.document_id
    count = conn.execute("SELECT COUNT(*) FROM documents WHERE filename = %s;", (pdf.name,)).fetchone()[0]
    assert count == 1


def test_invalid_vision_mode_is_rejected(conn, tmp_path):
    pdf = tmp_path / "mode_test.pdf"
    make_pdf(pdf, ["text"])
    with pytest.raises(ValueError):
        ingestion.ingest_pdf(conn, pdf, vision="everything", **COMMON)


def test_several_images_become_one_document_with_one_page_each(conn, tmp_path):
    paths = []
    for i in range(2):
        path = tmp_path / f"notes_{i}.png"
        Image.new("RGB", (60, 40), (i * 100, 50, 50)).save(path)
        paths.append(path)

    replies = iter(["First page of notes", "Second page of notes"])
    result = ingestion.ingest_images(
        conn, paths, name="Lecture notes test",
        transcribe=lambda image, use_cache=True: next(replies), **COMMON,
    )
    assert result.pages == 2 and result.vision_pages == [1, 2]
    text = stored_text(conn, result.document_id)
    assert text == {1: "First page of notes", 2: "Second page of notes"}
    file_type = conn.execute("SELECT file_type FROM documents WHERE id = %s;", (result.document_id,)).fetchone()[0]
    assert file_type == "image"


def test_bad_image_is_rejected_before_any_vision_call(conn, tmp_path):
    bad = tmp_path / "notes.gif"
    bad.write_bytes(b"x")
    vision = Vision()
    with pytest.raises(Exception, match="Unsupported"):
        ingestion.ingest_images(conn, [bad], transcribe=vision, **COMMON)
    assert vision.calls == 0


def test_diagrams_mode_reports_only_pages_where_a_diagram_was_added(conn, tmp_path):
    pdf = tmp_path / "no_diagram_test.pdf"
    make_pdf(pdf, ["text", "text"])
    result = ingestion.ingest_pdf(conn, pdf, vision="diagrams",
                                  transcribe=Vision("Just text, no picture."), **COMMON)
    assert result.vision_calls == 2
    assert result.vision_pages == []                          # nothing from vision was used
    source = conn.execute("SELECT source_method FROM documents WHERE id = %s;", (result.document_id,)).fetchone()[0]
    assert source == "text"


def test_page_title_is_the_first_nonempty_line_shortened():
    assert ingestion._page_title("\n\nPractice problem 2 · enzymatic\nbody text") == "Practice problem 2 · enzymatic"
    assert ingestion._page_title("one two three four", max_words=2) == "one two"
    assert ingestion._page_title("   \n  ") == ""
