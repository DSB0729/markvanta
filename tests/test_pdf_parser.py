"""
Tests for app/services/pdf_parser.py.
Run from the project root:  python -m pytest -q
(first install it with:     python -m pip install pytest)
"""

import pymupdf
import pytest

from app.services.pdf_parser import clean_text, extract_pdf, pages_as_tuples

LONG_TEXT = " ".join(["Finite state machines have states and transitions."] * 6)


def make_pdf(path, page_texts):
    """Build a small PDF where each page holds the given text ("" = blank page)."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
    doc.save(path)
    doc.close()


def test_page_numbers_and_text(tmp_path):
    pdf = tmp_path / "notes.pdf"
    make_pdf(pdf, [LONG_TEXT, LONG_TEXT + " Second page."])
    pages = extract_pdf(pdf)

    assert [p.page_number for p in pages] == [1, 2]
    assert "state machines" in pages[0].text
    assert "Second page" in pages[1].text
    assert not pages[0].needs_vision


def test_blank_page_is_flagged_for_vision(tmp_path):
    pdf = tmp_path / "mixed.pdf"
    make_pdf(pdf, [LONG_TEXT, ""])
    pages = extract_pdf(pdf)

    assert pages[0].needs_vision is False
    assert pages[1].needs_vision is True
    assert pages[1].word_count == 0


def test_pages_as_tuples(tmp_path):
    pdf = tmp_path / "t.pdf"
    make_pdf(pdf, [LONG_TEXT])
    result = pages_as_tuples(extract_pdf(pdf))

    assert result[0][0] == 1
    assert isinstance(result[0][1], str)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "does_not_exist.pdf")


def test_clean_text_joins_hyphenated_words_and_trims_blank_lines():
    raw = "Informa-\ntion   theory\n\n\n\nis fun  \n"
    assert clean_text(raw) == "Information theory\n\nis fun"


def test_side_by_side_columns_are_not_interleaved(tmp_path):
    """Regression test: three cards at the same height must stay separate."""
    columns = [
        "Membranes split the cell into separate regions.",
        "Each region holds a multiset of symbols, such as a2b.",
        "Rules rewrite objects and move them across membranes.",
    ]
    pdf = tmp_path / "cards.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for i, text in enumerate(columns):
        x = 40 + i * 180
        page.insert_textbox(pymupdf.Rect(x, 100, x + 160, 300), text, fontsize=11)
    doc.save(pdf)
    doc.close()

    page_text = " ".join(extract_pdf(pdf, min_words=1)[0].text.split())
    for sentence in columns:
        assert sentence in page_text
