"""
Tests for app/services/chunker.py. Run from the project root:  python -m pytest -q
"""

import pytest

from app.services.chunker import chunk_document, chunk_page_text


def make_paragraph(label: str, n_words: int) -> str:
    return " ".join(f"{label}{i}" for i in range(n_words))


def test_short_page_is_one_chunk_with_correct_page_number():
    chunks = chunk_document([(3, "Skin membrane: the outermost one.")])
    assert len(chunks) == 1
    assert chunks[0].page_number == 3
    assert chunks[0].chunk_index == 0


def test_chunks_never_cross_pages():
    pages = [(1, make_paragraph("alpha", 200)), (2, make_paragraph("beta", 200))]
    chunks = chunk_document(pages, max_words=100, overlap_words=10)

    for c in chunks:
        if c.page_number == 1:
            assert "beta" not in c.content
        else:
            assert "alpha" not in c.content
    assert {c.page_number for c in chunks} == {1, 2}


def test_chunk_indexes_are_sequential_across_pages():
    pages = [(1, make_paragraph("a", 250)), (2, make_paragraph("b", 250))]
    chunks = chunk_document(pages, max_words=100, overlap_words=10)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunks_respect_size_limit_plus_overlap():
    text = "\n\n".join(make_paragraph(f"p{i}_", 60) for i in range(10))
    for c in chunk_document([(1, text)], max_words=150, overlap_words=30):
        assert c.word_count <= 150 + 30


def test_paragraphs_are_kept_together_when_they_fit():
    text = make_paragraph("one", 70) + "\n\n" + make_paragraph("two", 70)
    chunks = chunk_document([(1, text)], max_words=100, overlap_words=0)
    assert len(chunks) == 2
    assert chunks[0].content == make_paragraph("one", 70)


def test_consecutive_chunks_on_a_page_overlap():
    text = make_paragraph("one", 80) + "\n\n" + make_paragraph("two", 80)
    first, second = chunk_page_text(text, max_words=100, overlap_words=10)
    tail = first.split()[-10:]
    assert second.split()[:10] == tail


def test_long_paragraph_without_blank_lines_is_split_and_nothing_is_lost():
    sentence = "This sentence has exactly seven words."
    text = " ".join([sentence] * 60)  # 420 words, one paragraph
    chunks = chunk_page_text(text, max_words=100, overlap_words=0)

    assert len(chunks) > 1
    assert all(len(c.split()) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_single_giant_sentence_is_cut_by_words():
    text = make_paragraph("w", 350)  # no punctuation at all
    chunks = chunk_page_text(text, max_words=100, overlap_words=0)
    assert all(len(c.split()) <= 100 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_empty_pages_produce_no_chunks():
    chunks = chunk_document([(1, ""), (2, "   \n\n "), (3, "Real text here.")])
    assert [c.page_number for c in chunks] == [3]
    assert chunks[0].chunk_index == 0


def test_invalid_settings_raise():
    with pytest.raises(ValueError):
        chunk_document([(1, "x")], max_words=0)
    with pytest.raises(ValueError):
        chunk_document([(1, "x")], max_words=50, overlap_words=50)
