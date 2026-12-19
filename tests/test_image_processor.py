"""Tests for app/services/image_processor.py. No network, no API key: the vision model is faked."""

import pymupdf
import pytest
from PIL import Image

from app.services import image_processor as ip


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ip, "CACHE_DIR", tmp_path / "cache")


class FakeClient:
    """Mimics client.models.generate_content; replies from a list (an item may be an Exception)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        class Response:
            text = reply

        return Response()


def small_image(color=(255, 0, 0), size=(40, 30)):
    return Image.new("RGB", size, color)


# ---------- preparing images ----------
def test_prepare_image_shrinks_large_images_and_keeps_ratio():
    big = Image.new("RGBA", (4000, 2000))
    result = ip.prepare_image(big)
    assert result.mode == "RGB"
    assert max(result.size) == ip.MAX_SIDE
    assert result.size == (2000, 1000)


def test_prepare_image_leaves_small_images_alone():
    assert ip.prepare_image(small_image()).size == (40, 30)


def test_load_image_file_accepts_png(tmp_path):
    path = tmp_path / "note.png"
    small_image().save(path)
    assert ip.load_image_file(path).size == (40, 30)


def test_load_image_file_rejects_wrong_type(tmp_path):
    path = tmp_path / "note.gif"
    path.write_bytes(b"x")
    with pytest.raises(ip.ImageError, match="Unsupported"):
        ip.load_image_file(path)


def test_load_image_file_rejects_missing_file(tmp_path):
    with pytest.raises(ip.ImageError, match="not found"):
        ip.load_image_file(tmp_path / "nope.png")


def test_load_image_file_rejects_files_that_are_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(ip, "MAX_FILE_MB", 0.00001)  # about 10 bytes
    path = tmp_path / "big.png"
    small_image().save(path)
    with pytest.raises(ip.ImageError, match="limit"):
        ip.load_image_file(path)


def test_load_image_file_rejects_corrupt_images(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"this is not a jpeg")
    with pytest.raises(ip.ImageError, match="Cannot read"):
        ip.load_image_file(path)


def test_render_page_returns_an_rgb_image(tmp_path):
    pdf = tmp_path / "p.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "hello")
    doc.save(pdf)
    doc.close()
    with pymupdf.open(pdf) as opened:
        image = ip.render_page(opened[0], dpi=100)
    assert image.mode == "RGB" and max(image.size) <= ip.MAX_SIDE


# ---------- cache key ----------
def test_cache_key_depends_on_image_model_and_prompt():
    a, b = small_image((1, 2, 3)), small_image((9, 9, 9))
    base = ip.cache_key(a, "m1", "p1")
    assert base == ip.cache_key(a, "m1", "p1")
    assert base != ip.cache_key(b, "m1", "p1")
    assert base != ip.cache_key(a, "m2", "p1")
    assert base != ip.cache_key(a, "m1", "p2")


# ---------- calling the model ----------
def test_transcribe_returns_text_and_uses_the_cache_second_time():
    client = FakeClient(["Hello from the page"])
    image = small_image()
    assert ip.transcribe_image(image, client=client) == "Hello from the page"
    assert ip.transcribe_image(image, client=client) == "Hello from the page"
    assert client.calls == 1


def test_transcribe_can_skip_the_cache():
    client = FakeClient(["one", "two"])
    image = small_image()
    assert ip.transcribe_image(image, client=client, use_cache=False) == "one"
    assert ip.transcribe_image(image, client=client, use_cache=False) == "two"


def test_transient_errors_are_retried_with_backoff():
    client = FakeClient([RuntimeError("503 UNAVAILABLE"), RuntimeError("429 RESOURCE_EXHAUSTED"), "ok"])
    waits = []
    text = ip.transcribe_image(small_image(), client=client, sleep=waits.append)
    assert text == "ok"
    assert client.calls == 3
    assert waits == [2.0, 4.0]


def test_permanent_errors_are_not_retried():
    client = FakeClient([ValueError("400 invalid argument")])
    with pytest.raises(ValueError):
        ip.transcribe_image(small_image(), client=client, sleep=lambda s: None)
    assert client.calls == 1


def test_gives_up_after_max_retries():
    client = FakeClient([RuntimeError("503 UNAVAILABLE")] * 3)
    with pytest.raises(RuntimeError):
        ip.transcribe_image(small_image(), client=client, max_retries=3, sleep=lambda s: None)
    assert client.calls == 3


def test_empty_answers_are_not_cached():
    client = FakeClient(["", "real text"])
    image = small_image()
    assert ip.transcribe_image(image, client=client) == ""
    assert ip.transcribe_image(image, client=client) == "real text"


# ---------- reading the answer ----------
def test_extract_diagrams_finds_every_tagged_description():
    text = "Title\n<diagram>Membrane 4 holds a d.\nIt is inside 3 [ [ ]4 ]3.</diagram>\nBody\n<DIAGRAM>Second</DIAGRAM>"
    assert ip.extract_diagrams(text) == ["Membrane 4 holds a d. It is inside 3 [ [ ]4 ]3.", "Second"]


def test_extract_diagrams_ignores_unclosed_tags():
    assert ip.extract_diagrams("<diagram>never closed") == []


def test_clean_vision_text_replaces_tags_and_strips_fences():
    raw = "```markdown\nSlide title\n<diagram>Three boxes</diagram>\n```"
    assert ip.clean_vision_text(raw) == "Slide title\nDiagram: Three boxes"
