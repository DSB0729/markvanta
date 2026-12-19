"""
image_processor.py - turn images into text with a vision model (Gemini).

Handles three kinds of input:
  - photos / screenshots uploaded by the user (PNG, JPG, WEBP)
  - PDF pages rendered to an image (scanned pages, or pages with diagrams)
  - the prompt in app/prompts/vision_prompt.txt tells the model what to extract

Vision calls are slow and use API quota, so every result is cached on disk
(outputs/vision_cache). Re-ingesting the same page with the same model and
prompt costs nothing.
"""

import hashlib
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageOps

load_dotenv(override=True)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_FILE_MB = 15
MAX_SIDE = 2000  # longest side in pixels, to keep calls fast and cheap
DEFAULT_MODEL = "gemini-3.5-flash-lite"

_APP_DIR = Path(__file__).resolve().parent.parent
PROMPT_FILE = _APP_DIR / "prompts" / "vision_prompt.txt"
CACHE_DIR = _APP_DIR.parent / "outputs" / "vision_cache"


class ImageError(ValueError):
    """The file is not a usable image (wrong type, too big, unreadable)."""


def vision_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def load_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------- preparing images
def prepare_image(img: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """RGB, with the longest side at most max_side pixels."""
    img = img.convert("RGB")
    width, height = img.size
    if max(width, height) > max_side:
        scale = max_side / max(width, height)
        img = img.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
    return img


def load_image_file(path: str | Path) -> Image.Image:
    """Validate and load an uploaded image. Raises ImageError with a clear message."""
    path = Path(path)
    if not path.exists():
        raise ImageError(f"File not found: {path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ImageError(f"Unsupported file type '{path.suffix}'. Allowed: {allowed}")
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise ImageError(f"{path.name} is {size_mb:.1f} MB; the limit is {MAX_FILE_MB} MB")
    try:
        with Image.open(path) as opened:
            opened.load()
            upright = ImageOps.exif_transpose(opened)  # phone photos store rotation in metadata
            return prepare_image(upright)
    except Exception as e:
        raise ImageError(f"Cannot read {path.name} as an image: {e}") from e


def render_page(page, dpi: int = 150) -> Image.Image:
    """Render a PyMuPDF page to an image (used for scanned pages and diagram pages)."""
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return prepare_image(image)


# ---------------------------------------------------------------- calling the model
def cache_key(img: Image.Image, model: str, prompt: str) -> str:
    digest = hashlib.sha256()
    digest.update(repr(img.size).encode())
    digest.update(img.tobytes())
    digest.update(model.encode())
    digest.update(prompt.encode())
    return digest.hexdigest()


def _make_client():
    from google import genai  # imported here so the module loads without the package

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found. Add it to your .env file.")
    return genai.Client(api_key=api_key)


def _is_transient(error: Exception) -> bool:
    """Rate limits and temporary server problems are worth retrying."""
    text = f"{type(error).__name__} {error}".lower()
    markers = ("429", "500", "502", "503", "504", "unavailable", "resource_exhausted",
               "rate", "overloaded", "timeout", "deadline")
    return any(marker in text for marker in markers)


def transcribe_image(
    img: Image.Image,
    *,
    use_cache: bool = True,
    client=None,
    max_retries: int = 4,
    sleep=time.sleep,
) -> str:
    """Send one image to the vision model and return the extracted text ("" if none)."""
    prompt, model = load_prompt(), vision_model()
    cache_file = CACHE_DIR / f"{cache_key(img, model, prompt)}.txt"
    if use_cache and cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    client = client or _make_client()
    delay = 2.0
    response = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=[prompt, img])
            break
        except Exception as e:
            if attempt == max_retries or not _is_transient(e):
                raise
            sleep(delay)
            delay *= 2

    text = (getattr(response, "text", None) or "").strip()
    if text and use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- reading the answer
_DIAGRAM = re.compile(r"<diagram>(.*?)</diagram>", re.IGNORECASE | re.DOTALL)


def extract_diagrams(vision_text: str) -> list[str]:
    """The descriptions the model wrapped in <diagram> tags."""
    return [" ".join(m.split()) for m in _DIAGRAM.findall(vision_text) if m.strip()]


def clean_vision_text(vision_text: str) -> str:
    """Turn the model's output into plain text for chunking: remove code fences
    and replace the diagram tags with a readable label."""
    text = vision_text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", text)
    text = re.sub(r"<diagram>\s*", "Diagram: ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*</diagram>", "", text, flags=re.IGNORECASE)
    return text.strip()
