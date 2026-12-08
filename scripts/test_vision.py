"""
test_vision.py - Try a vision LLM on your own study-material images.

Setup:
    pip install google-genai pillow python-dotenv
    Put your key in a .env file:   GEMINI_API_KEY=your_key_here
    (Get a free key from Google AI Studio.)

Usage:
    1. Create a folder called "samples" next to this script.
    2. Drop 5-6 test images in it: a screenshot, a textbook photo,
       neat handwriting, messy handwriting, a diagram, a blurry photo.
    3. Run:  python test_vision.py
    4. Check the "outputs" folder and compare each .txt with the original image.
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from PIL import Image

load_dotenv(override=True)

API_KEY = os.getenv("GEMINI_API_KEY")
# Model names change over time. If you get a "model not found" error,
# check Google AI Studio for the current Flash model and set GEMINI_MODEL in .env
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SAMPLES_DIR = Path("samples")
OUTPUT_DIR = Path("outputs")
MAX_SIDE = 2000  # resize big phone photos before sending
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

PROMPT = """You are extracting study material from an image so it can be used
for question answering and quiz generation later.

Rules:
1. Transcribe ALL text exactly as written, keeping the original order and structure.
2. If a diagram, flowchart, graph or figure is present, describe it in words
   (what it shows, labels, and how the parts connect) inside [DIAGRAM: ...].
3. Write math formulas in plain text or LaTeX.
4. Convert tables to markdown tables.
5. If any part is unclear or unreadable, write [unclear] instead of guessing.
6. Do not add explanations or information that is not in the image.
"""


def load_and_resize(path: Path) -> Image.Image:
    img = Image.open(path)
    img = img.convert("RGB")  # handles PNG with alpha, etc.
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))
    return img


def extract_text(client: genai.Client, img: Image.Image) -> str:
    response = client.models.generate_content(
        model=MODEL,
        contents=[PROMPT, img],
    )
    return response.text or ""


def main() -> None:
    if not API_KEY:
        raise SystemExit("GEMINI_API_KEY not found. Add it to your .env file.")

    if not SAMPLES_DIR.exists():
        SAMPLES_DIR.mkdir()
        raise SystemExit("Created 'samples' folder. Add some images and run again.")

    images = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not images:
        raise SystemExit("No images found in 'samples'. Add PNG/JPG/WEBP files.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    client = genai.Client(api_key=API_KEY)

    print(f"Model: {MODEL} | Images: {len(images)}\n")
    results = []

    for path in images:
        print(f"Processing {path.name} ...", end=" ", flush=True)
        start = time.time()
        try:
            img = load_and_resize(path)
            text = extract_text(client, img)
            elapsed = time.time() - start

            out_file = OUTPUT_DIR / f"{path.stem}.txt"
            out_file.write_text(text, encoding="utf-8")

            unclear = text.lower().count("[unclear]")
            results.append((path.name, len(text.split()), unclear, elapsed, "ok"))
            print(f"done in {elapsed:.1f}s")
        except Exception as e:  # keep going if one image fails
            results.append((path.name, 0, 0, time.time() - start, f"error: {e}"))
            print(f"FAILED ({e})")

    print("\n" + "=" * 70)
    print(f"{'Image':<28}{'Words':>8}{'[unclear]':>11}{'Time(s)':>10}  Status")
    print("-" * 70)
    for name, words, unclear, secs, status in results:
        print(f"{name:<28}{words:>8}{unclear:>11}{secs:>10.1f}  {status}")
    print("=" * 70)
    print(f"\nExtracted text saved in '{OUTPUT_DIR}/'. Compare each file with its image.")


if __name__ == "__main__":
    main()