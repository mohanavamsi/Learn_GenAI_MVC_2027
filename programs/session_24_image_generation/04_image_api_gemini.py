"""
Session 24 - Bonus - No GPU? Generate images through the Gemini API (an image-capable Gemini model).

The image model replies with "parts": some parts are text, and the image arrives as inline bytes.
The model name changes often: set GEMINI_IMAGE_MODEL in .env (python check_setup.py --models lists
models; image models have "image" in the name). Image generation usually needs billing enabled.

Run:      python 04_image_api_gemini.py
Expected: outputs/api_gemini.png
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import os
from google.genai import types
from common.config import gemini_client

IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)

# STEP 1: ask for an IMAGE (and optionally some text) back
r = gemini_client().models.generate_content(model=IMAGE_MODEL,
        contents="A cozy Indian tea stall at sunrise, watercolor style",
        config=types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"]))

# STEP 2: find the part that holds image bytes and save it
saved = False
for part in r.candidates[0].content.parts:
    if part.inline_data:                                     # image bytes come back as inline data
        (OUT / "api_gemini.png").write_bytes(part.inline_data.data)
        print("Saved", OUT / "api_gemini.png")
        saved = True
    elif part.text:
        print("Model says:", part.text)
if not saved:
    print("No image came back. Check GEMINI_IMAGE_MODEL in .env and whether your account allows image generation.")
