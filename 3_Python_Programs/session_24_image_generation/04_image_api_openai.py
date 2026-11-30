"""
Session 24 - Bonus - No GPU? Generate images through the OpenAI Images API.

The image is generated on OpenAI's servers and comes back as base64 text, which we decode into a PNG.
Image generation is billed per image (check the pricing page), so run it a few times, not in a loop.

Run:      python 04_image_api_openai.py
Expected: outputs/api_openai.png
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import base64, os
from common.config import openai_client

IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")      # set in .env; names change over time
OUT = pathlib.Path(__file__).with_name("outputs"); OUT.mkdir(exist_ok=True)

# STEP 1: describe the image (the same prompt as the local diffusion demos, so you can compare)
r = openai_client().images.generate(model=IMAGE_MODEL, size="1024x1024",
                                    prompt="A cozy Indian tea stall at sunrise, watercolor style")

# STEP 2: the image arrives as base64 text -> decode the bytes and save them as a PNG file
(OUT / "api_openai.png").write_bytes(base64.b64decode(r.data[0].b64_json))
print("Saved", OUT / "api_openai.png")
