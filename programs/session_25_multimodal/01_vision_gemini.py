"""
Session 25 - Part 3 - Vision with Gemini: read a chart, extract a bill into structured JSON.

Good habits for images: put the image BEFORE the question, and allow the model to say
"I can't read this" instead of guessing. For documents like bills, ask for a Pydantic schema,
then do the maths in normal Python (models are bad at arithmetic, code is perfect at it).

Run:      python 00_make_samples.py   (once)   then   python 01_vision_gemini.py   (2 requests)
Expected: the chart values + 2 insights, then a Bill object and the split per person.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
from google.genai import types
from pydantic import BaseModel
from common.config import gemini_client, gemini_config, GEMINI_MODEL, data_path

client = gemini_client()
# helper: load an image from data/ as a Gemini "Part"
img = lambda name: types.Part.from_bytes(data=data_path(__file__, name).read_bytes(), mime_type="image/png")

# STEP 1: read a chart (image first, then the question)
r = client.models.generate_content(model=GEMINI_MODEL, config=gemini_config(), contents=[
    img("chart.png"), "List the values you can read, then give 2 insights. If a value is hard to read, say so."])
print("CHART:\n", r.text)


class Item(BaseModel):
    name: str
    qty: int
    price: float


class Bill(BaseModel):
    items: list[Item]
    subtotal: float
    tax: float
    total: float


# STEP 2: bill image -> validated Bill object -> normal Python maths
bill = client.models.generate_content(model=GEMINI_MODEL, contents=[img("bill.png"), "Extract this restaurant bill."],
                                      config=gemini_config(response_mime_type="application/json", response_schema=Bill)).parsed
print("\nBILL:", bill)
print("Per person (4 friends): Rs", round(bill.total / 4, 2))
