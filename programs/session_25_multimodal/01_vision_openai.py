"""
Session 25 - Part 3 - Vision with OpenAI: read a chart, extract a bill into structured JSON.

Good habits for images: put the image BEFORE the question, and allow the model to say
"I can't read this" instead of guessing. For documents like bills, ask for a Pydantic schema,
then do the maths in normal Python (models are bad at arithmetic, code is perfect at it).

Run:      python 00_make_samples.py   (once)   then   python 01_vision_openai.py
Expected: the chart values + 2 insights, then a Bill object and the split per person.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import base64
from pydantic import BaseModel
from common.config import openai_client, OPENAI_MODEL, data_path

client = openai_client()


def image_part(name):
    b64 = base64.standard_b64encode(data_path(__file__, name).read_bytes()).decode()
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


# 1. read a chart (images BEFORE the question; allow "unreadable")
r = client.responses.create(model=OPENAI_MODEL, input=[{"role": "user", "content": [
    image_part("chart.png"),
    {"type": "input_text", "text": "List the values you can read, then give 2 insights. "
                                   "If a value is hard to read, say so instead of guessing."}]}])
print("CHART:\n", r.output_text)


# 2. bill -> validated structured data, then compute with normal code
class Item(BaseModel):
    name: str
    qty: int
    price: float


class Bill(BaseModel):
    items: list[Item]
    subtotal: float
    tax: float
    total: float


bill = client.responses.parse(model=OPENAI_MODEL, text_format=Bill, input=[{"role": "user", "content": [
    image_part("bill.png"), {"type": "input_text", "text": "Extract this restaurant bill."}]}]).output_parsed
print("\nBILL:", bill)
print("Per person (4 friends): Rs", round(bill.total / 4, 2))
