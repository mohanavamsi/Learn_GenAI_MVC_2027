"""
Session 10 - Part 5, Demo 2 - Structured output with a Pydantic schema (Gemini).

Set response_mime_type to JSON and pass the Pydantic class as response_schema;
response.parsed gives back a validated object, so your code never crashes on malformed JSON.

Run:      python 03_structured_output_gemini.py      (1 request)
Expected: an Invoice object, the same data as JSON, and the total with 18% GST added.
"""
# Setup line (same in every program): lets Python find the shared "common" folder. You can skip reading it.
import sys, pathlib; sys.path.append(str(next(p for p in pathlib.Path(__file__).resolve().parents if (p / "common").is_dir())))
import json
from pydantic import BaseModel
from common.config import gemini_client, gemini_config, GEMINI_MODEL


class Invoice(BaseModel):          # STEP 1: describe the data you want
    vendor: str
    invoice_number: str
    date: str
    total_amount: float
    currency: str
    line_items: list[str]


TEXT = """INVOICE #INV-2291 from Sri Lakshmi Traders, dated 12 Oct 2026.
2 x Office chairs, 1 x Standing desk. Grand total: INR 38,500."""

# STEP 2: ask for JSON that matches the schema
r = gemini_client().models.generate_content(
    model=GEMINI_MODEL,
    contents=f"Extract the invoice details.\n<invoice>{TEXT}</invoice>",
    config=gemini_config(response_mime_type="application/json", response_schema=Invoice),
)
inv = r.parsed                                 # STEP 3: a real Invoice object
print(inv)
print(json.dumps(inv.model_dump(), indent=2))
print("Total + 18% GST =", round(inv.total_amount * 1.18, 2))   # use it like normal data
